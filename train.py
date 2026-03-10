"""
Training script for GCP marker detection + classification.

Usage:
    python train.py --train_dir path/to/train_dataset --epochs 30 --batch_size 16
"""
import os
import argparse
import json
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import f1_score
from tqdm import tqdm

from dataset import GCPDataset, get_transforms, IMG_SIZE
from model import GCPModel, GCPLoss


def compute_pck(pred_kps, gt_kps, orig_sizes, thresholds=[10, 25, 50]):
    """
    Percentage of Correct Keypoints at given pixel thresholds.
    pred_kps, gt_kps: list of (x, y) in normalized [0,1] coords
    orig_sizes: list of (w, h) original image sizes
    """
    results = {t: 0 for t in thresholds}
    n = len(pred_kps)
    for (px, py), (gx, gy), (w, h) in zip(pred_kps, gt_kps, orig_sizes):
        # Convert normalized to pixel coords
        px_abs = px * w
        py_abs = py * h
        gx_abs = gx * w
        gy_abs = gy * h
        dist = np.sqrt((px_abs - gx_abs)**2 + (py_abs - gy_abs)**2)
        for t in thresholds:
            if dist <= t:
                results[t] += 1
    return {t: results[t] / n * 100 for t in thresholds}


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for images, keypoints, labels, _ in tqdm(loader, desc="Train", leave=False):
        images = images.to(device)
        keypoints = keypoints.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        pred_kp, pred_cls = model(images)
        loss, _, _ = criterion(pred_kp, pred_cls, keypoints, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def val_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_pred_kps, all_gt_kps = [], []
    all_pred_cls, all_gt_cls = [], []

    for images, keypoints, labels, _ in tqdm(loader, desc="Val", leave=False):
        images = images.to(device)
        keypoints = keypoints.to(device)
        labels = labels.to(device)

        pred_kp, pred_cls = model(images)
        loss, _, _ = criterion(pred_kp, pred_cls, keypoints, labels)
        total_loss += loss.item()

        all_pred_kps.extend(pred_kp.cpu().numpy().tolist())
        all_gt_kps.extend(keypoints.cpu().numpy().tolist())
        all_pred_cls.extend(pred_cls.argmax(1).cpu().numpy().tolist())
        all_gt_cls.extend(labels.cpu().numpy().tolist())

    # PCK with normalized coords - use IMG_SIZE as proxy for pixel space
    # (actual pixel accuracy computed during inference with real image sizes)
    fake_sizes = [(IMG_SIZE, IMG_SIZE)] * len(all_pred_kps)
    pck = compute_pck(all_pred_kps, all_gt_kps, fake_sizes, thresholds=[10, 25, 50])
    pck_scaled = {
        f"PCK@{t}px (on {IMG_SIZE}px img)": v for t, v in pck.items()
    }

    f1 = f1_score(all_gt_cls, all_pred_cls, average='macro', zero_division=0)

    return total_loss / len(loader), pck_scaled, f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_dir', type=str, required=True,
                        help='Path to train_dataset directory')
    parser.add_argument('--labels_json', type=str, default=None,
                        help='Path to curated_gcp_marks.json (default: train_dir/curated_gcp_marks.json)')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--val_split', type=float, default=0.15)
    parser.add_argument('--save_dir', type=str, default='checkpoints')
    parser.add_argument('--num_workers', type=int, default=4)
    args = parser.parse_args()

    labels_json = args.labels_json or os.path.join(args.train_dir, 'curated_gcp_marks.json')

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Dataset
    full_dataset = GCPDataset(args.train_dir, labels_json, transform=None)
    n_val = int(len(full_dataset) * args.val_split)
    n_train = len(full_dataset) - n_val
    train_ds, val_ds = random_split(
        full_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    # Apply transforms
    train_ds.dataset.transform = get_transforms(train=True)
    # We need separate transform for val - use a wrapper approach
    class ValSubset(torch.utils.data.Dataset):
        def __init__(self, subset):
            self.subset = subset
            self.transform = get_transforms(train=False)

        def __len__(self):
            return len(self.subset)

        def __getitem__(self, idx):
            # Temporarily swap transform
            orig_transform = self.subset.dataset.transform
            self.subset.dataset.transform = self.transform
            item = self.subset[idx]
            self.subset.dataset.transform = orig_transform
            return item

    val_dataset = ValSubset(val_ds)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers, pin_memory=True)

    print(f"Train: {n_train} | Val: {n_val}")

    # Model, optimizer, scheduler
    model = GCPModel(num_classes=3, pretrained=True).to(device)
    criterion = GCPLoss(alpha=10.0, beta=1.0)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_f1 = 0
    best_pck25 = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, pck, f1 = val_epoch(model, val_loader, criterion, device)
        scheduler.step()

        pck_25_key = [k for k in pck if '25' in k][0]
        pck_25 = pck[pck_25_key]

        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"PCK@25: {pck_25:.1f}% | F1: {f1:.4f}")

        history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'pck': pck,
            'macro_f1': f1
        })

        # Save best model (composite score)
        score = 0.5 * (pck_25 / 100) + 0.5 * f1
        best_score = 0.5 * (best_pck25 / 100) + 0.5 * best_f1
        if score > best_score:
            best_f1 = f1
            best_pck25 = pck_25
            ckpt_path = os.path.join(args.save_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'pck': pck,
                'macro_f1': f1,
            }, ckpt_path)
            print(f"  ✓ Saved best model (PCK@25={pck_25:.1f}%, F1={f1:.4f})")

    # Save training history
    with open(os.path.join(args.save_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete. Best PCK@25: {best_pck25:.1f}%, Best F1: {best_f1:.4f}")


if __name__ == '__main__':
    main()
