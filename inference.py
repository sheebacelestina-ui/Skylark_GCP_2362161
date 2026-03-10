"""
Inference script for GCP marker detection + classification.

Usage:
    python inference.py \
        --test_dir path/to/test_dataset \
        --checkpoint checkpoints/best_model.pth \
        --output_json predictions.json \
        --output_viz viz_outputs/   # optional: save annotated images
"""
import os
import json
import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F
from torchvision import transforms
from tqdm import tqdm

from dataset import IMG_SIZE, IDX_TO_SHAPE
from model import GCPModel

NORM_MEAN = (0.485, 0.456, 0.406)
NORM_STD = (0.229, 0.224, 0.225)


def get_inference_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ])


def find_images(test_dir):
    """Recursively find all images in test_dir."""
    exts = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}
    results = []
    for root, dirs, files in os.walk(test_dir):
        for f in files:
            if os.path.splitext(f)[1] in exts:
                full_path = os.path.join(root, f)
                rel_path = os.path.relpath(full_path, test_dir)
                results.append((rel_path, full_path))
    return sorted(results)


def draw_prediction(image_pil, x, y, shape, conf=None):
    """
    Draw a clear, professional annotation on the image:
      - Large crosshair lines pointing to the GCP center
      - Filled circle at the exact center point
      - Outer ring for visibility on any background
      - Semi-transparent label box with shape + confidence
    """
    # Work on RGBA for transparency support
    image_rgba = image_pil.convert("RGBA")
    overlay = Image.new("RGBA", image_rgba.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    ix, iy = int(x), int(y)
    W, H = image_pil.size

    # Scale crosshair size relative to image size
    arm = max(40, int(min(W, H) * 0.03))   # crosshair arm length
    lw  = max(3, int(min(W, H) * 0.003))   # line width
    r_inner = max(10, int(min(W, H) * 0.008))
    r_outer = r_inner + lw + 2

    # ── Crosshair shadow (black, slightly offset for contrast) ──
    offset = lw
    for dx, dy in [(offset, offset)]:
        draw.line([(ix - arm + dx, iy + dy), (ix + arm + dx, iy + dy)],
                  fill=(0, 0, 0, 180), width=lw)
        draw.line([(ix + dx, iy - arm + dy), (ix + dx, iy + arm + dy)],
                  fill=(0, 0, 0, 180), width=lw)

    # ── Crosshair (bright red) ──
    draw.line([(ix - arm, iy), (ix + arm, iy)], fill=(255, 50, 50, 230), width=lw)
    draw.line([(ix, iy - arm), (ix, iy + arm)], fill=(255, 50, 50, 230), width=lw)

    # ── Outer ring (white) for visibility ──
    draw.ellipse([(ix - r_outer, iy - r_outer), (ix + r_outer, iy + r_outer)],
                 outline=(255, 255, 255, 220), width=lw)

    # ── Inner filled circle (red) = exact center ──
    draw.ellipse([(ix - r_inner, iy - r_inner), (ix + r_inner, iy + r_inner)],
                 fill=(255, 50, 50, 240), outline=(255, 255, 255, 255), width=2)

    # ── Label box ──
    label_line1 = f"GCP: {shape}"
    label_line2 = f"Conf: {conf:.0%}" if conf is not None else ""
    label_lines = [l for l in [label_line1, label_line2] if l]

    font_size = max(16, int(min(W, H) * 0.018))
    char_w = int(font_size * 0.6)
    line_h = int(font_size * 1.4)
    box_w = max(len(l) for l in label_lines) * char_w + 16
    box_h = len(label_lines) * line_h + 12

    # Position: prefer right of center, shift if near edge
    lx = ix + r_outer + 10
    ly = iy - box_h // 2
    if lx + box_w > W - 10:
        lx = ix - r_outer - box_w - 10
    ly = max(5, min(ly, H - box_h - 5))

    # Semi-transparent dark background
    draw.rounded_rectangle([lx - 4, ly - 4, lx + box_w, ly + box_h],
                            radius=6, fill=(10, 10, 10, 200),
                            outline=(255, 255, 255, 180), width=2)

    # Text
    for i, line in enumerate(label_lines):
        color = (255, 230, 0, 255) if i == 0 else (180, 255, 180, 255)
        draw.text((lx + 4, ly + 4 + i * line_h), line, fill=color)

    # Merge overlay onto image
    combined = Image.alpha_composite(image_rgba, overlay)
    return combined.convert("RGB")


@torch.no_grad()
def run_inference(model, test_dir, device, output_json, output_viz=None):
    model.eval()
    transform = get_inference_transform()

    if output_viz:
        os.makedirs(output_viz, exist_ok=True)

    image_files = find_images(test_dir)
    print(f"Found {len(image_files)} images in {test_dir}")

    predictions = {}

    for rel_path, full_path in tqdm(image_files, desc="Inference"):
        try:
            img_pil = Image.open(full_path).convert('RGB')
            orig_w, orig_h = img_pil.size

            # Preprocess
            tensor = transform(img_pil).unsqueeze(0).to(device)

            # Forward pass
            pred_kp, pred_cls = model(tensor)

            # Denormalize keypoint to original image pixel coords
            kp = pred_kp[0].cpu().numpy()
            x_abs = float(kp[0] * orig_w)
            y_abs = float(kp[1] * orig_h)

            # Classification
            probs = F.softmax(pred_cls[0], dim=0).cpu().numpy()
            shape_idx = int(probs.argmax())
            shape = IDX_TO_SHAPE[shape_idx]
            conf = float(probs[shape_idx])

            # Store prediction (matching training label format exactly)
            predictions[rel_path] = {
                "mark": {
                    "x": round(x_abs, 2),
                    "y": round(y_abs, 2)
                },
                "verified_shape": shape
            }

            # Optional: save annotated image
            if output_viz:
                annotated = draw_prediction(img_pil.copy(), x_abs, y_abs, shape, conf)
                # Mirror directory structure
                out_path = os.path.join(output_viz, rel_path)
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                annotated.save(out_path)

        except Exception as e:
            print(f"[ERROR] {rel_path}: {e}")
            predictions[rel_path] = {
                "mark": {"x": 0.0, "y": 0.0},
                "verified_shape": "Cross"
            }

    # Save predictions
    with open(output_json, 'w') as f:
        json.dump(predictions, f, indent=2)

    print(f"\n✓ Saved {len(predictions)} predictions → {output_json}")
    if output_viz:
        print(f"✓ Annotated images saved → {output_viz}")

    return predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_dir', type=str, required=True,
                        help='Path to test_dataset directory')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint (.pth)')
    parser.add_argument('--output_json', type=str, default='predictions.json',
                        help='Output predictions JSON file')
    parser.add_argument('--output_viz', type=str, default=None,
                        help='(Optional) Directory to save annotated images')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    model = GCPModel(num_classes=3, pretrained=False).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")
    print(f"  Val PCK: {ckpt.get('pck', {})} | F1: {ckpt.get('macro_f1', '?'):.4f}")

    run_inference(model, args.test_dir, device, args.output_json, args.output_viz)


if __name__ == '__main__':
    main()
