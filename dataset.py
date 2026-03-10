"""
GCP Dataset - loads images and labels from train_dataset directory.
"""
import os
import json
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

SHAPE_CLASSES = ["Cross", "Square", "L-Shaped"]
SHAPE_TO_IDX = {s: i for i, s in enumerate(SHAPE_CLASSES)}
IDX_TO_SHAPE = {i: s for s, i in SHAPE_TO_IDX.items()}

IMG_SIZE = 512  # resize to this for training


def get_transforms(train=True):
    if train:
        return A.Compose([
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, p=0.5),
            A.GaussNoise(p=0.2),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ], keypoint_params=A.KeypointParams(format='xy', remove_invisible=False))
    else:
        return A.Compose([
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ], keypoint_params=A.KeypointParams(format='xy', remove_invisible=False))


class GCPDataset(Dataset):
    """
    Dataset for GCP marker keypoint localization + shape classification.
    
    Directory structure:
        train_dataset/
            curated_gcp_marks.json
            project_name/survey_name/gcp_id/image.JPG
    """

    def __init__(self, root_dir, labels_json, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []

        with open(labels_json, 'r') as f:
            annotations = json.load(f)

        for rel_path, ann in annotations.items():
            img_path = os.path.join(root_dir, rel_path)
            if not os.path.exists(img_path):
                # Try case-insensitive search
                img_path = self._find_image(root_dir, rel_path)
                if img_path is None:
                    print(f"[WARN] Image not found: {rel_path}")
                    continue

            x = ann["mark"]["x"]
            y = ann["mark"]["y"]
            shape = ann.get("verified_shape", "Cross")
            shape_idx = SHAPE_TO_IDX.get(shape, 0)
            self.samples.append((img_path, x, y, shape_idx, rel_path))

        print(f"Loaded {len(self.samples)} samples from {root_dir}")

    def _find_image(self, root, rel_path):
        """Try to find image with different extensions."""
        base = os.path.join(root, rel_path)
        for ext in ['.JPG', '.jpg', '.jpeg', '.JPEG', '.png', '.PNG']:
            candidate = os.path.splitext(base)[0] + ext
            if os.path.exists(candidate):
                return candidate
        return None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, x, y, shape_idx, rel_path = self.samples[idx]

        image = np.array(Image.open(img_path).convert('RGB'))
        orig_h, orig_w = image.shape[:2]

        # Normalize keypoint to [0, 1] relative to original image size
        # After resize, we scale back
        kp_x_norm = x / orig_w
        kp_y_norm = y / orig_h

        if self.transform:
            # Pass keypoints in pixel space for albumentations
            transformed = self.transform(image=image, keypoints=[(x, y)])
            image = transformed['image']
            kps = transformed['keypoints']
            if len(kps) > 0:
                tx, ty = kps[0]
                # Normalize to [0,1] based on resized image size
                kp_x_norm = tx / IMG_SIZE
                kp_y_norm = ty / IMG_SIZE
            else:
                # Keypoint went out of bounds (rare), use center
                kp_x_norm = 0.5
                kp_y_norm = 0.5

        keypoint = torch.tensor([kp_x_norm, kp_y_norm], dtype=torch.float32)
        label = torch.tensor(shape_idx, dtype=torch.long)

        return image, keypoint, label, rel_path
