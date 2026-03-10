"""
EDA script - run this FIRST to understand your dataset before training.

Usage:
    python eda.py --train_dir path/to/train_dataset
"""
import os
import json
import argparse
from collections import Counter
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def run_eda(train_dir):
    labels_json = os.path.join(train_dir, 'curated_gcp_marks.json')
    with open(labels_json, 'r') as f:
        annotations = json.load(f)

    print(f"Total annotations: {len(annotations)}")

    shapes = []
    xs, ys = [], []
    img_widths, img_heights = [], []
    missing_images = []
    x_norm_list, y_norm_list = [], []

    for rel_path, ann in annotations.items():
        x = ann["mark"]["x"]
        y = ann["mark"]["y"]
        shape = ann.get("verified_shape", "Unknown")
        shapes.append(shape)
        xs.append(x)
        ys.append(y)

        img_path = os.path.join(train_dir, rel_path)
        if os.path.exists(img_path):
            try:
                with Image.open(img_path) as img:
                    w, h = img.size
                    img_widths.append(w)
                    img_heights.append(h)
                    x_norm_list.append(x / w)
                    y_norm_list.append(y / h)
            except Exception as e:
                print(f"  [WARN] Could not open {img_path}: {e}")
        else:
            missing_images.append(rel_path)

    print(f"\n=== Dataset Overview ===")
    print(f"  Total samples: {len(annotations)}")
    print(f"  Missing images: {len(missing_images)}")

    print(f"\n=== Shape Distribution ===")
    shape_counts = Counter(shapes)
    for shape, count in shape_counts.items():
        pct = count / len(shapes) * 100
        print(f"  {shape}: {count} ({pct:.1f}%)")

    print(f"\n=== Keypoint Stats (pixel coords) ===")
    print(f"  X: min={min(xs):.1f}, max={max(xs):.1f}, mean={np.mean(xs):.1f}, std={np.std(xs):.1f}")
    print(f"  Y: min={min(ys):.1f}, max={max(ys):.1f}, mean={np.mean(ys):.1f}, std={np.std(ys):.1f}")

    if img_widths:
        print(f"\n=== Image Size Stats ===")
        print(f"  Width:  min={min(img_widths)}, max={max(img_widths)}, mean={np.mean(img_widths):.0f}")
        print(f"  Height: min={min(img_heights)}, max={max(img_heights)}, mean={np.mean(img_heights):.0f}")
        unique_sizes = Counter(zip(img_widths, img_heights))
        print(f"  Unique sizes: {len(unique_sizes)}")
        for size, cnt in unique_sizes.most_common(5):
            print(f"    {size[0]}x{size[1]}: {cnt} images")

        print(f"\n=== Normalized Keypoint Stats [0,1] ===")
        print(f"  X_norm: mean={np.mean(x_norm_list):.3f}, std={np.std(x_norm_list):.3f}")
        print(f"  Y_norm: mean={np.mean(y_norm_list):.3f}, std={np.std(y_norm_list):.3f}")

    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('GCP Dataset EDA', fontsize=14)

    # Shape distribution
    ax = axes[0, 0]
    labels_list = list(shape_counts.keys())
    values = [shape_counts[l] for l in labels_list]
    colors = ['#2196F3', '#4CAF50', '#FF9800']
    ax.bar(labels_list, values, color=colors[:len(labels_list)])
    ax.set_title('Shape Distribution')
    ax.set_ylabel('Count')
    for i, v in enumerate(values):
        ax.text(i, v + 0.5, str(v), ha='center')

    # Keypoint heatmap (normalized)
    ax = axes[0, 1]
    if x_norm_list:
        ax.hist2d(x_norm_list, y_norm_list, bins=30, cmap='hot')
        ax.set_title('Keypoint Distribution (normalized)')
        ax.set_xlabel('X (normalized)')
        ax.set_ylabel('Y (normalized)')
        ax.invert_yaxis()

    # Keypoint scatter
    ax = axes[1, 0]
    if img_widths:
        ax.scatter(x_norm_list, y_norm_list, alpha=0.3, s=10,
                   c=[['blue', 'green', 'orange'][['Cross', 'Square', 'L-Shaped'].index(s)]
                      if s in ['Cross', 'Square', 'L-Shaped'] else 'gray'
                      for s in shapes[:len(x_norm_list)]])
        ax.set_title('Keypoint Scatter by Shape')
        ax.set_xlabel('X (normalized)')
        ax.set_ylabel('Y (normalized)')
        ax.invert_yaxis()

    # Image size distribution
    ax = axes[1, 1]
    if img_widths:
        ax.scatter(img_widths, img_heights, alpha=0.5, s=20)
        ax.set_title('Image Size Distribution')
        ax.set_xlabel('Width (px)')
        ax.set_ylabel('Height (px)')

    plt.tight_layout()
    plt.savefig('eda_results.png', dpi=150, bbox_inches='tight')
    print(f"\n✓ EDA plots saved → eda_results.png")
    plt.show()

    return annotations, shape_counts


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_dir', type=str, required=True)
    args = parser.parse_args()
    run_eda(args.train_dir)
