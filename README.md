# GCP Marker Detection & Classification Pipeline

A machine learning pipeline that simultaneously performs **keypoint localization** (finding the center of GCP markers) and **shape classification** (Cross / Square / L-Shaped) from aerial drone images.

---

## Architecture

**EfficientNet-B0** (pretrained on ImageNet) with two heads:

```
Input Image (512×512)
       ↓
EfficientNet-B0 Backbone
       ↓
  Shared Neck (Linear → BN → ReLU → Dropout)
     ↙         ↘
Keypoint Head    Classification Head
(x, y) in [0,1]  (Cross / Square / L-Shaped)
```

**Why EfficientNet-B0?**
- Strong pretrained features from ImageNet → fast convergence
- Lightweight enough to train quickly on CPU or a single GPU
- 5.3M parameters — good trade-off between speed and accuracy

**Loss Function:**
```
Total Loss = 10 × MSE(keypoint) + 1 × CrossEntropy(classification)
```
Higher weight on keypoint loss because localization accuracy (PCK) is the harder task.

---

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download the dataset from Google Drive:
#    https://drive.google.com/drive/folders/1RDNiAO1EynKrRDomcVNXQW1-ct5zzvE5
#    Extract to get: train_dataset/ and test_dataset/
```

---

## Step 1: EDA (Recommended First)

```bash
python eda.py --train_dir path/to/train_dataset
```

Outputs:
- Console summary of shape distribution, image sizes, keypoint stats
- `eda_results.png` — visual plots

---

## Step 2: Training

```bash
python train.py \
    --train_dir path/to/train_dataset \
    --epochs 30 \
    --batch_size 16 \
    --lr 1e-3 \
    --save_dir checkpoints/
```

**GPU Training (recommended):**
```bash
# If you have a GPU, the script auto-detects it via torch.cuda.is_available()
# Typical training time: ~15-20 min for 30 epochs on GPU, ~2-3 hrs on CPU
```

**Faster/Lighter (CPU-friendly):**
```bash
python train.py \
    --train_dir path/to/train_dataset \
    --epochs 20 \
    --batch_size 8 \
    --num_workers 2 \
    --save_dir checkpoints/
```

Outputs:
- `checkpoints/best_model.pth` — best model weights
- `checkpoints/history.json` — training metrics per epoch

---

## Step 3: Inference (Generate predictions.json)

```bash
python inference.py \
    --test_dir path/to/test_dataset \
    --checkpoint checkpoints/best_model.pth \
    --output_json predictions.json \
    --output_viz viz_outputs/
```

- `predictions.json` — formatted exactly like training labels
- `viz_outputs/` — annotated images with crosshair + label (optional)

---

## Output Format

`predictions.json` matches the training label format exactly:

```json
{
    "project1/survey1/gcp1/DJI_0001.JPG": {
        "mark": {
            "x": 1024.5,
            "y": 850.2
        },
        "verified_shape": "L-Shaped"
    }
}
```

---

## Training Strategy

| Component | Choice | Reason |
|---|---|---|
| Backbone | EfficientNet-B0 | Fast, pretrained, good features |
| Input size | 512×512 | Balance between detail and speed |
| Augmentations | Flip, Rotate90, ColorJitter, GaussNoise | Handles varied lighting & orientation in aerial images |
| Optimizer | AdamW + CosineAnnealing | Stable convergence |
| Keypoint output | Normalized [0,1] → scaled back at inference | Works for any image resolution |

---

## Evaluation Metrics

- **PCK (Percentage of Correct Keypoints)** at 10px, 25px, 50px thresholds
- **Macro F1-Score** across 3 shape classes

---

## Dataset Assumptions

- Images follow the nested structure: `project/survey/gcp_id/image.JPG`
- GCP markers are always visible in the image (not occluded)
- Class imbalance (if any) handled by macro F1 metric
- Some images may have slightly different aspect ratios — handled by resize + normalized keypoints

---

## File Structure

```
gcp_pipeline/
├── dataset.py       # Dataset class + augmentations
├── model.py         # EfficientNet-B0 dual-head model + loss
├── train.py         # Training loop with PCK + F1 evaluation
├── inference.py     # Inference + predictions.json generation
├── eda.py           # Exploratory Data Analysis
├── requirements.txt
└── README.md
```
