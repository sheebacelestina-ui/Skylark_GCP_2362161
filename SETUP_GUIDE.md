# ✅ STEP-BY-STEP GUIDE — GCP Marker Detection Pipeline

---

## WHAT THIS PIPELINE DOES

```
INPUT:  Aerial drone image (any size)
           ↓
    EfficientNet-B0 Model
           ↓
OUTPUT: • Image with RED crosshair pointing to the exact GCP marker center
        • Shape label (Cross / Square / L-Shaped) + confidence score
        • predictions.json with (x, y) pixel coords + shape for every image
```

---

## STEP 1 — Download This Pipeline

Download and extract `gcp_pipeline.zip` from wherever you received it.

You should have this folder structure:
```
gcp_pipeline/
├── dataset.py
├── model.py
├── train.py
├── inference.py
├── eda.py
├── requirements.txt
└── README.md
```

---

## STEP 2 — Download the Dataset

1. Open this link in your browser:
   https://drive.google.com/drive/folders/1RDNiAO1EynKrRDomcVNXQW1-ct5zzvE5

2. You will see two folders: `train_dataset` and `test_dataset`

3. Download both folders:
   - Click on `train_dataset` → Click the ⬇ Download button (top right)
   - Click on `test_dataset` → Click the ⬇ Download button (top right)

4. Extract both zip files. You should now have:
   ```
   train_dataset/
       curated_gcp_marks.json       ← ground truth labels
       ProjectName/
           SurveyName/
               GCP_ID/
                   DJI_XXXX.JPG    ← aerial images

   test_dataset/
       ProjectName/
           SurveyName/
               GCP_ID/
                   DJI_XXXX.JPG    ← aerial images (no labels)
   ```

---

## STEP 3 — Set Up Python Environment

Open a terminal (Command Prompt / PowerShell on Windows, Terminal on Mac/Linux).

```bash
# Check Python version (need 3.8 or higher)
python --version

# Create a virtual environment (recommended)
python -m venv gcp_env

# Activate it:
# On Windows:
gcp_env\Scripts\activate
# On Mac/Linux:
source gcp_env/bin/activate

# Go into the pipeline folder
cd path/to/gcp_pipeline

# Install all dependencies
pip install -r requirements.txt
```

This installs: PyTorch, EfficientNet (timm), Albumentations, scikit-learn, Pillow, tqdm, matplotlib.

> ⏱ Installation takes 2–5 minutes depending on your internet speed.

---

## STEP 4 — (Optional but Recommended) Run EDA

This explores your dataset — shows class distribution, image sizes, keypoint spread.

```bash
python eda.py --train_dir path/to/train_dataset
```

**Example (Windows):**
```bash
python eda.py --train_dir C:\Users\YourName\Downloads\train_dataset
```

**Example (Mac/Linux):**
```bash
python eda.py --train_dir ~/Downloads/train_dataset
```

Output:
- Console printout of stats
- `eda_results.png` saved in current folder (open to see plots)

---

## STEP 5 — Train the Model

```bash
python train.py \
    --train_dir path/to/train_dataset \
    --epochs 30 \
    --batch_size 16 \
    --save_dir checkpoints
```

**Windows (use ^ instead of \ for line breaks, or write on one line):**
```bash
python train.py --train_dir C:\Users\YourName\Downloads\train_dataset --epochs 30 --batch_size 16 --save_dir checkpoints
```

**Mac/Linux:**
```bash
python train.py \
    --train_dir ~/Downloads/train_dataset \
    --epochs 30 \
    --batch_size 16 \
    --save_dir checkpoints
```

> ⏱ Training time:
> - With GPU (CUDA): ~15–20 minutes
> - Without GPU (CPU only): ~2–3 hours
>   → To speed up on CPU, use --epochs 15 --batch_size 8

After training, you will see:
```
checkpoints/
    best_model.pth     ← YOUR TRAINED MODEL WEIGHTS
    history.json       ← loss + accuracy per epoch
```

You will see output like:
```
Epoch  1/30 | Train Loss: 2.3421 | Val Loss: 1.9821 | PCK@25: 34.2% | F1: 0.3120
Epoch  5/30 | Train Loss: 0.8234 | Val Loss: 0.7123 | PCK@25: 68.5% | F1: 0.7234
  ✓ Saved best model (PCK@25=68.5%, F1=0.7234)
...
```

---

## STEP 6 — Run Inference on Test Dataset

This runs the trained model on all test images and:
- Generates `predictions.json` (for submission)
- Saves annotated images with **red crosshair + shape label** drawn on each image

```bash
python inference.py \
    --test_dir path/to/test_dataset \
    --checkpoint checkpoints/best_model.pth \
    --output_json predictions.json \
    --output_viz viz_outputs
```

**Windows:**
```bash
python inference.py --test_dir C:\Users\YourName\Downloads\test_dataset --checkpoint checkpoints\best_model.pth --output_json predictions.json --output_viz viz_outputs
```

**Mac/Linux:**
```bash
python inference.py \
    --train_dir ~/Downloads/test_dataset \
    --checkpoint checkpoints/best_model.pth \
    --output_json predictions.json \
    --output_viz viz_outputs
```

Output:
```
predictions.json       ← SUBMIT THIS FILE
viz_outputs/           ← Annotated images (open any to see the result)
    ProjectName/
        SurveyName/
            GCP_ID/
                DJI_XXXX.JPG   ← image with red crosshair drawn on it
```

---

## WHAT THE OUTPUT LOOKS LIKE

### predictions.json
```json
{
  "ProjectA/Survey1/GCP_01/DJI_0123.JPG": {
    "mark": {
      "x": 1043.25,
      "y": 872.10
    },
    "verified_shape": "Cross"
  },
  "ProjectA/Survey1/GCP_02/DJI_0124.JPG": {
    "mark": {
      "x": 512.80,
      "y": 430.55
    },
    "verified_shape": "L-Shaped"
  }
}
```

### Annotated Image (viz_outputs/)
Each image will have:
- 🔴 Red crosshair lines pointing to the detected GCP center
- 🔴 Red filled circle at the exact center point
- ⚪ White outer ring for visibility
- 🟡 Yellow label showing shape name (e.g. "GCP: Cross")
- 🟢 Green confidence score (e.g. "Conf: 94%")

---

## SUBMISSION CHECKLIST

| Item | Where to find it |
|------|-----------------|
| ✅ Code (all .py files) | `gcp_pipeline/` folder |
| ✅ `predictions.json` | Generated in Step 6 |
| ✅ Model weights | `checkpoints/best_model.pth` — upload to Google Drive and share link |
| ✅ README | `README.md` in gcp_pipeline/ |

---

## TROUBLESHOOTING

**"ModuleNotFoundError: No module named 'timm'"**
→ Run: `pip install timm`

**"CUDA out of memory"**
→ Reduce batch size: `--batch_size 8` or `--batch_size 4`

**"Image not found" warnings during training**
→ Normal if some images are missing. The script skips them automatically.

**Training is very slow (CPU)**
→ Use `--epochs 15 --batch_size 8 --num_workers 0`

**"RuntimeError: Expected all tensors to be on the same device"**
→ Make sure you're not mixing CPU/GPU. The script handles this automatically.
