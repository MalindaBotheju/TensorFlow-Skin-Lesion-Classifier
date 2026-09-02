# Skin Lesion Classifier — 7-Class CNN (HAM10000)

An end-to-end deep learning project: a fine-tuned CNN (EfficientNet-B0 via transfer learning)
that classifies dermatoscopic skin lesion images into 7 diagnostic categories from the
**HAM10000** dataset, deployed as a Streamlit app with AWS-backed prediction logging and a
live analytics dashboard.

**🔗 Live demo:** [skin-lesion-classifier-bwu35l5ohemtkwgh6aqdx4.streamlit.app](https://skin-lesion-classifier-bwu35l5ohemtkwgh6aqdx4.streamlit.app)

> **This is an educational / portfolio project, not a medical device.** It is not clinically
> validated and must never be used for real diagnostic or treatment decisions.

---

## Why this project

Skin cancer screening is a well-studied, high-value application of computer vision — catching
melanoma and other lesions early significantly improves outcomes. This project builds a CNN
classifier for that problem end-to-end: data pipeline, model training, honest evaluation on an
imbalanced medical dataset, a deployed application, and cloud-backed usage logging.

## Dataset

[HAM10000](https://www.nature.com/articles/sdata2018161) ("Human Against Machine with 10000
training images") — ~10,015 dermatoscopic images across 7 diagnostic categories:

| Class | Meaning | Approx. share |
|-------|---------|---------------|
| `nv`    | Melanocytic nevi (common moles) | ~67% |
| `mel`   | Melanoma | ~11% |
| `bkl`   | Benign keratosis-like lesions | ~11% |
| `bcc`   | Basal cell carcinoma | ~5% |
| `akiec` | Actinic keratoses / intraepithelial carcinoma | ~3% |
| `vasc`  | Vascular lesions | ~1.4% |
| `df`    | Dermatofibroma | ~1.1% |

The dataset is severely imbalanced — this shapes most of the design decisions below.

## Architecture

```
User uploads image → Streamlit app runs CNN inference → prediction shown
                              │
                              └──► logged to DynamoDB ──► Dashboard tab reads history back
```

- **Model**: EfficientNet-B0 pretrained on ImageNet, fine-tuned in two phases (frozen-backbone
  warm-up, then full fine-tuning at a lower learning rate).
- **App**: Streamlit, two tabs — `Predict` (upload an image, get a classification) and
  `Dashboard` (aggregate stats and history of past predictions).
- **Storage**: AWS DynamoDB — one lightweight record per prediction (class, confidence,
  timestamp). No images are stored, keeping storage trivial and avoiding privacy/cost overhead.
- **Hosting**: Streamlit Community Cloud.

## Modeling approach

- **Split**: patient/lesion-aware train/val/test split (grouped by `lesion_id`) to prevent the
  same lesion's duplicate images leaking across splits and inflating validation accuracy.
- **Imbalance handling**: class-weighted cross-entropy loss (weights inversely proportional to
  class frequency).
- **Augmentation**: random flips, rotation, and color jitter to improve generalization on a
  moderately small dataset.
- **Evaluation**: overall accuracy **and** balanced accuracy, plus full per-class
  precision/recall/F1 and a confusion matrix — overall accuracy alone is misleading on this
  dataset since a model predicting "benign mole" for everything scores ~67%.
- **Interpretability**: Grad-CAM visualizations to sanity-check the model is attending to the
  lesion itself rather than background artifacts (ink marks, rulers, hair).

## Results

Trained on Colab (T4 GPU), ~15 fine-tuning epochs with early stopping, test set of 1,481 images:

| Metric | Value |
|---|---|
| Overall test accuracy | 79.95% |
| Balanced accuracy | 72.97% |

Per-class breakdown:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| akiec | 0.48 | 0.59 | 0.53 | 46 |
| bcc | 0.60 | 0.75 | 0.66 | 71 |
| bkl | 0.60 | 0.67 | 0.63 | 168 |
| df | 0.70 | 0.70 | 0.70 | 20 |
| mel | 0.50 | 0.72 | 0.59 | 165 |
| nv | 0.96 | 0.85 | 0.90 | 992 |
| vasc | 0.76 | 0.84 | 0.80 | 19 |

**Reading these results:**
- **Melanoma recall (0.72)** is the number that matters most clinically — the model catches ~72%
  of true melanomas in the test set. Precision on `mel` is lower (0.50), meaning it also
  over-flags some benign lesions as melanoma. For a *screening* tool that's the right failure
  mode to bias toward: a false positive gets a second look from a dermatologist, a false negative
  gets missed entirely.
- **`akiec` is the weakest class** (precision 0.48) — a small, visually ambiguous category often
  confused with `bkl`/`bcc`. This is a known difficulty in the dataset, not a training bug.
- **`nv` is strong** (0.96 precision, 0.85 recall), as expected for the majority class with the
  most training data.
- The gap between overall accuracy (80%) and balanced accuracy (73%) is the imbalance showing
  through — a useful number to report alongside overall accuracy rather than instead of it.

A Grad-CAM check on the trained model confirms it's attending to the lesion itself (not
background artifacts like hair or ink marks), which is a reasonable sanity check that it learned
a clinically relevant feature rather than a dataset shortcut.

## Project structure

```
skin_lesion_project/
├── notebook/
│   └── train_skin_lesion_classifier.ipynb   # Full training pipeline (run in Google Colab)
├── app/
│   ├── app.py                                # Streamlit inference + dashboard app
│   ├── requirements.txt
│   ├── skin_lesion_model.pth                 # Trained weights
│   └── class_mapping.json
├── results/
│   └── gradcam_example.png
└── README.md
```

## How to run

### 1. Train the model (Google Colab)

1. Upload `notebook/train_skin_lesion_classifier.ipynb` to [Google Colab](https://colab.research.google.com).
2. `Runtime > Change runtime type > GPU` (T4 is fine).
3. Run all cells top to bottom. The notebook downloads HAM10000 automatically via `kagglehub`
   (falls back to manual Kaggle API upload if needed — see the fallback cell in the notebook).
4. At the end, it exports `skin_lesion_model.pth` and `class_mapping.json` — download both and
   place them in `app/`.

Training time on a free-tier T4 GPU: roughly 15–40 minutes depending on epoch count.

### 2. Run the app locally

```bash
cd app
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL Streamlit prints (typically `http://localhost:8501`).

### 3. (Optional) Enable prediction logging with AWS DynamoDB

The app works fully without this — the Dashboard tab just won't have anything to show. To enable
it:

**Create the DynamoDB table**
1. AWS Console → DynamoDB → **Create table**.
2. Table name: `skin_lesion_predictions`, partition key: `prediction_id` (String).
3. Leave capacity mode on-demand (default) — this is what keeps it free at low volume.

**Create an IAM user with limited access** (don't use your root account)
1. IAM → Users → **Create user**, e.g. `skin-lesion-app`.
2. Attach the AWS-managed `AmazonDynamoDBFullAccess` policy (fine for a personal project; scope
   it down to just this table for anything more serious).
3. Security credentials → **Create access key** → "Application running outside AWS".
4. Copy the Access key ID and Secret access key (the secret is shown only once).

**Set credentials locally**

Create `app/.env` (already covered by `.gitignore` — never commit this file):

```
AWS_ACCESS_KEY_ID=your_access_key_here
AWS_SECRET_ACCESS_KEY=your_secret_key_here
AWS_REGION=us-east-1
DYNAMODB_TABLE=skin_lesion_predictions
```

Reinstall requirements (`pip install -r requirements.txt`) to pick up `boto3` and
`python-dotenv`, then rerun `streamlit run app.py`. After a prediction, you should see
"✓ Logged to prediction history" — check the Dashboard tab to confirm.

**What gets logged**: one small record per prediction — `prediction_id`, `timestamp`,
`predicted_class`, `confidence`, and `top3`. No uploaded images are stored, which keeps storage
trivial and avoids the privacy/cost overhead of storing images in S3.

### 4. Deploy (Streamlit Community Cloud)

1. Push the repo to GitHub (make sure `.env` stays out of git per `.gitignore`).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app** → deploy from GitHub.
3. Repository: this repo, branch: `main`, main file path: `app/app.py`.
4. Under **Advanced settings → Secrets**, paste the same 4 AWS values in TOML format:
   ```toml
   AWS_ACCESS_KEY_ID = "your_access_key_here"
   AWS_SECRET_ACCESS_KEY = "your_secret_key_here"
   AWS_REGION = "us-east-1"
   DYNAMODB_TABLE = "skin_lesion_predictions"
   ```
5. Deploy. Streamlit Cloud auto-redeploys on every push to `main`.

## Limitations & honest caveats

- Trained on a single dataset collected from specific clinics — does not necessarily generalize
  to different skin tones, imaging equipment, or lighting conditions.
- Rare-class performance is inherently limited by how few training examples exist for `df` and
  `vasc`.
- Not validated against dermatologist-level ground truth beyond the dataset's own labels.
- Ordinary phone photos (not dermatoscope close-ups) are out-of-distribution for this model and
  will likely produce unreliable predictions.

## Possible extensions

- Compare against a from-scratch CNN baseline to quantify the transfer-learning gain.
- Try focal loss instead of class-weighted cross-entropy for the imbalance problem.
- Test-time augmentation or an ensemble of two backbones (e.g., EfficientNet-B0 + ResNet50).
- Scope the IAM policy down from `AmazonDynamoDBFullAccess` to just the one table.