# Skin Lesion Classifier — 7-Class CNN (HAM10000)

An end-to-end deep learning project: a fine-tuned CNN (EfficientNet-B0 via transfer learning)
that classifies dermatoscopic skin lesion images into 7 diagnostic categories from the
**HAM10000** dataset, plus a Streamlit app for interactive inference.

> **This is an educational / portfolio project, not a medical device.** It is not clinically
> validated and must never be used for real diagnostic or treatment decisions.

---

## Why this project

Skin cancer screening is a well-studied, high-value application of computer vision — catching
melanoma and other lesions early significantly improves outcomes. This project builds a CNN
classifier for that problem end-to-end: data pipeline, model training, honest evaluation on an
imbalanced medical dataset, and a usable demo interface.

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

## Approach

- **Model:** EfficientNet-B0 pretrained on ImageNet, fine-tuned in two phases (frozen-backbone
  warm-up, then full fine-tuning at a lower learning rate). Transfer learning outperforms a
  from-scratch CNN here given the limited data size relative to 7 classes.
- **Split:** patient/lesion-aware train/val/test split (grouped by `lesion_id`) to prevent the
  same lesion's duplicate images leaking across splits and inflating validation accuracy.
- **Imbalance handling:** class-weighted cross-entropy loss (weights inversely proportional to
  class frequency).
- **Augmentation:** random flips, rotation, and color jitter to improve generalization on a
  moderately small dataset.
- **Evaluation:** overall accuracy **and** balanced accuracy, plus full per-class
  precision/recall/F1 and a confusion matrix — overall accuracy alone is misleading on this
  dataset since a model predicting "benign mole" for everything scores ~67%.
- **Interpretability:** Grad-CAM visualizations to sanity-check the model is attending to the
  lesion itself rather than background artifacts (ink marks, rulers, hair).

## Results

*(Fill this in after training — numbers depend on your run.)*

| Metric | Value |
|---|---|
| Overall test accuracy | — |
| Balanced accuracy | — |
| Melanoma (`mel`) recall | — |
| BCC (`bcc`) recall | — |

Expect the rare classes (`df`, `vasc`) to underperform relative to `nv`/`mel` — this reflects the
dataset's class imbalance, not a modeling error, and is worth discussing explicitly rather than
hidden.

## Project structure

```
skin_lesion_project/
├── notebook/
│   └── train_skin_lesion_classifier.ipynb   # Full training pipeline (run in Google Colab)
├── app/
│   ├── app.py                                # Streamlit inference app
│   └── requirements.txt
└── README.md
```

## How to run

### 1. Train the model (Google Colab)

1. Upload `notebook/train_skin_lesion_classifier.ipynb` to [Google Colab](https://colab.research.google.com).
2. `Runtime > Change runtime type > GPU` (T4 is fine).
3. Run all cells top to bottom. The notebook downloads HAM10000 automatically via `kagglehub`
   (falls back to manual Kaggle API upload if needed — see the fallback cell).
4. At the end, it exports `skin_lesion_model.pth` and `class_mapping.json` — download both.

Training time on a free-tier T4 GPU: roughly 15–40 minutes depending on epoch count.

### 2. Run the Streamlit app (locally)

```bash
cd app
pip install -r requirements.txt
# place skin_lesion_model.pth and class_mapping.json in this folder
streamlit run app.py
```

Then open the local URL Streamlit prints (typically `http://localhost:8501`), upload a
dermatoscopic image, and view the prediction breakdown.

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
- Deploy the Streamlit app publicly (Streamlit Community Cloud / Hugging Face Spaces).
