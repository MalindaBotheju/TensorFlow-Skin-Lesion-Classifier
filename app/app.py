"""
Streamlit frontend for the HAM10000 skin lesion classifier.

Run locally:
    streamlit run app.py

Requires `skin_lesion_model.pth` and `class_mapping.json` (exported from the
training notebook) to be in the same folder as this file.

For prediction logging to AWS DynamoDB, see AWS_SETUP.md.
"""

import json
import os
import uuid
from datetime import datetime, timezone

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

try:
    import boto3
    from botocore.exceptions import ClientError, NoCredentialsError
    BOTO3_AVAILABLE = True
except ImportError:
    BOTO3_AVAILABLE = False

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def get_config(key, default=None):
    """Read config from Streamlit secrets (Streamlit Cloud) first, falling back
    to environment variables (local .env). Works identically in both places."""
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.environ.get(key, default)

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skin_lesion_model.pth")
CLASS_MAP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "class_mapping.json")
IMG_SIZE = 224

DYNAMODB_TABLE = get_config("DYNAMODB_TABLE", "skin_lesion_predictions")
AWS_REGION = get_config("AWS_REGION", "us-east-1")

CLASS_INFO = {
    "akiec": ("Actinic keratoses / intraepithelial carcinoma", "Pre-cancerous / cancerous — flag for review"),
    "bcc":   ("Basal cell carcinoma", "Cancerous — flag for review"),
    "bkl":   ("Benign keratosis-like lesion", "Benign"),
    "df":    ("Dermatofibroma", "Benign"),
    "mel":   ("Melanoma", "Cancerous — flag for review"),
    "nv":    ("Melanocytic nevus (common mole)", "Benign"),
    "vasc":  ("Vascular lesion", "Benign"),
}

HIGH_RISK_CLASSES = {"akiec", "bcc", "mel"}

st.set_page_config(page_title="Skin Lesion Classifier (Demo)", page_icon="🔬", layout="centered")


# ----------------------------------------------------------------------------
# DynamoDB logging (optional — app works fine without AWS configured)
# ----------------------------------------------------------------------------
@st.cache_resource
def get_dynamodb_table():
    if not BOTO3_AVAILABLE:
        return None
    access_key = get_config("AWS_ACCESS_KEY_ID")
    secret_key = get_config("AWS_SECRET_ACCESS_KEY")
    if not access_key or not secret_key:
        return None
    try:
        dynamodb = boto3.resource(
            "dynamodb",
            region_name=AWS_REGION,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
        )
        return dynamodb.Table(DYNAMODB_TABLE)
    except Exception:
        return None


def log_prediction(top_class, top_prob, ranked_results):
    table = get_dynamodb_table()
    if table is None:
        return False
    try:
        table.put_item(
            Item={
                "prediction_id": str(uuid.uuid4()),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "predicted_class": top_class,
                "confidence": str(round(top_prob, 4)),
                "top3": str([(c, round(p, 4)) for c, p in ranked_results[:3]]),
            }
        )
        return True
    except (ClientError, NoCredentialsError, Exception):
        return False


def fetch_prediction_history(limit=200):
    table = get_dynamodb_table()
    if table is None:
        return []
    try:
        response = table.scan(Limit=limit)
        items = response.get("Items", [])
        items.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
        return items
    except Exception:
        return []


# ----------------------------------------------------------------------------
# Model loading (cached so it only loads once per session)
# ----------------------------------------------------------------------------
@st.cache_resource
def load_model():
    with open(CLASS_MAP_PATH, "r") as f:
        idx_to_class = json.load(f)
    idx_to_class = {int(k): v for k, v in idx_to_class.items()}
    num_classes = len(idx_to_class)

    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(in_features, num_classes))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model, idx_to_class, device


def preprocess_image(image: Image.Image):
    transform = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return transform(image).unsqueeze(0)


def predict(model, idx_to_class, device, image: Image.Image):
    input_tensor = preprocess_image(image).to(device)
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]

    ranked = sorted(
        [(idx_to_class[i], float(probs[i])) for i in range(len(probs))],
        key=lambda x: x[1],
        reverse=True,
    )
    return ranked


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.title("🔬 Skin Lesion Classifier — Educational Demo")

st.caption(
    "Reminder: this tool is for demonstrating a CNN pipeline (portfolio/learning purposes only) "
    "and is not a substitute for professional medical evaluation."
)

tab_predict, tab_history = st.tabs(["Predict", "Dashboard"])

# ---- Predict tab ----
with tab_predict:
    uploaded_file = st.file_uploader(
        "Upload a dermatoscopic skin lesion image (JPG/PNG)", type=["jpg", "jpeg", "png"]
    )

    st.caption(
        "Tip: HAM10000-style close-up dermatoscopic images work best. Ordinary phone photos of "
        "skin will likely give unreliable results since the model wasn't trained on that kind of image."
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns([1, 1])
        with col1:
            st.image(image, caption="Uploaded image", use_container_width=True)

        try:
            model, idx_to_class, device = load_model()
        except FileNotFoundError:
            st.error(
                f"Model files not found. Make sure `{MODEL_PATH}` and `{CLASS_MAP_PATH}` "
                "(exported from the training notebook) are in this folder."
            )
            st.stop()

        with st.spinner("Running inference..."):
            results = predict(model, idx_to_class, device, image)

        top_class, top_prob = results[0]
        full_name, risk_label = CLASS_INFO.get(top_class, (top_class, "Unknown"))

        logged = log_prediction(top_class, top_prob, results)

        with col2:
            st.subheader("Top prediction")
            st.metric(label=full_name, value=f"{top_prob*100:.1f}% confidence")
            if top_class in HIGH_RISK_CLASSES:
                st.error(f"Category flagged as: {risk_label}")
            else:
                st.success(f"Category flagged as: {risk_label}")
            if logged:
                st.caption("✓ Logged to prediction history")

        st.subheader("Full prediction breakdown")
        for cls, prob in results:
            name, _ = CLASS_INFO.get(cls, (cls, ""))
            st.write(f"**{name}** ({cls})")
            st.progress(min(prob, 1.0), text=f"{prob*100:.1f}%")
    else:
        st.info("Upload an image above to get a prediction.")

# ---- Dashboard tab ----
with tab_history:
    st.subheader("Prediction history")

    table = get_dynamodb_table()
    if table is None:
        st.info(
            "AWS isn't configured, so history isn't available yet. See `AWS_SETUP.md` "
            "to connect a DynamoDB table — once set up, every prediction you make will "
            "show up here automatically."
        )
    else:
        history = fetch_prediction_history()
        if not history:
            st.info("No predictions logged yet. Make a prediction in the Predict tab to see it here.")
        else:
            counts = {}
            for item in history:
                cls = item.get("predicted_class", "unknown")
                counts[cls] = counts.get(cls, 0) + 1

            col1, col2, col3 = st.columns(3)
            col1.metric("Total predictions", len(history))
            most_common = max(counts, key=counts.get) if counts else "—"
            col2.metric("Most predicted class", CLASS_INFO.get(most_common, (most_common,))[0])
            high_risk_count = sum(v for k, v in counts.items() if k in HIGH_RISK_CLASSES)
            col3.metric("Flagged high-risk", high_risk_count)

            st.bar_chart(counts)

            st.subheader("Recent predictions")
            for item in history[:20]:
                cls = item.get("predicted_class", "unknown")
                name, _ = CLASS_INFO.get(cls, (cls, ""))
                conf = item.get("confidence", "—")
                ts = item.get("timestamp", "—")
                st.write(f"**{name}** — {float(conf)*100:.1f}% confidence — {ts}")

st.divider()
st.caption(
    "Reminder: this tool is for demonstrating a CNN pipeline (portfolio/learning purposes only) "
    "and is not a substitute for professional medical evaluation."
)
