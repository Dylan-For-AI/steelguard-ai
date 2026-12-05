"""Streamlit UI for SteelGuardAI — polished dashboard version.

Run locally:
    python -m streamlit run app.py
"""
from pathlib import Path

import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from src.steelguardai.transfer import SteelGuardResNet
from src.steelguardai.dataset import CLASSES


# --- Config ---
MODEL_PATH = Path("models/best_model_resnet.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

FRIENDLY_NAMES = {
    "crazing": "Crazing",
    "inclusion": "Inclusion",
    "patches": "Patches",
    "pitted_surface": "Pitted surface",
    "rolled-in_scale": "Rolled-in scale",
    "scratches": "Scratches",
}

# --- Page config ---
st.set_page_config(
    page_title="SteelGuardAI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Custom CSS ---
st.markdown("""
<style>
    /* Global */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    }
    .block-container {
        padding-top: 3rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }

    /* Typography */
    h1, h2, h3, p, span, div, label {
        color: #e2e8f0 !important;
    }
    h1 {
        font-weight: 700 !important;
        letter-spacing: -0.02em !important;
    }

    /* Cards */
    .card {
        background: rgba(30, 41, 59, 0.6);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 16px;
        padding: 28px;
        backdrop-filter: blur(10px);
        margin-bottom: 20px;
    }

    /* Upload zone */
    .stFileUploader > div {
        background: rgba(15, 23, 42, 0.5) !important;
        border: 2px dashed rgba(148, 163, 184, 0.3) !important;
        border-radius: 12px !important;
    }
    .stFileUploader > div:hover {
        border-color: #3b82f6 !important;
    }

    /* Prediction result */
    .prediction-box {
        background: linear-gradient(135deg, #1e40af 0%, #3b82f6 100%);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 16px;
        box-shadow: 0 10px 40px rgba(59, 130, 246, 0.3);
    }
    .prediction-class {
        font-size: 28px;
        font-weight: 700;
        color: white !important;
        margin: 0;
    }
    .prediction-confidence {
        font-size: 15px;
        color: rgba(255, 255, 255, 0.85) !important;
        margin-top: 4px;
    }

    /* Progress bars */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #3b82f6, #8b5cf6);
        border-radius: 8px;
    }
    .stProgress > div > div > div {
        background: rgba(148, 163, 184, 0.15);
        border-radius: 8px;
    }

    /* Badge */
    .badge {
        display: inline-block;
        background: rgba(59, 130, 246, 0.15);
        color: #60a5fa !important;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 600;
        border: 1px solid rgba(59, 130, 246, 0.3);
        margin-right: 8px;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# --- Model loading ---
@st.cache_resource
def load_model():
    model = SteelGuardResNet(num_classes=6, freeze_backbone=True).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model


@st.cache_resource
def get_transform():
    return transforms.Compose([
        transforms.Resize((200, 200)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def predict(model, transform, image):
    x = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    return probs


# --- Header ---
st.markdown(
    """
    <div style='text-align: center; margin-bottom: 40px;'>
        <h1 style='font-size: 42px; margin-bottom: 8px;'>SteelGuardAI</h1>
        <p style='color: #94a3b8; font-size: 17px; margin: 0;'>
            Surface defect classification on metal surfaces
        </p>
        <div style='margin-top: 20px;'>
            <span class='badge'>ResNet18</span>
            <span class='badge'>97.5% accuracy</span>
            <span class='badge'>6 classes</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# --- Main layout ---
col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.markdown("<h3 style='margin-bottom: 16px;'>Upload image</h3>", unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Drag and drop or click to browse",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    if uploaded is not None:
        img = Image.open(uploaded).convert("RGB")
        st.image(img, use_container_width=True)

with col_right:
    st.markdown("<h3 style='margin-bottom: 16px;'>Prediction</h3>", unsafe_allow_html=True)

    if uploaded is None:
        st.markdown(
            """
            <div class='card' style='text-align: center; padding: 60px 28px;'>
                <p style='color: #64748b; font-size: 15px; margin: 0;'>
                    Upload an image to get a prediction
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        model = load_model()
        transform = get_transform()
        probs = predict(model, transform, img)

        top_idx = int(probs.argmax())
        top_class = CLASSES[top_idx]
        top_conf = float(probs[top_idx])

        # Main prediction box
        st.markdown(
            f"""
            <div class='prediction-box'>
                <p class='prediction-class'>{FRIENDLY_NAMES[top_class]}</p>
                <p class='prediction-confidence'>Confidence: {top_conf:.1%}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Breakdown
        st.markdown(
            "<p style='color: #94a3b8; font-size: 13px; margin: 20px 0 8px 0; font-weight: 600;'>"
            "CLASS BREAKDOWN</p>",
            unsafe_allow_html=True,
        )
        sorted_pairs = sorted(zip(CLASSES, probs), key=lambda x: x[1], reverse=True)
        for cls, prob in sorted_pairs:
            st.markdown(
                f"<p style='font-size: 13px; margin: 6px 0; color: #cbd5e1;'>"
                f"{FRIENDLY_NAMES[cls]} — {prob:.1%}</p>",
                unsafe_allow_html=True,
            )
            st.progress(float(prob))


# --- Footer ---
st.markdown(
    """
    <div style='text-align: center; margin-top: 60px; padding-top: 24px;
                border-top: 1px solid rgba(148, 163, 184, 0.15);'>
        <p style='color: #64748b; font-size: 12px; margin: 0;'>
            Trained on NEU-DET · 1440 train / 360 validation images ·
            Frozen ResNet18 backbone
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)