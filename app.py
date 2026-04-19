"""
app.py  ──  Streamlit Web Application
──────────────────────────────────────
Real-time skin disease classification with:
  • Drag-and-drop image upload
  • Confidence bar chart per class
  • Grad-CAM heatmap overlay
  • Disclaimer & privacy notice

Run:
    streamlit run app.py
"""

import io
import json
import numpy as np
import cv2
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image


# ══════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════
MODEL_PATH  = "models/skin_classifier_final.keras"
META_PATH   = "models/model_meta.json"
IMAGE_SIZE  = (224, 224)

CLASS_INFO = {
    "Melanoma": {
        "emoji": "🔴",
        "desc" : "A serious form of skin cancer originating in melanocytes.",
        "color": "#FF4444",
    },
    "Eczema-like Nevi": {
        "emoji": "🟠",
        "desc" : "Benign melanocytic nevi with eczematous appearance.",
        "color": "#FF8C00",
    },
    "Psoriasis-like Keratosis": {
        "emoji": "🟡",
        "desc" : "Benign keratosis resembling psoriatic plaques.",
        "color": "#FFC107",
    },
    "Acne / AK": {
        "emoji": "🟢",
        "desc" : "Actinic keratosis / common acne-related lesions.",
        "color": "#4CAF50",
    },
}


# ══════════════════════════════════════════════
# PAGE SETUP
# ══════════════════════════════════════════════
st.set_page_config(
    page_title="DermAI — Skin Disease Classifier",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .reportview-container { background: #0F1117; }
    .stApp { background: linear-gradient(135deg, #0F1117 0%, #1A1D2E 100%); }
    .metric-card {
        background: rgba(255,255,255,0.05);
        border-radius: 12px;
        padding: 16px;
        border: 1px solid rgba(255,255,255,0.1);
        margin: 8px 0;
    }
    .prediction-badge {
        display: inline-block;
        padding: 8px 20px;
        border-radius: 20px;
        font-size: 1.2em;
        font-weight: bold;
    }
    .disclaimer {
        background: rgba(255, 200, 0, 0.1);
        border-left: 4px solid #FFC107;
        padding: 12px 16px;
        border-radius: 4px;
        font-size: 0.85em;
    }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════
# MODEL LOADER  (cached → single load per session)
# ══════════════════════════════════════════════
@st.cache_resource(show_spinner="Loading model …")
def load_model():
    """Load the trained Keras model and metadata once per session."""
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        with open(META_PATH) as f:
            meta = json.load(f)
        return model, meta
    except Exception as e:
        st.error(f"Could not load model: {e}")
        return None, {}


# ══════════════════════════════════════════════
# PREPROCESSING
# ══════════════════════════════════════════════
def preprocess_pil(pil_image: Image.Image) -> np.ndarray:
    """Convert PIL Image → model-ready numpy array (1, 224, 224, 3)."""
    img = pil_image.convert("RGB")
    img = img.resize(IMAGE_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


# ══════════════════════════════════════════════
# GRAD-CAM
# ══════════════════════════════════════════════
def compute_grad_cam(model: tf.keras.Model,
                     img_array: np.ndarray,
                     pred_class: int) -> np.ndarray | None:
    """
    Returns a Grad-CAM heatmap (H, W) normalized to [0,1].
    Automatically detects the last Conv2D layer.
    """
    last_conv = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv = layer.name
            break
    if last_conv is None:
        return None

    grad_model = tf.keras.Model(
        inputs=model.input,
        outputs=[model.get_layer(last_conv).output, model.output],
    )
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_array, training=False)
        loss = preds[:, pred_class]

    grads  = tape.gradient(loss, conv_out)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam    = conv_out[0] @ pooled[..., tf.newaxis]
    cam    = tf.squeeze(cam)
    cam    = tf.maximum(cam, 0) / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy()


def overlay_grad_cam(original_img: np.ndarray,
                     heatmap: np.ndarray,
                     alpha: float = 0.45) -> np.ndarray:
    """Blend Grad-CAM heatmap over the original image."""
    h, w = original_img.shape[:2]
    hm   = cv2.resize(heatmap, (w, h))
    hm   = np.uint8(255 * hm)
    hm   = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
    hm   = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
    orig = (original_img * 255).astype(np.uint8)
    return cv2.addWeighted(orig, 1 - alpha, hm, alpha, 0)


# ══════════════════════════════════════════════
# CONFIDENCE CHART
# ══════════════════════════════════════════════
def plot_confidence_chart(class_names: list[str],
                          probs: np.ndarray) -> plt.Figure:
    """Horizontal bar chart of prediction confidence."""
    fig, ax = plt.subplots(figsize=(7, 3))
    fig.patch.set_facecolor("#1A1D2E")
    ax.set_facecolor("#1A1D2E")

    colors = [info["color"] for info in CLASS_INFO.values()]
    y_pos  = np.arange(len(class_names))

    bars = ax.barh(y_pos, probs * 100, color=colors, height=0.55,
                   edgecolor="none")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(class_names, color="white", fontsize=11)
    ax.set_xlabel("Confidence (%)", color="white", fontsize=10)
    ax.set_xlim(0, 100)
    ax.tick_params(colors="white")
    ax.spines[:].set_visible(False)
    ax.xaxis.label.set_color("white")
    ax.tick_params(axis="x", colors="white")

    for bar, prob in zip(bars, probs):
        ax.text(
            bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
            f"{prob * 100:.1f}%", va="center", ha="left",
            color="white", fontsize=10
        )

    plt.tight_layout()
    return fig


# ══════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════
def render_sidebar(meta: dict):
    st.sidebar.markdown("## 🩺 DermAI")
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Model Info")

    if meta:
        st.sidebar.metric("Backbone",         meta.get("backbone", "—").title())
        st.sidebar.metric("Val Accuracy",     f"{meta.get('phase2_val_acc', 0):.2%}")
        st.sidebar.metric("Classes",          meta.get("num_classes", 4))

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Settings")
    show_gradcam = st.sidebar.checkbox("Show Grad-CAM Heatmap", value=True)
    threshold    = st.sidebar.slider(
        "Confidence threshold for alert", 0.5, 0.99, 0.75, step=0.05
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "<div class='disclaimer'>"
        "⚠️ <b>Medical Disclaimer</b><br>"
        "This tool is for educational and research purposes only. "
        "It is NOT a substitute for professional medical diagnosis. "
        "Always consult a qualified dermatologist."
        "</div>",
        unsafe_allow_html=True,
    )
    return show_gradcam, threshold


# ══════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════
def main():
    model, meta = load_model()

    # Header
    st.markdown("# 🩺 DermAI — Skin Disease Classifier")
    st.markdown("Upload a dermoscopic image to receive an AI-powered classification.")
    st.markdown("---")

    show_gradcam, threshold = render_sidebar(meta)

    # Upload widget
    col_upload, col_result = st.columns([1, 1.5], gap="large")

    with col_upload:
        st.markdown("### 📤 Upload Image")
        uploaded = st.file_uploader(
            "Choose a dermoscopic image",
            type=["jpg", "jpeg", "png", "bmp"],
            help="Supported formats: JPG, PNG, BMP",
        )

        if uploaded:
            pil_img = Image.open(uploaded)
            st.image(pil_img, caption="Uploaded Image", use_column_width=True)
            st.markdown(f"*Size: {pil_img.size[0]} × {pil_img.size[1]} px*")

    # Prediction
    if uploaded and model is not None:
        with st.spinner("Analysing image …"):
            img_array = preprocess_pil(pil_img)
            probs     = model.predict(img_array, verbose=0)[0]
            pred_idx  = int(np.argmax(probs))
            class_names = list(CLASS_INFO.keys())
            pred_name   = class_names[pred_idx]
            confidence  = float(probs[pred_idx])

        with col_result:
            st.markdown("### 🔬 Results")

            # Primary prediction
            info = CLASS_INFO[pred_name]
            st.markdown(
                f"<div class='metric-card'>"
                f"<p style='color:gray;margin:0'>Predicted Condition</p>"
                f"<h2 style='color:{info['color']};margin:4px 0'>"
                f"{info['emoji']} {pred_name}</h2>"
                f"<p style='color:gray;margin:0'>Confidence: "
                f"<b style='color:white'>{confidence:.1%}</b></p>"
                f"<p style='color:#AAAAAA;font-size:0.85em;margin-top:8px'>"
                f"{info['desc']}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )

            # Alert if above threshold
            if confidence >= threshold:
                st.warning(
                    f"⚠️ High confidence ({confidence:.1%}) detection. "
                    "Please consult a dermatologist."
                )

            # Confidence chart
            st.markdown("#### Confidence Distribution")
            fig = plot_confidence_chart(class_names, probs)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        # Grad-CAM
        if show_gradcam:
            st.markdown("---")
            st.markdown("### 🔍 Grad-CAM Explainability")
            st.markdown(
                "Highlighted regions show which areas of the image "
                "most influenced the model's decision."
            )

            heatmap = compute_grad_cam(model, img_array, pred_idx)

            if heatmap is not None:
                orig_arr = img_array[0]
                overlay  = overlay_grad_cam(orig_arr, heatmap)

                gc_col1, gc_col2, gc_col3 = st.columns(3)
                with gc_col1:
                    st.image(orig_arr,  caption="Original", clamp=True,
                             use_column_width=True)
                with gc_col2:
                    # Colorize heatmap for display
                    hm_display = plt.cm.jet(heatmap)[..., :3]
                    st.image(hm_display, caption="Grad-CAM", clamp=True,
                             use_column_width=True)
                with gc_col3:
                    st.image(overlay,   caption="Overlay", clamp=True,
                             use_column_width=True)
            else:
                st.info("Grad-CAM not available for this model architecture.")

        # Privacy notice
        st.markdown("---")
        st.info(
            "🔒 **Privacy**: Your image is processed in-memory only. "
            "No image data is stored or transmitted to external servers."
        )


if __name__ == "__main__":
    main()
