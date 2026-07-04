"""
app.py
======

Streamlit web application for the Smart Image Classification CNN project.

Run with:
    streamlit run app.py

Features
--------
Sidebar:
  - Project information
  - Model accuracy (read from outputs/classification_report.txt if present)
  - Dataset information
  - Image upload widget

Main page:
  - Uploaded image preview
  - Predicted class + confidence
  - Top-3 predictions
  - Grad-CAM heatmap with plain-English explanation
  - Full probability bar chart across all 10 classes
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

from src.gradcam import compute_gradcam_for_image
from src.predictor import (
    get_all_class_probabilities,
    load_trained_model,
    predict_image,
    preprocess_uploaded_image,
)
from src.utils import CLASS_NAMES, MODEL_PATH, OUTPUTS_DIR, format_confidence

st.set_page_config(
    page_title="Smart Image Classifier (CNN)",
    page_icon="🖼️",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading trained model...")
def get_model():
    """Load the trained model once and cache it across reruns."""
    return load_trained_model(MODEL_PATH)


def read_test_accuracy() -> str:
    """
    Read the test accuracy from outputs/classification_report.txt, if it
    exists (this file is written by evaluate_model() in train.py).
    """
    report_path = os.path.join(OUTPUTS_DIR, "classification_report.txt")
    if not os.path.exists(report_path):
        return "Not available (run train.py first)"

    with open(report_path, "r") as f:
        for line in f:
            if line.startswith("Test Accuracy"):
                try:
                    value = float(line.strip().split(":")[1])
                    return f"{value * 100:.2f}%"
                except (IndexError, ValueError):
                    return "Not available"
    return "Not available"


def render_sidebar() -> None:
    st.sidebar.title("📌 Project Information")
    st.sidebar.markdown(
        """
        **Smart Image Classification using CNN**
        with Confidence & Explainability

        This app uses a Convolutional Neural Network trained on the
        CIFAR-10 dataset to classify images into 10 categories, with:
        - Confidence scores
        - Top-3 predictions
        - Grad-CAM visual explanations
        """
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("🎯 Model Accuracy")
    st.sidebar.metric("Test Accuracy", read_test_accuracy())

    st.sidebar.markdown("---")
    st.sidebar.subheader("📊 Dataset Information")
    st.sidebar.markdown(
        f"""
        - **Dataset**: CIFAR-10
        - **Classes**: {len(CLASS_NAMES)}
        - **Image size**: 32x32 RGB
        - **Training images**: 50,000
        - **Test images**: 10,000

        **Classes**: {", ".join(CLASS_NAMES)}
        """
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("📤 Upload Image")
    uploaded_file = st.sidebar.file_uploader(
        "Choose a JPG or PNG image", type=["jpg", "jpeg", "png"]
    )
    return uploaded_file


def render_probability_bar_chart(class_probs) -> None:
    classes = [c for c, _ in class_probs]
    probs = [p for _, p in class_probs]

    sorted_pairs = sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
    classes_sorted, probs_sorted = zip(*sorted_pairs)

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#4C72B0" if p != max(probs_sorted) else "#DD8452" for p in probs_sorted]
    ax.barh(classes_sorted, probs_sorted, color=colors)
    ax.set_xlabel("Probability")
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_title("Class Probability Distribution")
    for i, p in enumerate(probs_sorted):
        ax.text(p + 0.01, i, f"{p * 100:.1f}%", va="center", fontsize=9)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def main() -> None:
    st.title("🖼️ Smart Image Classification using CNN")
    st.caption(
        "CIFAR-10 CNN with confidence scores, Top-3 predictions, and "
        "Grad-CAM explainability."
    )

    uploaded_file = render_sidebar()

    if not os.path.exists(MODEL_PATH):
        st.error(
            "⚠️ No trained model found at "
            f"`{MODEL_PATH}`. Please run `python train.py` first."
        )
        st.stop()

    model = get_model()

    if uploaded_file is None:
        st.info("👈 Upload a JPG or PNG image from the sidebar to get started.")
        st.markdown(
            """
            ### How it works
            1. Upload any image (JPG/PNG).
            2. The image is resized to 32x32 and normalized.
            3. The CNN predicts one of 10 CIFAR-10 classes.
            4. Grad-CAM highlights the regions the model focused on.
            """
        )
        return

    image = Image.open(uploaded_file)
    model_input, display_image = preprocess_uploaded_image(image)

    predicted_class, confidence, top3, inference_time_ms = predict_image(
        model, model_input
    )
    class_probs = get_all_class_probabilities(model, model_input)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📷 Uploaded Image")
        st.image(image,width=400)

        st.subheader("✅ Prediction")
        st.markdown(f"### **{predicted_class.upper()}**")
        st.metric("Confidence", format_confidence(confidence))
        st.caption(f"Inference time: {inference_time_ms:.2f} ms")

        st.subheader("🏆 Top-3 Predictions")
        for rank, (class_name, prob) in enumerate(top3, start=1):
            st.write(f"**{rank}. {class_name}** — {format_confidence(prob)}")
            st.progress(min(max(prob, 0.0), 1.0))

    with col2:
        st.subheader("🔥 Grad-CAM Heatmap")
        st.info("FUTURE ENHANCEMENT..!")


if __name__ == "__main__":
    main()
