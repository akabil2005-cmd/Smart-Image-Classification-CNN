"""
predict.py
==========

Command-line script to run inference (with confidence, Top-3 predictions,
and a Grad-CAM heatmap) on a single uploaded image.

Usage
-----
    python predict.py --image path/to/image.jpg
    python predict.py --image path/to/image.png --output outputs/gradcam_result.png

If --output is omitted, the Grad-CAM overlay is saved to
outputs/gradcam_<original_filename>.png
"""

import argparse
import os

import matplotlib.pyplot as plt
from PIL import Image

from src.gradcam import compute_gradcam_for_image
from src.predictor import (
    load_trained_model,
    predict_image,
    preprocess_uploaded_image,
)
from src.utils import MODEL_PATH, OUTPUTS_DIR, ensure_dirs, format_confidence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run CIFAR-10 CNN inference on a single image, with "
        "confidence score, Top-3 predictions, and Grad-CAM explanation."
    )
    parser.add_argument(
        "--image", type=str, required=True, help="Path to a JPG/PNG image."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_PATH,
        help=f"Path to the trained model (default: {MODEL_PATH}).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save the Grad-CAM overlay figure (default: auto-generated "
        "under outputs/).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs()

    if not os.path.exists(args.image):
        raise FileNotFoundError(f"Image not found: {args.image}")

    if not os.path.exists(args.model):
        raise FileNotFoundError(
            f"Model not found at {args.model}. Run `python train.py` first."
        )

    model = load_trained_model(args.model)

    image = Image.open(args.image)
    model_input, display_image = preprocess_uploaded_image(image)

    predicted_class, confidence, top3, inference_time_ms = predict_image(
        model, model_input
    )

    print("\n" + "=" * 50)
    print(f"Predicted Class : {predicted_class}")
    print(f"Confidence      : {format_confidence(confidence)}")
    print(f"Inference Time  : {inference_time_ms:.2f} ms")
    print("\nTop-3 Predictions:")
    for rank, (class_name, prob) in enumerate(top3, start=1):
        print(f"  {rank}. {class_name:<12} {format_confidence(prob)}")
    print("=" * 50 + "\n")

    # --- Grad-CAM ---
    overlay_image, explanation_text = compute_gradcam_for_image(
        model_input, display_image, model
    )
    print(f"Grad-CAM Explanation: {explanation_text}\n")

    # --- Save a combined figure: original + Grad-CAM overlay ---
    if args.output:
        output_path = args.output
    else:
        base_name = os.path.splitext(os.path.basename(args.image))[0]
        output_path = os.path.join(OUTPUTS_DIR, f"gradcam_{base_name}.png")

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(display_image)
    axes[0].set_title("Original (resized 32x32)")
    axes[0].axis("off")

    axes[1].imshow(overlay_image)
    axes[1].set_title(f"Grad-CAM: {predicted_class}")
    axes[1].axis("off")

    plt.suptitle(
        f"Prediction: {predicted_class} ({format_confidence(confidence)})",
        fontsize=12,
    )
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    print(f"Saved Grad-CAM visualization to {output_path}")


if __name__ == "__main__":
    main()
