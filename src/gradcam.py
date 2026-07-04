"""
gradcam.py
==========

Grad-CAM (Gradient-weighted Class Activation Mapping) implementation.

Grad-CAM answers the question: "Which regions of the input image most
influenced the CNN's prediction for a given class?" It works by:

1. Running the image through the network up to the last convolutional
   layer, capturing that layer's feature maps.
2. Computing the gradient of the predicted class score with respect to
   those feature maps.
3. Global-average-pooling the gradients to get an "importance weight"
   per feature-map channel.
4. Producing a weighted sum of the feature maps, followed by a ReLU
   (since we only care about features that have a *positive* influence
   on the class score).
5. Upsampling the resulting low-resolution heatmap back to the input
   image size and overlaying it as a color heatmap.

Reference: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep
Networks via Gradient-based Localization" (2017).
"""

from typing import Optional, Tuple

import cv2
import numpy as np
import tensorflow as tf

from src.model import get_last_conv_layer_name


def make_gradcam_heatmap(
    img_array: np.ndarray,
    model: tf.keras.Model,
    last_conv_layer_name: Optional[str] = None,
    pred_index: Optional[int] = None,
) -> np.ndarray:
    """
    Compute the raw Grad-CAM heatmap for a single image.

    Parameters
    ----------
    img_array : np.ndarray
        Preprocessed image batch of shape (1, H, W, C), normalized to [0, 1].
    model : tf.keras.Model
        The trained classification model.
    last_conv_layer_name : Optional[str]
        Name of the convolutional layer to hook into. If None, the last
        Conv2D layer in the model is used automatically.
    pred_index : Optional[int]
        Class index to explain. If None, the model's top predicted class
        is used.

    Returns
    -------
    np.ndarray
        2D heatmap array (values in [0, 1]) at the resolution of the
        target convolutional layer's feature maps.
    """
    if last_conv_layer_name is None:
        last_conv_layer_name = get_last_conv_layer_name(model)

    # Build a model that maps the input image to the activations of the
    # last conv layer as well as the final class predictions.
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    # Gradient of the target class score w.r.t. the feature map activations.
    grads = tape.gradient(class_channel, conv_outputs)

    # Average the gradients spatially to get one importance weight
    # per feature-map channel (this is the "global average pooling"
    # step described in the Grad-CAM paper).
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    # Weight each channel in the feature map by "how important it is"
    # for the target class, then sum across channels.
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # ReLU: keep only features with a *positive* influence on the class.
    heatmap = tf.maximum(heatmap, 0)

    # Normalize to [0, 1] for visualization.
    max_val = tf.math.reduce_max(heatmap)
    if max_val == 0:
        max_val = 1e-8
    heatmap = heatmap / max_val

    return heatmap.numpy()


def overlay_heatmap(
    original_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """
    Resize a raw Grad-CAM heatmap to the original image size and blend
    it with the original image.

    Parameters
    ----------
    original_image : np.ndarray
        The original image, shape (H, W, 3), values in [0, 255] (uint8)
        or [0, 1] (float).
    heatmap : np.ndarray
        Raw 2D Grad-CAM heatmap, values in [0, 1].
    alpha : float
        Blending weight of the heatmap over the original image.
    colormap : int
        OpenCV colormap to apply to the heatmap (default: COLORMAP_JET).

    Returns
    -------
    np.ndarray
        uint8 RGB image of the same size as `original_image`, showing
        the heatmap overlaid on top.
    """
    # Ensure original image is uint8 RGB in [0, 255].
    if original_image.dtype != np.uint8:
        img_uint8 = np.clip(original_image * 255.0, 0, 255).astype(np.uint8)
    else:
        img_uint8 = original_image

    h, w = img_uint8.shape[:2]

    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)

    # OpenCV colormaps expect BGR; apply colormap, then convert to RGB
    # so it composites correctly with our RGB original image.
    colored_heatmap = cv2.applyColorMap(heatmap_uint8, colormap)
    colored_heatmap = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(colored_heatmap, alpha, img_uint8, 1 - alpha, 0)
    return overlay


def generate_gradcam_explanation(heatmap: np.ndarray) -> str:
    """
    Produce a simple, human-readable sentence describing which part of
    the image the model focused on, based on where the heatmap's energy
    is concentrated (center vs. edges/corners).

    Parameters
    ----------
    heatmap : np.ndarray
        Raw 2D Grad-CAM heatmap, values in [0, 1].

    Returns
    -------
    str
        A one-sentence, plain-English explanation.
    """
    h, w = heatmap.shape
    yy, xx = np.mgrid[0:h, 0:w]

    total_weight = heatmap.sum()
    if total_weight <= 1e-8:
        return (
            "The model's attention was too diffuse to localize a clear "
            "region of interest for this prediction."
        )

    # Weighted centroid of the heatmap's "hot" area.
    cy = float((yy * heatmap).sum() / total_weight)
    cx = float((xx * heatmap).sum() / total_weight)

    # Normalize centroid to [0, 1] range for region classification.
    cy_norm = cy / max(h - 1, 1)
    cx_norm = cx / max(w - 1, 1)

    vertical = "central"
    if cy_norm < 0.33:
        vertical = "upper"
    elif cy_norm > 0.66:
        vertical = "lower"

    horizontal = "central"
    if cx_norm < 0.33:
        horizontal = "left"
    elif cx_norm > 0.66:
        horizontal = "right"

    if vertical == "central" and horizontal == "central":
        region_desc = "central features"
    else:
        region_desc = f"{vertical}-{horizontal} region of the image"

    return (
        f"The model mainly focused on the object's {region_desc} "
        f"before predicting this class."
    )


def compute_gradcam_for_image(
    preprocessed_image: np.ndarray,
    original_image: np.ndarray,
    model: tf.keras.Model,
    pred_index: Optional[int] = None,
) -> Tuple[np.ndarray, str]:
    """
    End-to-end convenience function: compute the heatmap, overlay it on
    the original image, and generate an explanatory sentence.

    Parameters
    ----------
    preprocessed_image : np.ndarray
        Batch of shape (1, H, W, C), normalized to [0, 1], ready for the model.
    original_image : np.ndarray
        The original (unnormalized or normalized) image, shape (H, W, C),
        used only for visual overlay purposes.
    model : tf.keras.Model
        Trained classification model.
    pred_index : Optional[int]
        Class index to explain (defaults to the model's top prediction).

    Returns
    -------
    (overlay_image, explanation_text)
    """
    heatmap = make_gradcam_heatmap(preprocessed_image, model, pred_index=pred_index)
    overlay_image = overlay_heatmap(original_image, heatmap)
    explanation_text = generate_gradcam_explanation(heatmap)
    return overlay_image, explanation_text
