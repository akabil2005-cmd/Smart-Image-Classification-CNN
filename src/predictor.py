"""
predictor.py
============

Loads a trained model and runs inference on new (uploaded) images,
including confidence scores, Top-3 predictions, and inference timing.
"""

import time
from typing import List, Tuple

import numpy as np
import tensorflow as tf
from PIL import Image

from src.utils import CLASS_NAMES, IMAGE_SIZE, MODEL_PATH


def load_trained_model(model_path: str = MODEL_PATH) -> tf.keras.Model:
    """
    Load a trained Keras model from disk.

    Parameters
    ----------
    model_path : str
        Path to the .keras model file (default: saved_models/model.keras).

    Returns
    -------
    tf.keras.Model
    """
    print(f"Loading model from {model_path} ...")
    model = tf.keras.models.load_model(model_path)
    print("Model loaded successfully.")
    return model


def preprocess_uploaded_image(image: Image.Image) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert a PIL image (any size/mode) into the format expected by the
    model: a (1, 32, 32, 3) float32 array normalized to [0, 1].

    Parameters
    ----------
    image : PIL.Image.Image
        The uploaded image (JPG/PNG).

    Returns
    -------
    (model_input, display_image) : Tuple[np.ndarray, np.ndarray]
        model_input   : shape (1, 32, 32, 3), float32, normalized [0, 1]
        display_image : shape (32, 32, 3), float32, normalized [0, 1]
                         (used for Grad-CAM overlay / display, matching
                         the resolution actually seen by the model)
    """
    image = image.convert("RGB")
    image_resized = image.resize(IMAGE_SIZE)
    img_array = np.array(image_resized).astype("float32") / 255.0

    model_input = np.expand_dims(img_array, axis=0)
    return model_input, img_array


def predict_image(
    model: tf.keras.Model,
    model_input: np.ndarray,
) -> Tuple[str, float, List[Tuple[str, float]], float]:
    """
    Run inference on a preprocessed image batch.

    Parameters
    ----------
    model : tf.keras.Model
        Trained classification model.
    model_input : np.ndarray
        Shape (1, 32, 32, 3), normalized to [0, 1].

    Returns
    -------
    predicted_class : str
        Human-readable class name of the top prediction.
    confidence : float
        Confidence (probability) of the top prediction, in [0, 1].
    top3 : List[Tuple[str, float]]
        List of (class_name, probability) for the top-3 predictions,
        sorted descending by probability.
    inference_time_ms : float
        Wall-clock inference time in milliseconds.
    """
    start = time.perf_counter()
    probabilities = model.predict(model_input, verbose=0)[0]
    inference_time_ms = (time.perf_counter() - start) * 1000

    top_indices = np.argsort(probabilities)[::-1][:3]
    top3 = [(CLASS_NAMES[i], float(probabilities[i])) for i in top_indices]

    predicted_class = top3[0][0]
    confidence = top3[0][1]

    return predicted_class, confidence, top3, inference_time_ms


def get_all_class_probabilities(
    model: tf.keras.Model,
    model_input: np.ndarray,
) -> List[Tuple[str, float]]:
    """
    Return the full probability distribution over all 10 classes,
    useful for plotting a probability bar chart in the Streamlit app.

    Returns
    -------
    List[Tuple[str, float]]
        [(class_name, probability), ...] in CLASS_NAMES order.
    """
    probabilities = model.predict(model_input, verbose=0)[0]
    return list(zip(CLASS_NAMES, [float(p) for p in probabilities]))
