"""
preprocessing.py
=================

Image normalization and dataset visualisation utilities.
"""

import os
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from src.utils import CLASS_NAMES, OUTPUTS_DIR


def normalize_images(images: np.ndarray) -> np.ndarray:
    """
    Scale uint8 image pixel values from [0, 255] to float32 [0.0, 1.0].

    Parameters
    ----------
    images : np.ndarray
        Array of shape (N, H, W, C) with dtype uint8.

    Returns
    -------
    np.ndarray
        Array of the same shape with dtype float32, values in [0, 1].
    """
    return images.astype("float32") / 255.0


def display_sample_images(
    images: np.ndarray,
    labels: np.ndarray,
    num_samples: int = 10,
    save_path: Optional[str] = None,
) -> None:
    """
    Plot a grid of sample dataset images with their class labels.

    Parameters
    ----------
    images : np.ndarray
        Batch of images, shape (N, H, W, C). Can be normalized or raw uint8.
    labels : np.ndarray
        Corresponding integer labels, shape (N,) or (N, 1).
    num_samples : int
        Number of images to display (grid is roughly square).
    save_path : Optional[str]
        If provided, the figure is also saved to this path.
    """
    labels = np.array(labels).flatten()
    cols = 5
    rows = int(np.ceil(num_samples / cols))

    plt.figure(figsize=(cols * 2, rows * 2.2))
    for i in range(num_samples):
        plt.subplot(rows, cols, i + 1)
        img = images[i]
        # If already normalized to [0, 1], matplotlib handles it fine.
        plt.imshow(img)
        plt.title(CLASS_NAMES[int(labels[i])], fontsize=9)
        plt.axis("off")
    plt.suptitle("Sample CIFAR-10 Images", fontsize=14)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"Saved sample images figure to {save_path}")

    plt.close()


def preprocess_pipeline(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
):
    """
    Convenience wrapper that normalizes train/val/test image arrays
    and saves a sample-images figure to outputs/sample_images.png.

    Parameters
    ----------
    x_train, x_val, x_test : np.ndarray
        Raw uint8 image arrays.
    y_train : np.ndarray
        Integer labels for x_train, used only to caption the sample
        images figure.

    Returns
    -------
    (x_train_norm, x_val_norm, x_test_norm)
    """
    # Visualise a handful of *raw* training images before normalisation.
    display_sample_images(
        x_train,
        y_train,
        num_samples=10,
        save_path=os.path.join(OUTPUTS_DIR, "sample_images.png"),
    )

    x_train_norm = normalize_images(x_train)
    x_val_norm = normalize_images(x_val)
    x_test_norm = normalize_images(x_test)

    return x_train_norm, x_val_norm, x_test_norm
