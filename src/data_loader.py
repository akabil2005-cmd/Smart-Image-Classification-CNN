"""
data_loader.py

Loads the local CIFAR-10 dataset from:

data/
    cifar10/
        train/
        test/

and returns NumPy arrays exactly like
tf.keras.datasets.cifar10.load_data().

This keeps the rest of the project unchanged.
"""

from pathlib import Path
from typing import Tuple

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------
# Dataset paths
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_DIR = PROJECT_ROOT / "data" / "cifar10" / "train"
TEST_DIR = PROJECT_ROOT / "data" / "cifar10" / "test"

CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


# ---------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------

def dataset_to_numpy(dataset):
    """
    Convert a tf.data.Dataset returned by image_dataset_from_directory
    into NumPy arrays.
    """

    images = []
    labels = []

    for image, label in dataset:
        images.append(image.numpy().astype(np.uint8))
        labels.append(label.numpy())

    x = np.stack(images)
    y = np.array(labels)

    return x, y


# ---------------------------------------------------------------------
# Main Loader
# ---------------------------------------------------------------------

def load_cifar10() -> Tuple[
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
]:
    """
    Loads the local CIFAR-10 dataset.

    Returns
    -------
    (x_train, y_train), (x_test, y_test)
    """

    if not TRAIN_DIR.exists():
        raise FileNotFoundError(
            f"\nTraining folder not found:\n{TRAIN_DIR}"
        )

    if not TEST_DIR.exists():
        raise FileNotFoundError(
            f"\nTesting folder not found:\n{TEST_DIR}"
        )

    print("\nLoading local CIFAR-10 dataset...\n")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        labels="inferred",
        label_mode="int",
        class_names=CLASS_NAMES,
        image_size=(32, 32),
        batch_size=None,
        shuffle=True,
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        labels="inferred",
        label_mode="int",
        class_names=CLASS_NAMES,
        image_size=(32, 32),
        batch_size=None,
        shuffle=False,
    )

    x_train, y_train = dataset_to_numpy(train_ds)
    x_test, y_test = dataset_to_numpy(test_ds)

    print(f"Train set : {x_train.shape}")
    print(f"Test set  : {x_test.shape}")

    return (x_train, y_train), (x_test, y_test)


# ---------------------------------------------------------------------
# Train / Validation Split
# ---------------------------------------------------------------------

def get_train_val_test_split(
    val_size: float = 0.1,
    random_state: int = 42,
):
    """
    Returns

    (x_train, y_train)

    (x_val, y_val)

    (x_test, y_test)
    """

    (x_train_full, y_train_full), (x_test, y_test) = load_cifar10()

    y_train_full = y_train_full.flatten()
    y_test = y_test.flatten()

    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full,
        y_train_full,
        test_size=val_size,
        random_state=random_state,
        stratify=y_train_full,
    )

    print(
        f"\nTrain : {len(x_train)}"
        f"\nVal   : {len(x_val)}"
        f"\nTest  : {len(x_test)}"
    )

    return (
        (x_train, y_train),
        (x_val, y_val),
        (x_test, y_test),
    )