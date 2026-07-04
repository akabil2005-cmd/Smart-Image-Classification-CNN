"""
utils.py
========

Small shared constants and helper functions used across the project.

Keeping these in one place avoids magic numbers/strings being duplicated
across train.py, predict.py, app.py, and the src/ modules.
"""

import os
import time
from contextlib import contextmanager
from typing import Generator, List

# ----------------------------------------------------------------------
# Global constants
# ----------------------------------------------------------------------

# CIFAR-10 class names, in the exact index order used by
# tf.keras.datasets.cifar10.load_data()
CLASS_NAMES: List[str] = [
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

IMAGE_SIZE = (32, 32)          # Native CIFAR-10 resolution (H, W)
IMAGE_CHANNELS = 3             # RGB
NUM_CLASSES = len(CLASS_NAMES)

# Project directory layout (all paths are resolved relative to the
# project root, i.e. the parent directory of this file's parent).
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAVED_MODELS_DIR = os.path.join(PROJECT_ROOT, "saved_models")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
MODEL_PATH = os.path.join(SAVED_MODELS_DIR, "model.keras")


def ensure_dirs() -> None:
    """Create the saved_models/ and outputs/ directories if missing."""
    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)


@contextmanager
def timer(label: str = "Elapsed") -> Generator[None, None, None]:
    """
    Simple context manager for timing a block of code.

    Example
    -------
    >>> with timer("Inference"):
    ...     model.predict(x)
    Inference: 12.34 ms
    """
    start = time.perf_counter()
    yield
    elapsed_ms = (time.perf_counter() - start) * 1000
    print(f"{label}: {elapsed_ms:.2f} ms")


def format_confidence(prob: float) -> str:
    """Format a probability (0-1) as a human readable percentage string."""
    return f"{prob * 100:.2f}%"
