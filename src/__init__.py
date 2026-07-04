"""
ImageClassifierCNN.src
=======================

Core source package for the Smart Image Classification CNN project.

Modules
-------
data_loader   : Loads and splits the CIFAR-10 dataset.
preprocessing : Normalization, augmentation helpers, and sample visualisation.
model         : CNN architecture definition and compilation.
evaluation    : Accuracy/loss curves, classification report, confusion matrix.
predictor     : Loads a trained model and runs inference on new images.
gradcam       : Grad-CAM heatmap generation and overlay utilities.
utils         : Shared constants and small helper functions.
"""

__all__ = [
    "data_loader",
    "preprocessing",
    "model",
    "evaluation",
    "predictor",
    "gradcam",
    "utils",
]
