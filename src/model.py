"""
model.py
========

Defines and compiles the CNN architecture used for CIFAR-10 classification.

Architecture (Keras Sequential API)
------------------------------------
Input (32, 32, 3)
  -> Conv2D(32, 3x3) -> ReLU -> MaxPooling2D
  -> Conv2D(64, 3x3) -> ReLU -> MaxPooling2D
  -> Conv2D(128, 3x3) -> ReLU
  -> Flatten
  -> Dense(256) -> ReLU -> Dropout(0.5)
  -> Dense(10) -> Softmax

Compiled with:
  - Adam optimizer
  - SparseCategoricalCrossentropy loss (labels are integers, not one-hot)
  - Accuracy metric
"""

import tensorflow as tf
from tensorflow.keras import layers, models

from src.utils import IMAGE_CHANNELS, IMAGE_SIZE, NUM_CLASSES


def build_model(
    input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], IMAGE_CHANNELS),
    num_classes: int = NUM_CLASSES,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """
    Build and compile the CNN.

    Parameters
    ----------
    input_shape : tuple
        Shape of a single input image, e.g. (32, 32, 3).
    num_classes : int
        Number of output classes (10 for CIFAR-10).
    learning_rate : float
        Learning rate for the Adam optimizer.

    Returns
    -------
    tf.keras.Model
        A compiled, ready-to-train Keras Sequential model.
    """
    model = models.Sequential(
        [
            layers.Input(shape=input_shape, name="input_image"),

            # --- Convolutional Block 1 ---
            layers.Conv2D(32, (3, 3), padding="same", name="conv1"),
            layers.ReLU(name="relu1"),
            layers.MaxPooling2D((2, 2), name="pool1"),

            # --- Convolutional Block 2 ---
            layers.Conv2D(64, (3, 3), padding="same", name="conv2"),
            layers.ReLU(name="relu2"),
            layers.MaxPooling2D((2, 2), name="pool2"),

            # --- Convolutional Block 3 ---
            # This is the last convolutional layer and therefore the layer
            # Grad-CAM will hook into (see src/gradcam.py). It has no
            # pooling applied after it, which preserves spatial resolution
            # for a more localized heatmap.
            layers.Conv2D(128, (3, 3), padding="same", name="conv3"),
            layers.ReLU(name="relu3"),

            # --- Classifier Head ---
            layers.Flatten(name="flatten"),
            layers.Dense(256, activation="relu", name="dense1"),
            layers.Dropout(0.5, name="dropout"),
            layers.Dense(num_classes, activation="softmax", name="predictions"),
        ],
        name="CIFAR10_CNN",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    return model


def get_last_conv_layer_name(model: tf.keras.Model) -> str:
    """
    Return the name of the last Conv2D layer in the model.

    Used by src/gradcam.py to automatically locate the target layer
    for Grad-CAM without hardcoding a layer name outside this module.
    """
    for layer in reversed(model.layers):
        if isinstance(layer, layers.Conv2D):
            return layer.name
    raise ValueError("No Conv2D layer found in the model.")


if __name__ == "__main__":
    # Quick sanity check: print a model summary when run directly.
    cnn = build_model()
    cnn.summary()
    print(f"Last conv layer: {get_last_conv_layer_name(cnn)}")
