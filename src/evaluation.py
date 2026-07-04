"""
evaluation.py
=============

Model evaluation utilities: accuracy/loss curves, classification report,
and confusion matrix, all saved as PNGs to the outputs/ directory.
"""

import os
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from src.utils import CLASS_NAMES, OUTPUTS_DIR


def plot_training_history(history: tf.keras.callbacks.History) -> None:
    """
    Plot and save training/validation accuracy and loss curves.

    Saves:
      outputs/accuracy.png
      outputs/loss.png
    """
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    hist = history.history

    # --- Accuracy curve ---
    plt.figure(figsize=(7, 5))
    plt.plot(hist["accuracy"], label="Train Accuracy")
    if "val_accuracy" in hist:
        plt.plot(hist["val_accuracy"], label="Validation Accuracy")
    plt.title("Model Accuracy over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    acc_path = os.path.join(OUTPUTS_DIR, "accuracy.png")
    plt.savefig(acc_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved accuracy curve to {acc_path}")

    # --- Loss curve ---
    plt.figure(figsize=(7, 5))
    plt.plot(hist["loss"], label="Train Loss")
    if "val_loss" in hist:
        plt.plot(hist["val_loss"], label="Validation Loss")
    plt.title("Model Loss over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    loss_path = os.path.join(OUTPUTS_DIR, "loss.png")
    plt.savefig(loss_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved loss curve to {loss_path}")


def evaluate_model(
    model: tf.keras.Model,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, float]:
    """
    Evaluate the model on the test set, printing and saving:
      - Test accuracy / loss
      - Classification report (precision, recall, F1 per class)
      - Confusion matrix heatmap (outputs/confusion_matrix.png)

    Returns
    -------
    dict
        {"test_loss": float, "test_accuracy": float}
    """
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")

    y_pred_probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.array(y_test).flatten()

    report = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, digits=4
    )
    print("\nClassification Report:\n")
    print(report)

    report_path = os.path.join(OUTPUTS_DIR, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Test Loss: {test_loss:.4f}\n")
        f.write(f"Test Accuracy: {test_accuracy:.4f}\n\n")
        f.write(report)
    print(f"Saved classification report to {report_path}")

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(9, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    cm_path = os.path.join(OUTPUTS_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved confusion matrix to {cm_path}")

    return {"test_loss": float(test_loss), "test_accuracy": float(test_accuracy)}
