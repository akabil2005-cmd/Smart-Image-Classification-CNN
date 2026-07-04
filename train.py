"""
train.py
========

End-to-end training script for the CIFAR-10 CNN.

Usage
-----
    python train.py

This will:
  1. Download CIFAR-10 (if not already cached locally by Keras).
  2. Split it into train / validation / test sets.
  3. Normalize pixel values and save a sample-images figure.
  4. Build and compile the CNN defined in src/model.py.
  5. Train for up to 20 epochs, with EarlyStopping and ModelCheckpoint.
  6. Save the best model to saved_models/model.keras.
  7. Plot and save accuracy/loss curves.
  8. Evaluate on the held-out test set (classification report + confusion
     matrix), saving both to outputs/.
"""

import tensorflow as tf

from src.data_loader import get_train_val_test_split
from src.evaluation import evaluate_model, plot_training_history
from src.model import build_model
from src.preprocessing import preprocess_pipeline
from src.utils import MODEL_PATH, ensure_dirs

# ----------------------------------------------------------------------
# Hyperparameters
# ----------------------------------------------------------------------
EPOCHS = 20
BATCH_SIZE = 64
VALIDATION_SIZE = 0.1
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 5


def main() -> None:
    ensure_dirs()

    # ------------------------------------------------------------------
    # 1. Load and split data
    # ------------------------------------------------------------------
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = get_train_val_test_split(
        val_size=VALIDATION_SIZE
    )

    # ------------------------------------------------------------------
    # 2. Preprocess: normalize + save a sample-images figure
    # ------------------------------------------------------------------
    x_train_norm, x_val_norm, x_test_norm = preprocess_pipeline(
        x_train, y_train, x_val, x_test
    )

    # ------------------------------------------------------------------
    # 3. Build model
    # ------------------------------------------------------------------
    model = build_model(learning_rate=LEARNING_RATE)
    model.summary()

    # ------------------------------------------------------------------
    # 4. Callbacks
    # ------------------------------------------------------------------
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
        verbose=1,
    )

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    )

    # ------------------------------------------------------------------
    # 5. Train
    # ------------------------------------------------------------------
    history = model.fit(
        x_train_norm,
        y_train,
        validation_data=(x_val_norm, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stopping, checkpoint],
        verbose=1,
    )

    # ------------------------------------------------------------------
    # 6. Ensure the final "best" model is saved (ModelCheckpoint already
    #    does this, but we save again here in case training finished
    #    without ever improving val_accuracy past its initial checkpoint,
    #    e.g. on a very short debug run).
    # ------------------------------------------------------------------
    model.save(MODEL_PATH)
    print(f"Final model saved to {MODEL_PATH}")

    # ------------------------------------------------------------------
    # 7. Plot training curves
    # ------------------------------------------------------------------
    plot_training_history(history)

    # ------------------------------------------------------------------
    # 8. Evaluate on test set
    # ------------------------------------------------------------------
    evaluate_model(model, x_test_norm, y_test)


if __name__ == "__main__":
    main()
