"""Model training pipeline for Traffic Sign Classification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

from src.config import (
    BATCH_SIZE,
    CLASS_NAMES_PATH,
    EPOCHS,
    IMG_SIZE,
    LEARNING_RATE,
    MODEL_PATH,
    NUM_CHANNELS,
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    ensure_project_dirs,
    ensure_writable_keras_home,
)
from src.model import build_model
from src.preprocess import load_class_names, load_split_arrays, prepare_dataset

ensure_writable_keras_home()
import tensorflow as tf  # noqa: E402
from tensorflow.keras.callbacks import Callback, EarlyStopping, ReduceLROnPlateau  # noqa: E402
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # noqa: E402


class _BestKerasCheckpoint(Callback):
    """Save best model in native .keras format without Keras 2.13 options kwarg bug."""

    def __init__(self, filepath: Path, monitor: str = "val_accuracy") -> None:
        super().__init__()
        self.filepath = Path(filepath)
        self.monitor = monitor
        self.best = -np.inf

    def on_epoch_end(self, epoch: int, logs: Dict | None = None) -> None:
        logs = logs or {}
        current = logs.get(self.monitor)
        if current is not None and current > self.best:
            print(
                f"\nEpoch {epoch + 1}: {self.monitor} improved from {self.best:.5f} to {current:.5f}, "
                f"saving model to {self.filepath}"
            )
            self.best = float(current)
            self.model.save(str(self.filepath))


def _random_photometric_jitter(img: np.ndarray) -> np.ndarray:
    """Apply mild brightness/contrast jitter safely on [0.0, 1.0] float32 RGB images."""
    alpha = np.random.uniform(0.85, 1.15)  # contrast
    beta = np.random.uniform(-0.08, 0.08)  # brightness
    jittered = np.clip(img * alpha + beta, 0.0, 1.0)
    return jittered.astype("float32")


def plot_training_curves(history_df: pd.DataFrame, output_path: Path) -> None:
    """Save training vs validation accuracy and loss curves to disk."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

    epochs = range(1, len(history_df) + 1)
    axes[0].plot(epochs, history_df["accuracy"], label="Train Accuracy", linewidth=2)
    axes[0].plot(epochs, history_df["val_accuracy"], label="Validation Accuracy", linewidth=2)
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history_df["loss"], label="Train Loss", linewidth=2)
    axes[1].plot(epochs, history_df["val_loss"], label="Validation Loss", linewidth=2)
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Categorical Cross-Entropy Loss")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def train_model(
    arch: str = "custom_cnn",
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    img_size: int = IMG_SIZE,
) -> Dict:
    """Train the CNN on preprocessed traffic sign crops and save best weights & plots."""
    ensure_project_dirs()
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)

    if not (PROCESSED_DATA_DIR / "train.csv").exists():
        print("Processed dataset not found; running preprocessing...")
        prepare_dataset(img_size=img_size)

    class_names = load_class_names()
    if CLASS_NAMES_PATH.exists():
        class_names = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    num_classes = len(class_names)

    X_train, y_train_int, y_train, _ = load_split_arrays("train", img_size=img_size, num_classes=num_classes)
    X_val, _, y_val, _ = load_split_arrays("val", img_size=img_size, num_classes=num_classes)

    print(f"Loaded training set: {X_train.shape}, validation set: {X_val.shape}, classes: {num_classes}")

    classes_present = np.unique(y_train_int)
    weights = compute_class_weight(class_weight="balanced", classes=classes_present, y=y_train_int)
    class_weight_dict = {int(c): float(w) for c, w in zip(classes_present, weights)}

    datagen = ImageDataGenerator(
        rotation_range=12,
        zoom_range=0.15,
        width_shift_range=0.10,
        height_shift_range=0.10,
        shear_range=0.08,
        fill_mode="nearest",
        preprocessing_function=_random_photometric_jitter,
    )
    datagen.fit(X_train)

    model = build_model(
        arch=arch,
        input_shape=(img_size, img_size, NUM_CHANNELS),
        num_classes=num_classes,
        learning_rate=learning_rate,
    )
    model.summary()

    callbacks = [
        _BestKerasCheckpoint(filepath=MODEL_PATH, monitor="val_accuracy"),
        EarlyStopping(
            monitor="val_loss",
            patience=25,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=6,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=batch_size, seed=RANDOM_SEED),
        steps_per_epoch=max(1, int(np.ceil(len(X_train) / batch_size))),
        epochs=epochs,
        validation_data=(X_val, y_val),
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1,
    )

    history_df = pd.DataFrame(history.history)
    history_df.to_csv(OUTPUTS_DIR / "training_history.csv", index=False)
    plot_training_curves(history_df, OUTPUTS_DIR / "training_curves.png")

    best_val_acc = float(history_df["val_accuracy"].max())
    best_val_loss = float(history_df["val_loss"].min())
    print(f"Training complete. Best val_accuracy={best_val_acc:.4f}, min val_loss={best_val_loss:.4f}")
    print(f"Best model saved to: {MODEL_PATH}")

    return {
        "best_val_accuracy": best_val_acc,
        "min_val_loss": best_val_loss,
        "epochs_run": len(history_df),
        "model_path": str(MODEL_PATH),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Traffic Sign Classification CNN.")
    parser.add_argument("--arch", default="custom_cnn", choices=["custom_cnn", "mobilenetv2"])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--img-size", type=int, default=IMG_SIZE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_model(
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        img_size=args.img_size,
    )


if __name__ == "__main__":
    main()
