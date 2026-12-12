"""Model evaluation script for Traffic Sign Classification."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.config import (
    CLASS_NAMES_PATH,
    IMG_SIZE,
    MODEL_PATH,
    OUTPUTS_DIR,
    ensure_project_dirs,
    ensure_writable_keras_home,
)
from src.preprocess import load_class_names, load_split_arrays

ensure_writable_keras_home()
from tensorflow.keras.models import load_model  # noqa: E402


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    output_path: Path,
) -> None:
    """Plot and save an annotated confusion matrix heatmap."""
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(11, 9), dpi=150)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Sample Count"},
        ax=ax,
    )
    ax.set_title("Test Set Confusion Matrix", fontsize=14, pad=12)
    ax.set_xlabel("Predicted Class", fontsize=11)
    ax.set_ylabel("True Class", fontsize=11)
    plt.xticks(rotation=40, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_sample_predictions(
    X_test: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    class_names: List[str],
    output_path: Path,
    max_samples: int = 16,
) -> None:
    """Save a 4x4 grid of test sign crops annotated with true/predicted labels."""
    count = min(max_samples, len(X_test))
    cols = 4
    rows = int(np.ceil(count / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(13, 3.2 * rows), dpi=150)
    axes_flat = np.atleast_1d(axes).ravel()

    # Sample evenly across test set so diverse classes appear
    indices = np.linspace(0, len(X_test) - 1, num=count, dtype=int)

    for ax, idx in zip(axes_flat, indices):
        ax.imshow(X_test[idx])
        true_lbl = class_names[int(y_true[idx])]
        pred_lbl = class_names[int(y_pred[idx])]
        conf = float(confidences[idx]) * 100.0
        correct = y_true[idx] == y_pred[idx]
        color = "#1b7f3a" if correct else "#c62828"
        ax.set_title(
            f"True: {true_lbl}\nPred: {pred_lbl} ({conf:.1f}%)",
            fontsize=9,
            color=color,
        )
        ax.axis("off")

    for ax in axes_flat[count:]:
        ax.axis("off")

    plt.suptitle("Sample Test Predictions", fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def evaluate_model(
    model_path: Path = MODEL_PATH,
    split: str = "test",
    img_size: int = IMG_SIZE,
) -> Dict:
    """Evaluate a saved TensorFlow model on the held-out split and export reports/plots."""
    ensure_project_dirs()
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run training first.")

    if CLASS_NAMES_PATH.exists():
        class_names = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    else:
        class_names = load_class_names()
    num_classes = len(class_names)

    model = load_model(str(model_path))
    X, y_true, y_onehot, _ = load_split_arrays(split, img_size=img_size, num_classes=num_classes)

    # Warmup + timed batch inference
    _ = model.predict(X[:1], verbose=0)
    t0 = time.perf_counter()
    probs = model.predict(X, batch_size=32, verbose=0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    avg_latency_ms = elapsed_ms / max(1, len(X))

    loss_val, keras_acc = model.evaluate(X, y_onehot, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    labels = list(range(num_classes))
    report_str = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    (OUTPUTS_DIR / "classification_report.txt").write_text(report_str, encoding="utf-8")
    plot_confusion_matrix(y_true, y_pred, class_names, OUTPUTS_DIR / "confusion_matrix.png")
    plot_sample_predictions(
        X, y_true, y_pred, confidences, class_names, OUTPUTS_DIR / "test_predictions.png"
    )

    summary = {
        "split": split,
        "num_samples": int(len(X)),
        "num_classes": num_classes,
        "test_loss": round(float(loss_val), 4),
        "test_accuracy": round(acc, 4),
        "keras_accuracy": round(float(keras_acc), 4),
        "macro_precision": round(float(precision_macro), 4),
        "macro_recall": round(float(recall_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "weighted_precision": round(float(precision_weighted), 4),
        "weighted_recall": round(float(recall_weighted), 4),
        "weighted_f1": round(float(f1_weighted), 4),
        "avg_inference_ms_per_image": round(float(avg_latency_ms), 3),
    }
    (OUTPUTS_DIR / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(f"=== {split.upper()} SET EVALUATION ({len(X)} samples) ===")
    print(f"Accuracy         : {acc * 100:.2f}%")
    print(f"Macro F1-Score   : {f1_macro * 100:.2f}%")
    print(f"Weighted F1-Score: {f1_weighted * 100:.2f}%")
    print(f"Test Loss        : {loss_val:.4f}")
    print(f"Avg Latency/Img  : {avg_latency_ms:.3f} ms\n")
    print(report_str)

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Traffic Sign Classification model.")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--img-size", type=int, default=IMG_SIZE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate_model(model_path=args.model_path, split=args.split, img_size=args.img_size)


if __name__ == "__main__":
    main()
