"""YOLOv11-to-Classification preprocessing pipeline for Traffic Sign Classification.

Extracts traffic sign crops from YOLOv11 bounding-box annotations, applies a
scene-level stratified train/validation split (keeping the raw test split strictly
isolated), standardizes image color space and dimensions, and exports structured
CSV manifests plus normalized NumPy arrays ready for TensorFlow training.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.config import (
    BBOX_PADDING_RATIO,
    CLASS_NAMES_PATH,
    DATA_YAML_PATH,
    DEFAULT_CLASS_NAMES,
    IMG_SIZE,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RAW_DATASET_DIR,
    VAL_SPLIT,
    ensure_project_dirs,
    ensure_writable_keras_home,
)

ensure_writable_keras_home()
from tensorflow.keras.utils import to_categorical  # noqa: E402

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_class_names(data_yaml_path: Path = DATA_YAML_PATH) -> List[str]:
    """Load ordered traffic sign class names from YOLOv11 data.yaml."""
    if data_yaml_path.exists():
        with open(data_yaml_path, "r", encoding="utf-8") as fh:
            meta = yaml.safe_load(fh) or {}
        names = meta.get("names")
        if isinstance(names, list) and names:
            return [str(name) for name in names]
    return list(DEFAULT_CLASS_NAMES)


def sanitize_class_dirname(class_name: str) -> str:
    """Convert a class label into a filesystem-safe directory name."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", class_name.strip()).strip("_")


def _parse_yolo_split(
    raw_dir: Path,
    split_name: str,
    class_names: List[str],
    padding_ratio: float = BBOX_PADDING_RATIO,
) -> List[Dict]:
    """Read image/label pairs from one YOLOv11 split and compute pixel crop boxes."""
    images_dir = raw_dir / split_name / "images"
    labels_dir = raw_dir / split_name / "labels"
    if not images_dir.exists() or not labels_dir.exists():
        return []

    records: List[Dict] = []
    image_files = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    for img_path in image_files:
        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            continue

        lines = [ln.strip() for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            continue

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        img_h, img_w = img_bgr.shape[:2]

        for box_idx, line in enumerate(lines):
            parts = line.split()
            if len(parts) < 5:
                continue
            class_id = int(float(parts[0]))
            if not (0 <= class_id < len(class_names)):
                continue

            cx, cy, bw, bh = (float(v) for v in parts[1:5])
            pad_w = bw * padding_ratio
            pad_h = bh * padding_ratio

            x1 = max(0, int(round((cx - bw / 2.0 - pad_w) * img_w)))
            y1 = max(0, int(round((cy - bh / 2.0 - pad_h) * img_h)))
            x2 = min(img_w, int(round((cx + bw / 2.0 + pad_w) * img_w)))
            y2 = min(img_h, int(round((cy + bh / 2.0 + pad_h) * img_h)))

            if (x2 - x1) < 4 or (y2 - y1) < 4:
                continue

            records.append(
                {
                    "source_split": split_name,
                    "source_image": str(img_path),
                    "image_stem": img_path.stem,
                    "box_idx": box_idx,
                    "class_id": class_id,
                    "class_name": class_names[class_id],
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "bbox_width": x2 - x1,
                    "bbox_height": y2 - y1,
                }
            )
    return records


def _resize_crop_rgb(crop_bgr: np.ndarray, img_size: int) -> np.ndarray:
    """Convert BGR crop to RGB and resize to (img_size, img_size) with appropriate interpolation."""
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    h, w = crop_rgb.shape[:2]
    interp = cv2.INTER_AREA if (h > img_size or w > img_size) else cv2.INTER_LINEAR
    return cv2.resize(crop_rgb, (img_size, img_size), interpolation=interp)


def _export_split_crops(
    records: List[Dict],
    target_split: str,
    processed_dir: Path,
    img_size: int,
) -> pd.DataFrame:
    """Crop, resize, and save PNG images for a split and return its manifest DataFrame."""
    split_dir = processed_dir / target_split
    split_dir.mkdir(parents=True, exist_ok=True)

    image_cache: Dict[str, np.ndarray] = {}
    manifest_rows: List[Dict] = []

    for rec in records:
        src_path = rec["source_image"]
        if src_path not in image_cache:
            image_cache[src_path] = cv2.imread(src_path)
        full_img = image_cache[src_path]
        if full_img is None:
            continue

        crop_bgr = full_img[rec["y1"] : rec["y2"], rec["x1"] : rec["x2"]]
        if crop_bgr.size == 0:
            continue

        resized_rgb = _resize_crop_rgb(crop_bgr, img_size=img_size)
        class_dir = split_dir / sanitize_class_dirname(rec["class_name"])
        class_dir.mkdir(parents=True, exist_ok=True)

        out_name = f"{rec['source_split']}_{rec['image_stem']}_b{rec['box_idx']}.png"
        out_path = class_dir / out_name
        cv2.imwrite(str(out_path), cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2BGR))

        manifest_rows.append(
            {
                "filepath": str(out_path.relative_to(processed_dir)).replace("\\", "/"),
                "class_id": rec["class_id"],
                "class_name": rec["class_name"],
                "source_split": rec["source_split"],
                "source_image": Path(src_path).name,
                "bbox_width": rec["bbox_width"],
                "bbox_height": rec["bbox_height"],
            }
        )

    df = pd.DataFrame(manifest_rows)
    df.to_csv(processed_dir / f"{target_split}.csv", index=False)
    return df


def prepare_dataset(
    raw_dir: Path = RAW_DATASET_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    img_size: int = IMG_SIZE,
    val_split: float = VAL_SPLIT,
    random_seed: int = RANDOM_SEED,
    clean: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Build processed train/val/test classification crops and manifests from YOLOv11 data."""
    ensure_project_dirs()
    class_names = load_class_names(raw_dir / "data.yaml")

    if clean and processed_dir.exists():
        shutil.rmtree(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Save class_names.json for training, evaluation, and real-time inference
    with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as fh:
        json.dump(class_names, fh, indent=2)

    train_valid_records = _parse_yolo_split(raw_dir, "train", class_names) + _parse_yolo_split(
        raw_dir, "valid", class_names
    )
    test_records = _parse_yolo_split(raw_dir, "test", class_names)

    if not train_valid_records:
        raise RuntimeError(f"No valid training annotations found in {raw_dir}")

    # Group by source_image for scene-level stratified split (prevents multi-box scene leakage)
    image_to_records: Dict[str, List[Dict]] = {}
    for rec in train_valid_records:
        image_to_records.setdefault(rec["source_image"], []).append(rec)

    unique_images = list(image_to_records.keys())
    primary_labels = [image_to_records[img][0]["class_id"] for img in unique_images]

    train_imgs, val_imgs = train_test_split(
        unique_images,
        test_size=val_split,
        random_state=random_seed,
        stratify=primary_labels,
    )

    train_records = [rec for img in train_imgs for rec in image_to_records[img]]
    val_records = [rec for img in val_imgs for rec in image_to_records[img]]

    manifests = {
        "train": _export_split_crops(train_records, "train", processed_dir, img_size),
        "val": _export_split_crops(val_records, "val", processed_dir, img_size),
        "test": _export_split_crops(test_records, "test", processed_dir, img_size),
    }
    return manifests


def load_split_arrays(
    split_name: str,
    processed_dir: Path = PROCESSED_DATA_DIR,
    img_size: int = IMG_SIZE,
    num_classes: int | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Load preprocessed RGB images as normalized float32 arrays and integer/one-hot labels."""
    csv_path = processed_dir / f"{split_name}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Processed manifest not found at {csv_path}. Run preprocessing first."
        )

    df = pd.read_csv(csv_path)
    if num_classes is None:
        num_classes = len(load_class_names())

    images: List[np.ndarray] = []
    valid_indices: List[int] = []

    for idx, rel_path in enumerate(df["filepath"]):
        img_path = processed_dir / rel_path
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        if img_rgb.shape[:2] != (img_size, img_size):
            img_rgb = cv2.resize(img_rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
        images.append(img_rgb)
        valid_indices.append(idx)

    df = df.iloc[valid_indices].reset_index(drop=True)
    X = np.asarray(images, dtype="float32") / 255.0
    y_int = df["class_id"].to_numpy(dtype="int32")
    y_onehot = to_categorical(y_int, num_classes=num_classes)
    return X, y_int, y_onehot, df


def main() -> None:
    """Run dataset preprocessing and print per-split class statistics."""
    manifests = prepare_dataset()
    class_names = load_class_names()
    print(f"Preprocessed dataset saved to: {PROCESSED_DATA_DIR}")
    print(f"Total classes: {len(class_names)} -> {class_names}")
    for split_name, df in manifests.items():
        print(f"  {split_name.upper():5s}: {len(df):4d} sign crops | classes represented: {df['class_id'].nunique()}")


if __name__ == "__main__":
    main()
