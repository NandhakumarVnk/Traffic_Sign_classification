"""Centralized configuration for the Traffic Sign Classification system."""

from __future__ import annotations

import os
from pathlib import Path

# Project directory layout
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATASET_DIR = PROJECT_ROOT / "traffic road signs.v4i.yolov11"
DATA_YAML_PATH = RAW_DATASET_DIR / "data.yaml"

PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

MODEL_PATH = MODELS_DIR / "traffic_sign_cnn.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"

# Image & training hyperparameters
IMG_SIZE = 64
NUM_CHANNELS = 3
VAL_SPLIT = 0.20
RANDOM_SEED = 42
BBOX_PADDING_RATIO = 0.08  # 8% margin around each sign bounding box

BATCH_SIZE = 32
EPOCHS = 60
LEARNING_RATE = 1e-3

# Default class names matching data.yaml (overridden dynamically when data.yaml is present)
DEFAULT_CLASS_NAMES = [
    "Ahead Only",
    "Animal Crossing",
    "Dead End",
    "Give Way",
    "No Entry",
    "No Horn",
    "Parking",
    "RoadWork",
    "Roundabout",
    "SpeedBreaker",
    "SpeedLimit 50",
    "StopSign",
    "TrafficLight",
]


def ensure_writable_keras_home() -> None:
    """Ensure KERAS_HOME points to a writable directory before importing TensorFlow."""
    if os.environ.get("KERAS_HOME"):
        return
    default_keras_dir = Path.home() / ".keras"
    try:
        default_keras_dir.mkdir(parents=True, exist_ok=True)
        probe = default_keras_dir / ".write_test"
        probe.touch()
        probe.unlink()
    except OSError:
        local_keras_dir = PROJECT_ROOT / ".keras_cache"
        local_keras_dir.mkdir(parents=True, exist_ok=True)
        os.environ["KERAS_HOME"] = str(local_keras_dir)


def ensure_project_dirs() -> None:
    """Create required output directories if they do not exist."""
    for directory in (PROCESSED_DATA_DIR, MODELS_DIR, OUTPUTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
