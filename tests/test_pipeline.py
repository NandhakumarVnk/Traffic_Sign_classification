"""End-to-end verification tests for the Traffic Sign Classification pipeline."""

from __future__ import annotations

import json
import unittest

from src.config import CLASS_NAMES_PATH, IMG_SIZE, MODEL_PATH, PROCESSED_DATA_DIR, RAW_DATASET_DIR
from src.predict_realtime import TrafficSignPredictor, _DetectionSmoother
from src.preprocess import load_class_names, load_split_arrays


class TrafficSignPipelineTests(unittest.TestCase):
    """Verify preprocessed data splits, trained model artifact, and inference contract."""

    def test_class_names_loaded(self) -> None:
        names = load_class_names()
        self.assertEqual(len(names), 13)
        self.assertIn("StopSign", names)
        self.assertIn("SpeedLimit 50", names)

    def test_processed_splits_and_normalization(self) -> None:
        for split in ("train", "val", "test"):
            csv_file = PROCESSED_DATA_DIR / f"{split}.csv"
            self.assertTrue(csv_file.exists(), f"Missing manifest {csv_file}")
            X, y_int, y_oh, df = load_split_arrays(split)
            self.assertGreater(len(X), 0)
            self.assertEqual(X.shape[1:], (IMG_SIZE, IMG_SIZE, 3))
            self.assertGreaterEqual(float(X.min()), 0.0)
            self.assertLessEqual(float(X.max()), 1.0)
            self.assertEqual(y_oh.shape[1], 13)
            self.assertEqual(len(df), len(y_int))

    def test_saved_model_inference(self) -> None:
        self.assertTrue(MODEL_PATH.exists(), f"Trained model missing at {MODEL_PATH}")
        self.assertTrue(CLASS_NAMES_PATH.exists(), f"Class names missing at {CLASS_NAMES_PATH}")
        class_names = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
        self.assertEqual(len(class_names), 13)

        import cv2
        import pandas as pd

        test_df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv")
        sample_path = PROCESSED_DATA_DIR / test_df.iloc[0]["filepath"]
        sample_bgr = cv2.imread(str(sample_path))
        self.assertIsNotNone(sample_bgr)

        predictor = TrafficSignPredictor(model_path=MODEL_PATH)
        result = predictor.predict_bgr(sample_bgr, top_k=3)
        self.assertIn(result["label"], class_names)
        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 1.0)
        self.assertEqual(len(result["top_k"]), 3)

    def test_dynamic_scene_detection_and_smoother(self) -> None:
        import cv2

        scene_imgs = sorted((RAW_DATASET_DIR / "test" / "images").glob("*.jpg"))
        self.assertGreater(len(scene_imgs), 0)
        scene_bgr = cv2.imread(str(scene_imgs[0]))
        self.assertIsNotNone(scene_bgr)

        predictor = TrafficSignPredictor(model_path=MODEL_PATH)
        det_result = predictor.detect_signs_bgr(scene_bgr, confidence_threshold=0.70)
        self.assertIn("detections", det_result)
        self.assertIn("proposals", det_result)
        self.assertGreater(len(det_result["proposals"]), 0)

        smoother = _DetectionSmoother()
        smoothed = smoother.update(det_result["detections"])
        self.assertEqual(len(smoothed), len(det_result["detections"]))


if __name__ == "__main__":
    unittest.main()
