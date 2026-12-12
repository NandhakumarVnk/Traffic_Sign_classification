"""Real-time Traffic Sign Recognition with dynamic sign localization and fullscreen UI."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from src.config import (
    BBOX_PADDING_RATIO,
    CLASS_NAMES_PATH,
    IMG_SIZE,
    MODEL_PATH,
    ensure_writable_keras_home,
)
from src.preprocess import load_class_names

ensure_writable_keras_home()
from tensorflow.keras.models import load_model  # noqa: E402

WINDOW_NAME = "Traffic Sign Recognition (TensorFlow)"

# Color palette (BGR) grouped by sign semantics for clear visual feedback
_WARNING_CLASSES = {"Animal Crossing", "RoadWork", "SpeedBreaker"}
_PROHIBITORY_CLASSES = {"StopSign", "No Entry", "No Horn", "Dead End", "Give Way"}


def _box_color_for_label(label: str) -> Tuple[int, int, int]:
    """Return a high-contrast BGR box color based on sign category."""
    if label in _PROHIBITORY_CLASSES:
        return (60, 76, 245)  # vivid red-orange
    if label in _WARNING_CLASSES:
        return (0, 195, 255)  # amber-gold
    return (80, 225, 100)  # emerald green


def _compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def _nms_boxes(
    boxes: List[Tuple[int, int, int, int]],
    scores: List[float],
    iou_threshold: float = 0.45,
) -> List[int]:
    """Return indices of boxes kept after Non-Maximum Suppression."""
    if not boxes:
        return []
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    kept: List[int] = []
    while order:
        idx = order.pop(0)
        kept.append(idx)
        order = [
            other for other in order if _compute_iou(boxes[idx], boxes[other]) <= iou_threshold
        ]
    return kept


def _pad_box(
    box: Tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
    padding_ratio: float = BBOX_PADDING_RATIO,
) -> Tuple[int, int, int, int]:
    """Expand a pixel bounding box by padding_ratio while staying inside frame bounds."""
    x1, y1, x2, y2 = box
    bw = x2 - x1
    bh = y2 - y1
    px = int(round(bw * padding_ratio))
    py = int(round(bh * padding_ratio))
    return (
        max(0, x1 - px),
        max(0, y1 - py),
        min(frame_w, x2 + px),
        min(frame_h, y2 + py),
    )


def propose_sign_regions(
    frame_bgr: np.ndarray,
    max_proposals: int = 5,
) -> List[Tuple[int, int, int, int]]:
    """Propose candidate traffic-sign bounding boxes via saturated HSV sign-color masks."""
    frame_h, frame_w = frame_bgr.shape[:2]
    frame_area = float(frame_h * frame_w)
    min_area = max(900.0, frame_area * 0.005)
    max_area = frame_area * 0.60

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    # High-saturation traffic-sign color masks (filters out dull walls, sky, and buildings)
    red_low = cv2.inRange(hsv, np.array([0, 90, 55]), np.array([10, 255, 255]))
    red_high = cv2.inRange(hsv, np.array([166, 90, 55]), np.array([180, 255, 255]))
    red_mask = cv2.bitwise_or(red_low, red_high)
    blue_mask = cv2.inRange(hsv, np.array([98, 95, 55]), np.array([128, 255, 255]))
    yellow_mask = cv2.inRange(hsv, np.array([15, 95, 70]), np.array([35, 255, 255]))

    candidate_boxes: List[Tuple[int, int, int, int]] = []
    candidate_scores: List[float] = []

    for mask in (red_mask, blue_mask, yellow_mask):
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=1)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            box_area = float(w * h)
            if w < 30 or h < 30 or box_area < min_area or box_area > max_area:
                continue

            aspect = w / float(h)
            if not (0.45 <= aspect <= 1.85):
                continue

            cnt_area = cv2.contourArea(cnt)
            extent = cnt_area / box_area
            hull_area = cv2.contourArea(cv2.convexHull(cnt))
            solidity = cnt_area / max(hull_area, 1.0)
            if extent < 0.25 or solidity < 0.55:
                continue

            padded = _pad_box((x, y, x + w, y + h), frame_w, frame_h)
            candidate_boxes.append(padded)
            candidate_scores.append(np.sqrt(box_area) * solidity)

    kept_indices = _nms_boxes(candidate_boxes, candidate_scores, iou_threshold=0.45)
    return [candidate_boxes[i] for i in kept_indices[:max_proposals]]


class TrafficSignPredictor:
    """Lightweight TensorFlow predictor supporting single-crop and dynamic multi-region detection."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        class_names_path: Path = CLASS_NAMES_PATH,
        img_size: int = IMG_SIZE,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        self.model = load_model(str(model_path))
        self.img_size = img_size

        if class_names_path.exists():
            self.class_names: List[str] = json.loads(class_names_path.read_text(encoding="utf-8"))
        else:
            self.class_names = load_class_names()

        # Warm up TensorFlow graph once for steady real-time FPS
        dummy = np.zeros((1, img_size, img_size, 3), dtype="float32")
        _ = self.model(dummy, training=False)

    def _prepare_crop(self, crop_bgr: np.ndarray) -> np.ndarray:
        """Convert BGR OpenCV crop to normalized [0, 1] RGB array of shape (H, W, 3)."""
        img_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]
        interp = cv2.INTER_AREA if (h > self.img_size or w > self.img_size) else cv2.INTER_LINEAR
        resized = cv2.resize(img_rgb, (self.img_size, self.img_size), interpolation=interp)
        return resized.astype("float32") / 255.0

    def preprocess_bgr(self, image_bgr: np.ndarray) -> np.ndarray:
        """Convert BGR OpenCV crop to normalized [0, 1] RGB tensor with batch dim."""
        return np.expand_dims(self._prepare_crop(image_bgr), axis=0)

    def predict_bgr(self, image_bgr: np.ndarray, top_k: int = 3) -> Dict:
        """Predict traffic sign class and top-k probabilities from a cropped BGR image."""
        t0 = time.perf_counter()
        tensor = self.preprocess_bgr(image_bgr)
        probs = self.model(tensor, training=False).numpy()[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        top_indices = np.argsort(probs)[::-1][:top_k]
        top_predictions: List[Tuple[str, float]] = [
            (self.class_names[int(i)], float(probs[int(i)])) for i in top_indices
        ]
        best_label, best_conf = top_predictions[0]
        return {
            "label": best_label,
            "confidence": best_conf,
            "top_k": top_predictions,
            "latency_ms": latency_ms,
        }

    def detect_signs_bgr(
        self,
        frame_bgr: np.ndarray,
        confidence_threshold: float = 0.85,
        max_proposals: int = 5,
    ) -> Dict:
        """Localize candidate traffic signs dynamically and batch-classify them with CNN."""
        t0 = time.perf_counter()
        proposals = propose_sign_regions(frame_bgr, max_proposals=max_proposals)
        if not proposals:
            return {
                "detections": [],
                "proposals": [],
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
            }

        batch = np.stack(
            [self._prepare_crop(frame_bgr[y1:y2, x1:x2]) for (x1, y1, x2, y2) in proposals],
            axis=0,
        )
        probs_batch = self.model(batch, training=False).numpy()

        raw_boxes: List[Tuple[int, int, int, int]] = []
        raw_scores: List[float] = []
        raw_labels: List[str] = []

        for box, probs in zip(proposals, probs_batch):
            best_idx = int(np.argmax(probs))
            conf = float(probs[best_idx])
            if conf >= confidence_threshold:
                raw_boxes.append(box)
                raw_scores.append(conf)
                raw_labels.append(self.class_names[best_idx])

        kept = _nms_boxes(raw_boxes, raw_scores, iou_threshold=0.35)
        detections = [
            {
                "box": raw_boxes[i],
                "label": raw_labels[i],
                "confidence": raw_scores[i],
            }
            for i in kept
        ]
        return {
            "detections": detections,
            "proposals": proposals,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
        }


class _DetectionSmoother:
    """Lightweight temporal smoother to reduce bounding-box jitter across webcam frames."""

    def __init__(self, alpha: float = 0.65, max_missed: int = 2) -> None:
        self.alpha = alpha
        self.max_missed = max_missed
        self.tracks: List[Dict] = []

    def update(self, detections: List[Dict]) -> List[Dict]:
        if not self.tracks:
            self.tracks = [{**det, "missed": 0} for det in detections]
            return detections

        matched_tracks = set()
        updated: List[Dict] = []

        for det in detections:
            best_idx = -1
            best_iou = 0.25
            for idx, trk in enumerate(self.tracks):
                if idx in matched_tracks or trk["label"] != det["label"]:
                    continue
                iou = _compute_iou(trk["box"], det["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx

            if best_idx >= 0:
                matched_tracks.add(best_idx)
                old_box = self.tracks[best_idx]["box"]
                new_box = det["box"]
                smooth_box = tuple(
                    int(round(self.alpha * n + (1.0 - self.alpha) * o))
                    for o, n in zip(old_box, new_box)
                )
                updated.append(
                    {
                        "box": smooth_box,
                        "label": det["label"],
                        "confidence": self.alpha * det["confidence"]
                        + (1.0 - self.alpha) * self.tracks[best_idx]["confidence"],
                        "missed": 0,
                    }
                )
            else:
                updated.append({**det, "missed": 0})

        for idx, trk in enumerate(self.tracks):
            if idx not in matched_tracks and trk["missed"] < self.max_missed:
                updated.append({**trk, "missed": trk["missed"] + 1})

        self.tracks = updated
        return [
            {"box": t["box"], "label": t["label"], "confidence": t["confidence"]}
            for t in self.tracks
        ]


def _draw_dynamic_detections(
    frame: np.ndarray,
    detections: List[Dict],
    proposals: List[Tuple[int, int, int, int]] | None = None,
    show_proposals: bool = False,
) -> np.ndarray:
    """Render dynamic bounding boxes, corner brackets, and label pills onto frame."""
    if show_proposals and proposals:
        for px1, py1, px2, py2 in proposals:
            cv2.rectangle(frame, (px1, py1), (px2, py2), (175, 175, 175), 1)

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        label = det["label"]
        conf = det["confidence"] * 100.0
        color = _box_color_for_label(label)

        # Main dynamic bounding box + crisp corner accents
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        corner_len = max(12, min(28, int(min(x2 - x1, y2 - y1) * 0.25)))
        t = 4
        for cx, cy, dx, dy in (
            (x1, y1, 1, 1),
            (x2, y1, -1, 1),
            (x1, y2, 1, -1),
            (x2, y2, -1, -1),
        ):
            cv2.line(frame, (cx, cy), (cx + dx * corner_len, cy), color, t)
            cv2.line(frame, (cx, cy), (cx, cy + dy * corner_len), color, t)

        text = f"{label}  {conf:.1f}%"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
        pill_y1 = max(0, y1 - th - baseline - 12)
        pill_y2 = pill_y1 + th + baseline + 10
        pill_x2 = min(frame.shape[1], x1 + tw + 16)

        cv2.rectangle(frame, (x1, pill_y1), (pill_x2, pill_y2), color, -1)
        cv2.putText(
            frame,
            text,
            (x1 + 8, pill_y2 - baseline - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (15, 15, 15),
            2,
            cv2.LINE_AA,
        )
    return frame


def _draw_hud(
    frame: np.ndarray,
    fps: float,
    latency_ms: float,
    num_detections: int,
    fullscreen: bool,
) -> None:
    """Draw a clean top HUD status bar and bottom control hints."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 48), (20, 22, 28), -1)
    cv2.rectangle(overlay, (0, h - 34), (w, h), (20, 22, 28), -1)
    cv2.addWeighted(overlay, 0.68, frame, 0.32, 0, frame)

    status = (
        f"TRAFFIC SIGN DETECTION (TensorFlow)   |   "
        f"FPS: {fps:.1f}   |   Latency: {latency_ms:.1f} ms   |   Signs: {num_detections}"
    )
    cv2.putText(frame, status, (16, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 244, 248), 2, cv2.LINE_AA)

    mode_str = "Fullscreen" if fullscreen else "Windowed"
    hints = f"[F] Toggle {mode_str}   [D] Show Candidate Proposals   [Q / Esc] Quit"
    cv2.putText(frame, hints, (16, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 210, 220), 1, cv2.LINE_AA)


def run_image_inference(
    predictor: TrafficSignPredictor,
    image_path: Path,
    save_path: Path | None = None,
    detect_boxes: bool = False,
    confidence_threshold: float = 0.70,
) -> Dict:
    """Run single-crop classification or dynamic scene box detection on an image."""
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    if detect_boxes:
        result = predictor.detect_signs_bgr(img_bgr, confidence_threshold=confidence_threshold)
        print(f"Image      : {image_path}")
        print(f"Detections : {len(result['detections'])} (from {len(result['proposals'])} proposals)")
        print(f"Latency    : {result['latency_ms']:.2f} ms")
        for det in result["detections"]:
            print(f"  - {det['label']:18s}: {det['confidence'] * 100:.2f}% @ box {det['box']}")
        if save_path is not None:
            annotated = _draw_dynamic_detections(img_bgr.copy(), result["detections"])
            save_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_path), annotated)
            print(f"Annotated image saved to: {save_path}")
        return result

    result = predictor.predict_bgr(img_bgr, top_k=3)
    print(f"Image      : {image_path}")
    print(f"Prediction : {result['label']} ({result['confidence'] * 100:.2f}%)")
    print(f"Latency    : {result['latency_ms']:.2f} ms")
    print("Top-3:")
    for name, prob in result["top_k"]:
        print(f"  - {name:18s}: {prob * 100:.2f}%")

    if save_path is not None:
        annotated = img_bgr.copy()
        text = f"{result['label']} ({result['confidence'] * 100:.1f}%)"
        cv2.putText(annotated, text, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 0), 2)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), annotated)
        print(f"Annotated image saved to: {save_path}")

    return result


def run_stream_inference(
    predictor: TrafficSignPredictor,
    source: int | str = 0,
    confidence_threshold: float = 0.85,
    fullscreen: bool = True,
    show_proposals: bool = False,
) -> None:
    """Run real-time dynamic traffic sign detection with fullscreen display support."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {source}")

    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    if fullscreen:
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    smoother = _DetectionSmoother(alpha=0.65, max_missed=2)
    prev_tick = time.perf_counter()

    print("Real-time Traffic Sign Detection started. Press 'f' to toggle fullscreen, 'q' or Esc to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            result = predictor.detect_signs_bgr(frame, confidence_threshold=confidence_threshold)
            detections = smoother.update(result["detections"])

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_tick, 1e-4)
            prev_tick = now

            _draw_dynamic_detections(
                frame,
                detections=detections,
                proposals=result["proposals"],
                show_proposals=show_proposals,
            )
            _draw_hud(
                frame,
                fps=fps,
                latency_ms=result["latency_ms"],
                num_detections=len(detections),
                fullscreen=fullscreen,
            )

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("f"):
                fullscreen = not fullscreen
                prop = cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, prop)
            elif key == ord("d"):
                show_proposals = not show_proposals
    finally:
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time Dynamic Traffic Sign Recognition.")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--image", type=Path, help="Path to a single traffic sign or scene image.")
    parser.add_argument("--detect", action="store_true", help="Enable dynamic box detection on --image.")
    parser.add_argument("--save-annotated", type=Path, help="Optional output path for annotated image.")
    parser.add_argument("--video", type=str, help="Path to a video file for stream inference.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    parser.add_argument("--threshold", type=float, default=0.85, help="Confidence threshold (default: 0.85).")
    parser.add_argument("--windowed", action="store_true", help="Start in windowed mode instead of fullscreen.")
    parser.add_argument("--show-proposals", action="store_true", help="Overlay candidate ROI boxes.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictor = TrafficSignPredictor(model_path=args.model_path)

    if args.image is not None:
        run_image_inference(
            predictor,
            args.image,
            save_path=args.save_annotated,
            detect_boxes=args.detect,
            confidence_threshold=args.threshold,
        )
    elif args.video is not None:
        run_stream_inference(
            predictor,
            source=args.video,
            confidence_threshold=args.threshold,
            fullscreen=not args.windowed,
            show_proposals=args.show_proposals,
        )
    else:
        run_stream_inference(
            predictor,
            source=args.camera,
            confidence_threshold=args.threshold,
            fullscreen=not args.windowed,
            show_proposals=args.show_proposals,
        )


if __name__ == "__main__":
    main()
