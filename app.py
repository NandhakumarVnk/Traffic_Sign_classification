"""Unified CLI entry point for the Traffic Sign Classification system."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import BATCH_SIZE, EPOCHS, IMG_SIZE, LEARNING_RATE, MODEL_PATH


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Traffic Sign Classification System (TensorFlow)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("preprocess", help="Crop YOLOv11 signs and build train/val/test splits.")

    train_p = subparsers.add_parser("train", help="Train the CNN classifier.")
    train_p.add_argument("--arch", default="custom_cnn", choices=["custom_cnn", "mobilenetv2"])
    train_p.add_argument("--epochs", type=int, default=EPOCHS)
    train_p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    train_p.add_argument("--lr", type=float, default=LEARNING_RATE)

    eval_p = subparsers.add_parser("evaluate", help="Evaluate trained model on test set.")
    eval_p.add_argument("--split", default="test", choices=["train", "val", "test"])

    pred_p = subparsers.add_parser("predict", help="Run inference on an image, video, or webcam.")
    pred_p.add_argument("--image", type=Path, help="Path to input image.")
    pred_p.add_argument("--detect", action="store_true", help="Detect dynamic sign boxes on --image.")
    pred_p.add_argument("--save-annotated", type=Path, help="Optional path to save annotated image.")
    pred_p.add_argument("--video", type=str, help="Path to input video.")
    pred_p.add_argument("--camera", type=int, default=0, help="Webcam index.")
    pred_p.add_argument("--threshold", type=float, default=0.85)
    pred_p.add_argument("--windowed", action="store_true", help="Start stream in windowed mode instead of fullscreen.")
    pred_p.add_argument("--show-proposals", action="store_true", help="Show candidate ROI boxes in stream.")

    all_p = subparsers.add_parser("all", help="Run preprocess, train, and evaluate end-to-end.")
    all_p.add_argument("--arch", default="custom_cnn", choices=["custom_cnn", "mobilenetv2"])
    all_p.add_argument("--epochs", type=int, default=EPOCHS)
    all_p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    all_p.add_argument("--lr", type=float, default=LEARNING_RATE)

    args = parser.parse_args()

    if args.command == "preprocess":
        from src.preprocess import main as preprocess_main

        preprocess_main()
    elif args.command == "train":
        from src.train import train_model

        train_model(
            arch=args.arch,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            img_size=IMG_SIZE,
        )
    elif args.command == "evaluate":
        from src.evaluate import evaluate_model

        evaluate_model(model_path=MODEL_PATH, split=args.split, img_size=IMG_SIZE)
    elif args.command == "predict":
        from src.predict_realtime import (
            TrafficSignPredictor,
            run_image_inference,
            run_stream_inference,
        )

        predictor = TrafficSignPredictor(model_path=MODEL_PATH)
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
    elif args.command == "all":
        from src.evaluate import evaluate_model
        from src.preprocess import main as preprocess_main
        from src.train import train_model

        preprocess_main()
        train_model(
            arch=args.arch,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            img_size=IMG_SIZE,
        )
        evaluate_model(model_path=MODEL_PATH, split="test", img_size=IMG_SIZE)


if __name__ == "__main__":
    main()
