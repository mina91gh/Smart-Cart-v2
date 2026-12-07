"""Train the Smart Cart detection model with Ultralytics YOLOv8.

Defaults match data.yaml and the values used for the original model;
every value can be overridden from the command line:

    python train_model.py
    python train_model.py --epochs 100 --batch 16 --imgsz 800
"""

import argparse

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", default="data.yaml", help="Dataset config (default: data.yaml)"
    )
    parser.add_argument(
        "--model", default="yolov8s.pt", help="Base model weights"
    )
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument(
        "--project",
        default="runs/detect",
        help="Where training runs are saved",
    )
    parser.add_argument("--name", default="train", help="Run name")
    return parser.parse_args()


def main():
    args = parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
