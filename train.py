"""Train a YOLOv8n cat-breed detector from scratch on the Roboflow Cat Breeds dataset."""

import argparse

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0", help="CUDA device index, 'mps', or 'cpu'")
    args = parser.parse_args()

    # Built from the architecture YAML, so training starts from random weights.
    model = YOLO("yolov8n.yaml")
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        patience=10,
    )


if __name__ == "__main__":
    main()
