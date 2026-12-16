"""Export the trained detector for on-device / cross-platform inference."""

import argparse

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="weights/best.pt")
    parser.add_argument(
        "--format",
        default="tflite",
        choices=["tflite", "onnx", "coreml", "saved_model"],
    )
    parser.add_argument("--half", action="store_true", help="float16 weights (smaller file)")
    args = parser.parse_args()

    path = YOLO(args.weights).export(format=args.format, half=args.half)
    print(f"Exported to {path}")


if __name__ == "__main__":
    main()
