"""Detect and classify cat breeds in one or more images."""

import argparse
from pathlib import Path

from ultralytics import YOLO

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", help="image files or a directory")
    parser.add_argument("--weights", default="weights/best.pt")
    parser.add_argument("--conf", type=float, default=0.25, help="minimum confidence")
    parser.add_argument("--show", action="store_true", help="open each result in a window")
    args = parser.parse_args()

    sources = []
    for item in map(Path, args.images):
        sources += sorted(p for p in item.iterdir() if p.suffix.lower() in IMAGE_EXTS) if item.is_dir() else [item]

    model = YOLO(args.weights)
    for result in model.predict([str(p) for p in sources], conf=args.conf, save=True):
        found = [
            f"{model.names[int(box.cls)]} ({float(box.conf):.0%})" for box in result.boxes
        ]
        print(f"{result.path}: {', '.join(found) or 'no cat found'}")
        if args.show:
            result.show()


if __name__ == "__main__":
    main()
