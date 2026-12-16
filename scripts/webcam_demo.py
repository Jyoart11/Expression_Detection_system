"""Real-time facial expression recognition from a webcam, video file or image.

Usage:
    python scripts/webcam_demo.py                      # default webcam
    python scripts/webcam_demo.py --source clip.mp4    # video file
    python scripts/webcam_demo.py --source face.jpg    # single image
Press 'q' in the preview window to quit.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(ROOT / "weights" / "best.pt"))
    p.add_argument("--source", default="0", help="webcam index, video path or image path")
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--save", action="store_true", help="save the annotated output under runs/")
    args = p.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    model = YOLO(args.weights)
    model.predict(
        source=source,
        imgsz=args.imgsz,
        conf=args.conf,
        show=True,
        save=args.save,
        project=str(ROOT / "runs"),
        name="predict",
    )


if __name__ == "__main__":
    main()
