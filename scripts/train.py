"""Fine-tune YOLO26n on the AffectNet expression dataset.

Examples:
    # 1-epoch smoke test to validate paths, labels and config
    python scripts/train.py --epochs 1 --name smoke_test

    # main run (CPU settings used for the published results)
    python scripts/train.py --epochs 10 --patience 5 --imgsz 320 --batch 2 --device cpu

    # GPU run at full resolution
    python scripts/train.py --epochs 50 --imgsz 512 --batch 32 --device 0

    # resume an interrupted run
    python scripts/train.py --resume runs/affectnet_yolo26n/weights/last.pt
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="yolo26n.pt", help="base weights (downloaded automatically)")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--device", default="cpu", help="'cpu', '0' for first GPU, 'mps' for Apple silicon")
    p.add_argument("--name", default="affectnet_yolo26n")
    p.add_argument("--resume", type=Path, help="path to last.pt to resume training")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.resume:
        YOLO(str(args.resume)).train(resume=True)
        return

    model = YOLO(args.model)
    model.train(
        data=str(ROOT / "data.yaml"),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=0,
        seed=0,
        deterministic=True,
        # absolute project path avoids the nested runs/detect/runs/detect folder
        project=str(ROOT / "runs"),
        name=args.name,
    )


if __name__ == "__main__":
    main()
