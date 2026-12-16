"""Evaluate a checkpoint on the held-out test split.

Reports mAP and per-class metrics, plus top-1 accuracy computed from the
confusion matrix. Every label in this dataset covers the whole image, so top-1
accuracy is the most honest single number; mAP is generous because it rewards
ranking the right class anywhere in the score list.

Usage:
    python scripts/evaluate.py --weights weights/best.pt
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(ROOT / "weights" / "best.pt"))
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    model = YOLO(args.weights)
    metrics = model.val(
        data=str(ROOT / "data.yaml"),
        split=args.split,
        imgsz=args.imgsz,
        device=args.device,
        project=str(ROOT / "runs"),
        name=f"eval_{args.split}",
    )

    print(f"\nmAP@50:     {metrics.box.map50:.3f}")
    print(f"mAP@50-95:  {metrics.box.map:.3f}")

    # Confusion matrix layout is [predicted, true]; the last row/col is "background".
    cm = metrics.confusion_matrix.matrix
    n = len(model.names)
    per_class = [cm[i, i] / cm[:, i].sum() if cm[:, i].sum() else 0.0 for i in range(n)]
    print(f"Top-1 acc:  {sum(cm[i, i] for i in range(n)) / cm[:, :n].sum():.3f}  (chance = {1 / n:.3f})")
    for i, acc in enumerate(per_class):
        print(f"  {model.names[i]:<9} {acc:.2f}")


if __name__ == "__main__":
    main()
