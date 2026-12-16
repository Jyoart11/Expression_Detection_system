"""Plot per-epoch validation metrics and losses from an Ultralytics results.csv.

Usage:
    python scripts/plot_results.py --csv results/main_run_results.csv --out assets/training_curves.png
"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=str(ROOT / "results" / "main_run_results.csv"))
    p.add_argument("--out", default=str(ROOT / "assets" / "training_curves.png"))
    args = p.parse_args()

    with open(args.csv, newline="") as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    rows = [r for r in rows if r["epoch"].isdigit()]
    epoch = [int(r["epoch"]) for r in rows]
    col = lambda k: [float(r[k]) for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epoch, col("metrics/mAP50(B)"), "o-", label="mAP@50")
    ax1.plot(epoch, col("metrics/precision(B)"), "o-", label="Precision")
    ax1.plot(epoch, col("metrics/recall(B)"), "o-", label="Recall")
    ax1.set(title="Validation metrics", xlabel="Epoch", ylim=(0.2, 0.6))
    ax1.legend()

    ax2.plot(epoch, col("train/cls_loss"), "o-", label="Train")
    ax2.plot(epoch, col("val/cls_loss"), "o-", label="Validation")
    ax2.set(title="Classification loss", xlabel="Epoch")
    ax2.legend()

    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.set_xticks(epoch)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
