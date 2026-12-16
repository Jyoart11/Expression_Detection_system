"""Sanity-check the YOLO dataset before training.

Checks, per split:
  * every image has a matching label file (and vice versa)
  * every label line is "class cx cy w h" with a valid class id
  * class distribution
  * how many boxes cover the whole image (0.5 0.5 1 1), a sign the task is
    really whole-image classification rather than detection

Usage:
    python scripts/check_dataset.py
"""
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def check_split(split_dir: Path, names: list[str]) -> None:
    images = {p.stem for p in (split_dir / "images").iterdir() if p.suffix.lower() in IMG_EXTS}
    labels = {p.stem for p in (split_dir / "labels").glob("*.txt")}

    classes, full_image, bad_lines = Counter(), 0, 0
    for stem in labels:
        for line in (split_dir / "labels" / f"{stem}.txt").read_text().splitlines():
            parts = line.split()
            if len(parts) != 5 or not parts[0].isdigit() or int(parts[0]) >= len(names):
                bad_lines += 1
                continue
            classes[names[int(parts[0])]] += 1
            if all(abs(float(v) - t) < 1e-3 for v, t in zip(parts[1:], (0.5, 0.5, 1, 1))):
                full_image += 1

    total = sum(classes.values())
    print(f"\n[{split_dir.name}] images={len(images)} labels={len(labels)} boxes={total}")
    print(f"  images without label: {len(images - labels)} | labels without image: {len(labels - images)}")
    print(f"  malformed label lines: {bad_lines}")
    print(f"  full-image boxes: {full_image}/{total}")
    for name in names:
        print(f"    {name:<9} {classes[name]:>6}")


def main() -> None:
    cfg = yaml.safe_load((ROOT / "data.yaml").read_text())
    for split in ("train", "valid", "test"):
        split_dir = ROOT / split
        if split_dir.exists():
            check_split(split_dir, cfg["names"])
        else:
            print(f"\n[{split}] missing - download the dataset first (see README)")


if __name__ == "__main__":
    main()
