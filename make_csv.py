"""Build test_imgs.csv from image files under images/."""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Workspace images live next to the FairFace repo: E:\Fairface\images
IMAGES_DIR = ROOT.parent / "images"
OUTPUT = ROOT / "test_imgs.csv"
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def main() -> None:
    paths: list[Path] = []
    if IMAGES_DIR.is_dir():
        found = (
            p
            for p in IMAGES_DIR.rglob("*")
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        )
        paths = sorted({p.resolve() for p in found}, key=lambda x: str(x).lower())

    with OUTPUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["img_path"])
        for p in paths:
            w.writerow([str(p)])

    print(f"Wrote {len(paths)} row(s) to {OUTPUT}")


if __name__ == "__main__":
    main()
