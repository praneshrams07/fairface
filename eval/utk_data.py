"""Download / filter UTK-Face-Revised and save filtered images + manifest."""
from __future__ import annotations

import csv
import re
from pathlib import Path

from datasets import Dataset, concatenate_datasets, load_dataset

from .labels import age_to_fairface_bin_index, utk_gender_to_fairface_id
from .paths import FAIRFACE_ROOT

# Filenames produced by prepare_utk_subset: utk_00001_a12_gMale.jpg
_STEM_RE = re.compile(r"^utk_(\d+)_a(\d+)_g(Male|Female)$", re.IGNORECASE)


def _concat_all_splits(ds_dict) -> Dataset:
    keys = [k for k in ("train", "validation", "valid", "test") if k in ds_dict]
    if not keys:
        keys = list(ds_dict.keys())
    parts = [ds_dict[k] for k in keys]
    if len(parts) == 1:
        return parts[0]
    return concatenate_datasets(parts)


def filter_utk_indian_age_4_18(example: dict) -> bool:
    race = (example.get("race") or "").strip().lower()
    try:
        age = int(example["age"])
    except (TypeError, ValueError):
        return False
    return race == "indian" and 4 <= age <= 18


def prepare_utk_subset(
    utk_dir: Path | None = None,
    manifest_path: Path | None = None,
    max_samples: int | None = None,
    hf_token: str | None = None,
) -> tuple[int, Path]:
    """
    Load deedax/UTK-Face-Revised, filter race==Indian and age in [4,18],
    save RGB images under FAIRFACE_ROOT/utkimages and write manifest CSV.

    Returns (count_saved, manifest_path).
    """
    utk_dir = utk_dir or (FAIRFACE_ROOT / "utkimages")
    manifest_path = manifest_path or (FAIRFACE_ROOT / "eval_outputs" / "utk_manifest.csv")
    utk_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    ds_dict = load_dataset("deedax/UTK-Face-Revised", token=hf_token)
    full = _concat_all_splits(ds_dict)
    filt = full.filter(filter_utk_indian_age_4_18)
    if max_samples is not None and max_samples > 0:
        filt = filt.select(range(min(max_samples, len(filt))))

    rows: list[dict] = []
    for i in range(len(filt)):
        ex = filt[i]
        age = int(ex["age"])
        gender = str(ex["gender"]).strip()
        race = str(ex["race"]).strip()
        stem = f"utk_{i:05d}_a{age}_g{gender.replace(' ', '')}"
        out_path = utk_dir / f"{stem}.jpg"
        img = ex["image"]
        if hasattr(img, "convert"):
            img = img.convert("RGB")
        img.save(out_path, quality=95)

        rows.append(
            {
                "utk_index": i,
                "image_path": str(out_path.resolve()),
                "age": age,
                "gender": gender,
                "race": race,
                "fairface_age_bin_index": age_to_fairface_bin_index(age),
                "fairface_gender_id": utk_gender_to_fairface_id(gender),
            }
        )

    fieldnames = [
        "utk_index",
        "image_path",
        "age",
        "gender",
        "race",
        "fairface_age_bin_index",
        "fairface_gender_id",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    return len(rows), manifest_path


def build_manifest_from_local_utkimages(
    utk_dir: Path | None = None,
    manifest_path: Path | None = None,
) -> tuple[int, Path]:
    """
    Scan utk_dir for .jpg/.jpeg/.png, parse utk_{idx}_a{age}_g{Male|Female} stems,
    write manifest CSV (race assumed Indian for rows that match the naming convention).

    Files that do not match the pattern are skipped (logged to stderr).
    """
    import sys

    utk_dir = (utk_dir or (FAIRFACE_ROOT / "utkimages")).resolve()
    manifest_path = (manifest_path or (FAIRFACE_ROOT / "eval_outputs" / "utk_manifest.csv")).resolve()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
    paths = sorted(
        p for p in utk_dir.iterdir() if p.is_file() and p.suffix in exts
    )
    rows: list[dict] = []
    skipped = 0
    for p in paths:
        m = _STEM_RE.match(p.stem)
        if not m:
            skipped += 1
            continue
        utk_index = int(m.group(1))
        age = int(m.group(2))
        gender = m.group(3).strip().capitalize()
        if gender.lower() == "male":
            gender = "Male"
        else:
            gender = "Female"
        rows.append(
            {
                "utk_index": utk_index,
                "image_path": str(p.resolve()),
                "age": age,
                "gender": gender,
                "race": "Indian",
                "fairface_age_bin_index": age_to_fairface_bin_index(age),
                "fairface_gender_id": utk_gender_to_fairface_id(gender),
            }
        )
    rows.sort(key=lambda r: (r["utk_index"], r["image_path"]))

    fieldnames = [
        "utk_index",
        "image_path",
        "age",
        "gender",
        "race",
        "fairface_age_bin_index",
        "fairface_gender_id",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    if skipped:
        print(
            f"Skipped {skipped} file(s) in {utk_dir} (filename must match utk_NNNNN_aAGE_gMale|Female)",
            file=sys.stderr,
        )

    return len(rows), manifest_path
