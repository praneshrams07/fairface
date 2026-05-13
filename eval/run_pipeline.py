#!/usr/bin/env python3
"""
UTK-Face-Revised (Indian, ages 4–18) vs FairFace under synthetic CCTV degradation.

Run from the FairFace repository root:

  # Use faces already saved under ./utkimages/ (no Hugging Face download)
  python -m eval.run_pipeline --output-dir ./eval_outputs --local-utkimages

  # Or reuse a manifest already in ./eval_outputs/utk_manifest.csv
  python -m eval.run_pipeline --output-dir ./eval_outputs --skip-utk-download

  # Or download/filter from Hugging Face (default)
  python -m eval.run_pipeline --output-dir ./eval_outputs

Outputs (under --output-dir):
  utk_manifest.csv, predictions.csv, metrics.json,
  degraded/<severity>/*.jpg, fairface_csv/*.csv, plots/*.png

Local filenames must match: utk_NNNNN_a{age}_gMale|Female.jpg (or .jpeg/.png).
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from .degradation import apply_degradation, default_severity_schedule
from .fairface_infer import FairFacePredictor
from .metrics import build_metrics_tables, save_metrics_json
from .paths import FAIRFACE_ROOT
from .utk_data import build_manifest_from_local_utkimages, prepare_utk_subset
from .visualize import plot_degradation_curves, plot_side_by_side_samples


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> int:
    ap = argparse.ArgumentParser(description="UTK vs FairFace CCTV degradation eval")
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=FAIRFACE_ROOT / "eval_outputs",
        help="Directory for all artifacts",
    )
    ap.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Cap UTK rows after filter (0 = no cap)",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--skip-utk-download",
        action="store_true",
        help="Reuse utk_manifest.csv inside --output-dir if it exists (no Hugging Face)",
    )
    ap.add_argument(
        "--local-utkimages",
        action="store_true",
        help="Build manifest by scanning ./utkimages/ (utk_NNNNN_aAGE_gMale|Female.*); skips HF download",
    )
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    os.chdir(FAIRFACE_ROOT)
    _set_seeds(args.seed)

    out: Path = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    utk_dir = FAIRFACE_ROOT / "utkimages"
    manifest_path = out / "utk_manifest.csv"
    degraded_root = out / "degraded"
    plots_dir = out / "plots"
    fair_csv_dir = out / "fairface_csv"

    if args.local_utkimages:
        n_saved, manifest_path = build_manifest_from_local_utkimages(
            utk_dir=utk_dir,
            manifest_path=manifest_path,
        )
        print(
            f"Built manifest from {utk_dir}: {n_saved} image(s) -> {manifest_path}"
        )
        if n_saved == 0:
            print(
                "No images matched utk_*_a*_gMale|Female pattern under utkimages/.",
                file=sys.stderr,
            )
            return 2
        manifest = pd.read_csv(manifest_path, dtype=str)
        for c in ("age", "fairface_age_bin_index", "fairface_gender_id", "utk_index"):
            manifest[c] = pd.to_numeric(manifest[c], errors="coerce").fillna(0).astype(int)
    elif args.skip_utk_download and manifest_path.is_file():
        manifest = pd.read_csv(manifest_path, dtype=str)
        for c in ("age", "fairface_age_bin_index", "fairface_gender_id", "utk_index"):
            if c in manifest.columns:
                manifest[c] = pd.to_numeric(manifest[c], errors="coerce").fillna(0).astype(int)
        n_saved = len(manifest)
        print(f"Loaded existing manifest: {n_saved} images")
    else:
        cap = args.max_samples if args.max_samples > 0 else None
        n_saved, manifest_path = prepare_utk_subset(
            utk_dir=utk_dir,
            manifest_path=manifest_path,
            max_samples=cap,
        )
        print(f"Saved {n_saved} UTK images under {utk_dir} (manifest: {manifest_path})")
        if n_saved == 0:
            print(
                "No rows after filter (race==Indian, age 4–18). Check dataset access or filters.",
                file=sys.stderr,
            )
            return 2
        manifest = pd.read_csv(manifest_path, dtype=str)
        for c in ("age", "fairface_age_bin_index", "fairface_gender_id", "utk_index"):
            manifest[c] = pd.to_numeric(manifest[c], errors="coerce").fillna(0).astype(int)

    configs = default_severity_schedule(base_seed=args.seed)

    meta_rows: list[dict] = []
    fair_csv_dir.mkdir(parents=True, exist_ok=True)
    for cfg in configs:
        ddir = degraded_root / cfg.name
        ddir.mkdir(parents=True, exist_ok=True)
        csv_paths: list[str] = []
        for _, row in manifest.iterrows():
            src = Path(row["image_path"])
            stem = src.stem
            outp = ddir / f"{stem}.jpg"
            base = Image.open(src).convert("RGB")
            apply_degradation(base, cfg).save(outp, quality=85)
            p = str(outp.resolve())
            csv_paths.append(p)
            meta_rows.append(
                {
                    "utk_index": int(row["utk_index"]),
                    "severity": cfg.name,
                    "degraded_path": p,
                    "age": int(row["age"]),
                    "gender": row["gender"],
                    "race": row["race"],
                    "fairface_age_bin_index": int(row["fairface_age_bin_index"]),
                    "fairface_gender_id": int(row["fairface_gender_id"]),
                }
            )
        fc = fair_csv_dir / f"{cfg.name}_img_paths.csv"
        pd.DataFrame({"img_path": csv_paths}).to_csv(fc, index=False)

    meta = pd.DataFrame(meta_rows)
    device = torch.device("cpu")
    predictor = FairFacePredictor(device=device)
    pred = predictor.predict_paths(meta["degraded_path"].tolist(), batch_size=args.batch_size)
    merged = pd.concat([meta.reset_index(drop=True), pred.reset_index(drop=True)], axis=1)

    merged["gender_conf_true"] = merged.apply(
        lambda r: float(r["gender_scores_fair"][int(r["fairface_gender_id"])]), axis=1
    )
    merged["age_conf_true"] = merged.apply(
        lambda r: float(r["age_scores_fair"][int(r["fairface_age_bin_index"])]), axis=1
    )

    pred_out = out / "predictions.csv"
    merged.to_csv(pred_out, index=False)
    print(f"Wrote predictions: {pred_out}")

    metrics = build_metrics_tables(merged, [c.name for c in configs])
    metrics["config"] = {
        "seed": args.seed,
        "dataset": "deedax/UTK-Face-Revised",
        "filters": {"race": "Indian", "age_min": 4, "age_max": 18},
        "degradation_presets": [c.to_dict() for c in configs],
        "fairface": "ResNet34 dual-head (7-race + 4-race), pre-cropped inference (no dlib)",
    }
    save_metrics_json(metrics, out / "metrics.json")
    print(f"Wrote metrics: {out / 'metrics.json'}")

    plot_degradation_curves(metrics, plots_dir)
    plot_side_by_side_samples(
        manifest,
        degraded_root,
        configs,
        plots_dir / "side_by_side_samples.png",
        n_samples=min(6, len(manifest)),
        seed=args.seed,
    )
    print(f"Wrote plots under {plots_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
