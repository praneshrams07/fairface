"""Plots: degradation curves and side-by-side samples."""
from __future__ import annotations

import random
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from .degradation import DegradationConfig, apply_degradation


def plot_degradation_curves(metrics: dict, out_dir: Path) -> None:
    """Save accuracy and confidence vs severity index."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sevs = list(metrics.get("severities", []))
    per = metrics.get("per_severity", {})
    xs = list(range(len(sevs)))
    g_acc = [per[s]["gender_accuracy"] for s in sevs if s in per]
    a_acc = [per[s]["age_bin_accuracy"] for s in sevs if s in per]
    g_cp = [per[s]["gender_conf_pred_mean"] for s in sevs if s in per]
    a_cp = [per[s]["age_conf_pred_mean"] for s in sevs if s in per]
    sevs_used = [s for s in sevs if s in per]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(range(len(g_acc)), g_acc, "o-", label="gender acc")
    axes[0].plot(range(len(a_acc)), a_acc, "s-", label="age-bin acc")
    axes[0].set_xticks(range(len(sevs_used)))
    axes[0].set_xticklabels(sevs_used, rotation=25, ha="right")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Accuracy vs severity")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(range(len(g_cp)), g_cp, "o-", label="mean max gender prob")
    axes[1].plot(range(len(a_cp)), a_cp, "s-", label="mean max age-bin prob")
    axes[1].set_xticks(range(len(sevs_used)))
    axes[1].set_xticklabels(sevs_used, rotation=25, ha="right")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Predicted-class confidence")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    g_t = [float(per[s]["gender_conf_true_mean"]) for s in sevs_used]
    a_t = [float(per[s]["age_conf_true_mean"]) for s in sevs_used]
    axes[2].plot(range(len(g_t)), g_t, "o-", label="mean p(true gender)")
    axes[2].plot(range(len(a_t)), a_t, "s-", label="mean p(true age bin)")
    axes[2].set_xticks(range(len(sevs_used)))
    axes[2].set_xticklabels(sevs_used, rotation=25, ha="right")
    axes[2].set_ylim(0, 1.05)
    axes[2].set_title("Ground-truth class confidence")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "degradation_curves.png", dpi=150)
    plt.close(fig)


def plot_side_by_side_samples(
    manifest: pd.DataFrame,
    degraded_root: Path,
    configs: list[DegradationConfig],
    out_path: Path,
    n_samples: int = 6,
    seed: int = 42,
) -> None:
    """Baseline vs selected severities in a grid (reads originals from disk)."""
    rng = random.Random(seed)
    idxs = list(range(len(manifest)))
    rng.shuffle(idxs)
    pick = idxs[: min(n_samples, len(manifest))]
    if not pick:
        return

    # show baseline + 2 severities for readability
    show_cfgs = [configs[0], configs[min(2, len(configs) - 1)], configs[-1]]
    nrows = len(pick)
    ncols = len(show_cfgs)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows), squeeze=False)
    for r, mi in enumerate(pick):
        row = manifest.iloc[mi]
        p = row["image_path"]
        base = Image.open(p).convert("RGB")
        for c, cfg in enumerate(show_cfgs):
            ax = axes[r, c]
            im = apply_degradation(base, cfg)
            ax.imshow(im)
            ax.axis("off")
            if r == 0:
                ax.set_title(cfg.name, fontsize=8)

    fig.suptitle("UTK-Face (Indian, age 4–18): baseline vs degraded", fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
