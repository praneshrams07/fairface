"""Accuracy, confusion matrices, confidence summaries."""
from __future__ import annotations

import json
from sklearn.metrics import accuracy_score, confusion_matrix


def build_metrics_tables(
    merged: pd.DataFrame,
    severity_levels: list[str],
) -> dict[str, Any]:
    """
    merged must include columns:
      severity, gender_preds_fair, age_preds_fair,
      fairface_gender_id, fairface_age_bin_index,
      gender_conf_pred, age_conf_pred,
      gender_conf_true, age_conf_true (optional; filled if scores parsed)
    """
    out: dict[str, Any] = {"severities": severity_levels, "per_severity": {}}

    gender_labels = ["Male", "Female"]
    age_bins = ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"]

    for sev in severity_levels:
        sub = merged[merged["severity"] == sev]
        if len(sub) == 0:
            continue
        g_acc = accuracy_score(sub["fairface_gender_id"], sub["gender_preds_fair"])
        a_acc = accuracy_score(sub["fairface_age_bin_index"], sub["age_preds_fair"])
        g_cm = confusion_matrix(
            sub["fairface_gender_id"],
            sub["gender_preds_fair"],
            labels=[0, 1],
        )
        a_cm = confusion_matrix(
            sub["fairface_age_bin_index"],
            sub["age_preds_fair"],
            labels=list(range(9)),
        )
        row = {
            "n": int(len(sub)),
            "gender_accuracy": float(g_acc),
            "age_bin_accuracy": float(a_acc),
            "gender_conf_pred_mean": float(sub["gender_conf_pred"].mean()),
            "age_conf_pred_mean": float(sub["age_conf_pred"].mean()),
            "gender_conf_true_mean": float(sub["gender_conf_true"].mean()),
            "age_conf_true_mean": float(sub["age_conf_true"].mean()),
            "confusion_gender": g_cm.tolist(),
            "confusion_age_bin": a_cm.tolist(),
            "gender_labels": gender_labels,
            "age_bin_labels": age_bins,
        }
        out["per_severity"][sev] = row

    # confidence degradation vs baseline
    base = out["per_severity"].get(severity_levels[0])
    if base:
        out["confidence_vs_baseline"] = {}
        for sev in severity_levels[1:]:
            cur = out["per_severity"].get(sev)
            if not cur:
                continue
            out["confidence_vs_baseline"][sev] = {
                "delta_gender_conf_pred_mean": cur["gender_conf_pred_mean"]
                - base["gender_conf_pred_mean"],
                "delta_age_conf_pred_mean": cur["age_conf_pred_mean"]
                - base["age_conf_pred_mean"],
            }
            if "gender_conf_true_mean" in cur and "gender_conf_true_mean" in base:
                out["confidence_vs_baseline"][sev][
                    "delta_gender_conf_true_mean"
                ] = cur["gender_conf_true_mean"] - base["gender_conf_true_mean"]
                out["confidence_vs_baseline"][sev][
                    "delta_age_conf_true_mean"
                ] = cur["age_conf_true_mean"] - base["age_conf_true_mean"]

    return out


def save_metrics_json(obj: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
