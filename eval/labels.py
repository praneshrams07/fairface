"""Map UTK integer age and string gender to FairFace label space."""
from __future__ import annotations

FAIRFACE_AGE_BINS: tuple[str, ...] = (
    "0-2",
    "3-9",
    "10-19",
    "20-29",
    "30-39",
    "40-49",
    "50-59",
    "60-69",
    "70+",
)


def age_to_fairface_bin_index(age: int) -> int:
    """Map scalar age (years) to FairFace age-bin index 0..8 (same as predict.py age_preds_fair)."""
    if age <= 2:
        return 0
    if age <= 9:
        return 1
    if age <= 19:
        return 2
    if age <= 29:
        return 3
    if age <= 39:
        return 4
    if age <= 49:
        return 5
    if age <= 59:
        return 6
    if age <= 69:
        return 7
    return 8


def fairface_bin_index_to_label(idx: int) -> str:
    return FAIRFACE_AGE_BINS[int(idx)]


def utk_gender_to_fairface_id(gender: str) -> int:
    """FairFace gender_preds_fair: 0 Male, 1 Female."""
    g = (gender or "").strip().lower()
    if g in ("male", "m"):
        return 0
    if g in ("female", "f"):
        return 1
    raise ValueError(f"Unknown UTK gender label: {gender!r}")


def fairface_gender_id_to_label(idx: int) -> str:
    return "Male" if int(idx) == 0 else "Female"
