"""Repository paths (FairFace root = parent of this eval package)."""
from __future__ import annotations

from pathlib import Path

EVAL_ROOT = Path(__file__).resolve().parent
FAIRFACE_ROOT = EVAL_ROOT.parent
