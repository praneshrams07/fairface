"""
Download FairFace PyTorch weights and dlib shape predictor into this repo.

Uses curl.exe with drive.usercontent.google.com (works when drive.google.com
HTTPS fails on some Windows / proxy setups). Requires curl in PATH (Windows 10+).
"""
from __future__ import annotations

import bz2
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAIR = os.path.join(ROOT, "fair_face_models")
DLIB = os.path.join(ROOT, "dlib_models")

# Official maintainer links (see dchen236/FairFace issue #32)
GDRIVE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id={id}"
ASSETS: list[tuple[str, str, str]] = [
    ("11y0Wi3YQf21a_VcspUV4FwqzhMcfaVAB", "res34_fair_align_multi_7_20190809.pt", FAIR),
    ("1fUJSLseDpgilArB_YKep9PnsR7QrPW5I", "fairface_alldata_4race_20191111.pt", FAIR),
]

DLIB_BZ2_URL = "https://dlib.net/files/shape_predictor_5_face_landmarks.dat.bz2"
DLIB_BZ2 = os.path.join(DLIB, "shape_predictor_5_face_landmarks.dat.bz2")
DLIB_DAT = os.path.join(DLIB, "shape_predictor_5_face_landmarks.dat")


def _curl_download(url: str, dest: str) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    cmd = [
        "curl.exe",
        "-L",
        "-C",
        "-",
        url,
        "-o",
        dest,
        "--max-time",
        "1800",
        "--retry",
        "5",
        "--retry-delay",
        "3",
    ]
    r = subprocess.run(cmd, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"curl failed ({r.returncode}) for {url}")


def main() -> int:
    os.makedirs(FAIR, exist_ok=True)
    os.makedirs(DLIB, exist_ok=True)

    for gid, name, folder in ASSETS:
        dest = os.path.join(folder, name)
        print(f"Download {name}")
        _curl_download(GDRIVE.format(id=gid), dest)
        print(f"  -> {dest} ({os.path.getsize(dest)} bytes)")

    if not os.path.isfile(DLIB_BZ2) or os.path.getsize(DLIB_BZ2) < 1000:
        print("Download shape_predictor_5_face_landmarks.dat.bz2")
        _curl_download(DLIB_BZ2_URL, DLIB_BZ2)
        print(f"  -> {DLIB_BZ2} ({os.path.getsize(DLIB_BZ2)} bytes)")

    print(f"Extract {DLIB_BZ2} -> {DLIB_DAT}")
    with bz2.open(DLIB_BZ2, "rb") as src, open(DLIB_DAT, "wb") as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)
    print(f"  -> {DLIB_DAT} ({os.path.getsize(DLIB_DAT)} bytes)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
