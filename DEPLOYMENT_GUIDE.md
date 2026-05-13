# FairFace Inference — Deployment Guide

**Project:** [FairFace (dchen236/FairFace)](https://github.com/dchen236/FairFace)  
**Audience:** Backend developers, ML engineers, DevOps, infrastructure teams  
**Scope:** Deploying the reference **batch inference** pipeline (`predict.py`) for **race**, **gender**, and **age** prediction from still images.

---

## 1. Project overview

### 1.1 What FairFace does

FairFace provides **pretrained PyTorch models** (ResNet-34–based) that estimate **demographic attributes** from **face-centric** imagery. The bundled reference script **`predict.py`** implements an end-to-end path: **detect faces → align/crop → classify**.

### 1.2 Supported predictions

| Attribute | 7-way model (`race` / `race_scores_fair`) | 4-way model (`race4` / `race_scores_fair_4`) |
|-----------|---------------------------------------------|-----------------------------------------------|
| **Race** | White, Black, Latino_Hispanic, East Asian, Southeast Asian, Indian, Middle Eastern | White, Black, Asian, Indian |
| **Gender** | Male, Female | Same |
| **Age** | Binned: `0-2`, `3-9`, `10-19`, …, `70+` (9 bins) | Same bins (scores aligned to same head layout) |

Both race heads are trained; the exported CSV includes **human-readable labels** plus **per-attribute softmax score vectors**.

### 1.3 Inference workflow summary

1. **Input:** CSV listing image paths (`img_path` column).  
2. **Face detection & alignment (dlib):** CNN face detector + 5-point landmarks → aligned face chips saved under `detected_faces/`.  
3. **Classification (PyTorch):** Each chip is resized to **224×224**, ImageNet-normalized, and run through **two** ResNet-34 heads (7-race and 4-race checkpoints).  
4. **Output:** `test_outputs.csv` (default filename in reference script) plus cropped faces on disk.

### 1.4 Supported image formats

Any format **dlib can decode** when loaded as RGB (typically **JPEG, PNG**). The reference code preserves the **original extension** on saved face crops.

---

## 2. System requirements

| Area | Recommendation |
|------|------------------|
| **OS** | **Linux** (recommended for production), **macOS**, **Windows** (supported; native build tooling may be required for `dlib` if wheels are unavailable). |
| **Python** | **3.8–3.12** tested in community workflows; use a **64-bit** interpreter. |
| **CPU** | **AVX-capable** x86_64 or arm64; **≥4 cores** recommended for throughput workloads. Face CNN + ResNet inference is CPU-viable but **latency scales with image size and face count**. |
| **RAM** | **≥8 GB** minimum for small batches; **16 GB+** if processing large photos or high concurrency. |
| **GPU (optional)** | **NVIDIA GPU** with a **PyTorch build that matches your CUDA driver** if you want GPU inference for the **torch** portion. **dlib** GPU acceleration (if built for CUDA) is **separate** from PyTorch CUDA. |
| **Disk** | **~500 MB–1.5 GB** for Python env + PyTorch CPU wheels; **+ ~200 MB** for FairFace checkpoints; **+ ~15–20 MB** for dlib CNN + landmark files; working space for crops and logs. |

---

## 3. Repository setup

### 3.1 Clone and enter the project

```bash
git clone https://github.com/dchen236/FairFace.git
cd FairFace
```

### 3.2 Repository layout (reference)

| Path | Purpose |
|------|---------|
| `predict.py` | Main **image → CSV** inference script. |
| `predict_bbox.py` | Same pipeline plus **bounding box** metadata in the output CSV. |
| `test_imgs.csv` | Example **input** CSV (single column `img_path`). |
| `test_outputs.csv` | Example **output** CSV (schema reference). |
| `fair_face_models/` | **You create this** — stores `.pt` checkpoints. |
| `dlib_models/` | **You create this** — stores dlib `.dat` models. |
| `detected_faces/` | **Created at runtime** — stores aligned face crops. |
| `README.md` | Paper link, citation, high-level setup. |

---

## 4. Python environment setup

### 4.1 Create and activate a virtual environment

**Linux / macOS**

```bash
python3 -m venv fairface_env
source fairface_env/bin/activate
python -m pip install --upgrade pip
```

**Windows (PowerShell)**

```powershell
py -3 -m venv fairface_env
.\fairface_env\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 4.2 Core dependencies

Install **PyTorch** using the [official install selector](https://pytorch.org/get-started/locally/) (pick **CPU** or **CUDA** build to match your hardware and driver).

Then install Python packages used by the reference scripts:

```bash
pip install pandas pillow numpy torchvision
```

### 4.3 dlib installation

```bash
pip install dlib
```

**Notes:**

- On **Linux**, a compiler toolchain (`build-essential`, `cmake`) is often required if a **prebuilt wheel** is not available for your Python version.  
- On **Windows**, if `pip install dlib` attempts a **source build**, install **Visual Studio Build Tools (C++)** *or* use a **prebuilt wheel** from a trusted source that matches your **Python ABI** (see §10).  
- **NumPy 2.x** may be incompatible with some **prebuilt dlib wheels**; if `dlib.load_rgb_image` fails with cryptic type errors, pin **NumPy &lt; 2** (e.g. `pip install "numpy>=1.26,<2"`) as a mitigation.

### 4.4 CPU-only vs CUDA (PyTorch)

| Mode | Install guidance |
|------|-------------------|
| **CPU** | Install the default CPU wheel from PyTorch (`+cpu` index URLs on Linux/Windows where applicable). |
| **CUDA** | Install a **CUDA-enabled** `torch`/`torchvision` pair that matches your **NVIDIA driver** matrix. Verify with `python -c "import torch; print(torch.cuda.is_available())"`. |

The reference script selects `cuda:0` when `torch.cuda.is_available()`, otherwise **CPU**.

---

## 5. Downloading pretrained models

### 5.1 FairFace PyTorch checkpoints (required)

Place these files under **`fair_face_models/`** next to `predict.py`:

| File | Role |
|------|------|
| `fairface_alldata_20191111.pt` | **7-race** head weights (canonical name in upstream README). |
| `fairface_alldata_4race_20191111.pt` | **4-race** head weights. |

**Download sources (maintainer/community):**

- **Google Drive folder (original README):**  
  `https://drive.google.com/drive/folders/1F_pXfbzWvG-bhCpNsRj6F_xsdjpesiFu?usp=sharing`
- If filenames or links change, see repository **Issues** (e.g. discussion of replacement Drive files). Some deployments mirror **`res34_fair_align_multi_7_20190809.pt`** as an alternate **7-way** checkpoint — **verify** against your internal model registry before production use.

### 5.2 dlib models (required)

Place these under **`dlib_models/`** next to `predict.py`:

| File | Role |
|------|------|
| `mmod_human_face_detector.dat` | CNN face detector. |
| `shape_predictor_5_face_landmarks.dat` | 5-point landmark predictor for alignment. |

**Typical sources:**

- Official dlib model files: `https://dlib.net/files/` (often distributed as **`.bz2`** — extract to `.dat`).  
- The README also references bundling dlib assets with the Drive download; **either** source is acceptable if checksums are verified internally.

### 5.3 Example directory tree (production layout)

```text
FairFace/
├── predict.py
├── predict_bbox.py
├── test_imgs.csv
├── fair_face_models/
│   ├── fairface_alldata_20191111.pt
│   └── fairface_alldata_4race_20191111.pt
├── dlib_models/
│   ├── mmod_human_face_detector.dat
│   └── shape_predictor_5_face_landmarks.dat
├── detected_faces/          # created at runtime
└── test_outputs.csv           # default output path in reference script
```

---

## 6. Folder structure (recommended production layout)

Keep **immutable** assets (weights, dlib models) on a read-only volume or image layer; write **transient** outputs to a dedicated data directory.

```text
/opt/fairface/
├── app/                       # git checkout or release artifact
│   ├── predict.py
│   ├── fair_face_models/      # mount or sync from secrets store
│   └── dlib_models/
├── work/                      # RW volume
│   ├── input_manifests/
│   ├── detected_faces/
│   └── results/
└── logs/
```

At runtime, set the process **working directory** to `app/` (or pass absolute paths in CSV — see §7).

---

## 7. Input payload requirements

### 7.A CSV payload format (**critical**)

The reference CLI expects **one CSV** with **exactly one column header**:

```text
img_path
```

**Example (`inputs.csv`):**

```csv
img_path
/opt/data/photos/person_0001.jpg
/opt/data/photos/person_0002.png
```

| Rule | Details |
|------|---------|
| **Column name** | Must be **`img_path`** (case-sensitive in `pandas.read_csv`). |
| **Paths** | **Absolute paths are strongly recommended** in services and Windows deployments (avoids ambiguity about the process working directory). |
| **Relative paths** | Supported **only if** they resolve correctly from the **current working directory** when the script runs. |
| **Extensions** | Typically **`.jpg`, `.jpeg`, `.png`**; use common formats your `dlib`/PIL stack can decode. |

**Upstream README note:** The authors recommend full paths. Treat that as a **production default**.

### 7.B Image requirements

| Topic | Guidance |
|-------|----------|
| **Resolution** | No fixed minimum in code; very large images are **downscaled** (longest side **800 px** in `detect_face`) before the CNN detector to control compute. |
| **Face visibility** | **At least one detectable face** per image; otherwise the image is **skipped** with a console message (no row in `test_outputs.csv` for that source image). |
| **Multiple faces** | Each detected face becomes a **separate** crop: `{basename}_face0.{ext}`, `_face1.{ext}`, … under `detected_faces/`. The classifier runs **per crop**. |
| **Unsupported / corrupt inputs** | May raise exceptions during decode; wrap service calls with **per-image error isolation** (see §10). |

### 7.C Internal processing pipeline

| Stage | Implementation detail |
|-------|-------------------------|
| **Load image** | `dlib.load_rgb_image(path)` — expects a filesystem path to an RGB-decodable image. |
| **Resize for detection** | Longest side scaled to **800 px** (preserving aspect ratio). |
| **Face detection** | `dlib.cnn_face_detection_model_v1` on the resized image. |
| **Landmarks** | `dlib.shape_predictor` (5 landmarks). |
| **Alignment / crop** | `dlib.get_face_chips` → **300×300** chips (padding **0.25**). |
| **Classifier preprocess** | `torchvision` transforms: **PIL → 224×224 → tensor → ImageNet normalize**. |
| **Inference** | Two ResNet-34 models; logits split into **race (7)**, **gender (2)**, **age (9)** for the 7-way head; **race (4)** for the 4-way head. |
| **Postprocess** | Softmax per group; argmax indices mapped to string labels in the output CSV. |

### 7.D Batch processing behavior

| Aspect | Behavior in `predict.py` |
|--------|---------------------------|
| **Batch semantics** | **Not** mini-batched across images for dlib; images are processed **sequentially**. ResNet inference is **one face at a time** in a Python loop. |
| **Ordering** | After crops are written, classification iterates `os.listdir(detected_faces)` — order is **filesystem-dependent** (not guaranteed to match input CSV order). **Production services should sort** or carry explicit metadata if order matters. |
| **Runtime** | Dominated by **image size**, **face count**, and **CPU vs GPU** for torch. Large photos and multiple faces increase wall time substantially. |
| **Memory** | Models are loaded **once** per process; peak memory scales with **torch** + **dlib** working buffers and **image dimensions**. |

---

## 8. Running inference

### 8.1 Command

From the directory containing `predict.py` (and model folders):

```bash
python predict.py --csv /path/to/your_inputs.csv
```

**Windows PowerShell example:**

```powershell
Set-Location E:\deploy\FairFace
.\fairface_env\Scripts\python.exe predict.py --csv .\work\inputs.csv
```

### 8.2 Arguments and outputs

| Item | Value |
|------|-------|
| **Argument** | `--csv` — path to the input manifest CSV. |
| **Face crops directory** | `detected_faces/` (created if missing). |
| **Default output CSV** | `test_outputs.csv` in the working directory (filename is **hardcoded** in the reference script’s `main` block). |

### 8.3 Logging

Expect **stdout** messages such as:

- Progress markers during detection (`---i/N---`).  
- `"Sorry, there were no faces found in '...'"` when a file yields zero detections.  
- `"saved results at test_outputs.csv"` when classification completes.

There is **no structured JSON logging** in the reference script — add wrappers for production (see §12).

---

## 9. Output structure

### 9.1 Files and directories

| Artifact | Description |
|----------|-------------|
| `detected_faces/*` | Aligned face crops used as classifier inputs. |
| `test_outputs.csv` | Final tabular predictions (default path). |

### 9.2 Output CSV schema (exported columns)

The reference script writes (in order):

| Column | Type / content |
|--------|----------------|
| `face_name_align` | Relative path fragment to the crop under `detected_faces/` (as joined by the script). |
| `race` | 7-way predicted race **label**. |
| `race4` | 4-way predicted race **label**. |
| `gender` | `Male` or `Female`. |
| `age` | One of the **9** age bin labels. |
| `race_scores_fair` | Softmax vector over **7** races (serialized by pandas — treat as **string** unless you change export). |
| `race_scores_fair_4` | Softmax vector over **4** races. |
| `gender_scores_fair` | Softmax vector over **2** genders. |
| `age_scores_fair` | Softmax vector over **9** bins. |

**Score vector semantics (7-way race order):**

`[White, Black, Latino_Hispanic, East Asian, Southeast Asian, Indian, Middle Eastern]`

**4-way race order:** `[White, Black, Asian, Indian]`

### 9.3 Example output rows (illustrative)

| face_name_align | race | race4 | gender | age |
|-----------------|------|-------|--------|-----|
| `detected_faces/photo_001_face0.jpg` | Indian | Indian | Male | 10-19 |
| `detected_faces/photo_002_face0.jpg` | East Asian | Asian | Female | 20-29 |

> **Parsing tip:** For machine consumption, consider a **wrapper** that writes **JSONL** or **Parquet** with numeric `numpy` arrays instead of relying on pandas’ default CSV serialization for score columns.

---

## 10. Error handling & troubleshooting

| Symptom | Likely cause | Mitigation |
|---------|--------------|------------|
| `FileNotFoundError` for `*.pt` | Missing FairFace weights or wrong working directory | Verify `fair_face_models/` next to `predict.py` or run with CWD set to the app directory. |
| `FileNotFoundError` for `dlib_models/*.dat` | Missing dlib assets | Download/extract models into `dlib_models/`. |
| `KeyError: 'img_path'` | CSV missing header or wrong column name | Ensure header is exactly `img_path`. |
| `Sorry, there were no faces found...` | No detectable face at 800 px scale | Try higher-resolution sources; accept partial coverage; log skips in your service layer. |
| Image decode errors | Corrupt file / unsupported codec | Validate inputs; transcode to JPEG/PNG upstream. |
| `dlib` build failures on Windows | No MSVC toolchain | Install **VS Build Tools (C++)** or use a **compatible prebuilt wheel**. |
| `unknown type` / dlib load failures with NumPy 2 | Binary ABI mismatch | Pin **NumPy &lt; 2** or use a `dlib` build compiled for NumPy 2. |
| `torch.load` / `weights_only` errors (PyTorch ≥2.6) | Default safe unpickling | In custom forks, pass `weights_only=False` **only** for trusted checkpoints, or `torch.jit`/export to safer formats. |
| CUDA errors in torch | Driver / wheel mismatch | Reinstall matching `torch` CUDA build; fall back to CPU. |
| Path issues on Windows | Mixed separators / relative paths | Prefer **absolute** `img_path` values; normalize with `os.path.normpath`. |

---

## 11. CPU vs GPU deployment

| Layer | CPU | GPU (typical) |
|-------|-----|---------------|
| **dlib CNN detector** | Runs on CPU in most default wheels | GPU only if **your dlib build** enables CUDA (separate from PyTorch). |
| **PyTorch ResNet** | Supported; slower | **Faster** when `torch.cuda.is_available()` and CUDA-enabled wheels are installed. |
| **Fallback** | Always available | If CUDA unavailable, reference code uses **CPU** automatically. |

**Throughput expectation:** treat CPU deployment as **best-effort batch**; GPU helps most for **high volumes** of already-cropped tensors — the **dlib** stage may still dominate wall time.

---

## 12. Production deployment recommendations

| Area | Recommendation |
|------|------------------|
| **Containerization** | Ship a **version-pinned** image: OS + Python + CUDA (optional) + wheels. Mount `fair_face_models/` and `dlib_models/` as read-only volumes. |
| **API wrapping** | Do **not** expose arbitrary filesystem paths from untrusted clients. Accept **uploaded bytes** or **server-side object keys**; write to a quarantine directory; return JSON with parsed scores as arrays. |
| **Batch inference** | Use a **job queue** (Celery, SQS, Argo, etc.) with **per-tenant quotas**; horizontal scale **workers**, not threads inside one heavy Python process (GIL + native libs). |
| **Logging** | Structured logs: `request_id`, image id, timings for **detect** vs **classify**, device, and skip reasons. |
| **Monitoring** | Track **p95 latency**, **error rate**, **face-not-found rate**, **GPU utilization** (if applicable), and **queue depth**. |
| **Model caching** | Load models **once per worker process** (reference already does); use **read-only** mounts and integrity checks on boot. |
| **Concurrency** | Prefer **multiple single-GPU worker processes** over one multi-threaded monster process. |
| **Security** | **Never** `torch.load` / pickle from untrusted sources; sanitize paths; virus-scan uploads; isolate execution with least-privilege service accounts. |

### 12.1 Known outdated / fragile patterns (upstream)

| Item | Risk | Suggested improvement |
|------|------|------------------------|
| `torchvision.models.resnet34(pretrained=True)` | Deprecated API | Migrate to `weights=ResNet34_Weights.IMAGENET1K_V1` (or `DEFAULT`). |
| Hardcoded `test_outputs.csv` | Inflexible in services | Parameterize output path via CLI/env. |
| `os.listdir` order for crops | Nondeterministic ordering | Sort filenames or embed mapping metadata. |
| CSV stores nested arrays as strings | Parsing pain | Emit JSON/Parquet sidecar with numeric tensors. |

---

## 13. Suggested REST API payload (future wrapper)

The reference script is **not** an HTTP server. The following is a **recommended contract** if you wrap inference behind an API.

### 13.1 Request (multipart upload pattern)

**`POST /v1/predict`**

```http
POST /v1/predict HTTP/1.1
Content-Type: multipart/form-data; boundary=----boundary

------boundary
Content-Disposition: form-data; name="image"; filename="sample.jpg"
Content-Type: image/jpeg

<binary JPEG bytes>
------boundary
Content-Disposition: form-data; name="request_id"

550e8400-e29b-41d4-a716-446655440000
------boundary--
```

**Alternative (server-side path — trusted internal only):**

```json
{
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "image_uri": "s3://internal-bucket/uploads/sample.jpg"
}
```

### 13.2 Response (example)

```json
{
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "faces": [
    {
      "face_index": 0,
      "race": "Indian",
      "race4": "Indian",
      "gender": "Male",
      "age": "10-19",
      "confidence": {
        "race7": [0.01, 0.01, 0.01, 0.01, 0.01, 0.92, 0.03],
        "race4": [0.02, 0.01, 0.05, 0.92],
        "gender": { "Male": 0.99, "Female": 0.01 },
        "age": { "0-2": 0.0, "3-9": 0.08, "10-19": 0.85 }
      }
    }
  ],
  "model": {
    "fairface_7way": "fairface_alldata_20191111.pt",
    "fairface_4way": "fairface_alldata_4race_20191111.pt"
  }
}
```

> **Bias & compliance:** Demographic inference can carry **legal and ethical** obligations. Document **intended use**, **limitations**, and **human oversight** in your product’s policy materials.

---

## 14. Deployment validation checklist

Use this checklist before promoting to production.

- [ ] **Repository** pinned to a **tag/commit**; checksum recorded.  
- [ ] **Python version** pinned; virtualenv or container image reproducible.  
- [ ] **`torch` / `torchvision`** installed from a controlled index (CPU or CUDA as designed).  
- [ ] **`dlib`** import succeeds (`python -c "import dlib"`).  
- [ ] **FairFace weights** present under `fair_face_models/` with expected filenames (or documented alternates).  
- [ ] **dlib models** present under `dlib_models/` with expected filenames.  
- [ ] **Smoke inference** on `test_imgs.csv` completes and produces **`detected_faces/`** + **`test_outputs.csv`**.  
- [ ] **CSV contract** validated: header `img_path`, UTF-8 encoding, paths resolvable from runtime CWD or absolute.  
- [ ] **No-face** behavior understood and logged (skipped images).  
- [ ] **Multi-face** behavior validated (multiple `_faceN` crops).  
- [ ] **Device selection** verified (`CUDA` vs `CPU`) in staging.  
- [ ] **Resource limits** set (CPU/memory/GPU/timeouts) for workers.  
- [ ] **Security review** completed for file paths / uploads / `torch.load` trust boundaries.  
- [ ] **Observability**: logs + metrics + tracing wired for the wrapper service.  
- [ ] **Runbook** includes rollback (previous model version + previous container tag).

---

## Document control

| Field | Value |
|-------|-------|
| **Applies to** | Reference `predict.py` / `predict_bbox.py` in `dchen236/FairFace` |
| **Maintainer** | Your organization owns fork-specific changes (paths, logging, packaging) |

*Prepared using the BMAD **bmad-agent-tech-writer** documentation conventions: task-first structure, operational clarity, and explicit assumptions for engineering handoff.*
