"""FairFace ResNet inference on aligned face images (no dlib), CPU-safe."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torchvision import transforms

from .paths import FAIRFACE_ROOT


def _load_state_dict_weights(path: str, device: torch.device) -> dict:
    return torch.load(path, map_location=device, weights_only=False)


def _load_fair7_state_dict(device: torch.device) -> dict:
    candidates = [
        str(FAIRFACE_ROOT / "fair_face_models" / "fairface_alldata_20191111.pt"),
        str(FAIRFACE_ROOT / "fair_face_models" / "res34_fair_align_multi_7_20190809.pt"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return _load_state_dict_weights(path, device)
    raise FileNotFoundError("Missing 7-race FairFace weights: " + ", ".join(candidates))


class FairFacePredictor:
    """Loads FairFace heads and runs forward on RGB PIL paths (pre-cropped faces)."""

    def __init__(self, device: torch.device | None = None):
        self.device = device or torch.device("cpu")
        self.trans = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.model_7 = torchvision.models.resnet34(weights="IMAGENET1K_V1")
        self.model_7.fc = nn.Linear(self.model_7.fc.in_features, 18)
        self.model_7.load_state_dict(_load_fair7_state_dict(self.device))
        self.model_7 = self.model_7.to(self.device).eval()

        p4 = FAIRFACE_ROOT / "fair_face_models" / "fairface_alldata_4race_20191111.pt"
        self.model_4 = torchvision.models.resnet34(weights="IMAGENET1K_V1")
        self.model_4.fc = nn.Linear(self.model_4.fc.in_features, 18)
        self.model_4.load_state_dict(_load_state_dict_weights(str(p4), self.device))
        self.model_4 = self.model_4.to(self.device).eval()

    def _read_rgb(self, path: str) -> np.ndarray:
        path = os.path.normpath(os.path.expanduser(str(path)))
        im = Image.open(path).convert("RGB")
        return np.ascontiguousarray(np.asarray(im, dtype=np.uint8))

    @torch.inference_mode()
    def predict_paths(self, paths: list[str], batch_size: int = 16) -> pd.DataFrame:
        rows: list[dict] = []
        for i in range(0, len(paths), batch_size):
            chunk = paths[i : i + batch_size]
            tensors = []
            for p in chunk:
                rgb = self._read_rgb(p)
                tensors.append(self.trans(rgb))
            x = torch.stack(tensors, dim=0).to(self.device)

            out7 = self.model_7(x).cpu().numpy()
            out4 = self.model_4(x).cpu().numpy()

            for j, p in enumerate(chunk):
                o7 = np.squeeze(out7[j])
                race_l = o7[:7]
                gen_l = o7[7:9]
                age_l = o7[9:18]
                race_p = np.exp(race_l - race_l.max()) / np.sum(np.exp(race_l - race_l.max()))
                gen_p = np.exp(gen_l - gen_l.max()) / np.sum(np.exp(gen_l - gen_l.max()))
                age_p = np.exp(age_l - age_l.max()) / np.sum(np.exp(age_l - age_l.max()))
                rp = int(np.argmax(race_p))
                gp = int(np.argmax(gen_p))
                ap = int(np.argmax(age_p))

                o4 = np.squeeze(out4[j])
                r4 = o4[:4]
                r4_p = np.exp(r4 - r4.max()) / np.sum(np.exp(r4 - r4.max()))
                r4_pred = int(np.argmax(r4_p))

                race_names = [
                    "White",
                    "Black",
                    "Latino_Hispanic",
                    "East Asian",
                    "Southeast Asian",
                    "Indian",
                    "Middle Eastern",
                ]
                race4_names = ["White", "Black", "Asian", "Indian"]
                age_names = [
                    "0-2",
                    "3-9",
                    "10-19",
                    "20-29",
                    "30-39",
                    "40-49",
                    "50-59",
                    "60-69",
                    "70+",
                ]
                rows.append(
                    {
                        "img_path": p,
                        "race_preds_fair": rp,
                        "race": race_names[rp],
                        "race_preds_fair_4": r4_pred,
                        "race4": race4_names[r4_pred],
                        "gender_preds_fair": gp,
                        "gender": "Male" if gp == 0 else "Female",
                        "age_preds_fair": ap,
                        "age": age_names[ap],
                        "race_scores_fair": race_p.tolist(),
                        "race_scores_fair_4": r4_p.tolist(),
                        "gender_scores_fair": gen_p.tolist(),
                        "age_scores_fair": age_p.tolist(),
                        "gender_conf_pred": float(gen_p.max()),
                        "age_conf_pred": float(age_p.max()),
                    }
                )
        return pd.DataFrame(rows)
