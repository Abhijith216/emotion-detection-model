"""Inference wrapper: turns raw grayscale face crops into emotion probabilities.

Preprocessing mirrors data.build_transforms(train=False) exactly:
resize to img_size -> scale to [0, 1] -> normalise with the checkpoint's mean/std.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, cast

import cv2
import numpy as np
import torch
from PIL import Image

from .checkpoint import load_checkpoint
from .data import build_transforms
from .utils import get_device


class EmotionPredictor:
    def __init__(self, checkpoint: str | Path, device: str = "auto", tta: bool = False) -> None:
        self.device = get_device(device)
        self.model, meta = load_checkpoint(checkpoint, self.device)
        self.class_names: list[str] = list(meta["class_names"])
        self.img_size: int = int(meta["img_size"])
        self.mean: float = float(meta["norm_mean"])
        self.std: float = float(meta["norm_std"])
        self.tta = tta
        self.transform = build_transforms(train=False)

    def _prepare(self, crop: np.ndarray) -> np.ndarray:
        if not isinstance(crop, np.ndarray) or crop.dtype != np.uint8 or crop.size == 0:
            raise ValueError("Face crops must be nonempty uint8 images.")
        if crop.ndim not in (2, 3) or (crop.ndim == 3 and crop.shape[2] not in (3, 4)):
            raise ValueError("Expected grayscale, BGR, or BGRA face crop.")
        if crop.ndim == 3:  # tolerate BGR/BGRA input
            crop = cv2.cvtColor(crop, cv2.COLOR_BGRA2RGB if crop.shape[2] == 4 else cv2.COLOR_BGR2RGB)
        tensor = cast(torch.Tensor, self.transform(Image.fromarray(crop)))
        return tensor.numpy()[0]

    @torch.inference_mode()
    def predict_proba(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        """crops: list of 2-D uint8 grayscale face images of any size -> array [N, num_classes]."""
        if len(crops) == 0:
            return np.zeros((0, len(self.class_names)), dtype=np.float32)
        batch = np.stack([self._prepare(c) for c in crops])[:, None]  # [N, 1, H, W]
        x = torch.from_numpy(batch).to(self.device)
        probs = torch.softmax(self.model(x), dim=1)
        if self.tta:
            probs = (probs + torch.softmax(self.model(torch.flip(x, dims=[3])), dim=1)) / 2
        return probs.cpu().numpy()

    def predict(self, crop: np.ndarray) -> tuple[str, float]:
        p = self.predict_proba([crop])[0]
        i = int(p.argmax())
        return self.class_names[i], float(p[i])
