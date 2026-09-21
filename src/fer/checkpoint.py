"""Checkpoints are self-describing: weights + architecture + preprocessing + class names.

Inference code never guesses any of these, which is what prevents the classic
"trained one way, deployed another" bug.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .constants import CLASS_NAMES, IMG_SIZE, NORM_MEAN, NORM_STD, NUM_CLASSES
from .model import EmotionCNN

FORMAT_VERSION = 1


def default_model_args() -> dict[str, Any]:
    return {"num_classes": NUM_CLASSES, "in_channels": 1, "widths": [64, 128, 256, 512], "dropout": 0.4}


def build_checkpoint(model: EmotionCNN, model_args: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        "format_version": FORMAT_VERSION,
        "model_state": model.state_dict(),
        "model_args": model_args,
        "class_names": list(CLASS_NAMES),
        "img_size": IMG_SIZE,
        "norm_mean": NORM_MEAN,
        "norm_std": NORM_STD,
        **extra,
    }


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[EmotionCNN, dict[str, Any]]:
    """Load a checkpoint written by `build_checkpoint`. Returns (model in eval mode, metadata)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    # Restricts unpickling; still only load checkpoints from trusted sources.
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or ckpt.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint format (expected {FORMAT_VERSION}). "
            "Retrain or use the matching code version."
        )
    expected = {"class_names": list(CLASS_NAMES), "img_size": IMG_SIZE,
                "norm_mean": NORM_MEAN, "norm_std": NORM_STD}
    for key, value in expected.items():
        if ckpt.get(key) != value:
            raise ValueError(f"Checkpoint {key} is incompatible with this preprocessing version.")
    if not {"model_args", "model_state"} <= ckpt.keys():
        raise ValueError("Checkpoint is missing model arguments or weights.")
    if ckpt["model_args"].get("num_classes") != NUM_CLASSES or ckpt["model_args"].get("in_channels") != 1:
        raise ValueError("Checkpoint must classify seven classes from grayscale input.")
    args = dict(ckpt["model_args"])
    args["widths"] = tuple(args["widths"])
    model = EmotionCNN(**args)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    meta = {k: v for k, v in ckpt.items() if k != "model_state"}
    return model, meta
