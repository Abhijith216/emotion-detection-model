"""Small helpers shared by all entry points."""

from __future__ import annotations

import json
import logging
import random
import sys
import os
import tempfile
from pathlib import Path

import numpy as np
import torch


def setup_logging(log_file: str | Path | None = None, level: int = logging.INFO) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )


def set_seed(seed: int) -> None:
    """Seed every RNG we use. (cuDNN autotuning can still make GPU runs not bit-exact.)"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(preference: str = "auto") -> torch.device:
    if preference != "auto":
        device = torch.device(preference)
        if device.type not in ("cpu", "cuda", "mps"):
            raise ValueError("Supported devices: auto, cpu, cuda, cuda:N, mps")
        if device.type == "cuda" and (not torch.cuda.is_available() or
                (device.index is not None and device.index >= torch.cuda.device_count())):
            raise ValueError("Requested CUDA device is unavailable. Use --device cpu or install a compatible CUDA PyTorch build.")
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise ValueError("Requested MPS device is unavailable.")
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_json(obj: object, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def atomic_torch_save(obj: object, path: str | Path) -> None:
    """Replace on the same filesystem only after a complete, flushed write."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(obj, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
