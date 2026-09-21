"""FER-2013 loading, augmentation and splitting.

Expected layout (this is exactly what the Kaggle 'msambare/fer2013' download contains):

    data/
      train/{angry,disgust,fear,happy,neutral,sad,surprise}/*.jpg
      test/{angry,disgust,fear,happy,neutral,sad,surprise}/*.jpg

Design decisions
* The official test split is NEVER used for model selection. A stratified validation
  set is carved out of `train/` instead, so the final test score is an honest estimate.
* Augmentation is applied to the training subset only (two ImageFolder instances that
  share files but use different transforms).
* Class weights are returned so the loss can compensate for the rare 'disgust' class.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision import transforms as T

from .constants import CLASS_NAMES, IMG_SIZE, NORM_MEAN, NORM_STD

log = logging.getLogger(__name__)


def build_transforms(train: bool) -> T.Compose:
    head = [T.Grayscale(num_output_channels=1), T.Resize((IMG_SIZE, IMG_SIZE))]
    tail = [T.ToTensor(), T.Normalize((NORM_MEAN,), (NORM_STD,))]
    if not train:
        return T.Compose(head + tail)
    augment = [
        T.RandomHorizontalFlip(),
        T.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    ]
    # RandomErasing works on tensors, so it goes after Normalize.
    return T.Compose(head + augment + tail + [T.RandomErasing(p=0.25, scale=(0.02, 0.15), value=0)])


def _check_split_dir(path: Path) -> None:
    if not path.is_dir():
        raise FileNotFoundError(
            f"Missing folder: {path}\n"
            "Download FER-2013 from https://www.kaggle.com/datasets/msambare/fer2013 and unzip it so that "
            "<data-dir>/train and <data-dir>/test exist (see README, 'Get the dataset')."
        )
    found = tuple(sorted(p.name for p in path.iterdir() if p.is_dir()))
    if found != CLASS_NAMES:
        raise ValueError(f"{path} must contain exactly the class folders {CLASS_NAMES}, found {found}.")


@dataclass
class DataBundle:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    class_names: tuple[str, ...]
    train_class_counts: np.ndarray  # samples per class in the training subset

    def class_weights(self) -> np.ndarray:
        """Softened inverse-frequency weights: (N / (K * n_c)) ** 0.5.

        Full inverse frequency gives 'disgust' a ~16x weight, which makes training noisy;
        the square root keeps most of the benefit with far better stability.
        """
        counts = self.train_class_counts.astype(np.float64)
        k = len(counts)
        return (counts.sum() / (k * np.maximum(counts, 1))) ** 0.5


def make_dataloaders(
    data_dir: str | Path,
    batch_size: int = 128,
    val_fraction: float = 0.1,
    num_workers: int = 2,
    seed: int = 42,
    pin_memory: bool = False,
) -> DataBundle:
    import torch

    if batch_size < 1 or num_workers < 0 or not 0 < val_fraction < 1:
        raise ValueError("batch_size must be positive, num_workers nonnegative, and val_fraction in (0, 1).")
    root = Path(data_dir)
    train_dir, test_dir = root / "train", root / "test"
    _check_split_dir(train_dir)
    _check_split_dir(test_dir)

    train_aug = datasets.ImageFolder(train_dir, transform=build_transforms(train=True))
    train_plain = datasets.ImageFolder(train_dir, transform=build_transforms(train=False))
    test_set = datasets.ImageFolder(test_dir, transform=build_transforms(train=False))
    if tuple(train_aug.classes) != CLASS_NAMES or tuple(test_set.classes) != CLASS_NAMES:
        raise ValueError("Dataset class ordering does not match the model.")

    targets = np.asarray(train_aug.targets)
    train_idx, val_idx = train_test_split(
        np.arange(len(targets)), test_size=val_fraction, stratify=targets, random_state=seed
    )
    counts = np.bincount(targets[train_idx], minlength=len(CLASS_NAMES))
    log.info("train=%d val=%d test=%d | per-class train counts: %s",
             len(train_idx), len(val_idx), len(test_set), dict(zip(CLASS_NAMES, counts.tolist())))

    common = dict(num_workers=num_workers, pin_memory=pin_memory, persistent_workers=False)
    gen = torch.Generator().manual_seed(seed)
    # BatchNorm2d retains spatial samples even for a singleton batch in this architecture.
    return DataBundle(
        train=DataLoader(Subset(train_aug, train_idx.tolist()), batch_size=batch_size, shuffle=True,
                         drop_last=False, generator=gen, **common),
        val=DataLoader(Subset(train_plain, val_idx.tolist()), batch_size=batch_size, shuffle=False, **common),
        test=DataLoader(test_set, batch_size=batch_size, shuffle=False, **common),
        class_names=CLASS_NAMES,
        train_class_counts=counts,
    )
