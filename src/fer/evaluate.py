"""Evaluation: accuracy, macro-F1, per-class report and a confusion-matrix plot."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader

from .checkpoint import load_checkpoint
from .data import make_dataloaders
from .utils import get_device, save_json, setup_logging

log = logging.getLogger(__name__)


@torch.inference_mode()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device, tta: bool = False):
    """Return (probabilities [N, K], targets [N]). `tta` averages the image with its mirror."""
    model.eval()
    all_probs, all_targets = [], []
    for x, y in loader:
        x = x.to(device)
        probs = torch.softmax(model(x), dim=1)
        if tta:
            probs = (probs + torch.softmax(model(torch.flip(x, dims=[3])), dim=1)) / 2
        all_probs.append(probs.cpu().numpy())
        all_targets.append(y.numpy())
    return np.concatenate(all_probs), np.concatenate(all_targets)


def compute_metrics(probs: np.ndarray, targets: np.ndarray, class_names) -> dict:
    preds = probs.argmax(1)
    labels = list(range(len(class_names)))
    return {
        "accuracy": float((preds == targets).mean()),
        "macro_f1": float(f1_score(targets, preds, labels=labels, average="macro", zero_division=0)),
        "per_class": classification_report(targets, preds, labels=labels, target_names=list(class_names),
                                           output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(targets, preds, labels=labels).tolist(),
    }


def save_confusion_matrix_plot(cm: np.ndarray, class_names, path: str | Path) -> None:
    import matplotlib

    matplotlib.use("Agg")  # headless-safe
    import matplotlib.pyplot as plt

    cm = np.asarray(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (row-normalised)")
    for i in range(norm.shape[0]):
        for j in range(norm.shape[1]):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate_and_save(model, loader, device, class_names, out_dir: str | Path, tag: str = "test", tta: bool = False) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    probs, targets = predict_loader(model, loader, device, tta=tta)
    metrics = compute_metrics(probs, targets, class_names)
    save_json(metrics, out_dir / f"{tag}_metrics.json")
    save_confusion_matrix_plot(np.array(metrics["confusion_matrix"]), class_names, out_dir / f"{tag}_confusion_matrix.png")
    log.info("%s | accuracy=%.4f macro_f1=%.4f%s", tag, metrics["accuracy"], metrics["macro_f1"], " (TTA)" if tta else "")
    for name in class_names:
        r = metrics["per_class"][name]
        log.info("   %-9s precision=%.3f recall=%.3f f1=%.3f support=%d", name, r["precision"], r["recall"], r["f1-score"], r["support"])
    return metrics


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Evaluate a trained checkpoint on the FER-2013 test set.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--output-dir", default=None, help="Defaults to the checkpoint's folder.")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--tta", action="store_true", help="Test-time augmentation with horizontal flip.")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)

    setup_logging()
    device = get_device(args.device)
    model, meta = load_checkpoint(args.checkpoint, device)
    bundle = make_dataloaders(args.data_dir, batch_size=args.batch_size, num_workers=args.num_workers,
                              pin_memory=device.type == "cuda")
    out_dir = args.output_dir or Path(args.checkpoint).parent
    evaluate_and_save(model, bundle.test, device, meta["class_names"], out_dir, tag="test_tta" if args.tta else "test", tta=args.tta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
