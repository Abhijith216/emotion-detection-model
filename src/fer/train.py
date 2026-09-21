"""Train the emotion CNN.

    python -m fer.train --data-dir data --output-dir runs/exp1 --epochs 60

Outputs in --output-dir:
    best.pt            best checkpoint by validation accuracy (use this for inference)
    last.pt            full training state, for --resume after an interruption
    history.csv        per-epoch metrics        curves.png   loss/accuracy curves
    config.json        every hyper-parameter    train.log    console log
    test_metrics.json, test_confusion_matrix.png   final score of best.pt on the untouched test set
"""

from __future__ import annotations

import argparse
import csv
import logging
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from .checkpoint import build_checkpoint, default_model_args, load_checkpoint
from .data import make_dataloaders
from .evaluate import evaluate_and_save
from .model import EmotionCNN, count_parameters
from .utils import atomic_torch_save, get_device, save_json, set_seed, setup_logging

log = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--output-dir", default="runs/exp1")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3, help="Peak learning rate (AdamW).")
    p.add_argument("--weight-decay", type=float, default=5e-2)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--patience", type=int, default=15, help="Early-stop after this many epochs without val improvement.")
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--no-class-weights", action="store_true", help="Disable class-weighted loss.")
    p.add_argument("--no-amp", action="store_true", help="Disable mixed precision on CUDA.")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:1 | mps")
    p.add_argument("--resume", default=None, help="Path to a last.pt to continue training from.")
    return p.parse_args(argv)


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, amp=False, grad_clip=0.0):
    """One pass over `loader`. Trains if an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    loss_sum, n = 0.0, 0
    preds, targets = [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(x)
                loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            loss_sum += loss.item() * x.size(0)
            n += x.size(0)
            preds.append(logits.argmax(1).cpu())
            targets.append(y.cpu())
    preds, targets = torch.cat(preds).numpy(), torch.cat(targets).numpy()
    return {
        "loss": loss_sum / max(n, 1),
        "acc": float((preds == targets).mean()),
        "macro_f1": float(f1_score(targets, preds, average="macro", zero_division=0)),
    }


def save_history(history: list[dict], out_dir: Path) -> None:
    if not history:
        return
    with open(out_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(ep, [h["train_loss"] for h in history], label="train")
    axes[0].plot(ep, [h["val_loss"] for h in history], label="val")
    axes[0].set(title="Loss", xlabel="epoch")
    axes[1].plot(ep, [h["train_acc"] for h in history], label="train")
    axes[1].plot(ep, [h["val_acc"] for h in history], label="val")
    axes[1].set(title="Accuracy", xlabel="epoch")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "curves.png", dpi=150)
    plt.close(fig)


def run_training(args: argparse.Namespace) -> dict:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir / "train.log")
    save_json(vars(args), out_dir / "config.json")

    set_seed(args.seed)
    device = get_device(args.device)
    use_amp = device.type == "cuda" and not args.no_amp
    log.info("device=%s amp=%s", device, use_amp)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True  # faster; fixed 48x48 inputs

    bundle = make_dataloaders(args.data_dir, batch_size=args.batch_size, val_fraction=args.val_fraction,
                              num_workers=args.num_workers, seed=args.seed, pin_memory=device.type == "cuda")

    model_args = default_model_args()
    model = EmotionCNN(**{**model_args, "widths": tuple(model_args["widths"])}).to(device)
    log.info("model parameters: %.2fM", count_parameters(model) / 1e6)

    weights = None if args.no_class_weights else torch.tensor(bundle.class_weights(), dtype=torch.float32, device=device)
    if weights is not None:
        log.info("class weights: %s", dict(zip(bundle.class_names, np.round(weights.cpu().numpy(), 2).tolist())))
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup = min(args.warmup_epochs, max(args.epochs - 1, 0))
    cosine = CosineAnnealingLR(optimizer, T_max=max(args.epochs - warmup, 1), eta_min=args.lr * 0.01)
    if warmup > 0:
        scheduler = SequentialLR(optimizer, [LinearLR(optimizer, start_factor=0.1, total_iters=warmup), cosine], milestones=[warmup])
    else:
        scheduler = cosine
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: list[dict] = []
    best_acc, bad_epochs, start_epoch = 0.0, 0, 1
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        scheduler.load_state_dict(state["scheduler_state"])
        scaler.load_state_dict(state["scaler_state"])
        history, best_acc, bad_epochs = state["history"], state["best_val_acc"], state["bad_epochs"]
        start_epoch = state["epoch"] + 1
        log.info("resumed from %s at epoch %d (best val acc so far %.4f)", args.resume, start_epoch, best_acc)

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        tr = run_epoch(model, bundle.train, criterion, device, optimizer, scaler, use_amp, args.grad_clip)
        va = run_epoch(model, bundle.val, criterion, device, amp=use_amp)
        scheduler.step()

        history.append({"epoch": epoch, "lr": lr, "train_loss": tr["loss"], "train_acc": tr["acc"],
                        "val_loss": va["loss"], "val_acc": va["acc"], "val_macro_f1": va["macro_f1"]})
        improved = va["acc"] > best_acc
        if improved:
            best_acc, bad_epochs = va["acc"], 0
            atomic_torch_save(
                build_checkpoint(model, model_args, epoch=epoch, val_acc=va["acc"], val_macro_f1=va["macro_f1"]),
                out_dir / "best.pt",
            )
        else:
            bad_epochs += 1
        atomic_torch_save(
            {"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
             "scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict(),
             "history": history, "best_val_acc": best_acc, "bad_epochs": bad_epochs, "epoch": epoch},
            out_dir / "last.pt",
        )
        save_history(history, out_dir)
        log.info("epoch %3d/%d | lr %.2e | train loss %.3f acc %.3f | val loss %.3f acc %.3f f1 %.3f | %.0fs%s",
                 epoch, args.epochs, lr, tr["loss"], tr["acc"], va["loss"], va["acc"], va["macro_f1"],
                 time.time() - t0, "  *best*" if improved else "")
        if bad_epochs >= args.patience:
            log.info("early stopping: no improvement for %d epochs", args.patience)
            break

    # Final, one-time evaluation on the untouched test set using the best checkpoint.
    model, meta = load_checkpoint(out_dir / "best.pt", device)
    test_metrics = evaluate_and_save(model, bundle.test, device, meta["class_names"], out_dir, tag="test")
    evaluate_and_save(model, bundle.test, device, meta["class_names"], out_dir, tag="test_tta", tta=True)
    summary = {"best_val_acc": best_acc, "test_acc": test_metrics["accuracy"], "test_macro_f1": test_metrics["macro_f1"]}
    save_json(summary, out_dir / "summary.json")
    return summary


def main(argv: list[str] | None = None) -> int:
    run_training(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
