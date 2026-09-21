"""Export best.pt to ONNX for lightweight deployment (onnxruntime, mobile, web, C++)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch

from .checkpoint import load_checkpoint
from .utils import setup_logging

log = logging.getLogger(__name__)


def export(checkpoint: str, output: str, opset: int = 17, verify: bool = True) -> Path:
    """`opset` only applies to the classic exporter; the modern one picks a recent opset itself."""
    model, meta = load_checkpoint(checkpoint, "cpu")
    size = int(meta["img_size"])
    dummy = torch.randn(1, 1, size, size)
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:  # modern exporter (torch >= 2.5; needs `pip install onnx onnxscript`)
        program = torch.onnx.export(model, (dummy,), str(out), input_names=["input"], output_names=["logits"],
                                    dynamic_shapes={"x": {0: torch.export.Dim("batch")}}, dynamo=True)
        if not out.exists() and program is not None:
            program.save(str(out))
    except TypeError:  # older torch without the `dynamo` argument -> classic exporter
        torch.onnx.export(model, dummy, str(out), input_names=["input"], output_names=["logits"],
                          dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=opset)
    log.info("exported %s", out)
    if verify:
        try:
            import onnxruntime as ort
        except ImportError:
            log.warning("onnxruntime not installed; skipped numerical verification (pip install onnxruntime)")
            return out
        sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        batch = torch.randn(3, 1, size, size)
        with torch.inference_mode():
            ref = model(batch).numpy()
        got = sess.run(None, {"input": batch.numpy()})[0]
        max_diff = float(np.abs(ref - got).max())
        log.info("max |torch - onnx| = %.2e", max_diff)
        if max_diff > 1e-3:
            raise RuntimeError(f"ONNX output differs from PyTorch by {max_diff:.2e}")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", default="emotion_cnn.onnx")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--no-verify", action="store_true")
    a = p.parse_args(argv)
    setup_logging()
    export(a.checkpoint, a.output, a.opset, verify=not a.no_verify)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
