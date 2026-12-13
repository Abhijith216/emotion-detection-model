# Facial Emotion Recognition

A reproducible FER-2013 pipeline for training a grayscale CNN, evaluating it on the official test split, exporting ONNX, and running webcam or video inference.

## Setup

Use Python 3.11 or newer. A virtual environment is recommended:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Download the FER-2013 dataset from [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013/data) and extract it as:

```text
data/
  train/{angry,disgust,fear,happy,neutral,sad,surprise}/*.jpg
  test/{angry,disgust,fear,happy,neutral,sad,surprise}/*.jpg
```

Run `fer-audit --data-dir data` before a long training job. It checks the folder layout and reports image counts.

## Train and evaluate

```powershell
fer-train --data-dir data --output-dir runs/fer2013 --epochs 60
fer-eval --checkpoint runs/fer2013/best.pt --data-dir data
```

Training writes `best.pt`, an interruption-safe `last.pt`, metrics, plots, configuration, and logs. To continue after an interruption:

```powershell
fer-train --data-dir data --output-dir runs/fer2013 --epochs 60 --resume runs/fer2013/last.pt
```

The official test split is held out until the best validation checkpoint is selected. Use `--device auto`, `cpu`, `cuda`, `cuda:1`, or `mps` as appropriate.

## Real-time inference

```powershell
fer-realtime --checkpoint runs/fer2013/best.pt
fer-realtime --checkpoint runs/fer2013/best.pt --source video.mp4 --output annotated.mp4 --no-window
```

Press `q` or `Esc` to quit and `s` to save a screenshot. Haar detection is intentionally dependency-light; the detector can be replaced with a stronger face detector through the `detect(frame_bgr)` interface in `fer.realtime`.

## ONNX export

Install optional ONNX dependencies and export the trained model:

```powershell
python -m pip install -e ".[onnx]"
fer-export-onnx --checkpoint runs/fer2013/best.pt --output runs/fer2013/emotion_cnn.onnx
```

## Development

Run the tests with:

```powershell
python -m pytest
```

The project stores generated datasets, checkpoints, videos, logs, and run artifacts outside version control. Emotion labels are model predictions, not reliable measurements of a person's internal emotional state; use the system with consent and avoid high-impact decisions.

## Verified trained checkpoint

The CPU evaluation of the local best.pt on 7,178 FER-2013 test images achieved **59.22% accuracy** and **0.5239 macro F1** without test-time augmentation. See [per-class metrics and checkpoint checksum](reports/fer2013-test.json). The weights and dataset are excluded from Git. A fresh training run can produce different weights.

```sh
fer-eval --checkpoint runs/fer2013/best.pt --data-dir data --device cpu --num-workers 0 --output-dir runs/verification
```
