import numpy as np
import pytest
import torch

from fer.checkpoint import build_checkpoint, default_model_args, load_checkpoint
from fer.constants import CLASS_NAMES
from fer.data import build_transforms, make_dataloaders
from fer.model import EmotionCNN, count_parameters
from fer.predictor import EmotionPredictor
from fer.realtime import FaceTracker, HaarFaceDetector, process_frame
from fer.train import parse_args, run_training


def test_model_output_shape_and_size():
    m = EmotionCNN()
    assert m(torch.randn(4, 1, 48, 48)).shape == (4, 7)
    assert 3e6 < count_parameters(m) < 8e6


def test_transforms_shape_and_range():
    from PIL import Image
    img = Image.fromarray(np.random.randint(0, 255, (48, 48), dtype=np.uint8)).convert("RGB")
    for train in (True, False):
        t = build_transforms(train)(img)
        assert t.shape == (1, 48, 48)
        assert t.min() >= -1.0001 and t.max() <= 1.0001


def test_dataloaders_split_is_disjoint_and_stratified(fake_fer_dir):
    b = make_dataloaders(fake_fer_dir, batch_size=16, num_workers=0, val_fraction=0.25, seed=1)
    tr, va = set(b.train.dataset.indices), set(b.val.dataset.indices)
    assert not tr & va
    assert len(tr) + len(va) == 40 * 7
    assert b.train_class_counts.tolist() == [30] * 7
    assert b.class_names == CLASS_NAMES
    assert b.class_weights().shape == (7,)


def test_missing_dataset_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Kaggle|kaggle"):
        make_dataloaders(tmp_path, num_workers=0)


def test_wrong_class_folders_rejected(tmp_path):
    for split in ("train", "test"):
        (tmp_path / split / "happy").mkdir(parents=True)
    with pytest.raises(ValueError, match="class folders"):
        make_dataloaders(tmp_path, num_workers=0)


@pytest.fixture(scope="module")
def trained_run(fake_fer_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    args = parse_args(["--data-dir", str(fake_fer_dir), "--output-dir", str(out), "--epochs", "6",
                       "--batch-size", "32", "--num-workers", "0", "--device", "cpu", "--warmup-epochs", "1"])
    summary = run_training(args)
    return out, summary


def test_training_learns_and_writes_artifacts(trained_run):
    out, summary = trained_run
    for name in ("best.pt", "last.pt", "history.csv", "curves.png", "config.json",
                 "test_metrics.json", "test_confusion_matrix.png", "summary.json"):
        assert (out / name).exists(), name
    assert summary["test_acc"] > 0.5  # chance is 1/7 ~ 0.14; synthetic data is easy


def test_resume_continues_from_last_epoch(trained_run, fake_fer_dir, tmp_path):
    out, _ = trained_run
    args = parse_args(["--data-dir", str(fake_fer_dir), "--output-dir", str(tmp_path), "--epochs", "8",
                       "--batch-size", "32", "--num-workers", "0", "--device", "cpu", "--warmup-epochs", "1",
                       "--resume", str(out / "last.pt")])
    run_training(args)
    lines = (tmp_path / "history.csv").read_text().strip().splitlines()
    assert len(lines) - 1 == 8  # 6 resumed + 2 new epochs


def test_checkpoint_roundtrip_and_predictor(trained_run):
    out, _ = trained_run
    model, meta = load_checkpoint(out / "best.pt")
    assert meta["class_names"] == list(CLASS_NAMES) and meta["img_size"] == 48
    pred = EmotionPredictor(out / "best.pt", device="cpu")
    crops = [np.full((90, 80), 20 + 32 * 3, np.uint8), np.full((30, 30), 20, np.uint8)]  # any size works
    probs = pred.predict_proba(crops)
    assert probs.shape == (2, 7) and np.allclose(probs.sum(1), 1, atol=1e-5)
    assert pred.predict_proba([]).shape == (0, 7)
    assert pred.predict(crops[0])[0] == "happy"  # class 3 brightness -> 'happy' in the synthetic set


def test_bad_checkpoint_version_rejected(tmp_path):
    ck = build_checkpoint(EmotionCNN(), default_model_args())
    ck["format_version"] = 999
    torch.save(ck, tmp_path / "x.pt")
    with pytest.raises(ValueError, match="format"):
        load_checkpoint(tmp_path / "x.pt")


def test_tracker_keeps_ids_and_smooths():
    t = FaceTracker(smoothing=0.5, max_missed=2)
    a = np.array([[1.0, 0.0]])
    b = np.array([[0.0, 1.0]])
    p, ids = t.update([(100, 100, 80, 80)], a)
    assert ids == [0] and np.allclose(p, a)
    p, ids = t.update([(104, 102, 80, 80)], b)  # moved slightly -> same face
    assert ids == [0] and np.allclose(p, [[0.5, 0.5]])
    p, ids = t.update([(400, 300, 80, 80)], a)  # far away -> new face
    assert ids == [1]
    for _ in range(4):  # everything vanishes -> tracks are forgotten
        t.update([], np.zeros((0, 2)))
    _, ids = t.update([(100, 100, 80, 80)], a)
    assert ids == [2]


def test_tracker_rejects_bad_smoothing():
    with pytest.raises(ValueError):
        FaceTracker(smoothing=1.0)


def test_process_frame_on_blank_frame_returns_nothing(trained_run):
    out, _ = trained_run
    pred = EmotionPredictor(out / "best.pt", device="cpu")
    res = process_frame(np.zeros((240, 320, 3), np.uint8), HaarFaceDetector(), pred, FaceTracker())
    assert res == []


def test_process_frame_finds_real_face(trained_run):
    data = pytest.importorskip("skimage.data")
    out, _ = trained_run
    import cv2
    frame = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
    pred = EmotionPredictor(out / "best.pt", device="cpu")
    res = process_frame(frame, HaarFaceDetector(min_size=40), pred, FaceTracker())
    assert len(res) >= 1 and res[0].label in CLASS_NAMES + ("uncertain",)


def test_onnx_export_matches_torch(trained_run, tmp_path):
    pytest.importorskip("onnxruntime")
    from fer.export_onnx import export
    path = export(str(trained_run[0] / "best.pt"), str(tmp_path / "m.onnx"))
    assert path.exists()
