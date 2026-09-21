"""Real-time emotion recognition from a webcam or a video file.

    python -m fer.realtime --checkpoint runs/exp1/best.pt            # default webcam
    python -m fer.realtime --checkpoint runs/exp1/best.pt --source 1 # second camera
    python -m fer.realtime --checkpoint runs/exp1/best.pt --source clip.mp4 --output out.mp4

Keys:  q / Esc = quit    s = save screenshot

Pipeline per frame: detect faces -> crop -> classify -> temporal smoothing per tracked face -> draw.
The face detector is a small class, so you can swap Haar for a stronger one (YuNet, MediaPipe, RetinaFace)
by implementing `detect(frame_bgr) -> list[(x, y, w, h)]`.
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .predictor import EmotionPredictor
from .utils import setup_logging

log = logging.getLogger(__name__)

# BGR colours per emotion (unknown names fall back to white).
COLORS = {
    "angry": (0, 0, 230), "disgust": (0, 140, 60), "fear": (200, 60, 160), "happy": (0, 200, 255),
    "neutral": (200, 200, 200), "sad": (230, 120, 30), "surprise": (0, 165, 255),
}


class HaarFaceDetector:
    """OpenCV's bundled frontal-face Haar cascade: zero downloads, fast on CPU, frontal faces only."""

    def __init__(self, min_size: int = 60, scale_factor: float = 1.1, min_neighbors: int = 5) -> None:
        path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(str(path))
        if self.cascade.empty():
            raise RuntimeError(f"Could not load Haar cascade at {path}")
        self.min_size, self.scale_factor, self.min_neighbors = min_size, scale_factor, min_neighbors

    def detect(self, frame_bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
        gray = cv2.equalizeHist(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))  # equalise for detection only
        faces = self.cascade.detectMultiScale(gray, scaleFactor=self.scale_factor, minNeighbors=self.min_neighbors,
                                              minSize=(self.min_size, self.min_size))
        return [tuple(int(v) for v in f) for f in faces]


@dataclass
class _Track:
    track_id: int
    center: np.ndarray
    probs: np.ndarray
    missed: int = 0


class FaceTracker:
    """Greedy nearest-centre tracker that smooths class probabilities over time (EMA).

    Without smoothing the label flickers every few frames because single-frame predictions are noisy.
    `smoothing` in [0, 1): 0 = no smoothing, 0.6 = each new frame contributes 40 %.
    """

    def __init__(self, smoothing: float = 0.6, max_missed: int = 10, match_ratio: float = 0.75) -> None:
        if not 0.0 <= smoothing < 1.0:
            raise ValueError("smoothing must be in [0, 1)")
        self.smoothing, self.max_missed, self.match_ratio = smoothing, max_missed, match_ratio
        self._tracks: list[_Track] = []
        self._next_id = 0

    def update(self, boxes: list[tuple[int, int, int, int]], probs: np.ndarray) -> tuple[np.ndarray, list[int]]:
        """Return (smoothed probs aligned with `boxes`, track ids). Call once per frame, even with no faces."""
        smoothed = np.zeros_like(probs)
        ids = [-1] * len(boxes)
        matched: set[int] = set()
        order = sorted(range(len(boxes)), key=lambda i: -boxes[i][2] * boxes[i][3])  # big faces first
        for i in order:
            x, y, w, h = boxes[i]
            center = np.array([x + w / 2, y + h / 2], dtype=np.float32)
            best, best_d = None, self.match_ratio * max(w, h)
            for t in self._tracks:
                if t.track_id in matched:
                    continue
                d = float(np.linalg.norm(t.center - center))
                if d < best_d:
                    best, best_d = t, d
            if best is None:
                best = _Track(self._next_id, center, probs[i].copy())
                self._next_id += 1
                self._tracks.append(best)
            else:
                best.probs = self.smoothing * best.probs + (1 - self.smoothing) * probs[i]
                best.center = center
            best.missed = 0
            matched.add(best.track_id)
            smoothed[i], ids[i] = best.probs, best.track_id
        for t in self._tracks:
            if t.track_id not in matched:
                t.missed += 1
        self._tracks = [t for t in self._tracks if t.missed <= self.max_missed]
        return smoothed, ids


@dataclass
class FaceResult:
    box: tuple[int, int, int, int]
    label: str
    confidence: float
    probs: np.ndarray
    track_id: int


def process_frame(frame_bgr, detector, predictor: EmotionPredictor, tracker: FaceTracker,
                  min_confidence: float = 0.0) -> list[FaceResult]:
    """Detect -> classify -> smooth. Pure function of its inputs (no drawing, no window) so it is testable."""
    h_img, w_img = frame_bgr.shape[:2]
    boxes = []
    for x, y, w, h in detector.detect(frame_bgr):
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, w_img), min(y + h, h_img)
        if x1 - x0 > 1 and y1 - y0 > 1:
            boxes.append((x0, y0, x1 - x0, y1 - y0))
    if boxes:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        probs = predictor.predict_proba([gray[y:y + h, x:x + w] for x, y, w, h in boxes])
    else:
        probs = np.zeros((0, len(predictor.class_names)), dtype=np.float32)
    smoothed, ids = tracker.update(boxes, probs)
    results = []
    for box, p, tid in zip(boxes, smoothed, ids):
        i = int(p.argmax())
        label = predictor.class_names[i] if p[i] >= min_confidence else "uncertain"
        results.append(FaceResult(box, label, float(p[i]), p, tid))
    return results


def _put_text(img, text, org, scale, color, thickness=1):
    """Text with a dark outline so it stays readable on any background."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_results(frame, results: list[FaceResult], class_names: list[str], fps: float | None = None) -> None:
    for r in results:
        x, y, w, h = r.box
        color = COLORS.get(r.label, (255, 255, 255))
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        text = f"{r.label} {r.confidence * 100:.0f}%"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = y - 6 if y - th - base - 6 > 0 else y + h + th + 6  # keep the label on screen
        cv2.rectangle(frame, (x, ty - th - base), (x + tw + 4, ty + base), color, -1)
        cv2.putText(frame, text, (x + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    if results:  # probability bars for the largest face
        main = max(results, key=lambda r: r.box[2] * r.box[3])
        for i, (name, p) in enumerate(zip(class_names, main.probs)):
            y0 = 10 + i * 22
            cv2.rectangle(frame, (10, y0), (10 + int(150 * p), y0 + 16), COLORS.get(name, (255, 255, 255)), -1)
            cv2.rectangle(frame, (10, y0), (160, y0 + 16), (255, 255, 255), 1)
            _put_text(frame, f"{name} {p * 100:.0f}%", (168, y0 + 13), 0.45, (255, 255, 255))
    if fps is not None:
        _put_text(frame, f"{fps:.1f} FPS", (10, frame.shape[0] - 12), 0.6, (0, 255, 0), 2)


def open_source(source: str, width: int | None, height: int | None) -> tuple[cv2.VideoCapture, bool]:
    """Open a camera index (e.g. '0') or a video file path. Returns (capture, is_webcam)."""
    is_webcam = source.isdigit()
    cap = cv2.VideoCapture(int(source) if is_webcam else source)
    if not cap.isOpened():
        hint = ("Check that no other app is using the camera, that the index is right (try --source 1), and that "
                "camera permission is granted to your terminal/IDE." if is_webcam else "Check the file path and codec.")
        raise RuntimeError(f"Could not open video source '{source}'. {hint}")
    if is_webcam:
        if width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap, is_webcam


def run(args: argparse.Namespace) -> int:
    predictor = EmotionPredictor(args.checkpoint, device=args.device, tta=args.tta)
    detector = HaarFaceDetector(min_size=args.min_face)
    tracker = FaceTracker(smoothing=args.smoothing)
    cap, is_webcam = open_source(args.source, args.width, args.height)
    writer = None
    fps, prev, frames, failures = None, time.time(), 0, 0
    shots = Path("screenshots")
    log.info("running on %s | press q or Esc to quit, s for a screenshot", predictor.device)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                failures += 1
                if not is_webcam or failures > 30:  # end of file, or camera really gone
                    log.info("no more frames (%s)", "end of video" if not is_webcam else "camera stopped responding")
                    break
                time.sleep(0.03)
                continue
            failures = 0
            if is_webcam and not args.no_mirror:
                frame = cv2.flip(frame, 1)  # mirror view feels natural
            results = process_frame(frame, detector, predictor, tracker, args.min_confidence)

            now = time.time()
            inst = 1.0 / max(now - prev, 1e-6)
            fps, prev = (inst if fps is None else 0.9 * fps + 0.1 * inst), now
            draw_results(frame, results, predictor.class_names, fps)

            if args.output:
                if writer is None:
                    h, w = frame.shape[:2]
                    src_fps = cap.get(cv2.CAP_PROP_FPS)
                    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"),
                                             src_fps if src_fps and src_fps > 1 else 20.0, (w, h))
                writer.write(frame)
            frames += 1
            if args.max_frames and frames >= args.max_frames:
                break
            if not args.no_window:
                cv2.imshow("Facial emotion recognition", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if key == ord("s"):
                    shots.mkdir(exist_ok=True)
                    path = shots / f"emotion_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(str(path), frame)
                    log.info("saved %s", path)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
    log.info("processed %d frames", frames)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Real-time facial emotion recognition.")
    p.add_argument("--checkpoint", required=True, help="Path to best.pt")
    p.add_argument("--source", default="0", help="Camera index or path to a video file (default: 0)")
    p.add_argument("--width", type=int, default=None, help="Requested webcam width")
    p.add_argument("--height", type=int, default=None, help="Requested webcam height")
    p.add_argument("--min-face", type=int, default=60, help="Smallest face (pixels) to detect")
    p.add_argument("--smoothing", type=float, default=0.6, help="Temporal smoothing in [0,1); 0 disables")
    p.add_argument("--min-confidence", type=float, default=0.35, help="Show 'uncertain' below this confidence")
    p.add_argument("--tta", action="store_true", help="Also classify the mirrored crop (slower, a bit more accurate)")
    p.add_argument("--no-mirror", action="store_true", help="Do not mirror webcam frames")
    p.add_argument("--no-window", action="store_true", help="Headless mode (no GUI); use with --output/--max-frames")
    p.add_argument("--output", default=None, help="Write the annotated video to this .mp4 path")
    p.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = unlimited)")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)
    setup_logging()
    try:
        return run(args)
    except (RuntimeError, FileNotFoundError, ValueError) as e:  # user-facing problems: message, not a traceback
        log.error("%s", e)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
