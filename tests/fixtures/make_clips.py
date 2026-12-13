"""Deterministic test clips generated from ``pretrained/portrait.jpg``.

Every clip is fully deterministic (fixed transforms, fixed noise seed) so
parity baselines captured on different machines/containers compare equal.

Clips (tests/fixtures/clips/):
  pan.mp4        face slides horizontally across the frame
  rotate.mp4     face rotates -20..+20 degrees around its center
  scale.mp4      face scales 0.7x..1.3x
  noface.mp4     deterministic gradient+noise, no face anywhere
  multiface.mp4  two copies of the portrait side by side
  firstface.mp4  a face only on frame 0
  oneframe.mp4   a face only on frame 30

Optionally set FACE_TEST_VIDEO=/path/to/clip to also copy a real clip in as
``real.mp4`` (its identity is recorded by hash in the baseline tooling).

Usage:  .venv/bin/python tests/fixtures/make_clips.py [--out DIR] [--frames N]
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PORTRAIT = REPO_ROOT / "pretrained" / "portrait.jpg"
DEFAULT_OUT = Path(__file__).resolve().parent / "clips"

WIDTH, HEIGHT = 640, 480
FPS = 30.0


def base_image() -> np.ndarray:
    img = cv2.imread(str(PORTRAIT), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(
            f"error: {PORTRAIT} not found; run "
            "'python -m tools.download_models --test-image' first")
    return img


def scaled(img: np.ndarray, width: int, height: int) -> np.ndarray:
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)


def fit(img: np.ndarray, box_w: int, box_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(box_w / w, box_h / h)
    return scaled(img, max(1, int(round(w * s))), max(1, int(round(h * s))))


def blank() -> np.ndarray:
    return np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)


def paste(canvas: np.ndarray, img: np.ndarray, x: int, y: int) -> None:
    """Alpha-free paste with clipping."""
    h, w = img.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(WIDTH, x + w), min(HEIGHT, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    canvas[y0:y1, x0:x1] = img[y0 - y:y1 - y, x0 - x:x1 - x]


def rotate(img: np.ndarray, degrees: float) -> np.ndarray:
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    m = cv2.getRotationMatrix2D(center, degrees, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT)


def gradient_background(seed: int = 1234) -> np.ndarray:
    """Deterministic textured background that contains no face."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    grad = (128.0 + 60.0 * np.sin(xx / 37.0) * np.cos(yy / 53.0))
    noise = rng.normal(0.0, 6.0, size=(HEIGHT, WIDTH, 3)).astype(np.float32)
    return np.clip(grad[:, :, None] + noise, 0, 255).astype(np.uint8)


def face_frames(img: np.ndarray, count: int) -> list[np.ndarray]:
    """Frames with the portrait fitted into the canvas center."""
    fitted = fit(img, 360, 440)
    fh, fw = fitted.shape[:2]
    frames = []
    for _ in range(count):
        canvas = blank()
        paste(canvas, fitted, (WIDTH - fw) // 2, (HEIGHT - fh) // 2)
        frames.append(canvas)
    return frames


def make_pan(img: np.ndarray, count: int) -> list[np.ndarray]:
    fitted = fit(img, 380, 440)
    fh, fw = fitted.shape[:2]
    x0, x1 = 40, WIDTH - fw - 40
    frames = []
    for i in range(count):
        t = i / max(1, count - 1)
        canvas = blank()
        paste(canvas, fitted, int(round(x0 + (x1 - x0) * t)),
              (HEIGHT - fh) // 2)
        frames.append(canvas)
    return frames


def make_rotate(img: np.ndarray, count: int) -> list[np.ndarray]:
    fitted = fit(img, 360, 400)
    fh, fw = fitted.shape[:2]
    frames = []
    for i in range(count):
        t = i / max(1, count - 1)
        angle = -20.0 + 40.0 * t
        canvas = blank()
        paste(canvas, rotate(fitted, angle), (WIDTH - fw) // 2,
              (HEIGHT - fh) // 2)
        frames.append(canvas)
    return frames


def make_scale(img: np.ndarray, count: int) -> list[np.ndarray]:
    frames = []
    for i in range(count):
        t = i / max(1, count - 1)
        factor = 0.7 + 0.6 * t
        w = max(8, int(round(360 * factor)))
        h = max(8, int(round(440 * factor)))
        canvas = blank()
        paste(canvas, scaled(img, w, h), (WIDTH - w) // 2, (HEIGHT - h) // 2)
        frames.append(canvas)
    return frames


def make_noface(count: int) -> list[np.ndarray]:
    bg = gradient_background()
    return [bg.copy() for _ in range(count)]


def make_multiface(img: np.ndarray, count: int) -> list[np.ndarray]:
    small = fit(img, 240, 300)
    sh, sw = small.shape[:2]
    canvas = blank()
    paste(canvas, small, 80, (HEIGHT - sh) // 2)
    paste(canvas, small, WIDTH - 80 - sw, (HEIGHT - sh) // 2 + 20)
    return [canvas.copy() for _ in range(count)]


def make_firstface(img: np.ndarray, count: int) -> list[np.ndarray]:
    face = face_frames(img, 1)[0]
    bg = gradient_background(seed=99)
    return [face] + [bg.copy() for _ in range(count - 1)]


def make_oneframe(img: np.ndarray, count: int, at: int = 30) -> list[np.ndarray]:
    face = face_frames(img, 1)[0]
    bg = gradient_background(seed=77)
    return [face if i == at else bg.copy() for i in range(count)]


def write_clip(path: Path, frames: list[np.ndarray]) -> None:
    # Prefer H.264 (decodes everywhere DeepStream runs); fall back to MPEG-4.
    for fourcc in ("avc1", "H264", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc),
                                 FPS, (WIDTH, HEIGHT))
        if writer.isOpened():
            break
        writer.release()
    else:
        raise SystemExit(f"error: no working video encoder for {path}")
    for frame in frames:
        writer.write(frame)
    writer.release()
    # Verify the file reads back with the expected frame count.
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    if n != len(frames):
        raise SystemExit(
            f"error: {path} wrote {len(frames)} frames but reads back {n}")
    print(f"[clip] {path.name}: {len(frames)} frames, {fourcc}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--frames", type=int, default=60)
    args = parser.parse_args()

    img = base_image()
    args.out.mkdir(parents=True, exist_ok=True)
    n = args.frames

    writers = {
        "pan": lambda: make_pan(img, n),
        "rotate": lambda: make_rotate(img, n),
        "scale": lambda: make_scale(img, n),
        "noface": lambda: make_noface(n),
        "multiface": lambda: make_multiface(img, n),
        "firstface": lambda: make_firstface(img, n),
        "oneframe": lambda: make_oneframe(img, n),
    }
    for name, factory in writers.items():
        write_clip(args.out / f"{name}.mp4", factory())

    real = os.environ.get("FACE_TEST_VIDEO")
    if real:
        src = Path(real)
        if not src.is_file():
            raise SystemExit(f"error: FACE_TEST_VIDEO {src} not found")
        shutil.copyfile(src, args.out / "real.mp4")
        print(f"[clip] real.mp4 copied from {src}")


if __name__ == "__main__":
    main()
