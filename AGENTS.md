# AGENTS.md

MediaPipe face detection + 478-point landmarks reimplemented in Python on ONNX
Runtime, with a C++17 port in `cpp/`. `README.md` is the user manual; this file
is the agent cheat sheet.

## Layout and flow

- `faceframework/face_pipeline.py` is the numerical core: letterbox, SSD
  anchors, sigmoid + weighted NMS, 1.5x rotated ROI crop, landmark projection.
  Its APIs take **RGB**; `pipeline.py` converts the BGR frames OpenCV returns.
- `faceframework/pipeline.py` (`BiggestFacePipeline`) selects the largest face
  above threshold and runs CUDA then CPU providers. The single-image CLI
  constructs `FacePipeline` directly, so it is CPU-only.
- `main.py` + `faceframework/app.py` is the video/camera display loop. It always
  calls `cv2.imshow`, so the Python app has no headless mode; use the
  single-image CLI for headless checks.
- `cpp/` mirrors the Python algorithm and CLI, sharing `pretrained/`. Keep the
  detection/landmark math in sync when changing either side.
- `cpp/deepstream/` is a separate C++17 library (`face_ds`) and video CLI. It
  runs both models through DeepStream `nvinfer` (detector primary, landmarker
  secondary) and uses an axis-aligned square crop, not the rotated ROI.
- In the reference Python/C++ pipeline the detector variant is inferred from
  the ONNX input size: 128 -> near range / 896 anchors, 192 -> far range /
  2304 anchors. `--far` only selects the model file; it does not change
  decoding code. The DeepStream library selects the size from `DetectorVariant`.

## Commands

```bash
# runtime setup (add requirements-dev.txt for model bootstrap/verification)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# display app
python main.py --video clip.mp4          # or --camera 0; add --far for >~2 m

# headless single-image run + keypoint/landmark consistency check
python -m faceframework.face_pipeline --image pretrained/portrait.jpg \
    --out annotated.jpg --json result.json --show-check

# model bootstrap / verification
python -m tools.download_models --test-image   # also fetches portrait.jpg
python -m tools.convert_to_onnx
python -m tools.verify_parity

# C++ build and run
cmake -S cpp -B cpp/build && cmake --build cpp/build -j
cpp/build/face_video --pretrained pretrained --video clip.mp4

# DeepStream library: host lacks the SDK/plugins; build/run in the
# faceframework-ds container (exact docker commands in
# cpp/deepstream/README.md), then:
cpp/deepstream/build/face_ds_cli --pretrained pretrained --video clip.mp4
```

- `pretrained/` is generated and gitignored. `main.py` auto-downloads and
  converts all models when any ONNX file is missing; that first run needs
  `requirements-dev.txt` and network access to `storage.googleapis.com`.
  Prefer running the tools explicitly to see failures early.
- Keep full `opencv-python` (not `opencv-python-headless`): the preview needs
  the Qt GUI build.
- C++ CMake defaults OpenCV and ONNX Runtime to `$HOME/.local`; override with
  `-DOpenCV_DIR=...` / `-DORT_ROOT=...`. ORT GPU is expected; `--cpu` forces
  CPU, and `--no-display --max-frames N` gives a headless benchmark.

## Verification quirks

- `tools.verify_parity` needs both the tflite and ONNX files side by side.
  Source weights are fp16, so max abs differences around `1e-4` (detectors) and
  `1e-3` (landmarker) are expected, not regressions.
- There are no tests, lint, typecheck, or CI config on `main`; `tests/` holds
  only a stale ignored `.pyc`. Do not invent pytest/lint commands or claim a
  test suite passes.

## Gotchas

- Detection post-processing is a deliberate MediaPipe port. Keep affine
  letterbox/ROI math in floats (rounding content sizes changes scores), run
  weighted NMS before projecting boxes, and keep the 1.5x ROI expansion. Small
  "cleanups" here alter detections.
- `config.json` is merged over defaults in `faceframework/config.py`.
  `pretrained_dir` resolves relative to the repo root, not the CWD; a
  `--config` path resolves relative to the CWD.
- `main.py` sets `QT_QPA_FONTDIR` before importing `cv2` because the
  opencv-python Qt GUI bundles no fonts. Preserve that import order.
- DeepStream `nvinfer` crops object ROIs with 2-pixel rounding; the library
  uses even square bounds so landmark projection stays aligned. It writes
  configs to per-instance `pretrained/deepstream/cpp/instance_*/` dirs
  (removed by `deinit()`) and TensorRT engines next to the ONNX files (both
  gitignored). Engine names are canonical; `.model-fingerprint` sidecars
  invalidate stale engines, and a lock serializes cold builds across processes.
- Detector projection mirrors `nvinfer`'s integer letterbox: it rounds the
  source crop down to even pixels, truncates the scaled destination size, and
  centers that integer destination. Do not replace it with an ideal float
  letterbox; odd output sizes shift coordinates by several pixels.
- The landmark square is "up to 1.5x", not always 1.5x: `nvinfer` cannot crop
  past the surface, so edge/large faces are capped to the frame and slid
  inward.
- The DeepStream detector probe turns the largest decoded box into an
  `NvDsObjectMeta` for the secondary `nvinfer`; detection details travel in a
  mutex-protected frame-number map, not custom DeepStream user metadata. Keep
  that split when changing the metadata path.
- `face_ds_cli --timing` adds pad probes on mux, detector, landmarker and
  appsink and reports wall-clock stage timings from `Result::timing`. They
  exclude demux/decode and are not pure GPU kernel times; use Nsight Systems
  for kernel-level profiling.
