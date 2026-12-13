# face-framework

This project is a reimplementation of the MediaPipe face pipeline. Models and
algorithm design belong to the MediaPipe project (Google LLC, Apache-2.0):

- MediaPipe Face Detection: <https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector>
- MediaPipe Face Landmarker: <https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker>
- MediaPipe repository: <https://github.com/google-ai-edge/mediapipe>
- BlazeFace paper: Bazarevsky et al., *BlazeFace: Sub-millisecond Neural Face
  Detection on Mobile GPUs*, arXiv:1907.05047

Model files under `pretrained/` are generated from the official MediaPipe model URLs and remain under their original (Apache-2.0) license.

## Layout

```
main.py                  Python display app entry point (video / camera / --far)
config.json              shared runtime config (models, thresholds, source, runtime)
faceframework/           Python library (pipeline, overlay, sources, app, config)
common/                  face::common — shared result/timing/config types + parser
onnxruntime/             face::ort — ONNX Runtime backend library
deepstream/              face::ds — DeepStream backend library
tools/                   C++ CLIs, shared rendering, parity tools; Python model scripts
eval/                    four-way evaluation: runners, alignment, metrics, report
third_party/nlohmann/    vendored JSON parser (MIT, pinned v3.11.3)
container/               build/run scripts (ORT on host, DS in the container image)
tests/                   deterministic fixtures, parity baselines, installed consumers
pretrained/              downloaded tflite + converted onnx models (generated)
runs/                    evaluation outputs (generated; gitignored)
```

The GTK example (`examples/gtk/`) is a planned follow-up iteration; the root
CMake option `FACE_BUILD_GTK` is prepared for it.

## Install

Runtime:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Bootstrap/verification dependencies (only if you need to download/convert or
re-verify the models):

```bash
pip install -r requirements-dev.txt
```

## Usage

On first run the models are fetched into `pretrained/` automatically (tflite +
tf2onnx conversion), which requires the dev dependencies above.

```bash
# webcam (device index)
python main.py --camera 0

# video file (FPS taken from the file, config fallback)
python main.py --video /path/to/clip.mp4

# faces farther than ~2 m: full-range detector
python main.py --video /path/to/clip.mp4 --far

# custom config
python main.py --video clip.mp4 --config myconfig.json
```

In the preview window: `q` quits, `space` pauses. `--camera` takes priority over
`--video` when both are given. Without `--far`, the near-range
(`blaze_face_short_range`) detector is used.

### Engine CLI (single image)

```bash
python -m faceframework.face_pipeline --image pretrained/portrait.jpg \
    --out annotated.jpg --json result.json [--show-check]
```

### Tools

Three standalone scripts handle the models. The download step needs no
TensorFlow; the other two need the dev dependencies
(`pip install -r requirements-dev.txt`).

1. Download the official MediaPipe models (tflite):

   ```bash
   python -m tools.download_models                # into pretrained/
   python -m tools.download_models --test-image   # also fetches portrait.jpg
   ```

   - `--models-dir DIR` — target directory (default `pretrained/`)
   - `--test-image` — additionally downloads the sample face image
   - Fetches the two BlazeFace detectors and `face_landmarker.task`, and
     extracts `face_landmarks_detector.tflite` from the task bundle;
     already-present files are skipped.

2. Convert tflite -> ONNX (requires tensorflow-cpu + tf2onnx):

   ```bash
   python -m tools.convert_to_onnx
   ```

   - `--models-dir DIR` — directory with the tflite models (default `pretrained/`)
   - `--opset N` — ONNX opset version (default 16)
   - Converts both detectors and the landmarker next to the tflite files; if a
     tflite file is missing it errors with a reminder to run the download
     script first.

3. Check ONNX numerically matches tflite (optional):

   ```bash
   python -m tools.verify_parity [--models-dir DIR] [--atol F] [--seed N]
   ```

The steps are independent commands; `python main.py` runs download +
conversion automatically on first run when ONNX files are missing.

## C++ libraries

The C++ side consists of two independently installable libraries sharing one
result/timing/config contract (`common/`, namespace `face`):

- **`face::ort`** (`onnxruntime/`) — biggest-face detection + 478-point
  landmarks on ONNX Runtime (CUDA provider with CPU fallback). Video-file or
  camera sources; CLI: `face_ort_cli`.
- **`face::ds`** (`deepstream/`) — the same models through DeepStream
  `nvinfer` (detector primary, landmarker secondary, custom CUDA
  preprocessing for the rotated landmark crop). Video sources; CLI:
  `face_ds_cli`. Built inside the `faceframework-ds` container.

Both libraries expose `init()`, `process()`, `configure()` (runtime-safe
thresholds with revision boundaries), `request_stop()` and `deinit()`. Every
frame-bearing result carries the frame identity (`frame_index`,
`source_index`, `pts_ns`, processed size), the configuration revision actually
applied, the biggest face or an explicit no-face marker, tri-state stage
timings (`runtime.timing`, `runtime.debug_timing`) and — when enabled — owned
frame pixels (`runtime.deliver_frames`).

Interactive display for the C++ side is the GTK example (a later iteration);
for now the Python app (`main.py`) provides the OpenCV preview.

### Dependencies

- C++17 compiler and CMake >= 3.16
- `face::ort`: OpenCV (`core`, `imgproc`, `videoio`) and ONNX Runtime **GPU**
  (shared libraries, CUDA Execution Provider). CMake picks OpenCV up through
  `find_package` (override with `-DOpenCV_DIR=...`) and ONNX Runtime from
  `$HOME/.local` (override with `-DORT_ROOT=...`).
- `face::ds`: the DeepStream SDK, GStreamer development files and TensorRT —
  only available inside the `faceframework-ds` container image (the host does
  not provide them). It needs no OpenCV.

### Build and run

```bash
# host build (ONNX Runtime backend only)
cmake -S . -B build -DFACE_BUILD_DS=OFF && cmake --build build -j
cmake --install build --prefix "$PWD/build/install"
build/install/bin/face_ort_cli --video /path/to/clip.mp4 --timing

# both backends: ORT on the host, DS inside the container image
container/build.sh
container/run.sh --backend ort --video clip.mp4
container/run.sh --backend ds  --video clip.mp4
```

`container/build.sh --backend ort|ds|all [--clean]` and
`container/run.sh --backend ort|ds --video PATH [extra CLI args]` wrap the
commands above. Install staging is project-local (`build/install`); the
DeepStream build tree is `build-ds/`.

CLI options (both): `--config PATH`, `--video PATH` / `--camera INDEX`
(ORT only), `--detector near|far`, `--min-score F`, `--nms-iou F`,
`--gpu-id N`, `--max-frames N`, `--timing`, `--debug-timing`,
`--deliver-frames`, `--json PATH` + `--sample-every N` (parity-baseline
records). The DeepStream CLI adds `--output-width/height`, `--no-rotate` and
`--preprocess-lib PATH`.

### Configuration

`config.json` is shared by the Python app and both C++ backends. Relative
paths resolve against the config file's directory; `models.*` resolve against
`pretrained_dir`. Legacy keys are migrated explicitly (`video.fallback_fps`
→ `source.fallback_fps`, `camera.fps` → `source.camera_fps`,
`deepstream.timing_max_age_frames` → `deepstream.inflight_max_age_frames`);
the new key wins and a warning is printed. `faceframework/config.py` and
`common/src/config.cpp` implement the same rules;
`tools/check_config_parity.py` cross-checks them.

### Parity baselines and consumers

- `tests/fixtures/make_clips.py` generates deterministic clips from
  `pretrained/portrait.jpg` (pan, rotate, scale, no-face, multi-face,
  first-frame-face, one-frame-face).
- `tests/baselines/` holds the pre-restructure capture JSONs (plus the
  measured DeepStream noise floor); `tools/compare_baseline.py` gates the
  restructured CLIs against them (exact face counts, 1e-2 px geometry, 1e-3
  scores).
- `tests/consumer/` builds small programs against the installed prefix via
  `find_package(face_ort)` / `find_package(face_ds)` and exercises the
  lifecycle, configuration boundaries, timing states, frame delivery,
  cancellation and plugin discovery.

## Four-way evaluation (`eval/`)

Compares four implementations of the same pipeline against the native
MediaPipe reference:

| approach | implementation | environment |
|---|---|---|
| `py_mp` | `mediapipe.tasks.vision.FaceLandmarker` (VIDEO mode, reference) | `.venv-eval` |
| `py_ort` | `faceframework.pipeline.BiggestFacePipeline` | `.venv` |
| `cpp_ort` | `face::ort` via `eval_runner_ort` | host binaries |
| `cpp_ds` | `face::ds` via `eval_runner_ds` | `faceframework-ds` container |

One command produces the report (the orchestrator itself needs cv2 + numpy,
so run it with the repo `.venv`):

```bash
# one-time: the MediaPipe reference environment
python3 -m venv .venv-eval && .venv-eval/bin/pip install mediapipe opencv-python-headless

# build the eval runners (container/build.sh passes -DFACE_BUILD_EVAL=ON)
container/build.sh            # ort on the host + ds in the container

python -m eval.run --config eval/configs/eval.json --video clip.mp4 \
    --approaches py_mp,py_ort,cpp_ort,cpp_ds --warmup 30 [--verify-frames]
```

Outputs land in `runs/<run_id>/`: `<approach>.jsonl` (accuracy JSONL: header
line + one record per frame), `<approach>.frames.jsonl` (frame manifest —
the alignment source), `<approach>.timing.json` (bounded FIFO timing
summary), per-run logs, `summary.json` and `summary.md`. A failing backend
does not stop the others; its log tail is reported.

Key behaviors:

- **Statistics are outside the libraries.** `face::eval_fifo`
  (`eval/include/face_eval/fifo.hpp`, mirrored by `eval/collector.py`) keeps
  at most 1024 records per phase (warm-up and steady state separately);
  latency percentiles come from the FIFO, throughput from the full steady
  wall span. The accuracy JSONL carries no timing, so the cap is never
  bypassed.
- **Alignment is explicit.** Absolute source PTS (never per-run
  normalization) gates pairing with half the local reference interval (so
  variable frame rate uses the interval actually spanning the frame); runs
  with repeated/decreasing/missing timestamps are `pts_unreliable`,
  timestamp matches that imply cross-order `source_index` are
  `alignment_ambiguous`, fallback pairs need `--verify-frames` content
  confirmation (64-bit dHash + mean RGB + channel histogram, bit-identical
  between the C++ and Python sides for 3- and 4-byte pixels) or are
  `alignment_unverified`. PTS gaps mark `missing`. Nothing is silently
  paired.
- **Content is verified on every comparable pair.** With `--verify-frames`
  every pair with fingerprints and equal processed size is compared, not
  only the fallback pairs; the report shows the measured dHash Hamming,
  mean-RGB and histogram differences and excludes the geometry of a run with
  a gross mismatch. The same pass reports delivered-buffer stability
  (`buffer_stable`: a `false` frame is a contract violation and adds a
  caveat).
- **Matching is like-for-like.** A box derived from the 478 landmarks (min/max
  x/y) is matched when IoU ≥ 0.3 or the centroid is within 0.25× the
  reference inter-ocular distance (landmarks 33/263); failures are reported
  as `different_face`, presence disagreements as one-sided counts. MediaPipe's
  null score/presence/keypoints/box stay null, never 0. Landmark error is
  2D-only (z differs in normalization across stacks).
- **Timing honesty.** MediaPipe reports only the overall
  `detect_for_video` call. `total` spans are not comparable across backends
  (ORT starts at the source read, DeepStream at mux output); span definitions
  are printed with the report tables, DeepStream `active` is labeled
  *observed* (it can include upstream backpressure), and
  `--slow-consumer-ms N` demonstrates the effect.
- **Geometry precondition.** The orchestrator pins the DeepStream output size
  to the source; a run whose processed size differs is labeled `scaled` and
  excluded from geometry metrics (timing still reported).

`eval/configs/eval.json` holds the environments (interpreter paths, the
DeepStream command template), alignment tolerances, matching thresholds and
verification thresholds. `eval/selftest.py` covers the alignment/metrics/
collector logic with synthetic frames (`.venv/bin/python -m eval.selftest`).

## Dependencies

- `requirements.txt` is the minimum to **run** the framework: `onnxruntime-gpu`, `numpy` and `opencv-python`
- `requirements-dev.txt` adds the one-time **bootstrap/verification** stack (`tensorflow-cpu`, `tf2onnx`, `onnx`) plus everything from the runtime file via `-r requirements.txt`
  - The heavy bootstrap imports stay lazy, so a normal run never touches TensorFlow.

## License

MIT. See [LICENSE](LICENSE).
