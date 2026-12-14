# face-framework

A reimplementation of the MediaPipe face pipeline (face detection + 478-point
face landmarks) on ONNX Runtime, with two C++ backends and a four-way
evaluation against native MediaPipe.

Models and algorithm design belong to the MediaPipe project (Google LLC,
Apache-2.0):

- [MediaPipe Face Detection](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector)
- [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)
- [MediaPipe repository](https://github.com/google-ai-edge/mediapipe)
- BlazeFace paper: Bazarevsky et al., *BlazeFace: Sub-millisecond Neural Face
  Detection on Mobile GPUs*, arXiv:1907.05047

Model files under `pretrained/` are generated from the official MediaPipe model
URLs and keep their original (Apache-2.0) license.

## Contents

- [Setup](#setup)
- [Quick start](#quick-start)
- [Project layout](#project-layout)
- [Single-image CLI](#single-image-cli)
- [C++ libraries](#c-libraries)
- [GTK example](#gtk-example)
- [Configuration](#configuration)
- [Parity baselines and consumers](#parity-baselines-and-consumers)
- [Four-way evaluation](#four-way-evaluation-eval)
- [Python dependencies](#python-dependencies)
- [License](#license)

## Setup

**All builds and execution run in Docker.** The host needs Docker, a
compatible NVIDIA driver, and NVIDIA Container Toolkit for GPU workloads.
No host Python packages, CUDA, cuDNN, OpenCV, ONNX Runtime or compiler setup
is required.

The step-by-step instructions, image selection, camera/display handling and
troubleshooting are in **[setup.md](setup.md)**.

## Quick start

Complete [setup.md](setup.md) steps 1–4 first. Then run the demos through
the container wrapper:

```bash
container/build.sh --gtk                     # image + all C++/GTK artifacts
container/build.sh --models --test-image    # official models + sample image
container/build.sh --convert                # tflite -> ONNX, inside Docker

container/run.sh --app --camera 0
container/run.sh --app --video tests/fixtures/clips/pan.mp4
container/run.sh --app --video /path/to/clip.mp4 --far
container/run.sh --app --video clip.mp4 --config myconfig.json
```

Use `--app` for the Python display app. Only `--far` and `--config` are
accepted. GTK and DeepStream commands are in [setup.md](setup.md).

- In the preview window, `q` quits and `space` pauses.
- `--camera` takes priority over `--video` when both are given.
- Without `--far`, the near-range detector (`blaze_face_short_range`) is used.

Videos and `--config` files outside the repository are mounted one file at a
time, read-only, automatically. Other external files are declared explicitly:

```bash
container/run.sh --input /data/labels.json --output /data/out.json \
  --python my_script.py --labels /data/labels.json --out /data/out.json
```

Only arguments that exactly match a declared path are rewritten. Pass
`--input`/`--output` before `--python`, `--tools` or `--eval`. `--python` runs
the app environment, `--tools` the conversion environment, and `--eval` the
four-way evaluation. See `container/run.sh --help` for all modes.

## Project layout

| Path | Contents |
|---|---|
| `main.py` | Python display app entry point (video / camera / `--far`) |
| `config.json` | Shared runtime config: models, thresholds, source, runtime |
| `setup.md` | Docker-only installation, build and execution guide |
| `faceframework/` | Python library: pipeline, overlay, sources, app, config |
| `common/` | `face::common`: shared result, timing and config types, plus the JSON parser |
| `onnxruntime/` | `face::ort`: ONNX Runtime backend library |
| `deepstream/` | `face::ds`: DeepStream backend library |
| `tools/` | C++ CLIs, shared rendering, parity tools, Python model scripts |
| `eval/` | Four-way evaluation: runners, alignment, metrics, report |
| `examples/gtk/` | GTK4 display example (`face_gtk_ort` / `face_gtk_ds`) |
| `third_party/nlohmann/` | Vendored JSON parser (MIT, pinned v3.11.3) |
| `container/` | Unified Docker image, build/run wrappers, model tools and checks |
| `tests/` | Deterministic fixtures, parity baselines, installed consumers |
| `pretrained/` | Downloaded tflite and converted ONNX models (generated) |
| `runs/` | Evaluation outputs (generated, gitignored) |

## Single-image CLI

```bash
container/run.sh --python -m faceframework.face_pipeline \
    --image pretrained/portrait.jpg \
    --out build/annotated.jpg --json build/result.json [--show-check]
```

Model download, conversion and verification scripts are described in
[setup.md, step 4](setup.md#4-models).

## C++ libraries

Two independently installable libraries share one result, timing and config
contract (`common/`, namespace `face`):

| Library | Backend | Sources | CLI | Built in |
|---|---|---|---|---|
| `face::ort` (`onnxruntime/`) | ONNX Runtime, CUDA provider with CPU fallback | Video file or camera | `face_ort_cli` | Project Docker image |
| `face::ds` (`deepstream/`) | DeepStream `nvinfer` (detector primary, landmarker secondary) with custom CUDA preprocessing for the rotated landmark crop | Video file (`live` mode off) or camera (`v4l2src`, `live-source=1`) | `face_ds_cli` | Project Docker image |

Both libraries expose the same lifecycle:

`init()` → `process()` → `configure()` → `request_stop()` → `deinit()`

Every frame result includes:

- Frame identity: `frame_index`, `source_index`, `pts_ns`, processed size.
- The configuration revision that was actually applied.
- The biggest face, or an explicit no-face marker.
- Tri-state stage timings (`runtime.timing`, `runtime.debug_timing`).
- Owned frame pixels, when `runtime.deliver_frames` is enabled.

For an interactive display of the C++ side, use the GTK example. The Python
app (`main.py`) provides an OpenCV preview.

Build and CLI details: [setup.md, step 6](setup.md#6-build-and-run-the-c-backends).
The host-side wrapper starts a container for either backend.

### CLI options

Both CLIs accept:

| Option | Purpose |
|---|---|
| `--config PATH` | Config file |
| `--video PATH` / `--camera INDEX` | Source |
| `--detector near\|far` | Detector variant |
| `--min-score F`, `--nms-iou F` | Thresholds |
| `--gpu-id N` | CUDA device |
| `--max-frames N` | Stop after N frames |
| `--timing`, `--debug-timing` | Stage timings |
| `--deliver-frames` | Return owned frame pixels |
| `--json PATH` + `--sample-every N` | Parity-baseline records |

The DeepStream CLI adds `--output-width`, `--output-height`, `--no-rotate` and
`--preprocess-lib PATH`.

## GTK example

`examples/gtk/` builds two binaries that share one UI module:

- `face_gtk_ort` links `face::ort`.
- `face_gtk_ds` links `face::ds`.

The backend is chosen at build time. `gtk.backend` in the config must match the
binary (`"ort"` or `"ds"`); otherwise the app exits with a clear error.

Ready-to-use configs: `config.gtk-ort.json` and `config.gtk-ds.json`. Each sets
only `gtk.backend`. Everything else comes from the shared defaults, and paths
resolve against the repo root.

The app always forces:

- `runtime.deliver_frames` on, because annotation needs the pixels.
- `runtime.timing` on, because the exit report needs stage measurements.
  `--no-timing` turns this off, and the report says so.

Build and display setup: [setup.md, step 8](setup.md#8-gtk-example).

### Options

| Option | Purpose |
|---|---|
| `--config PATH` | Config file |
| `--video PATH` / `--camera INDEX` | Source (camera takes priority) |
| `--pace` / `--no-pace` | File playback pacing (default from `source.pace`; cameras always run at device rate) |
| `--min-score F`, `--nms-iou F` | Applied via `configure()` after `init()`; the revision is reported |
| `--max-frames N` | Stop after N frames |
| `--warmup N` | Warm-up frames (default 30 for files, 10 for cameras) |
| `--report PATH` | Write the runtime report as JSON |
| `--no-timing` | Disable stage timing |

### How it works

- One worker thread owns the backend. It runs `init()`, then the paced
  `process()` loop, then `deinit()`, all on that thread.
- Results reach the UI through a single-slot buffer and `g_idle_add`. A newer
  frame overwrites one not yet shown. Dropped frames are counted and kept out
  of the statistics.
- Termination uses one guarded path for every trigger:
  - Ctrl+W, window close or Alt+F4
  - SIGINT or SIGTERM
  - End of stream
  - Backend errors
- On termination, the UI requests a stop and keeps the main loop responsive. It
  waits for the worker's completion callback, which joins the thread, prints
  the report once and quits.
- The shutdown bound is `2 × frame interval + 250 ms` (longer for cameras). If
  the worker is still inside a blocking call (for example a cold TensorRT
  engine build), the app logs an overrun and does not force it.
- The app never joins or tears down from the wrong thread.

### Exit report

The report contains:

- Backend and init time.
- Warm-up summary.
- Steady window. Records are capped at 1024 per phase; truncation is labeled.
- Stage table (tri-state).
- Throughput split:
  - Playback fps: measured over the paced wall span.
  - `process()` call rate.
  - Processing capacity: 1000 / observed `active` p50.

Paced and saturated numbers are never equated. Under pacing, observed `active`
includes pacing jitter and upstream backpressure.

## Configuration

`config.json` is shared by the Python app and both C++ backends.

- Relative paths resolve against the config file's directory, not the
  caller's working directory. A copied config can resolve its models under
  a different directory; use an explicit path or adjust the copy.
- `models.*` resolve against `pretrained_dir`.
- Legacy keys are migrated automatically. The new key wins and a warning is printed.

| Legacy key | Current key |
|---|---|
| `video.fallback_fps` | `source.fallback_fps` |
| `camera.fps` | `source.camera_fps` |
| `deepstream.timing_max_age_frames` | `deepstream.inflight_max_age_frames` |

`faceframework/config.py` and `common/src/config.cpp` implement the same rules.
`tools/check_config_parity.py` checks that they agree.

## Parity baselines and consumers

- `tests/fixtures/make_clips.py` generates deterministic clips from
  `pretrained/portrait.jpg`: pan, rotate, scale, no-face, multi-face,
  first-frame-face and one-frame-face.
- `tests/baselines/` holds the pre-restructure capture JSONs and the measured
  DeepStream noise floor.
- `tools/compare_baseline.py` checks the restructured CLIs against the
  baselines. Tolerances: exact face counts, 1e-2 px for geometry, 1e-3 for scores.
- `tests/consumer/` builds small programs against the installed prefix via
  `find_package(face_ort)` and `find_package(face_ds)`. They exercise the
  lifecycle, configuration boundaries, timing states, frame delivery,
  cancellation and plugin discovery.

## Four-way evaluation (`eval/`)

Compares four implementations of the same pipeline against native MediaPipe:

| Approach | Implementation | Environment |
|---|---|---|
| `py_mp` | `mediapipe.tasks.vision.FaceLandmarker` (VIDEO mode, reference) | `/opt/face-app` venv in the image |
| `py_ort` | `faceframework.pipeline.BiggestFacePipeline` | `/opt/face-app` venv in the image |
| `cpp_ort` | `face::ort` via `eval_runner_ort` | Project image |
| `cpp_ds` | `face::ds` via `eval_runner_ds` | Project image |

All four approaches run in the same project container. The orchestrator
launches their processes directly; no nested Docker is needed. Image setup:
[setup.md, steps 3–4](setup.md#3-build-the-container-image).

### Run it

```bash
container/run.sh --eval --config eval/configs/eval.json --video clip.mp4 \
    --approaches py_mp,py_ort,cpp_ort,cpp_ds --warmup 30 [--verify-frames]
```

### Outputs

Written to `runs/<run_id>/`:

| File | Content |
|---|---|
| `<approach>.jsonl` | Accuracy records: header line + one record per frame |
| `<approach>.frames.jsonl` | Frame manifest (the alignment source) |
| `<approach>.timing.json` | Bounded FIFO timing summary |
| `*.log` | Per-run logs |
| `summary.json`, `summary.md` | Report |

A failing backend does not stop the others. Its log tail appears in the report.

### How the comparison works

```mermaid
flowchart LR
    V[Source video] --> R[py_mp reference]
    V --> A[py_ort]
    V --> B[cpp_ort]
    V --> C[cpp_ds]
    R --> M[Manifests]
    A --> M
    B --> M
    C --> M
    M --> AL[Alignment by PTS + content]
    AL --> ME[Metrics over common frames]
    ME --> S[summary.json / summary.md]
```

- **Statistics live outside the libraries.** `face::eval_fifo`
  (`eval/include/face_eval/fifo.hpp`, mirrored by `eval/collector.py`) keeps at
  most 1024 records per phase: warm-up and steady state separately.
  - Latency percentiles come from the FIFO.
  - Throughput comes from the full steady wall span.
  - The accuracy JSONL has no timing fields, so the cap is never bypassed.
- **Alignment is explicit.**
  - Pairing uses absolute source PTS, never per-run normalization. The gate is
    half the local reference interval, so variable frame rate works.
  - Runs with repeated, decreasing or missing timestamps are `pts_unreliable`.
  - Timestamp matches that imply cross-order `source_index` are
    `alignment_ambiguous`.
  - Fallback pairs need content confirmation under `--verify-frames`, or they
    are `alignment_unverified`. Confirmation uses a 64-bit dHash, mean RGB and a
    channel histogram, and is bit-identical between C++ and Python for 3- and
    4-byte pixels.
  - PTS gaps are `missing`.
  - Content confirmation applies only when timestamps are unavailable or
    unreliable. With two trustworthy timestamp sets, the PTS gate decides: a
    mismatch is `missing`, never a content pair across time-shifted frames.
  - Nothing is paired silently.
- **Content is verified on every comparable pair.**
  - With `--verify-frames`, every pair with fingerprints and equal processed
    size is compared, not only fallback pairs.
  - The report shows dHash Hamming distance, mean-RGB and histogram differences.
  - A run with a gross mismatch has its geometry excluded.
  - `buffer_stable` reports whether delivered buffers stayed unchanged. A
    `false` is a contract violation and adds a caveat.
- **Matching is like-for-like.**
  - A box is derived from the 478 landmarks (min/max x and y).
  - Two boxes match when IoU ≥ 0.3, or when the centroid lies within 0.25× the
    reference inter-ocular distance (landmarks 33 and 263).
  - Failures are reported as `different_face`. Presence disagreements are
    reported as one-sided counts.
  - MediaPipe's null score, presence, keypoints and box stay null, never 0.
  - Landmark error is 2D only, because z is normalized differently across stacks.
- **Timing is reported honestly.**
  - MediaPipe reports only the overall `detect_for_video` call.
  - `total` spans are not comparable across backends: ORT starts at the source
    read, DeepStream at mux output. Span definitions print with the report tables.
  - DeepStream `active` is labeled *observed*, because it can include upstream
    backpressure. `--slow-consumer-ms N` demonstrates the effect.
- **Delivery stays out of benchmarks.**
  - Main runs force `runtime.deliver_frames` off.
  - Only `--verify-frames` turns it on.
  - A failed verification run excludes that approach's accuracy. The evaluation
    never falls back to unverified pairing.
- **Geometry metrics use a common set of frames.** They are computed over the
  coverage intersection of all compared approaches, so every approach is scored
  on the same reference frames.
- **Geometry requires matching size.** The orchestrator pins the DeepStream
  output size to the source. A run whose processed size differs is labeled
  `scaled` and excluded from geometry metrics. Its timing is still reported.

### Configuration and tests

- `eval/configs/eval.json` holds the container launch configuration, the
  four runner environments, alignment tolerances, matching thresholds and
  verification thresholds.
- `eval/selftest.py` covers alignment, metrics and collector logic with
  synthetic frames:

  ```bash
  container/test.sh --quick
  ```

  This also runs the config-parity check and builds the installed-library
  consumers inside Docker.

## Python dependencies

- `requirements.txt`: the minimum packages to **run** the framework:
  `onnxruntime-gpu`, `numpy` and full `opencv-python`. The full OpenCV build
  provides the Qt-based `cv2.imshow` preview.
- `requirements-dev.txt`: the bootstrap/verification stack
  (`tensorflow-cpu`, `tf2onnx`, `onnx`). It includes `requirements.txt`.
  Heavy imports are lazy, so a normal run never loads TensorFlow.
- `container/requirements-app.txt`: the pinned application/MediaPipe image
  environment. Keep the ORT/OpenCV/NumPy versions in sync with
  `requirements.txt`.
- `container/requirements-convert.txt`: the separate model-conversion
  environment. TensorFlow is not installed into the app environment.

These files describe what the **image** installs. The host does not need
them installed. The wrapper's `--python`, `--app` and `--eval` commands use
the image's interpreter paths.

## License

MIT. See [LICENSE](LICENSE).
