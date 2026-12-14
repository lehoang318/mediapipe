# Setup guide: Docker-only workflow

Build and run every part of this project inside Docker: Python demos and
model tools, C++ libraries and CLIs, GTK examples, and four-way evaluation.
For the framework and evaluation methodology, see the [README](README.md).

No host Python environment, CUDA toolkit, cuDNN, OpenCV, ONNX Runtime,
compiler or CMake installation is needed. The host needs:

- Docker Engine with permission to use its daemon.
- An NVIDIA GPU and a compatible NVIDIA driver.
- NVIDIA Container Toolkit.
- An X11 or Wayland display for preview windows.
- Internet access for the initial model/image downloads.

## Contents

- [1. Prepare the host](#1-prepare-the-host)
- [2. Clone the repository](#2-clone-the-repository)
- [3. Build the container image](#3-build-the-container-image)
- [4. Prepare the models and fixtures](#4-prepare-the-models-and-fixtures)
- [5. Run the Python demo](#5-run-the-python-demo)
- [6. Run the C++ backends](#6-run-the-c-backends)
- [7. Run the GTK examples](#7-run-the-gtk-examples)
- [8. Run the four-way evaluation](#8-run-the-four-way-evaluation)
- [9. Check the installation](#9-check-the-installation)
- [External files, cameras and GPUs](#external-files-cameras-and-gpus)
- [Dependency selection and troubleshooting](#dependency-selection-and-troubleshooting)

## 1. Prepare the host

Install Docker and NVIDIA Container Toolkit following your distribution's
instructions:

- [Docker installation](https://docs.docker.com/engine/install/)
- [NVIDIA Container Toolkit installation](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)

Check that Docker can see the GPU:

```bash
docker run --rm --gpus all nvidia/cuda:13.0.1-base-ubuntu24.04 \
  nvidia-smi
```

This downloads a small NVIDIA check image. The project image supplies its own
CUDA runtime, cuDNN and TensorRT; no host CUDA toolkit is needed.

Choose the DeepStream base yourself. The wrapper does not match your driver
automatically, so check the NVIDIA install docs for your GPU and driver first:

| `FACE_DS_VERSION` | Docs minimum driver | NVIDIA install docs |
|---|---|---|
| `9.2` | 595.58.03 | <https://docs.nvidia.com/deepstream/text/DS_Installation.html> |
| `9.0` | 590.48.01 | <https://archive.docs.nvidia.com/metropolis/deepstream/9.0/text/DS_Installation.html> |

Set the version on every wrapper call, or export it once:

```bash
export FACE_DS_VERSION=9.0
```

The wrapper prints your host driver next to the documented minimum. A driver
below the minimum can still fail, as the DeepStream GTK crash on a 590 driver
with the 9.2 base showed.

## 2. Clone the repository

```bash
git clone <repository-url>
cd <repository>
```

Commands below run from the repository root. Generated artifacts stay inside
it: `pretrained/`, `build/`, `build-*/` and `runs/` are ignored by Git.

## 3. Build the container image

```bash
FACE_DS_VERSION=9.0 container/build.sh --gtk
```

This pulls and checks the pinned DeepStream base, builds
`faceframework-all:latest`, and compiles the C++ libraries, CLIs, evaluation
runners and GTK binaries inside that image. The same image runs everything.

| Command | Purpose |
|---|---|
| `container/build.sh --backend ort` | Build only the ORT backend and its tools |
| `container/build.sh --backend ds` | Build only the DeepStream backend and its tools |
| `container/build.sh --gtk` | Also build both GTK binaries |
| `container/build.sh --force` | Rebuild the image even if it exists |
| `container/build.sh --clean` | Remove previous build directories first |

Installs go to `build/install-ort` and `build/install-ds`. `build/install`
combines the selected backends for the CLI and consumer contract. GTK binaries
go to `build/install-gtk/bin`.

The GPU smoke test runs at the end of the build only when models are already
present. On a fresh checkout it is skipped, and `container/test.sh` runs it
after step 4.

## 4. Prepare the models and fixtures

```bash
container/build.sh --models --test-image
container/build.sh --convert
container/run.sh --tools -m tools.verify_parity
container/run.sh --python tests/fixtures/make_clips.py
container/test.sh
```

- `--models --test-image` downloads the official detectors, the task bundle,
  the extracted landmark model and `portrait.jpg`.
- `--convert` converts the tflite files to ONNX in the conversion environment.
- `--tools -m tools.verify_parity` checks ONNX against tflite on CPU. It runs in
  the conversion environment, which has TensorFlow and a CPU ONNX Runtime. The
  expected fp16 tolerances are documented in the README.
- `make_clips.py` writes the deterministic test clips used in the examples
  below (`tests/fixtures/clips/`, ignored by Git).
- `container/test.sh` runs the repository checks and the GPU readiness check.
  It needs a GPU and the prepared models.

Models are shared by all approaches and do not depend on the CUDA version.

## 5. Run the Python demo

```bash
container/run.sh --app --video tests/fixtures/clips/pan.mp4
container/run.sh --app --camera 0
```

`--app` runs `main.py`. Only `--far` and `--config PATH` are accepted after it.
Use `--far` for faces beyond about two metres. In the preview, `q` quits and
`space` pauses. The preview needs a display.

For a single image:

```bash
container/run.sh --python -m faceframework.face_pipeline \
  --image pretrained/portrait.jpg \
  --out build/annotated.jpg --json build/result.json --show-check
```

`--python` runs the app environment (`/opt/face-app`). Arguments after it are
passed through unchanged.

## 6. Run the C++ backends

The build in step 3 compiled both CLIs. Run them with:

```bash
container/run.sh --backend ort --video tests/fixtures/clips/pan.mp4 --timing
container/run.sh --backend ds --video tests/fixtures/clips/pan.mp4 --timing
```

`--cli PATH` selects another binary inside the repository. Other options are
forwarded unchanged to the CLI.

## 7. Run the GTK examples

```bash
container/run.sh --gtk --backend ort --video tests/fixtures/clips/pan.mp4
container/run.sh --gtk --backend ds --video tests/fixtures/clips/pan.mp4
```

The wrapper selects `build/install-gtk/bin/face_gtk_<backend>` and its
matching `config.gtk-<backend>.json`. It forwards the X11 socket or the
Wayland socket. Both can be present. With no display it fails with a clear
error.

The DS run starts through `container/gtk_ds_launch.sh`. It preloads NVIDIA's
`libnvds_lljpeg.so` into the app only, because GTK loads the system libjpeg and
breaks DeepStream's MJPEG decoding (for example `raw.avi`). The GStreamer
plugin scanner runs without the preload.

The app forces frame delivery and stage timing. Its exit report separates
paced playback from processing capacity. Camera support is described below.

## 8. Run the four-way evaluation

```bash
container/run.sh --eval --config eval/configs/eval.json \
  --video tests/fixtures/clips/pan.mp4 \
  --approaches py_mp,py_ort,cpp_ort,cpp_ds --warmup 30 --verify-frames
```

The image contains the MediaPipe reference, the Python ORT environment and both
C++ runners. The orchestrator launches the four approaches as separate
processes inside the same container. It does not start Docker from inside
Docker. `--runs-dir` must be inside the repository, because the container
writes there.

Reports are written to `runs/<run_id>/summary.json` and `summary.md`.
See the [evaluation section](README.md#four-way-evaluation-eval) for timing
and alignment semantics.

## 9. Check the installation

```bash
container/test.sh          # repository checks, GPU readiness, consumers
container/test.sh --quick  # skips the CLI and runner --help checks
```

`test.sh` runs `eval.selftest`, the config parity check, real CUDA inference
in the app environment and in C++, and builds the installed-library consumers
for each backend that was built.

## External files, cameras and GPUs

### Videos and other files

Inside the repository, pass paths directly. A video or `--config` file outside
the repository is mounted read-only, one file at a time, automatically.
Any other external file is declared explicitly:

```bash
container/run.sh --backend ort --video /path/to/clip.mp4 --timing
container/run.sh --input /data/labels.json --output /data/out.json \
  --python my_script.py --labels /data/labels.json --out /data/out.json
```

- `--input PATH` maps one file read-only. `--output PATH` maps one file
  writable; it is created if missing, and its directory must already exist.
- Only arguments that exactly match a declared path are rewritten. Declare
  options before `--python`, `--tools` or `--eval`.
- Directories are never mounted, and the Docker socket is never mounted.
- The repository is mounted at its host path, so repository paths are the same
  inside and outside the container.
- Relative paths resolve against the caller's directory when it is inside the
  repository. Otherwise use absolute paths.

### Cameras

```bash
container/run.sh --app --camera 0
container/run.sh --gtk --backend ds --camera 0
```

The wrapper checks `/dev/videoN` and forwards that device (adding the host's
`video` group). The index inside the container is the host index supplied on
the command line. Camera support depends on the host driver and device
permissions; no physical camera was available during the Docker workflow
verification.

### GPU selection

- Default: detect the host GPU and pass `--gpus all` when available.
- `--gpu=1`: require a visible host GPU.
- `--gpu=0`: explicit CPU-only ORT run. This is not a GPU performance
  measurement and does not make DeepStream CPU-capable.
- ORT's normal configuration can also fall back to CPU. Check the provider
  recorded in results and reports rather than assuming a successful exit means
  CUDA ran.

## Dependency selection and troubleshooting

### Where CUDA and ONNX Runtime come from

- **DeepStream/CUDA/TensorRT/cuDNN:** the pinned NVIDIA DeepStream samples image
  (CUDA 13.2, cuDNN 9).
- **C++ ONNX Runtime:** the official GitHub 1.30.0 CUDA 13 archive, downloaded
  during the image build and checked against its published SHA-256 digest.
- **Python ONNX Runtime (app):** `onnxruntime-gpu==1.32.0` in `/opt/face-app`.
  Its package metadata targets CUDA 13. It bundles no CUDA libraries and uses
  the image's CUDA 13.2 runtime and cuDNN 9. The smoke test verifies it.
- **Conversion and parity:** `/opt/face-convert` holds TensorFlow, tf2onnx and
  a CPU-only ONNX Runtime. It never shares an environment with the GPU runtime.
- **OpenCV:** MediaPipe's `opencv-contrib-python` is installed without its
  dependency graph, then the pinned full `opencv-python` is force-reinstalled.
  The build asserts that the preview build reports a GUI toolkit.

Do not treat the host's CUDA version as the version inside the container, and
do not mix ORT wheels or archives between environments. The GPU readiness check
(`container/smoke_test.py`) runs real inference in both the app Python
environment and C++. Provider registration alone is not sufficient.

### Common failures

- **Docker permission denied:** configure Docker's user group or run through
  your system's approved Docker access workflow.
- **Base image unavailable:** check GHCR access and network connectivity.
  The base image's content address is checked before the build.
- **GPU not visible:** check the host driver, NVIDIA Container Toolkit and
  `docker run --gpus all ... nvidia-smi`. Do not install host CUDA first.
- **Display errors:** check `DISPLAY`/`WAYLAND_DISPLAY`, the X11 socket and
  Xauthority cookie. The wrapper forwards these only for display runs.
- **Build artifacts owned by root:** older root-owned artifacts (from before
  host-UID runs) can be removed through the image as root:

  ```bash
  docker run --rm --user 0:0 -v "$PWD:$PWD" -w "$PWD" faceframework-all:latest \
    rm -rf build build-* runs
  ```

  This removes build outputs and evaluation runs in this checkout. It does not
  remove `pretrained/` or `tests/fixtures/clips/`.

The host remains responsible only for Docker, the NVIDIA driver and runtime,
and the display and device plumbing. Everything else is built or executed in
Docker.
