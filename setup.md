# Setup guide

Build and run the C++ libraries, GTK examples, Python demos and
four-way evaluation inside Docker. Model download and ONNX conversion run on the host in `.venv`.
For the framework and evaluation methodology, see the [README](README.md).

No host Python environment, CUDA toolkit, cuDNN, OpenCV, ONNX Runtime,
compiler or CMake installation is needed. The host needs:

- Docker Engine with permission to use its daemon.
- An NVIDIA GPU with NVIDIA driver 590.48.01 (the supported driver).
- NVIDIA Container Toolkit.
- An X11 or Wayland display for preview windows.
- Internet access for the initial model/image downloads.

## Contents

- [1. Prepare the host](#1-prepare-the-host)
- [2. Clone the repository](#2-clone-the-repository)
- [3. Build the container image](#3-build-the-container-image)
- [4. Prepare the models](#4-prepare-the-models)
- [5. Run the Python demo](#5-run-the-python-demo)
- [6. Run the C++ backends](#6-run-the-c-backends)
- [7. Run the GTK examples](#7-run-the-gtk-examples)
- [8. Run the four-way evaluation](#8-run-the-four-way-evaluation)
- [9. Check the installation](#9-check-the-installation)
- [External files, cameras and GPUs](#external-files-cameras-and-gpus)
- [Adapting to another NVIDIA platform](#adapting-to-another-nvidia-platform)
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

Supported versions. Other drivers and DeepStream versions are not supported.

| Component | Supported |
|---|---|
| Platform | Linux x86-64, NVIDIA GeForce RTX 3060 (the built-in target) |
| NVIDIA driver | `590.48.01` (check with `nvidia-smi`) |
| DeepStream | `9.0`, image `faceframework-all:ds9.0` from `nvcr.io/nvidia/deepstream:9.0-samples-multiarch` |
| NVIDIA docs | <https://archive.docs.nvidia.com/metropolis/deepstream/9.0/text/DS_Installation.html> |

The wrapper selects this base itself and does not check the driver. Make sure
`nvidia-smi` reports 590.48.01 before you build.

## 2. Clone the repository

```bash
git clone <repository-url>
cd <repository>
```

Commands below run from the repository root. Generated artifacts stay inside
it: `pretrained/`, `build/`, `build-*/` and `runs/` are ignored by Git.

## 3. Build the container image

```bash
container/build.sh --gtk
```

This pulls and checks the pinned DeepStream 9.0 base, builds
`faceframework-all:ds9.0`, and compiles the C++ libraries, evaluation
runners and GTK binaries inside that image. The same image runs everything.

| Command | Purpose |
|---|---|
| `container/build.sh --backend ort` | Build only the ORT backend |
| `container/build.sh --backend ds` | Build only the DeepStream backend |
| `container/build.sh --gtk` | Also build both GTK binaries |
| `container/build.sh --force` | Rebuild the image even if it exists. Required after changing `container/Dockerfile.all` or the requirements files |
| `container/build.sh --clean` | Remove the selected backends' build trees first |

Installs go to `build/install-ort` and `build/install-ds`. `build/install`
combines the selected backends for the installed-consumer contract. GTK binaries
go to `build/install-gtk/bin`.

## 4. Prepare the models

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
container/build.sh --models
container/build.sh --convert
.venv/bin/python -m tools.verify_parity
```

- `.venv` is the host virtualenv. `requirements.txt` is its only requirements
  file.
- `--models` downloads the official detectors, the task bundle and the
  extracted landmark model into `pretrained/`.
- `--convert` converts the tflite files to ONNX on the host. Existing ONNX
  files are kept; `.venv/bin/python -m tools.convert_to_onnx --force` rebuilds
  them.
- `tools.verify_parity` checks ONNX against tflite on CPU. The expected fp16
  tolerances are documented in the README.

Models are shared by all approaches and do not depend on the CUDA version.

## 5. Run the Python demo

```bash
container/run.sh --app --video clip.mp4
container/run.sh --app --camera 0
```

`clip.mp4` is any video file.

`--app` runs `main.py`. Only `--far` and `--config PATH` are accepted after it.
Use `--far` for faces beyond about two metres. In the preview, `q` quits and
`space` pauses. The preview needs a display.

`--python` runs the app environment (`/opt/face-app`). Arguments after it are
passed through unchanged.

## 6. Run the C++ backends headless

There is no standalone command-line program for the C++ backends. Use:

- `container/run.sh --eval` runs them with stage timing and accuracy records
  (step 8).
- The GTK example (step 7) shows them on screen.

## 7. Run the GTK examples

```bash
container/run.sh --gtk --backend ort --video clip.mp4
container/run.sh --gtk --backend ds --video clip.mp4
```

The wrapper selects `build/install-gtk/bin/face_gtk_<backend>` and its
matching `config/config.gtk-<backend>.ini`. It forwards the X11 socket or the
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
container/run.sh --eval --config eval/eval.json \
  --video clip.mp4 \
  --approaches py_ort,cpp_ort,cpp_ds --warmup 30 --verify-frames
```

The image contains the MediaPipe reference, the Python ORT environment and both
C++ runners. The orchestrator launches the four approaches as separate
processes inside the same container. It does not start Docker from inside
Docker. `--runs-dir` must be inside the repository, because the container
writes there.

Reports are written to `runs/<run_id>/summary.json` and `summary.md`.
See the [evaluation section](README.md#four-way-evaluation-eval) for timing
and alignment semantics.

## External files, cameras and GPUs

### Videos and other files

Inside the repository, pass paths directly. A video or `--config` file outside
the repository is mounted read-only, one file at a time, automatically.

```bash
container/run.sh --gtk --backend ort --video /path/to/clip.mp4
```

- `--input PATH` maps one file read-only. `--output PATH` maps one file
  writable; it is created if missing, and its directory must already exist.
- Only arguments that exactly match a declared path are rewritten. Declare
  options before `--python` or `--eval`.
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

## Adapting to another NVIDIA platform

The scripts only support the built-in target: Linux x86-64, RTX 3060, driver
590.48.01 and the DeepStream 9.0 image. They do not detect other hardware. To
run elsewhere, change the values below and verify the result.

| Your change | What to edit | Notes |
|---|---|---|
| Another GPU, same driver and image | Nothing | TensorRT engines are built per GPU, but the cache key does not include the GPU model. Delete `pretrained/*.engine` and `*.model-fingerprint` once after a GPU change. |
| Another driver, CUDA series or DeepStream base | `container/common.sh`: `ALL_BASE_IMAGE`, `ALL_BASE_IMAGE_ID`, `DS_CUDA_SERIES`. `container/Dockerfile.all`: `ORT_URL` and `ORT_SHA256` (the ORT CUDA build must match the base), and the OS guard. `backends/deepstream/CMakeLists.txt`: `DS_ROOT` and CUDA paths if they differ. | The wrapper does not check the driver. Check `nvidia-smi` yourself and confirm the base's driver requirements. |
| Another project image | `FACE_ALL_IMAGE` (environment variable) | Sets the image tag only. The base and Dockerfile are unchanged, so the built-in image is kept. |
| Jetson or another aarch64 system | Not supported | Needs its own JetPack-based base, an aarch64 ORT build, and a review of the `nvinfer` configs. Treat it as a new port. |

Steps for a port:

1. Use a separate checkout or worktree. `pretrained/`, `build/` and engine
   caches are per checkout.
2. Edit the rows above. Keep the base, CUDA series and ORT archive consistent.
   To get `ALL_BASE_IMAGE_ID` for a new base, run
   `docker image inspect <base> --format '{{.Id}}'` after pulling it.
3. Run `container/build.sh --force --gtk`, then `--models` and
   `--convert`, as in steps 3–4.

## Dependency selection and troubleshooting

### Where CUDA and ONNX Runtime come from

- **DeepStream/CUDA/TensorRT/cuDNN:** the pinned NVIDIA DeepStream 9.0 samples
  image (CUDA 13.1 development packages, cuDNN 9).
- **C++ ONNX Runtime:** the official GitHub 1.30.0 CUDA 13 archive, downloaded
  during the image build and checked against its published SHA-256 digest.
- **Python ONNX Runtime (app):** `onnxruntime-gpu==1.32.0` in `/opt/face-app`.
  Its package metadata targets CUDA 13. It bundles no CUDA libraries and uses
  the image's CUDA 13.1 runtime and cuDNN 9.
- **OpenCV:** MediaPipe's `opencv-contrib-python` is installed without its
  dependency graph, then the pinned full `opencv-python` is force-reinstalled.
  The build asserts that the preview build reports a GUI toolkit.

Do not treat the host's CUDA version as the version inside the container, and
do not mix ORT wheels or archives between environments.

### Common failures

- **Docker permission denied:** configure Docker's user group or run through
  your system's approved Docker access workflow.
- **Base image unavailable:** check network access to NVIDIA NGC (`nvcr.io`).
  The base image's content address is checked before a build. A reused project
  image is not re-checked; use `--force` after changing the base.
- **GPU not visible:** check the host driver, NVIDIA Container Toolkit and
  `docker run --gpus all ... nvidia-smi`. Do not install host CUDA first.
- **Display errors:** check `DISPLAY`/`WAYLAND_DISPLAY`, the X11 socket and
  Xauthority cookie. The wrapper forwards these only for display runs.
- **Build artifacts owned by root:** older root-owned artifacts (from before
  host-UID runs) can be removed through the image as root:

  ```bash
  docker run --rm --user 0:0 -v "$PWD:$PWD" -w "$PWD" faceframework-all:ds9.0 \
    rm -rf build build-* runs
  ```

  This removes build outputs and evaluation runs in this checkout. It does not
  remove `pretrained/`.

The host remains responsible only for Docker, the NVIDIA driver and runtime,
and the display and device plumbing. Everything else is built or executed in
Docker.
