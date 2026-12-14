# Setup and usage

The example targets Linux x86-64, an RTX 3060, driver `590.48.01`, and
DeepStream 9.0. For other platforms, see [hardware porting](hardware-porting.md).

```mermaid
flowchart LR
    P[Prerequisites] --> B[Build Docker image and C++]
    P --> V[Create host virtualenv]
    V --> M[Download and convert models]
    B --> R[Run example or evaluation]
    M --> R
```

## Prerequisites

- Docker Engine and permission to use its daemon.
- NVIDIA driver and [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).
- Host Python with `venv` support.
- Internet access for images, dependencies, and models.
- X11 or Wayland for GTK or Python previews. Evaluation is headless.

Use the [Docker](https://docs.docker.com/engine/install/) and
[DeepStream](https://docs.nvidia.com/metropolis/deepstream/9.0/text/DS_Installation.html)
guides for host-specific installation. The project image supplies CUDA, cuDNN,
TensorRT, OpenCV, ONNX Runtime, and C++ build tools.

Check the driver and Docker GPU access:

```bash
nvidia-smi
docker run --rm --gpus all nvidia/cuda:13.0.1-base-ubuntu24.04 nvidia-smi
```

- The Docker check may download an image. It checks GPU forwarding only.
- The project's DeepStream 9.0 image uses CUDA 13.1.
- Scripts report visible GPUs but do not enforce a driver version.

## Build the project

Run from the repository root:

```bash
container/build.sh --gtk
```

- Builds `faceframework-all:ds9.0` from the pinned DeepStream 9.0 base.
- Builds both C++ backends, evaluation runners, and GTK examples in Docker.
- Uses the same image for builds and runs.

| Build option | Effect |
|---|---|
| `--backend ort` or `--backend ds` | Build one backend; the image still uses DeepStream. |
| `--gtk` | Also build GTK binaries. |
| `--force` | Rebuild the image after recipe or requirements changes. |
| `--clean` | Remove the selected backend build trees first. |

Backend installs use `build/install-ort` and `build/install-ds`. The selected
installs are combined in `build/install`; GTK binaries use `build/install-gtk/bin`.
A single-backend build replaces the combined install. Rebuild both for a
four-way evaluation.

## Prepare the models

Create the host virtual environment and prepare the MediaPipe models:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
container/build.sh --models
container/build.sh --convert
```

- Models are stored in `pretrained/`. The landmark model comes from the task bundle.
- Download and conversion skip existing files. The app does not prepare models.
- To reconvert deliberately, run `.venv/bin/python -m tools.convert_to_onnx --force`.

Optional: compare the TFLite and ONNX models on CPU:

```bash
.venv/bin/python -m tools.verify_parity
```

Source weights use fp16. Default absolute tolerances are `1e-4` for detectors
and `1e-3` for the landmarker.

## Run GTK

DeepStream:

```bash
container/run.sh --gtk --backend ds --video /path/to/clip.mp4
```

C++ ONNX Runtime:

```bash
container/run.sh --gtk --backend ort --video /path/to/clip.mp4
```

- The first DeepStream run may build TensorRT engine caches.
- Close the window, press Ctrl+W, or send Ctrl+C to stop.
- The UI remains responsive during shutdown. A blocking SDK call or engine
  build can delay exit.
- The exit report separates paced playback throughput from estimated capacity.
  Its `active` time is observed wall time, not GPU kernel time.
- The DeepStream launcher preloads NVIDIA's `libnvds_lljpeg.so` to avoid an
  MJPEG/libjpeg conflict. It does not preload the GStreamer plugin scanner.

Useful options: `--pace`, `--no-pace`, `--min-score`, `--nms-iou`,
`--max-frames`, `--warmup`, `--report`, and `--no-timing`. Frame delivery and
timing are enabled for display; `--no-timing` disables stage timing.

## Other run modes

Python ONNX Runtime preview:

```bash
container/run.sh --app --video /path/to/clip.mp4
```

- Press `q` to quit or space to pause.
- Add `--far` for the far-range detector.
- `--app` accepts `--far` and `--config` in addition to source options.

Headless evaluation:

```bash
container/run.sh --eval --video /path/to/clip.mp4 \
  --approaches py_ort,cpp_ort,cpp_ds --warmup 30 --verify-frames
```

Results go to `runs/<run_id>/`. See [evaluation](evaluation.md) for details.
The C++ backends use evaluation runners; there is no standalone backend CLI.

## Configuration

- `config/config.ini`: shared runtime config for the Python app and C++ consumers.
- `config/config.gtk-ds.ini` and `config/config.gtk-ort.ini`: select the GTK
  backend and set `models.pretrained_dir = ../pretrained`.
- Each config is merged over built-in defaults, not over another config file.
- A custom GTK config must set `backend = ds` or `backend = ort` in its `[gtk]`
  section. The value must match the binary.

INI files use `[section]` headers and `key = value` lines:

- Comments occupy a whole line and start with `#` or `;`.
- Booleans are `true` or `false`; lists are comma-separated.
- Duplicate sections or keys are errors. Unknown keys are ignored.
- Empty values mean unset only for nullable fields.
- Relative paths resolve from the config file's directory. Model filenames
  resolve from `models.pretrained_dir`. Adjust paths when copying a config.

### Files and mounts

- The repository is mounted at its host path. Other directories and the Docker
  socket are not mounted.
- External `--video` and `--config` files are mounted individually, read-only.
  Relative paths in an external config may resolve differently in the container.
- Before `--python` or `--eval`, use `--input PATH` for external read-only files
  and `--output PATH` for writable files. Output parent directories must exist.
- For these flags, only arguments matching declared paths are rewritten.
- Relative CLI paths resolve from the caller's directory inside the repository.
  Otherwise, use absolute paths.

### GPU and camera

- By default, the wrapper passes visible GPUs to Docker. `--gpu=1` requires a GPU.
- `--gpu=0` requests no GPU. Use it only for CPU-capable paths, not DeepStream.
- Put GPU options before `--eval` or `--python`.
- ONNX Runtime may fall back to CPU. Check its provider before comparing timings.
- GTK and Python preview accept either `--video PATH` or `--camera INDEX`.
- Cameras require `/dev/videoN`, device support, and host permissions. Physical
  camera operation has not been verified in the example environment.

See `container/run.sh --help` and `container/build.sh --help` for wrapper modes.

## Troubleshooting

- **Docker permission denied:** check access to the Docker daemon.
- **Base image unavailable or changed:** check `nvcr.io` access. The build checks
  the base image ID and reuses an existing project image unless `--force` is used.
- **GPU unavailable:** check `nvidia-smi`, the driver, Container Toolkit, and
  the Docker GPU check above. Host CUDA is not the first thing to install.
- **Models not found:** check model preparation and `models.pretrained_dir`.
  Resolve the path relative to the config file.
- **Display unavailable:** check `DISPLAY` / `WAYLAND_DISPLAY`, socket access,
  and permissions. Evaluation needs no display.
- **Root-owned artifacts:** identify the affected paths before privileged cleanup.
  Preserve engine caches, per-instance directories, and results unless unneeded.
