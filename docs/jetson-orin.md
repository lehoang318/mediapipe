# Jetson AGX Orin setup example

This porting example targets **Jetson AGX Orin with JetPack 6.2.2**. It is not
validated by this project. No Orin hardware was available for testing. Treat it
as a starting point and validate each step on the target.

It shows how to apply [hardware porting](hardware-porting.md) when the validated
RTX 3060 Docker workflow cannot be reused unchanged.

## Target stack

| Component | Version |
|---|---|
| Board | Jetson AGX Orin (Ampere, SM 87) |
| JetPack / L4T | 6.2.2 / 36.5 |
| OS / kernel | Ubuntu 22.04 / Linux 5.15 |
| CUDA / cuDNN / TensorRT | 12.6.10 / 9.3.0 / 10.3.0 |
| GStreamer / OpenCV | 1.20.3 / 4.8.0 |
| DeepStream | 7.1 (arm64) |

- NVIDIA lists DeepStream 7.1 support for JetPack 6.2.2.
- DeepStream 8.0 and later require newer JetPack releases and do not match
  this target.
- The DeepStream 7.1 compatibility table lists JetPack 6.1 GA. The compute
  stack matches; validate the installation on the board.
- See the [JetPack 6.2.2 page](https://developer.nvidia.com/embedded/jetpack-sdk-622)
  and [DeepStream 7.1 installation guide](https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_Installation.html).

```mermaid
flowchart LR
    A[JetPack 6.2.2] --> B[Install DeepStream 7.1 natively]
    B --> C[Install native build dependencies]
    C --> D[Prepare model files]
    D --> E[Build C++ on Orin]
    E --> F[Run GTK or eval runner]
    F --> G[Validate and package]
```

## Why the x86 Docker flow does not carry over

- `container/Dockerfile.all` enforces `x86_64`, installs Ubuntu 24.04 packages,
  and downloads an x64 CUDA 13 ONNX Runtime archive.
- `container/common.sh` uses dGPU image checks and `--gpus all`. Jetson
  containers use the NVIDIA runtime instead.
- DeepStream 7.1 Jetson containers are deployment-only. Build applications
  natively on Orin, then package them in a derived container if needed.
- The official DeepStream 7.1 container targets JetPack 6.1. Reports indicate
  decoder issues on JetPack 6.2.2 containers. Use the native installation
  first.

## 1. Install JetPack and DeepStream

1. Flash JetPack 6.2.2 (L4T 36.5) or upgrade JetPack 6.2.x as described by
   NVIDIA. Install the SDK components needed for development (CUDA, cuDNN,
   TensorRT, multimedia, container runtime).
2. Install DeepStream 7.1 natively. For example, with the arm64 Debian package
   from the NGC catalog:

```bash
sudo apt install ./deepstream-7.1_7.1.0-1_arm64.deb
sudo ldconfig
```

3. Install the native build dependencies:

```bash
sudo apt update
sudo apt install build-essential cmake pkg-config \
  libgtk-4-dev libopencv-dev libgstreamer1.0-dev \
  libgstreamer-plugins-base1.0-dev gstreamer1.0-libav \
  gstreamer1.0-plugins-good gstreamer1.0-plugins-bad \
  gstreamer1.0-plugins-ugly
```

4. Verify the installation:

```bash
cat /etc/nv_tegra_release
nvcc --version
gst-inspect-1.0 nvinfer
```

- If `nvrtc.h` is missing, install the matching CUDA dev package, such as
  `cuda-nvrtc-dev-12-6`.
- Optionally set the performance mode before measurements:

```bash
sudo nvpmodel -m 0
sudo jetson_clocks
```

## 2. Prepare models

Recommended path:

1. Prepare `pretrained/` on an x86 host using [setup](setup.md#prepare-the-models).
2. Copy only model files to the Orin checkout: `*.onnx` and
   `face_landmarker.task`.
3. Start with a fresh `pretrained/` directory or separate checkout.

- Do not copy TensorRT engines, `.model-fingerprint` sidecars, or
  `pretrained/deepstream/cpp/instance_*` directories. Engine caches are
  target-specific; Orin builds SM 87 engines on first run.
- The host `requirements.txt` and `container/requirements-app.txt` target the
  x86 project environments (Python 3.12 in the image). JetPack 6.2.2 provides
  Python 3.10 on arm64. Review package availability before preparing models or
  running Python code on Orin.

## 3. Build C++ on Orin

Build the DeepStream backend, evaluation runner, and GTK example natively:

```bash
export PATH=/usr/local/cuda/bin:$PATH
cmake -S . -B build-orin -DCMAKE_BUILD_TYPE=Release \
  -DFACE_BUILD_DS=ON -DFACE_BUILD_ORT=OFF \
  -DFACE_BUILD_EVAL=ON -DFACE_BUILD_GTK=ON \
  -DDS_ROOT=/opt/nvidia/deepstream/deepstream-7.1 \
  -DOpenCV_DIR=/usr/lib/aarch64-linux-gnu/cmake/opencv4
cmake --build build-orin -j"$(nproc)"
cmake --install build-orin --prefix build/install
```

- Use `-DFACE_BUILD_GTK=OFF` to skip the GTK example and `-DOpenCV_DIR=...`.
- `backends/deepstream/CMakeLists.txt` contains x86 CUDA path hints, but the
  default `/usr/local/cuda` paths resolve on JetPack. If CMake cannot find the
  CUDA driver library, pass `CUDA_DRIVER_LIB=...` as a cache variable.
- The custom preprocessing plugin compiles its kernel with NVRTC at runtime
  using the detected GPU architecture (SM 87).
- The DeepStream CMake target uses `DS_ROOT` for include and library paths.

Optional ONNX Runtime backend:

- Microsoft does not provide a prebuilt C++ CUDA GPU archive for this
  configuration. Build ONNX Runtime for aarch64 with the CUDA EP against
  JetPack's CUDA 12.6 and cuDNN 9.3, following the
  [ONNX Runtime Jetson instructions](https://onnxruntime.ai/docs/build/eps.html#nvidia-jetson-tx1tx2nanoxavierorinthor).
- Configure with `-DFACE_BUILD_ORT=ON -DORT_ROOT=/path/to/ort` and build the
  ONNX Runtime library for Orin (`sm_87`).
- Python ONNX Runtime and MediaPipe are also needed for the Python side of the
  evaluation; verify arm64/Python 3.10 availability separately.

## 4. Run and validate

Run the DeepStream GTK example on the board:

```bash
./build/install/bin/face_gtk_ds \
  --config config/config.gtk-ds.ini \
  --video /path/to/clip.mp4
```

- Use a display session on the host or forward `DISPLAY` / `WAYLAND_DISPLAY`.
- The first run builds TensorRT engines next to the ONNX files. This may take
  several minutes and is not interruptible.
- Prefer an H.264 clip for initial validation. If MJPEG playback fails with a
  libjpeg conflict, compare with the preload wrapper in
  `container/gtk_ds_launch.sh` and verify the library path on Jetson.

Headless validation with the C++ runner:

```bash
./build/install/bin/eval_runner_ds \
  --config config/config.ini \
  --video /path/to/clip.mp4 \
  --out-dir runs/orin-check \
  --warmup 10 --max-frames 300 --verify-frames
```

- Artifacts are written under `runs/orin-check/`.
- The current four-way evaluation wrapper is tied to the x86 Docker image.
  `eval/run.py` relays host invocations to `container/run.sh`, and
  `eval/eval.json` uses `/opt/face-app/bin/python` and image paths. Port those
  separately before using four-way evaluation on Orin.
- The MediaPipe reference (`py_mp`) always runs in the evaluator and needs a
  working arm64 Python environment.

## Porting checklist

| Item | RTX 3060 example | AGX Orin / JetPack 6.2.2 |
|---|---|---|
| Build environment | Docker, Ubuntu 24.04, x86_64 | Native build on Orin, Ubuntu 22.04 arm64 |
| CUDA / TensorRT | 13.1 / 10.14 | 12.6 / 10.3 |
| DeepStream | 9.0 | 7.1 |
| ONNX Runtime C++ | Prebuilt x64 CUDA 13 archive | Build from source for aarch64 CUDA EP |
| Python environment | Python 3.12 image pins | Python 3.10 arm64; verify packages |
| TensorRT caches | SM 86 x86 engines | Generate SM 87 engines on Orin |
| Runtime wrapper | Docker with `--gpus all` | Native execution |
| Camera | USB V4L2 | USB V4L2; CSI needs Argus/`nvarguscamerasrc` |

For a deployment container, start from
`nvcr.io/nvidia/deepstream:7.1-samples-multiarch`, add the built binaries and
required libraries, and run with `--runtime nvidia`. Mount video/display
devices and validate runtime compatibility on the target.

See [hardware porting](hardware-porting.md) for generic guidance and
[extending](extending.md) for DeepStream stage details.
