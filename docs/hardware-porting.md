# Adapting to other NVIDIA hardware

The example targets Linux x86-64, RTX 3060, driver `590.48.01`, and DeepStream
9.0. Other platforms are not validated. They may need changes to the image,
dependencies, or runtime settings.

Installation cannot be fully automated across platforms. Check NVIDIA's
[DeepStream compatibility guide](https://docs.nvidia.com/metropolis/deepstream/9.0/text/DS_Installation.html)
and [container guide](https://docs.nvidia.com/metropolis/deepstream/9.0/text/DS_docker_containers.html)
for the target platform and SDK release.

See the [Jetson AGX Orin example](jetson-orin.md) for a worked port to JetPack
6.2.2 and DeepStream 7.1.

```mermaid
flowchart LR
    A[Identify hardware and driver] --> B[Choose compatible SDK and image]
    B --> C[Adapt project settings]
    C --> D[Isolate caches and build]
    D --> E[Run and evaluate]
```

## Choose the stack

1. Identify the GPU, architecture, OS, and driver. Check NVIDIA's compatibility
   requirements for the intended DeepStream release.
2. Choose a DeepStream container. Check its CUDA, cuDNN, TensorRT, GStreamer,
   and OS versions against the host driver.
3. Check ONNX Runtime, MediaPipe, OpenCV, and other packages for the target
   architecture. Some may require replacement or a source build.
4. Keep build outputs and TensorRT caches separate from other hardware and SDK
   combinations. A separate checkout is one option.

- Host CUDA is separate from the container's CUDA stack.
- Another compatible x86-64 GPU may work without script changes, but still needs
  validation.
- Jetson and other ARM targets need a platform-specific review. The
  multi-architecture base does not make this x86-64 build recipe portable.

## Review project settings

| Location | Check |
|---|---|
| `container/common.sh` | `DS_VERSION`, `ALL_BASE_IMAGE`, `ALL_BASE_IMAGE_ID`, `DS_CUDA_SERIES`, GPU and device forwarding. |
| `container/Dockerfile.all` | OS/architecture guards, CUDA packages, ORT archive and checksum, OpenCV and library paths. |
| `container/requirements-app.txt`, `requirements.txt` | Package versions and target availability. Keep host and container environments separate. |
| `backends/deepstream/CMakeLists.txt` | DeepStream, CUDA, NVRTC, architecture-specific and runtime library paths. |
| `backends/deepstream/src/` | Element and config compatibility, memory handling, and the NVRTC/CUDA preprocessing plugin. |
| `container/run.sh` | GPU, display, and device forwarding. |

After choosing a base image:

1. Inspect its ID: `docker image inspect <base-image> --format '{{.Id}}'`.
2. Deliberately update the expected ID in `container/common.sh`.
3. Rebuild with `container/build.sh --force --gtk`.

`FACE_ALL_IMAGE` changes the project image tag only. It does not select a base
or make the recipe portable.

The example uses CUDA 13.1 development packages, cuDNN 9, and a
checksum-verified C++ ONNX Runtime CUDA 13 archive. Check the target image and
package compatibility; do not assume these versions apply.

## Isolate engine caches

- TensorRT engines are generated beside the ONNX models.
- Cache names do not identify the GPU. Engines from another GPU or stack may
  be unsuitable.
- Use a separate model directory or checkout. Do not delete existing engines,
  fingerprint sidecars, or per-instance directories without checking first.
- Isolate caches before changing stacks. The backend automatically removes and
  rebuilds engines when its model or DeepStream/TensorRT fingerprint changes.

## Validate the target

1. Confirm Docker sees the intended GPU and driver.
2. Build and prepare models using [setup](setup.md).
3. Run DeepStream on a known video. The first run may build engines.
4. Run [evaluation](evaluation.md). Inspect failures, alignment, accuracy, and
   timing; compare with a known baseline if available.
5. Validate camera and display paths separately if needed.

Successful startup alone does not establish accuracy or performance.
