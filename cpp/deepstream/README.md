# face_ds: C++ DeepStream library

A C++17 library that runs the MediaPipe face detector and 478-point landmarker
in NVIDIA DeepStream. It is video-backed: `init()` opens a video file,
`process()` returns the next decoded frame's result, and `deinit()` stops the
pipeline.

## Pipeline

```mermaid
flowchart LR
    V[video file] --> D[nvurisrcbin + nvstreammux<br/>1280x720 NVMM]
    D --> DET[nvinfer detector<br/>near 128 or far 192]
    DET --> P[pad probe<br/>decode tensors, weighted NMS,<br/>select largest face]
    P --> ROI[1.5x detector ROI<br/>eye-line rotation angle]
    ROI --> PRE[nvdspreprocess<br/>custom CUDA tensor prep]
    PRE --> LMK[nvinfer landmarker<br/>input-tensor-from-meta]
    LMK --> OUT[box, keypoints,<br/>478 landmarks, scores]
```

Both networks are `nvinfer`/TensorRT models from `pretrained/`. The detector
runs as the primary model; the landmarker is a secondary model. Raw detector
tensors are returned with `output-tensor-meta=1` and decoded in C++.

The landmarker is fed a preprocessed NHWC float tensor: `nvdspreprocess`
supplies the face object's processing surface and the custom
`libface_ds_preprocess.so` samples the rotated 1.5x ROI into the landmarker
input. `input-tensor-from-meta=1` makes `nvinfer` skip its own crop and
normalization. Set `Config::rotate_landmarks = false` (CLI `--no-rotate`) to use
the older axis-aligned square crop and let `nvinfer` preprocess directly.

## API

Headers live in `include/face_ds/`. The CMake target is `face_ds`.

```cpp
#include <face_ds/face_processor.hpp>

#include <iostream>

face_ds::Config cfg;
cfg.video_path = "/path/to/video.avi";
cfg.pretrained_dir = "pretrained";
cfg.detector = face_ds::DetectorVariant::kNearRange;  // or kFarRange
cfg.gpu_id = 0;  // decoder, converters, mux, preprocessing and both models
cfg.rotate_landmarks = true;  // eye-line-aligned landmark crop (default)
// cfg.preprocess_lib_path = "/path/to/libface_ds_preprocess.so";

face_ds::FaceProcessor processor;
if (!processor.init(cfg)) {
  std::cerr << processor.last_error() << "\n";
  return 1;
}

while (true) {
  face_ds::Result result = processor.process();
  if (result.status == face_ds::Status::kEndOfStream) break;
  if (result.status == face_ds::Status::kError) {
    std::cerr << result.error << "\n";
    break;
  }
  if (result.face) {
    // result.face->box = {x, y, w, h} in output_width x output_height pixels
    // result.face->landmarks = 478 {x, y, z} points in full-frame pixels
    // result.face->score / presence = confidence scores
  }
}
processor.deinit();
```

`init(video_path, DetectorVariant)` is a shortcut for the default configuration.
Results are one per decoded frame and keep video order. No-face frames return
`kOk` with an empty `face`. Set `Config::collect_timing = true` to populate
`Result::timing` with per-stage measurements (see
[Performance measurement](#performance-measurement)).

`Config::preprocess_lib_path` may be left empty: the library resolves
`FACE_DS_PREPROCESS_LIB`, then `libface_ds_preprocess.so` next to the executable,
then the build-tree path. A non-empty path (or environment variable) must
exist; it is not silently replaced by a fallback. `Config::landmark_input_name`
defaults to `input_12`, the input layer of the bundled landmarker ONNX model.

## Geometry / limitations

- The input is normalized to `output_width` x `output_height` by `nvstreammux`
  (default 1280x720); all coordinates are in that space.
- The landmark ROI is 1.5x the detector box (`width` and `height` expanded
  independently) rotated by the angle between detector keypoints 0 and 1 (left
  and right eye). This matches MediaPipe's `DetectionsToRectsCalculator` plus
  `RectTransformationCalculator`.
- The ROI is cropped and FIT-scaled into the 256x256 landmarker input with zero
  padding, matching the reference Python/C++ pipeline. FIT-scaling means the
  sampled region is a square of side `max(ROI width, ROI height)` even when the
  ROI itself is not square. Pixels outside the video frame are sampled as
  black; the ROI is not capped or slid inward.
- `nvdspreprocess` still needs an axis-aligned object rectangle. The library
  uses the bounding rectangle of that sampled square, clipped to the frame and
  rounded to even pixels; it selects the unit and provides a 512x512 processed
  crop. The custom kernel maps the exact floating-point rotated region into that
  surface, so the rectangle only affects the intermediate resolution, not
  landmark positioning.
- With `rotate_landmarks = false`, the old path uses an axis-aligned square of
  up to 1.5x the longest side, capped to the frame, and `nvinfer`'s own
  preprocessing. This remains useful for A/B comparison.
- The rotated path is validated on dGPU. It assumes `nvdspreprocess` produces a
  linear CUDA-device RGBA surface (`scaling-pool-memory-type=2`); Jetson
  surface-array memory would need an EGL/CUDA interop path.
- Only the largest detected face is returned.

## Build and run in the DeepStream container

The host does not have the DeepStream plugins or development headers. Build and
run inside the provided `faceframework-ds` image (DeepStream 9.2).

```bash
REPO=$(pwd)

# The image keeps CMake under /root/.local/bin, so build as root and restore
# ownership of the generated build tree.
docker run --rm --gpus all -v "$REPO":"$REPO" -w "$REPO" \
  --entrypoint bash faceframework-ds:latest -lc \
  "cmake -S cpp/deepstream -B cpp/deepstream/build && \
   cmake --build cpp/deepstream/build -j && \
   chown -R $(id -u):$(id -g) cpp/deepstream/build"
```

`face_ds` is static by default; add `-DBUILD_SHARED_LIBS=ON` to the configure
step for a shared library. The build also produces `libface_ds_preprocess.so`,
the custom `nvdspreprocess` library. It uses NVRTC to compile its CUDA kernel at
runtime, so the runtime image needs the CUDA headers and libraries but not
`nvcc`. The preprocess config points at the library path; `deinit()` removes the
generated config but not the `.so`.

Run a video (mount the directory containing it read-only):

```bash
VIDEO=/path/to/video.avi
VIDEO_DIR=$(dirname "$VIDEO")

docker run --rm --gpus all -e HOME=/tmp \
  -v "$REPO":"$REPO" -v "$VIDEO_DIR":"$VIDEO_DIR":ro \
  -w "$REPO" --user "$(id -u):$(id -g)" faceframework-ds:latest \
  cpp/deepstream/build/face_ds_cli \
  --pretrained pretrained --video "$VIDEO"
```

Add `--far` for the full-range detector, `--json results.json` for per-frame
coordinates, and `--verbose` for one line per frame. `--max-frames N` stops
early. `--gpu-id N` moves the whole pipeline to another GPU, and
`--output-width`/`--output-height` override the mux output size. `--no-rotate`
selects the axis-aligned landmark crop, and `--preprocess-lib PATH` overrides the
custom preprocessing library.

The first run builds TensorRT engines next to the ONNX files
(`pretrained/*.engine`, about 30 s per model); later runs deserialize them.
`init: ... ms` reports that startup separately from the per-frame timings.
Each engine has a `.model-fingerprint` sidecar, so replacing or reconverting an
ONNX file at the same path invalidates the cached engine instead of silently
loading old weights. Engine builds are serialized across processes with
`pretrained/.face_ds_engines.lock`.

Generated `nvinfer` and `nvdspreprocess` configs are written to per-instance
directories under `pretrained/deepstream/cpp/instance_<variant>_XXXXXX/` and
removed by `deinit()`. `mkdtemp` makes the names unique across processes and
containers.
This lets multiple processors run at once without sharing writable config
files. `pretrained/` is gitignored.

## Performance measurement

`--timing` attaches extra pad probes and fills `Result::timing` with per-frame
wall-clock stage timings (milliseconds). `--warmup N` drops the first N frames
from the statistics. `--verbose` also prints each frame's breakdown.

```bash
cpp/deepstream/build/face_ds_cli --pretrained pretrained --video clip.mp4 \
  --timing --warmup 30
```

The end-of-run table reports mean/p50/p95/p99/max for frames with and without a
face. Throughput is consumer throughput: wall-clock time from the first frame
after warm-up until the last one is consumed, including per-frame CLI work but
excluding the trailing end-of-stream call. Decoding starts during `init()`, so
early frames can already be buffered; use a long enough window for
steady-state numbers.

| Field | Interval |
|---|---|
| `total_ms` | `nvstreammux` output -> `process()` return |
| `detector_ms` | detector `nvinfer` sink -> src |
| `detection_ms` | CPU tensor decode + weighted NMS + largest-box selection + landmark ROI construction |
| `convert_ms` | `nvstreammux` output -> detector sink (`nvvideoconvert`, RGBA capsfilter, scheduling) |
| `queue_ms` | end of CPU detection -> `nvdspreprocess` sink, including the pipeline queue (landmarker sink with `rotate_landmarks = false`) |
| `preprocess_ms` | `nvdspreprocess` sink -> landmarker sink: custom tensor preparation, kernel, and handoff to `nvinfer`; 0 with `rotate_landmarks = false` |
| `landmarker_ms` | landmarker `nvinfer` sink -> src |
| `tail_ms` | landmarker src -> appsink arrival |
| `sink_wait_ms` | appsink arrival -> `process()` pulled the sample |
| `parse_ms` | landmark projection, result assembly and sample release |
| `process_ms` | whole `process()` call, including waiting for a sample and sample release |

Caveats:

- `total_ms` starts at the `nvstreammux` output and excludes demux and video
  decode. `process_ms` is the wall-clock duration of the call, so it can also
  include waiting for demux/decode and file I/O; neither value is
  camera-to-result latency. Timestamps come from the host `steady_clock`, not
  from buffer PTS.
- `nvinfer` stages include scheduling, preprocessing and output handling, not
  only GPU kernel time. `preprocess_ms` includes the custom kernel's stream
  synchronization and the handoff into `nvinfer`, so it is a wall-clock stage,
  not a pure kernel measurement.
- `process_ms` is not the frame latency: a frame may already be queued in the
  appsink when `process()` is called.
- The pad probes add overhead; compare against a run without `--timing` when
  measuring peak throughput.
- With `--json`, each frame object gains a `timing` object while `--timing` is
  enabled, so results can be post-processed directly.
- For GPU kernel detail, profile a separate run with Nsight Systems. The custom
  CPU stages are bracketed by the probes, so they are visible as gaps between
  the `nvinfer` ranges.

### Short-clip test

For a fast smoke test, take the first 90 frames of a 30 fps video:

```bash
ffmpeg -y -i "$VIDEO" -frames:v 90 -c:v copy /tmp/opencode/face_ds_3s.avi
```

Then mount `/tmp/opencode` and use `--video /tmp/opencode/face_ds_3s.avi`.
Run once without and once with `--far` to exercise both detector variants.
