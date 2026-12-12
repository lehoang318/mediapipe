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
    P --> ROI[axis-aligned square ROI<br/>up to 1.5x longest side]
    ROI --> LMK[nvinfer landmarker<br/>256x256]
    LMK --> OUT[box, keypoints,<br/>478 landmarks, scores]
```

Both networks are `nvinfer`/TensorRT models from `pretrained/`. The detector
runs as the primary model; the landmarker is a secondary model on the expanded
face object. Raw output tensors are returned with `output-tensor-meta=1` and
decoded in C++.

## API

Headers live in `include/face_ds/`. The CMake target is `face_ds`.

```cpp
#include <face_ds/face_processor.hpp>

#include <iostream>

face_ds::Config cfg;
cfg.video_path = "/path/to/video.avi";
cfg.pretrained_dir = "pretrained";
cfg.detector = face_ds::DetectorVariant::kNearRange;  // or kFarRange
cfg.gpu_id = 0;  // applied to the decoder, converters, mux and both models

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

## Geometry / limitations

- The input is normalized to `output_width` x `output_height` by `nvstreammux`
  (default 1280x720); all coordinates are in that space.
- The landmark crop is an axis-aligned square sized to 1.5x the longest side of
  the detected box. This is the deliberate no-rotated-affine-warp variant: it
  only crops and resizes. The reference Python/C++ pipeline rotates the crop;
  tilted faces may therefore get different landmark accuracy here.
- `nvinfer` cannot crop past the input surface. At frame edges, and for faces
  whose 1.5x square is larger than the frame, the square is capped to the
  shorter frame dimension and slid inward. It is therefore "up to 1.5x" rather
  than always 1.5x, and the crop always stays inside the frame.
- The crop bounds are rounded to even pixels because `nvinfer` rounds object
  crops to even coordinates before scaling.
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
step for a shared library.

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
`--output-width`/`--output-height` override the mux output size.

The first run builds TensorRT engines next to the ONNX files
(`pretrained/*.engine`, about 30 s per model); later runs deserialize them.
`init: ... ms` reports that startup separately from the per-frame timings.
Each engine has a `.model-fingerprint` sidecar, so replacing or reconverting an
ONNX file at the same path invalidates the cached engine instead of silently
loading old weights. Engine builds are serialized across processes with
`pretrained/.face_ds_engines.lock`.

Generated nvinfer configs are written to per-instance directories under
`pretrained/deepstream/cpp/instance_<variant>_XXXXXX/` and removed by
`deinit()`. `mkdtemp` makes the names unique across processes and containers.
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
| `detection_ms` | CPU tensor decode + weighted NMS + largest-box selection + landmark crop construction |
| `convert_ms` | `nvstreammux` output -> detector sink (`nvvideoconvert`, RGBA capsfilter, scheduling) |
| `queue_ms` | end of CPU detection -> landmarker sink, including the pipeline queue |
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
  only GPU kernel time.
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
