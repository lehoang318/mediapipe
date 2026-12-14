# AGENTS.md

MediaPipe face detection + 478-point landmarks reimplemented in Python on ONNX
Runtime, plus two separately installable C++17 backends (`backends/onnxruntime/`,
`backends/deepstream/`) over a shared contract in `common/`. `README.md` and
`docs/` are the user documentation; this file is the agent cheat sheet.

## Layout and flow

- `faceframework/face_pipeline.py` is the numerical core: letterbox, SSD
  anchors, sigmoid + weighted NMS, 1.5x rotated ROI crop, landmark projection.
  Its APIs take **RGB**; `pipeline.py` converts the BGR frames OpenCV returns.
- `faceframework/pipeline.py` (`BiggestFacePipeline`) selects the largest face
  above threshold and runs CUDA then CPU providers. `FacePipeline` used
  directly is CPU-only.
- `main.py` + `faceframework/app.py` is the video/camera display loop. It always
  calls `cv2.imshow`, so the Python app has no headless mode. The C++ backends
  run headless only through the eval runners.
- `common/` (`face::common`) holds the shared `face::Result`/`FrameTiming`/
  `Config` contract, the INI config parser (`common/src/ini.cpp`) and the
  shared SSD anchor math (`common/src/anchors.cpp`).
  Both backends link it. Statistics/warm-up/sample storage stay OUT of the
  backend libraries: `eval/` owns the bounded collector (`face::eval_fifo`).
- `backends/onnxruntime/` (`face::ort`, `FaceOrt`) mirrors the Python algorithm: video
  or camera source, `init()/process()/configure()/request_stop()/deinit()`,
  tri-state stage timings, optional owned BGR frame delivery. Its decode math
  (`src/decode.cpp`) and `src/face_pipeline.cpp` are byte-parity with the
  pre-restructure port.
- `backends/deepstream/` (`face::ds`, `FaceDs`) runs both models through DeepStream
  `nvinfer` (detector primary, landmarker secondary). The landmarker is fed by
  `nvdspreprocess` plus `libface_ds_preprocess.so`, which samples the rotated
  square the reference landmarker sees (side `max(1.5x width, 1.5x height)`)
  with a custom CUDA kernel (NVRTC) and hands `nvinfer` a tensor
  (`input-tensor-from-meta=1`). `deepstream.rotate_landmarks=false` keeps the
  older axis-aligned square path for comparison. Video-file or camera
  sources (the camera branch is `v4l2src` + `live-source=1`; see the camera
  gotcha below).
- Landmarks are decoded at the landmarker **src probe**, not at appsink: with
  `runtime.deliver_frames` the appsink buffer is converted to system memory and
  the preprocess/tensor metadata is gone by then. Keep that split.
- One bounded `FrameState` map per in-flight frame (keyed by mux `frame_num`)
  carries detection, the no-face marker, PTS, the applied revision and timing
  timestamps; it replaced the old detection/timing maps. Missing/incomplete
  state returns `kError`, never a fabricated no-face result.
- In the reference Python/C++ pipeline the detector variant is inferred from
  the ONNX input size: 128 -> near range / 896 anchors, 192 -> far range /
  2304 anchors. `--detector far` only selects the model file; it does not
  change decoding code.
- `tools/` holds the host model scripts (download, tflite-to-ONNX conversion,
  parity). `container/` wraps host (ORT) and container (DS) builds/runs. `eval/runners/json_util.h` holds the SHA-256 and JSON escaping
  the eval runners use.
- `eval/` is the four-way evaluation: `run.py` orchestrates `py_mp`
  (MediaPipe reference), `py_ort`, `cpp_ort` (`eval_runner_ort`) and
  `cpp_ds` (`eval_runner_ds`) as separate processes in the SAME project
  image; the host wrapper only launches that image. `collector.py`/
  `framehash.py` mirror the C++ `face_eval` headers bit-for-bit;
  `alignment.py` + `metrics.py` + `report.py` produce
  `runs/<run_id>/summary.{json,md}`.
- `examples/gtk/` is the GTK4 display example (iteration 3): one shared UI
  module (`ui.{h,cpp}`, GtkApplication + GtkPicture + GtkShortcutController +
  `g_idle_add`) and two backend binaries (`face_gtk_ort` links `face::ort`,
  `face_gtk_ds` links `face::ds`). Backend selection is build-time; the
  runtime `gtk.backend` config must name the binary's backend or the app
  exits with a clear error. The worker thread owns the backend
  (init/process-loop/deinit), pacing and the `face::eval_fifo` collector
  live in the app, and shutdown is asynchronous (the UI never blocks the
  main loop in `join()`). `FACE_BUILD_GTK` is AUTO/ON/OFF; the host lacks
  GTK4 on the host, so the binaries build in the unified project image
  (`container/build.sh --gtk`) and install to `build/install-gtk/bin`
  (kept apart from `build/install`). `examples/gtk/render.{h,cpp}` holds the
  OpenCV overlay and HUD drawing; only the GTK example uses it.
  `config/config.gtk-ort.ini` / `config/config.gtk-ds.ini` select the binary and
  set `models.pretrained_dir = ../pretrained`; everything else comes from the
  defaults.
  Synthetic X key injection was tried and does not reach GTK4 apps in
  this environment (verified with a minimal probe), so Ctrl+W /
  close-request cannot be driven from tests here — the other termination
  triggers (SIGINT/SIGTERM/EOS/max-frames/errors) cover the same guarded
  shutdown path.

## Commands

```bash
# C++ builds and runs use Docker; model preparation uses the host .venv.
# The example host needs Docker, NVIDIA driver 590.48.01 and Container Toolkit.
# DeepStream base is fixed to 9.0 (image faceframework-all:ds9.0), see common.sh.
container/build.sh --gtk                 # image, both backends, eval runners, GTK
container/build.sh --models               # official models
.venv/bin/python -m tools.convert_to_onnx  # or: container/build.sh --convert (host)
.venv/bin/python -m tools.verify_parity     # host, CPU inference (TF + ORT from requirements.txt)

# Python display app; --camera 0 also works; --far selects full range
container/run.sh --app --video clip.mp4

# Both C++ backends run in the SAME project image (no host execution):
container/run.sh --gtk --backend ort --config config/config.gtk-ort.ini --video clip.mp4
container/run.sh --gtk --backend ds --config config/config.gtk-ds.ini --video clip.mp4
# gtk.backend must match the binary; installs stay in build/install-gtk.

# Four-way evaluation: all four runners are separate processes in one image.
container/run.sh --eval --config eval/eval.json --video clip.mp4 \
  --approaches py_ort,cpp_ort,cpp_ds --warmup 30 --verify-frames
```

- `pretrained/` is generated and gitignored. Prepare it explicitly with
  `container/build.sh --models` and `--convert` on the host. The
  Docker image has no TensorFlow; only the app's Python ORT wheel is installed.
- Keep full `opencv-python` (not `opencv-python-headless`): the preview needs
  the Qt GUI build.
- `container/Dockerfile.all` pins the DeepStream 9.0 base (the only supported
  DS version) and downloads the official C++ ORT CUDA 13 archive with a
  checksum check. The Python ORT wheel targets CUDA 13 and bundles no CUDA
  libraries; it uses the base image's CUDA 13.1 and cuDNN 9.
- Direct CMake still defaults ORT/OpenCV to `$HOME/.local`, but the supported
  Docker workflow passes `-DORT_ROOT=/opt/ort` and `-DOpenCV_DIR=...`.
  `FACE_BUILD_DS` is AUTO/ON/OFF; `FACE_DS_SHARED` (ON) controls shared vs
  static `face_ds`; `FACE_DS_UNINSTALLED` (OFF) adds the build-tree plugin
  fallback.

## Verification quirks

- `tools.verify_parity` needs both the tflite and ONNX files side by side.
  Source weights are fp16, so max abs differences around `1e-4` (detectors) and
  `1e-3` (landmarker) are expected, not regressions.
- No recorded CLI captures are tracked. Regression checks are the four-way
  evaluation (`runs/<run_id>/summary.md`).
- There is no test suite, pytest, lint, typecheck or CI on `main`. Do not
  invent test commands.

## Gotchas

- Detection post-processing is a deliberate MediaPipe port. Keep affine
  letterbox/ROI math in floats (rounding content sizes changes scores), run
  weighted NMS before projecting boxes, and keep the 1.5x ROI expansion. Small
  "cleanups" here alter detections. The ORT decode (`backends/onnxruntime/src/
  decode.cpp`) and the DS decode (`backends/deepstream/src/decode.cpp`) are separate
  copies of the same math; keep them in sync and check with the four-way
  evaluation.
- `config/config.ini` is merged over defaults in both `faceframework/config.py` and
  `common/src/config.cpp` (same rules). Relative paths resolve against the **config
  file's directory** (not the CWD): a config copy in `build/` resolves
  `pretrained_dir` under `build/`. `FACE_REPO_ROOT`
  only affects the C++ default-config lookup.
- `main.py` sets `QT_QPA_FONTDIR` before importing `cv2` because the
  opencv-python Qt GUI bundles no fonts. Preserve that import order.
- DeepStream `nvinfer` crops object ROIs with 2-pixel rounding; the library
  uses even bounds for its object rectangles so preprocessing stays aligned. It
  writes configs to per-instance `pretrained/deepstream/cpp/instance_*/` dirs
  (removed by `deinit()`) and TensorRT engines next to the ONNX files (both
  gitignored). Engine names are canonical; `.model-fingerprint` sidecars
  invalidate stale engines, and a lock (which polls the stop flag) serializes
  cold builds across processes.
- `nvdspreprocess` must use `process-on-all-objects=1` for the largest-face
  object. With `0` it expects ROI params and processes a predefined region. The
  SGIE parser also requires `src-ids` in the group.
- In input-tensor mode, `nvinfer` attaches its output tensor to the
  `NvDsRoiMeta` inside the batch-level `GstNvDsPreProcessBatchMeta`, not to the
  object's user meta. `find_landmark_tensors()` scans that ROI vector first.
  That metadata does NOT survive the NVMM->system `nvvideoconvert` used for
  frame delivery — hence landmark decoding at the landmarker src probe.
- `libface_ds_preprocess.so` uses NVRTC plus the CUDA driver API. The DS runtime
  image has flattened CUDA headers missing `crt/host_config.h`, so the source
  defines `__CUDA_RUNTIME_H__` before including `nvdspreprocess_interface.h` and
  deliberately avoids `cuda_runtime.h`. Do not add CUDA runtime headers to that
  translation unit without fixing the include path.
- The preprocessing CUDA kernel is compiled at `init()` time (about 0.1–0.3 s).
  It samples the rotated square from the plugin's 512x512 axis-aligned
  processing surface; the object rectangle stored in metadata is that square's
  clipped bounding box. That surface is a stretched crop, so the kernel's
  `crop_left/top` + `scale_ratio_x/y` mapping must match `scale_and_fill_data`.
- The custom tensor callback runs on `nvdspreprocess`'s output thread, possibly
  after the input buffer has been unmapped. Do not dereference
  `unit.input_surf_params`; the processing surface plus `scale_ratio_x/y` are
  enough. The library also pushes/pops the CUDA context so it does not replace
  the caller's current context.
- Plugin discovery (`deepstream.preprocess_lib_path` /
  `FACE_DS_PREPROCESS_LIB` / dladdr on `face_ds::BuildId` / `$ORIGIN`-relative
  `${libdir}/face_ds` / build-tree default last, only with
  `-DFACE_DS_UNINSTALLED=ON`): an explicit value must exist; a bad explicit
  path fails instead of falling back. A static `face_ds` build cannot discover
  an installed plugin and fails with a clear message.
- Detector projection mirrors `nvinfer`'s integer letterbox: it rounds the
  source crop down to even pixels, truncates the scaled destination size, and
  centers that integer destination. Do not replace it with an ideal float
  letterbox; odd output sizes shift coordinates by several pixels.
- The rotated path samples the reference square (FIT-scaling) and samples
  outside the frame as black, matching Python. Only the legacy
  `rotate_landmarks=false` path caps/slides the square because it relies on
  `nvinfer`'s crop.
- The DeepStream detector probe turns the largest decoded box into an
  `NvDsObjectMeta` for the secondary `nvinfer`; detection details travel in the
  bounded mutex-protected `FrameState` map, not custom DeepStream user
  metadata. Keep that split when changing the metadata path.
- GStreamer in the DS image is 1.24: there is no `gst/video/video.h` umbrella
  and no `GST_VIDEO_META` macro; use `gst_buffer_get_video_meta()` and
  `video_meta->stride[0]`.
- `runtime.timing` timings are wall-clock stage spans, not GPU kernel times;
  DS `capture` is unavailable by design and DS `active` is *observed* (includes
  upstream backpressure). Use Nsight Systems for kernel-level profiling.
- Files created inside the container are root-owned; the host user cannot
  delete them. Remove them with `docker run --rm -v $PWD:$PWD <image> rm ...`.
  This also applies to `runs/<run_id>/` artifacts written by `cpp_ds` runs:
  the orchestrator merges the verify manifests over root-owned files via
  atomic rename (works because the run directory is host-owned); a plain
  in-place rewrite would fail with EACCES.
- Evaluation contract details (`eval/`): the four approaches are named
  `py_mp`/`py_ort`/`cpp_ort`/`cpp_ds`. `py_mp` always runs and is not listed in
  `--approaches`, which takes only the candidates; each
  runner writes `<approach>.jsonl` + `<approach>.frames.jsonl` +
  `<approach>.timing.json` into `--out-dir` and buffers accuracy lines in
  memory so serialization stays out of the steady wall span. The accuracy
  JSONL carries NO timing fields (the 1024-record FIFO cap is never
  bypassed). `--verify-frames` is a separate re-run per approach (timing
  off, fingerprints on); the C++ runners additionally re-hash the previous
  frame after the next `process()` to prove the delivery contract
  (`buffer_stable`; full-fingerprint equality, not just the dHash, so a
  uniform-frame change is detected; the last frame has none by design). The
  orchestrator counts true/false/absent in the merge stats and the report
  flags a `false` as a contract violation. A failed or identity-mismatched
  verification pass excludes that approach's accuracy (never PTS-only
  metrics), and geometry metrics use the common coverage intersection across
  approaches. Content fallback pairing is allowed only when timestamps are
  unavailable or unreliable; two trustworthy timestamp sets make the PTS
  gate authoritative. `face_eval` headers
  are reused by the eval runners, so keep `eval/` configured unconditionally in the
  root CMake even with `FACE_BUILD_EVAL=OFF`. MediaPipe timestamps are forced
  strictly increasing for the task API; the manifest keeps the source-faithful
  `pts_ns` and the header reports the basis (`pts_source`).
- The C++/Python frame fingerprints (`eval/include/face_eval/frame_hash.hpp`
  vs `eval/framehash.py`) must stay bit-identical (integer gray weights,
  9x8 block means, dHash bit i = row*8+col at position 63-i); a change on
  one side silently invalidates `--verify-frames` comparisons. The C++ side
  must step 4 bytes per pixel for RGBA/BGRA (DeepStream delivers RGBA) and 3
  for RGB/BGR; stepping by 3 on an RGBA buffer reads overlapping triples and
  yields a plausible but wrong fingerprint. `--verify-frames` now compares
  every paired frame with fingerprints, not only the fallback pairs.
- GTK example (`examples/gtk/`) threading/teardown invariants: only the
  worker thread calls `deinit()`; the UI never blocks the main loop in
  `join()` (shutdown sets the stop flag, waits for the worker's completion
  callback, then joins the finished thread); a shutdown-bound overrun is
  logged, never forced — keep that split when changing the shutdown path.
  `gdk_memory_texture_new` takes ownership of a `GBytes` copy of the pixels
  (no manual buffer lifetime management); keep that ownership when changing
  the display path. `gtk.backend` is strict (absent/null/
  mismatched exits with a clear error); the example parses the raw config
  file for it because the shared `face::` parser does not carry GTK keys.
  File playback paces on trusted PTS (fallback: `source_index` / fps); the
  camera path never paces. The exit report separates playback throughput
  (paced wall span) from processing capacity (1000 / observed `active` p50)
  and never equates paced `active` with the saturated benchmark numbers.
- DeepStream camera sources (iteration 3): `source.camera` takes priority
  over `source.video` (as in `face::ort`). The camera branch is
  `v4l2src do-timestamp=true` + a best-effort V4L2 probe (capsfilter
  geometry/format only when `VIDIOC_G_FMT` succeeds; the exact frame-rate
  rational from `VIDIOC_G_PARM`, falling back to `source.camera_fps`) +
  `nvstreammux live-source=1` with a one-frame `batched-push-timeout`; file
  sources keep
  `nvurisrcbin` + `live-source=0`, the path the eval and headless DS runs cover. The probe uses
  `device_caps` when the driver reports per-device capabilities and requires
  `V4L2_CAP_VIDEO_CAPTURE` + `V4L2_CAP_STREAMING`. `face_gtk_ds --camera`
  and `init()` fail with `last_error()` for a missing device. The pre-mux PTS
  queue is pushed and popped on different GStreamer streaming threads; every
  access is mutex-guarded.
- GTK DS JPEG clash: GTK loads the system `libjpeg.so.8` into the process.
  DeepStream's `nvjpegdec` (MJPEG sources such as `raw.avi`) then binds its
  `jpeg_*` calls to it and crashes (exit 139, `avidemux0:sink`). The fix is
  the launcher preload `libnvds_lljpeg.so` in `container/gtk_ds_launch.sh`
  (app process only; the plugin scanner runs without it). Do not set
  `LD_PRELOAD` through `docker run -e`: the NVIDIA entrypoint's helpers hang.
  The library cannot fix this from inside the process.
