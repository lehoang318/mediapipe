# AGENTS.md

MediaPipe face detection + 478-point landmarks reimplemented in Python on ONNX
Runtime, plus two separately installable C++17 backends (`onnxruntime/`,
`deepstream/`) over a shared contract in `common/`. `README.md` is the user
manual; this file is the agent cheat sheet.

## Layout and flow

- `faceframework/face_pipeline.py` is the numerical core: letterbox, SSD
  anchors, sigmoid + weighted NMS, 1.5x rotated ROI crop, landmark projection.
  Its APIs take **RGB**; `pipeline.py` converts the BGR frames OpenCV returns.
- `faceframework/pipeline.py` (`BiggestFacePipeline`) selects the largest face
  above threshold and runs CUDA then CPU providers. The single-image CLI
  constructs `FacePipeline` directly, so it is CPU-only.
- `main.py` + `faceframework/app.py` is the video/camera display loop. It always
  calls `cv2.imshow`, so the Python app has no headless mode; the C++ CLIs are
  headless.
- `common/` (`face::common`) holds the shared `face::Result`/`FrameTiming`/
  `Config` contract, the JSON config parser (vendored nlohmann/json under
  `third_party/`) and the shared SSD anchor math (`common/src/anchors.cpp`).
  Both backends link it. Statistics/warm-up/sample storage stay OUT of the
  backend libraries: `eval/` owns the bounded collector (`face::eval_fifo`).
- `onnxruntime/` (`face::ort`, `FaceOrt`) mirrors the Python algorithm: video
  or camera source, `init()/process()/configure()/request_stop()/deinit()`,
  tri-state stage timings, optional owned BGR frame delivery. Its decode math
  (`src/decode.cpp`) and `src/face_pipeline.cpp` are byte-parity with the
  pre-restructure port; the baseline gate proves it.
- `deepstream/` (`face::ds`, `FaceDs`) runs both models through DeepStream
  `nvinfer` (detector primary, landmarker secondary). The landmarker is fed by
  `nvdspreprocess` plus `libface_ds_preprocess.so`, which samples the rotated
  square the reference landmarker sees (side `max(1.5x width, 1.5x height)`)
  with a custom CUDA kernel (NVRTC) and hands `nvinfer` a tensor
  (`input-tensor-from-meta=1`). `deepstream.rotate_landmarks=false` keeps the
  older axis-aligned square path for comparison. Video sources only; camera
  sources are a later iteration.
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
- `tools/` holds the C++ CLIs (`face_ort_cli`, `face_ds_cli`), the shared
  `render.{h,cpp}` annotation code, the parity tooling and the Python model
  scripts. `tests/` holds deterministic fixtures, parity baselines and the
  installed-tree consumers. `container/` wraps host (ORT) and container (DS)
  builds/runs. The CLIs print bounded timing summaries through
  `face::eval_fifo` (the retired `tools/cli_stats.h` was replaced by it).
- `eval/` is the four-way evaluation (iteration 2): `run.py` orchestrates
  `py_mp` (MediaPipe reference, `.venv-eval`), `py_ort`, `cpp_ort`
  (`eval_runner_ort`) and `cpp_ds` (`eval_runner_ds`, via
  `container/run.sh --cli`); `collector.py`/`framehash.py` mirror the C++
  `face_eval` headers bit-for-bit; `alignment.py` + `metrics.py` + `report.py`
  produce `runs/<run_id>/summary.{json,md}`. `eval/selftest.py` covers the
  alignment/metrics logic with synthetic frames. `examples/gtk/` is the
  remaining later iteration (`FACE_BUILD_GTK` is prepared).

## Commands

```bash
# runtime setup (add requirements-dev.txt for model bootstrap/verification)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# display app
python main.py --video clip.mp4          # or --camera 0; add --far for >~2 m

# headless single-image run + keypoint/landmark consistency check
python -m faceframework.face_pipeline --image pretrained/portrait.jpg \
    --out annotated.jpg --json result.json --show-check

# model bootstrap / verification
python -m tools.download_models --test-image   # also fetches portrait.jpg
python -m tools.convert_to_onnx
python -m tools.verify_parity

# C++ host build (ONNX Runtime backend) + install + consumers
cmake -S . -B build -DFACE_BUILD_DS=OFF && cmake --build build -j
cmake --install build --prefix "$PWD/build/install"
build/install/bin/face_ort_cli --video clip.mp4 --timing

# DeepStream: host lacks the SDK/plugins; build/run in the faceframework-ds
# image via the container scripts (builds into build-ds/, installs into
# build/install/ alongside the ORT parts):
container/build.sh --backend ds          # or: --backend all, --clean
container/run.sh --backend ds --video clip.mp4
container/run.sh --backend ort --video clip.mp4

# parity + config-resolution gates
.venv/bin/python tests/fixtures/make_clips.py     # deterministic clips
python3 tools/compare_baseline.py tests/baselines/<clip>/<name>.json new.json
python3 tools/check_config_parity.py              # Python vs C++ config
# installed consumers (DS one inside the container, see tests/consumer/)
cmake -S tests/consumer -B tests/consumer/build \
  -DCMAKE_PREFIX_PATH="$PWD/build/install" -DFACE_CONSUMER_DS=OFF

# four-way evaluation (runners built by container/build.sh, which passes
# -DFACE_BUILD_EVAL=ON; the orchestrator needs the repo .venv for cv2)
python3 -m venv .venv-eval && .venv-eval/bin/pip install mediapipe opencv-python-headless
.venv/bin/python -m eval.run --config eval/configs/eval.json --video clip.mp4 \
    --approaches py_mp,py_ort,cpp_ort,cpp_ds --warmup 30 [--verify-frames]
.venv/bin/python -m eval.selftest                 # synthetic alignment/metrics checks
```

- `pretrained/` is generated and gitignored. `main.py` auto-downloads and
  converts all models when any ONNX file is missing; that first run needs
  `requirements-dev.txt` and network access to `storage.googleapis.com`.
  Prefer running the tools explicitly to see failures early.
- Keep full `opencv-python` (not `opencv-python-headless`): the preview needs
  the Qt GUI build.
- C++ CMake defaults OpenCV and ONNX Runtime to `$HOME/.local`; override with
  `-DOpenCV_DIR=...` / `-DORT_ROOT=...`. `FACE_BUILD_DS` is AUTO/ON/OFF;
  `FACE_DS_SHARED` (ON) controls the shared vs static `face_ds` library;
  `FACE_DS_UNINSTALLED` (OFF) adds the build-tree plugin fallback.

## Verification quirks

- `tools.verify_parity` needs both the tflite and ONNX files side by side.
  Source weights are fp16, so max abs differences around `1e-4` (detectors) and
  `1e-3` (landmarker) are expected, not regressions.
- `tools/compare_baseline.py` is the restructure gate: baseline JSONs in
  `tests/baselines/` were captured with the removed pre-restructure CLIs.
  Expected: identical face counts, <=1e-2 px box/keypoint/landmark deltas,
  <=1e-3 score deltas. The measured DeepStream noise floor is zero
  (`tests/baselines/noise_floor.json`).
- There is no pytest/lint/typecheck/CI on `main`. `tests/` holds fixtures,
  baselines and consumer programs (plus a stale ignored `.pyc`); the consumers
  are ad-hoc binaries, not a test suite. The one scripted check is
  `eval/selftest.py` (synthetic alignment/metrics/collector logic, run with
  the repo `.venv`). Do not invent other test commands.
- TSan: the sanitizer-instrumented ORT stress binary is unstable in this
  environment ("unexpected memory mapping" FATALs); the unsanitized stress
  build (`tests/consumer/tsan_configure.cpp`) is the reliable check.

## Gotchas

- Detection post-processing is a deliberate MediaPipe port. Keep affine
  letterbox/ROI math in floats (rounding content sizes changes scores), run
  weighted NMS before projecting boxes, and keep the 1.5x ROI expansion. Small
  "cleanups" here alter detections. The ORT decode (`onnxruntime/src/
  decode.cpp`) and the DS decode (`deepstream/src/decode.cpp`) are separate
  copies of the same math; keep them in sync and re-run the baseline gate.
- `config.json` is merged over defaults in both `faceframework/config.py` and
  `common/src/config.cpp` (same rules, cross-checked by
  `tools/check_config_parity.py`). Relative paths resolve against the **config
  file's directory** (not the CWD): a config copy in `build/` resolves
  `pretrained_dir` under `build/`. Legacy keys (`video.fallback_fps`,
  `camera.fps`, `deepstream.timing_max_age_frames`) migrate to `source.*` /
  `deepstream.inflight_*`; the new key wins with a warning. `FACE_REPO_ROOT`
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
  `py_mp`/`py_ort`/`cpp_ort`/`cpp_ds` (`mp` is an orchestrator alias); each
  runner writes `<approach>.jsonl` + `<approach>.frames.jsonl` +
  `<approach>.timing.json` into `--out-dir` and buffers accuracy lines in
  memory so serialization stays out of the steady wall span. The accuracy
  JSONL carries NO timing fields (the 1024-record FIFO cap is never
  bypassed). `--verify-frames` is a separate re-run per approach (timing
  off, fingerprints on); the C++ runners additionally re-hash the previous
  frame after the next `process()` to prove the delivery contract
  (`buffer_stable`; the last frame has none by design). The orchestrator
  counts true/false/absent in the merge stats and the report flags a
  `false` as a contract violation. `face_eval` headers
  are reused by the CLIs, so keep `eval/` configured unconditionally in the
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
