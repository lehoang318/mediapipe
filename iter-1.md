# Iteration 1 — C++ libraries, shared contract, and timing API

## Goal

Turn the two C++ ports into separately installable libraries with one shared
result/timing contract, a shared JSON configuration, and an opt-in per-frame
timing API. Statistics, warm-up accounting and sample storage stay outside the
libraries.

The contract fixes carried over from review: frame identity on every result,
configuration boundaries that are precise and explicitly scoped under
concurrency, timing state that distinguishes unavailable from not-applicable,
relocatable installation,
legacy-config migration, and a reproducible parity baseline captured before the
old tree is removed.

New in this revision:

- identity and PTS validity are explicit, not inferred from order;
- DeepStream keeps one bounded per-frame state map, including no-face markers;
- cancellation is documented as best effort, with no false hard bound;
- delivered frame pixels are part of this iteration, not iteration 3;
- installed plugin discovery requires a shared backend or an explicit path.

## Layout

```
CMakeLists.txt
common/                            # compiled static library face::common
  include/face/{face.hpp,timing.hpp,config.hpp}
  src/config.cpp
onnxruntime/
  CMakeLists.txt
  include/face_ort/face_ort.hpp
  src/{face_ort,face_pipeline,anchors,decode,source}.cpp
deepstream/
  CMakeLists.txt
  include/face_ds/face_ds.hpp
  src/{face_ds,decode,rotated_preprocess,source}.cpp
tools/                             # face_ort_cli, face_ds_cli, baseline capture
  render.{h,cpp}                   # draw_face(const face::Face&), draw_hud
third_party/nlohmann/json.hpp      # vendored, pinned, MIT
container/{build.sh,run.sh}
eval/                              # iteration 2 (runners, collector, orchestration)
examples/gtk/                      # iteration 3
tests/
  fixtures/make_clips.py           # deterministic test clips
  baselines/                       # captured before refactor, small samples
  consumer/                        # install-tree consumers, both backends
build/install/                     # project-local install staging
```

`common/` is a compiled library (it has a config parser), not an interface
target; both backends link it. Keep `cpp/` working until the baseline gate in
"Parity baseline" passes, then remove it.

## Shared result identity

Identity must be available without frame delivery, so it lives on `Result`:

```cpp
namespace face {

enum class Status { kOk, kEndOfStream, kCancelled, kError };

enum class PixelFormat { kBgr8, kBgra8, kRgba8 };

struct Frame {                       // pixels only; present with deliver_frames
  int stride = 0;
  PixelFormat format = PixelFormat::kBgr8;
  std::vector<std::uint8_t> pixels;
};

struct Result {
  Status status = Status::kOk;
  bool has_frame = false;            // identity fields are valid
  std::uint64_t frame_index = 0;     // returned-result ordinal
  std::uint64_t source_index = 0;    // source-stage ordinal; see below
  std::int64_t pts_ns = -1;          // source presentation time; -1 unavailable
  int width = 0, height = 0;         // processed frame size
  std::uint32_t config_revision = 0; // configuration actually applied
  std::optional<Face> face;
  std::string error;
  FrameTiming timing;
  std::optional<Frame> frame;        // only when runtime.deliver_frames
};

}  // namespace face
```

Identity rules:

- `frame_index` advances for every frame-bearing result (`has_frame`), whether
  `kOk` or a frame-local error. End-of-stream, cancellation and pre-frame
  errors set `has_frame = false` and do not advance it. A frame-local error
  keeps the identity of the frame that failed.
- `source_index` is a monotonically increasing ordinal in the source-stage
  domain:
  - ONNX Runtime: the OpenCV read ordinal, incremented only after a successful
    read.
  - DeepStream: `NvDsFrameMeta::frame_num` observed on the mux buffer. This is
    the mux input ordinal, not necessarily the decoder output ordinal when
    sources drop before the mux. The header in evaluation code records the
    domain as `source_index_domain: "opencv_read" | "nvds_mux_frame_num"`.
- `pts_ns` is the source presentation timestamp:
  - ONNX Runtime: `CAP_PROP_POS_MSEC` after a successful read, converted to ns.
  - DeepStream: a pre-mux `GstBuffer::pts` probe. If the probe is unavailable,
    `pts_ns` stays `-1`; `NvDsFrameMeta::buf_pts` is exposed only as a debug
    stage and is not mislabeled as a source timestamp.
  - A timestamp is stored only when it is finite, non-negative and strictly
    greater than the previous stored timestamp. Repeated, decreasing or missing
    timestamps produce `pts_ns = -1` for that frame. The run header records
    `pts_quality: "ok" | "degraded" | "unavailable"`.
- Terminal results set `has_frame = false`. Their `config_revision` is the
  revision published when the result was produced, but revision checks apply
  only to `has_frame` results.
- `width`/`height` are the pixels actually processed (source size for ORT,
  mux output size for DeepStream). Reports use them instead of assuming.
- ONNX Runtime must populate `Face::keypoints` (currently only the internal
  `Detection` has them) so the evaluation can compare like fields. This is a
  non-math-changing exposure of the selected detection's six pixel-space
  keypoints.
- Rendering moves to `tools/render.{h,cpp}` and takes `const face::Face&`
  instead of the ORT-only `FaceResult`; the 14-point overlay and HUD logic are
  reused unchanged.

### Delivered pixels (this iteration)

`runtime.deliver_frames` is implemented here for both backends, because
iteration 2's `--verify-frames` depends on it:

- ONNX Runtime returns a copy of the BGR frame read from OpenCV
  (`PixelFormat::kBgr8`).
- DeepStream adds an `nvvideoconvert` after the landmarker when delivery is on,
  uses appsink caps `video/x-raw,format=RGBA` in system memory, and returns
  RGBA pixels (`PixelFormat::kRgba8`) with stride and dimensions. The conversion
  is opted in and is excluded from benchmark runs.
- The returned buffer is owned by `Result` and stays valid after the next
  `process()` call. The backend never aliases a reusable capture buffer.
- A failed file read produces `kEndOfStream`; a failed camera read produces
  `kError` with a device message, so the GTK app can distinguish normal file end
  from a camera disconnect.

## Timing contract

```cpp
enum class TimeState { kMeasured, kUnavailable, kNotApplicable };

struct StageTime {
  TimeState state = TimeState::kUnavailable;
  double ms = 0.0;
};

struct NamedTime { std::string name; StageTime value; };

struct FrameTiming {
  StageTime capture;        // frame acquisition
  StageTime detect;         // detector path
  StageTime landmark;       // actual landmark work
  StageTime consumer_wait;  // completed frame waiting for the caller
  StageTime active;         // processing latency; see rules
  StageTime total;          // backend-defined end-to-end span
  std::vector<NamedTime> debug;
};
```

Rules:

- `kMeasured` only when the interval was timed; `kUnavailable` when the backend
  cannot separate it; `kNotApplicable` when the stage did not run (landmark on a
  no-face frame, `consumer_wait` for ORT).
- Nothing defaults to a measured `0.0`.
- `total`:
  - ORT: read start → result return.
  - DeepStream: mux output → result return.
- `capture`:
  - ORT: the source read.
  - DeepStream: `kUnavailable`; decode and demux happen before the observed
    span.
- `active` is the processing latency estimate:
  - ORT: `total - capture` when both are measured.
  - DeepStream: `total - consumer_wait` when both are measured, labeled
    **observed active**. It excludes sink wait but still includes upstream
    backpressure when the consumer falls behind and the bounded queues fill.
    This caveat is recorded in every summary; it is not claimed to be
    pacing-free.
- Benchmark throughput is measured separately from observed `active`
  (iteration 2), with a saturated consumer and output writing outside the timed
  span. A paced consumer run reports playback throughput, not benchmark
  throughput.
- `runtime.debug_timing` controls the extra `debug` entries; the core fields are
  populated whenever `runtime.timing` is enabled. `debug` is empty otherwise.
- No percentiles, FIFO or accumulation in the libraries. `init_ms()` is a
  separate scalar; it includes TensorRT engine build for DeepStream.
- Statistics live in `eval/` (iteration 2) as the header-only target
  `face::eval_fifo`, shared with the GTK app.

## Configuration

```json
{
  "pretrained_dir": "pretrained",
  "models": {
    "detector_near": "blaze_face_short_range.onnx",
    "detector_far":  "blaze_face_full_range.onnx",
    "landmarker":    "face_landmarks_detector.onnx",
    "face_landmarker_task": "face_landmarker.task"
  },
  "detector": { "variant": "near" },
  "face": {
    "min_score": 0.7, "nms_iou": 0.5,
    "min_detection_confidence": null,
    "min_face_presence_confidence": 0.5,
    "min_tracking_confidence": 0.5
  },
  "source": {
    "video": null, "camera": null,
    "fallback_fps": 30.0, "camera_fps": 30.0, "pace": false
  },
  "runtime": {
    "gpu_id": 0,
    "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    "timing": false, "debug_timing": false, "deliver_frames": false
  },
  "deepstream": {
    "output_width": 1280, "output_height": 720,
    "rotate_landmarks": true, "preprocess_lib_path": "",
    "stall_timeout_ms": 30000,
    "inflight_max_age_frames": 64,
    "inflight_max_entries": 256
  },
  "display": { "window": "face_framework" },
  "eval": { }, "gtk": { }
}
```

**Legacy migration (explicit, both languages):**

| Legacy key | New key |
|---|---|
| `video.fallback_fps` | `source.fallback_fps` |
| `camera.fps` | `source.camera_fps` |
| `face.min_score`, `face.nms_iou` | unchanged |
| `display.window` | unchanged |
| `pretrained_dir` | unchanged |
| `deepstream.timing_max_age_frames` | `deepstream.inflight_max_age_frames` |

New and legacy keys may coexist; the new key wins and a warning is printed.
Identical values are accepted silently. `faceframework/config.py` gains the same
mapping and the same config-relative path resolution so Python and C++ resolve
one file identically (cross-check in acceptance). The default `config.json`
lives at the repo root, so existing behavior is unchanged.

MediaPipe settings:

- `models.face_landmarker_task` resolves like `models.*`.
- `face.min_detection_confidence`, when null, falls back to `face.min_score`.
- `face.min_face_presence_confidence` and `face.min_tracking_confidence`
  default to 0.5.
- `face.nms_iou` has no MediaPipe equivalent; documented, and the runner warns
  when it differs from the default.

**Resolution:**

- Relative paths inside a config file resolve against **the config file's
  directory** (`pretrained_dir`, and `models.*` against `pretrained_dir`).
  The default `config.json` at the repo root keeps today's behavior.
  `FACE_REPO_ROOT` overrides only the default-config lookup; there is no
  compiled-in repository root, so installed binaries work from any prefix.
- A `--config` path resolves against the CWD.
- Validation: `0 < min_score < 1`, `0 <= nms_iou < 1`, confidences in `[0, 1]`,
  positive sizes, non-empty model names, `camera >= 0`, known provider/variant
  names, positive `inflight_max_age_frames` and `inflight_max_entries`.

**Runtime-safe fields:** `face.min_score`, `face.nms_iou`. Everything else
(models, variant, output size, rotation path, providers, delivery, preprocess
library) requires `deinit()` + `init()`.

**Parser:** vendor `nlohmann/json.hpp` under `third_party/` (no JSON library on
the host or guaranteed in the DeepStream image).

## Lifecycle and concurrency

```cpp
struct RuntimeConfig { float min_score; float nms_iou; };

enum class IdentityDomain { kFrameIndex, kSourceIndex };

struct ConfigureResult {
  bool ok = false;
  std::string error;
  std::uint32_t revision = 0;
  IdentityDomain domain = IdentityDomain::kFrameIndex;
  std::uint64_t first_affected_index = 0;  // domain-specific lower bound
};

class FaceOrt / FaceDs {
 public:
  bool init(const Config&);                 // cancellable between steps
  Result process();                         // parameterless
  ConfigureResult configure(const RuntimeConfig&);  // any thread
  void request_stop();                      // any thread, idempotent
  void deinit();                            // owner thread only, idempotent
  bool initialized() const;
  const std::string& last_error() const;
  double init_ms() const;
  bool stop_requested() const;
};
```

**Configuration boundary (one identity domain per backend).** Publication and
boundary computation happen under one mutex, and each backend records the last
index for which it snapshotted the configuration under that same mutex:

- ONNX Runtime (domain `kFrameIndex`): `process()` takes the snapshot and
  records `in_flight_index = frame_index` under the lock at frame start.
  `configure()` publishes, then sets `first_affected_index =
  in_flight ? in_flight_index + 1 : last_returned_frame + 1`. A frame can only
  start after the lock is released, so it observes the new revision.
- DeepStream (domain `kSourceIndex`): the detector probe takes the snapshot and
  updates `last_snapshotted_source_index` under the lock. `configure()` publishes
  and sets `first_affected_index = last_snapshotted_source_index + 1`, or `0`
  when no frame has reached the detector. Frames already past the detector may
  still use the old revision; frames that reach the detector with
  `source_index >= first_affected_index` use the new revision. No stronger
  claim is made.
- Consecutive updates recompute the boundary from the latest snapshot. A later
  call may supersede an earlier boundary; each result still carries the
  revision actually applied, and `first_affected_index` is a per-call lower
  bound.
- Every frame-bearing result (`has_frame`) carries the `config_revision` applied
  at its snapshot point, including no-face frames. Terminal results are excluded
  from boundary checks.
- Invalid updates leave revision and config untouched.

**Thread rules.** `init()`/`process()`/`deinit()` run on one owner thread;
`configure()`/`request_stop()` may be called from any thread. `configure()`
before a successful `init()` fails with `ok = false`. `request_stop()` before
`init()` is remembered, and the next `init()` fails with `last_error() ==
"cancelled"`; `deinit()` before `init()` is a no-op.

**Cancellation (best effort).**

`request_stop()` is immediate and idempotent. `init()` checks the flag before
starting and between steps; `process()` checks it before touching the source and
between DeepStream's 100 ms appsink slices. Library waits that expose a timeout
are polled with the flag.

The library cannot interrupt calls that the SDK or driver implements
synchronously. In particular:

- TensorRT engine construction inside the pipeline state transition;
- ONNX Runtime session creation and inference;
- OpenCV camera reads and video codec open/read;
- engine-lock waits owned by another process;
- device teardown.

The documented contract is therefore: `request_stop()` returns immediately; a
blocked operation is reported as an overrun when it exceeds the expected shutdown
bound (`2 x frame interval + 250 ms`), and `process()`/`init()` return
`kCancelled`/`false` only after the blocking call returns. No hard cancellation
bound is promised. A cancelled `init()` cleans up after the blocking call and
reports `last_error() == "cancelled"`; a later `init()` must succeed. Callers
that need a hard bound must isolate the backend in a child process and terminate
it; this is not required for the GTK example.

**Bounded per-frame state (DeepStream).** One map keyed by `source_index`
replaces the separate detection and timing maps:

```cpp
struct FrameState {
  bool seen_by_detector = false;
  bool has_face = false;                 // distinguishes no-face from missing
  std::optional<DetectionMeta> detection;
  std::optional<TimingEntry> timing;
  std::uint32_t revision = 0;
};
```

- A record is created at the first observation of the frame: the mux probe when
  timing is enabled, otherwise the detector probe. The detector probe sets
  `seen_by_detector` and `has_face`, so frames where no face is found still have
  an explicit record.
- Records are erased when the corresponding result is consumed.
- On each mux probe, records older than `inflight_max_age_frames` are evicted,
  and the map is capped at `inflight_max_entries`; exceeding either bound is
  logged and counted.
- A delivered frame whose record is missing, or whose record exists but has
  `seen_by_detector == false`, is **not** treated as no-face. It returns
  `Status::kError` with `"frame state evicted"` / `"frame state incomplete"`, and
  the run reports the count.
- The map is maintained even when timing is disabled, because it carries the
  no-face marker and the applied revision.
- No mutex is held across blocking waits.

## Timing boundaries

| Backend | capture | detect | landmark | consumer_wait | total |
|---|---|---|---|---|---|
| ONNX Runtime | source read | det_pre+det_infer+det_post | lmk_pre+lmk_infer+lmk_post | `kNotApplicable` | read → result |
| DeepStream | `kUnavailable` | convert+detector+detection | preprocess+landmarker | sink wait | mux out → result |

- ORT `active = total - capture`.
- DeepStream `active = total - consumer_wait` (observed; includes upstream
  backpressure when queues fill).
- On a no-face DeepStream frame, `landmark = kNotApplicable`; queue, preprocess
  and tail are reported only as debug stages when they were actually observed.
  No-face frames do not acquire a measured zero for landmark work.
- Debug stages: ORT adds `det_pre/infer/post`, `lmk_pre/infer/post`, `process`;
  DeepStream adds `detector`, `detection`, `convert`, `queue`, `preprocess`,
  `landmarker`, `tail`, `sink_wait`, `parse`, `process`. Overflow/eviction
  counts are reported separately as per-run counters, not as stage timings.
- `deliver_frames` adds the pixel copy/conversion and is excluded from
  benchmark runs.
- All values are wall-clock, not GPU kernel times.

## Build, install, relocatability

- Root options: `FACE_BUILD_ORT` (ON), `FACE_BUILD_DS` (ON only if the SDK is
  found), `FACE_BUILD_TOOLS` (ON), `FACE_BUILD_EVAL` (OFF this iteration),
  `FACE_BUILD_GTK` (OFF), `FACE_INSTALL` (ON), `FACE_DS_SHARED` (ON when
  installing).
- Targets: `face::common` (static), `face::ort`, `face::ds`,
  `face_ort_cli`, `face_ds_cli`. Backends build independently.
- Install: headers, libraries, package configs, and
  `libface_ds_preprocess.so` under `${libdir}/face_ds`.
- Plugin discovery:
  1. explicit `preprocess_lib_path`;
  2. `FACE_DS_PREPROCESS_LIB`;
  3. the directory of the shared `face_ds` library via `dladdr` on a symbol
     exported by `face::ds`;
  4. `${libdir}/face_ds` relative to the executable/library `$ORIGIN` rpath.
  When `face::ds` is linked statically, steps 3 and 4 cannot identify an
  installed backend; the library then fails with a clear message unless an
  explicit path or environment variable is set. Installed builds never point
  back into the source tree; the build-tree path is used only when
  `FACE_DS_UNINSTALLED` is defined.
- `container/build.sh` builds ORT on the host and DS in
  `faceframework-ds:latest` (image already present; clear error if missing);
  `container/run.sh` runs a video through either backend.
- `tests/consumer/` builds against the project-local install prefix for both
  backends (DS consumer inside the image).
- Install staging is project-local: `build/install`. Relocation is tested by
  moving that prefix to another project-local path and by running the consumer
  from a directory that contains only the consumer binary, with the build tree
  renamed or hidden.

## Parity baseline (do this first)

Before touching the mathematical sources:

1. Expose the selected detection's six pixel-space keypoints on the current
   ORT `FaceResult` (no numeric changes), then add `--json PATH
   --sample-every N` to the current `cpp/src/main.cpp` and the same sampling
   option to `face_ds_cli` (which already has `--json`) to dump per-frame
   `frame, has_face, score, presence, box, keypoints, landmarks`.
2. Record alongside each baseline: model file names and hashes, ONNX Runtime or
   TensorRT version, provider, detector variant, input dimensions, coordinate
   units (pixels), serialization precision, and the fixture identity.
3. Generate deterministic clips from `pretrained/portrait.jpg`
   (`tests/fixtures/make_clips.py`: pan, rotate, scale, no-face, multi-face,
   first-frame-face, one-frame-face) and optionally include a real clip via
   `FACE_TEST_VIDEO`.
4. Capture near/far and rotated/`--no-rotate` baselines into
   `tests/baselines/<clip>/<backend>_<variant>.json`: all frames' counts, boxes,
   scores and keypoints; landmarks for 10 sampled frames (keeps files small).
   `--sample-every` controls landmark sampling only; box/score/keypoint records
   are written for every frame.
5. Run the DeepStream baseline twice on the same GPU and host to establish the
   noise floor before choosing tolerances.
6. `tools/compare_baseline.py` re-runs the new library/CLI and compares:
   identical face counts, boxes/landmarks within the recorded noise floor
   (defaults 1e-2 px, scores 1e-3), and keypoints within the same box tolerance.
   The old tree is removed only after this gate passes.

## Commands

```bash
cmake -S . -B build -DFACE_BUILD_DS=OFF && cmake --build build -j
cmake --install build --prefix "$PWD/build/install"
container/build.sh                 # ORT host + DS in the image
container/run.sh --backend ort --video clip.mp4
container/run.sh --backend ds  --video clip.mp4
```

## Acceptance checks

1. ONNX Runtime configures, builds and installs with
   `-DFACE_BUILD_DS=OFF`; DeepStream builds in the image. Neither references
   the other SDK.
2. Consumers under `tests/consumer/` build with `find_package(face_ort)` and
   `find_package(face_ds)` against `build/install`; running the installed DS
   consumer still finds the plugin after the build tree is renamed or hidden and
   the install prefix is moved to another project-local path. A static
   `face::ds` consumer without an explicit plugin path fails with a clear
   message.
3. Baseline gate passes for ORT near/far on generated clips and for DS rotated/
   `--no-rotate`, within the recorded noise floor; face counts and keypoint
   counts are exact.
4. `configure()`: ORT's boundary accounts for an in-flight frame; every
   `has_frame` result carries the applied revision, including no-face frames; no
   ORT result with `frame_index >= boundary` reports an older revision, and no
   DeepStream result with `source_index >= boundary` that reached the detector
   reports an older revision (stress test under TSan). Consecutive updates and
   updates before the first frame behave as documented. Invalid values are
   rejected without changing revision.
5. `init()`/`process()`/`deinit()` are repeatable; `deinit()` twice is safe;
   failed and cancelled inits leave no resources and allow a later successful
   init.
6. Timing states are correct: DS `capture = kUnavailable`; a no-face frame has
   `landmark = kNotApplicable`; ORT `consumer_wait = kNotApplicable`; when both
   are measured, `active <= total`. Disabling timing removes the extra probes
   but keeps the per-frame no-face/revision state.
7. A 5000-frame DS run keeps the per-frame state map bounded with timing both on
   and off. Injected drops produce `frame state evicted` errors rather than
   fabricated no-face results; memory stays flat.
8. `request_stop()` returns immediately and `process()` returns `kCancelled`
   once the current blocking operation completes. A stalled camera read or cold
   engine build is reported as an overrun, not hidden. Cancellation during
   `init()` cleans up and permits a later successful init.
9. When enabled, `deliver_frames` returns owned pixels for both backends; the
   buffer remains valid after the next `process()` call, and DeepStream returns
   RGBA with the expected stride and dimensions.
10. Legacy and new configs resolve identically in Python and C++ (same values);
    config-relative paths work from a different CWD; the MediaPipe task path and
    confidence defaults resolve consistently.
11. No FIFO/percentile/histogram/report code exists under `common/`,
    `onnxruntime/` or `deepstream/`.
