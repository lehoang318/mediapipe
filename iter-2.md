# Iteration 2 — MediaPipe reference and four-way evaluation

## Goal

Compare four implementations against a native MediaPipe reference, with a
defined identity/alignment contract and a bounded statistics protocol outside
the C++ libraries.

Approaches: Python MediaPipe (reference), Python ONNX Runtime, C++ ONNX
Runtime, C++ DeepStream.

## Runner architecture

Statistics and framing live in `eval/`, not in `face::ort`/`face::ds`:

```
eval/
  CMakeLists.txt
  include/face_eval/fifo.hpp        # header-only collector, C++ target face::eval_fifo
  runners/{ort_main.cpp,ds_main.cpp}  # link one backend + face::eval_fifo
  runners/{ort,mediapipe}.py
  collector.py                      # Python mirror of the FIFO collector
  run.py                            # orchestrator
  configs/eval.json
```

- `eval_runner_ort` / `eval_runner_ds` are separate executables (not the
  `tools/` CLIs): they enable `runtime.timing`, own the FIFO collector, and
  write accuracy JSONL, a frame manifest, and `timing_summary.json`. This keeps
  stats out of the libraries while avoiding unbounded per-frame timing logs.
- `py_ort` runs `faceframework.pipeline.BiggestFacePipeline` and times
  `detect`/`landmark_single` with the same collector.
- `py_mp` runs `mediapipe.tasks.vision.FaceLandmarker` and records only overall
  call time.
- The orchestrator invokes each runner in its own process and environment:
  `.venv` for `py_ort`, `.venv-eval` for `py_mp` (MediaPipe may require
  `numpy < 2` while `requirements.txt` requires `numpy >= 2`), host binaries or
  `container/run.sh --backend ds` for the C++ runners. Interpreter paths and the
  DS command template come from `eval.json`.
- No runner imports another runner's code; the JSONL/JSON schemas are the
  contract.
- `deliver_frames` for both backends is implemented in iteration 1, so
  `--verify-frames` does not depend on iteration 3.

## Accuracy schema (JSONL, one line per frame)

```json
{"approach":"cpp_ds","frame_index":17,"source_index":17,"pts_ns":566700000,
 "status":"ok","width":1920,"height":1080,
 "face":{"score":0.93,"presence":null,
         "box":[x,y,w,h],"box_source":"detector",
         "keypoints":[[x,y]],
         "landmarks":[[x,y,z]]}}
```

- `face` is `null` on a no-face frame with `status:"ok"`; a failed frame uses
  `status:"error"` and an `error` string.
- `score`, `presence`, `keypoints` and `box` are **nullable**. MediaPipe
  exposes no detector score, keypoints or detector box, and the Face Landmarker
  result has no landmark-presence score. It reports `score: null`,
  `presence: null`, `keypoints: null`, `box: null`, or a box with
  `box_source:"landmarks"` when the evaluator derives one. Comparisons only use
  boxes with the same `box_source` and only presences where both sides provide
  one.
- Landmarks are 2D-comparable: error metrics use `x, y` only. `z` is kept for
  records but excluded from metrics (MediaPipe normalizes z by image width, the
  C++ paths scale it by ROI width).
- `pts_ns` is the source PTS (`-1` if unavailable); `width`/`height` are the
  processed frame size. Coordinates are pixels in that size.
- A run header line records versions, provider/delegate, model paths and
  hashes, detector variant, precision, `source_index_domain`, `pts_source`,
  `pts_quality`, and the resolved config.
- A separate `<approach>.frames.jsonl` manifest records
  `{frame_index, source_index, pts_ns, width, height, dhash?, mean_rgb?}` for
  every processed frame. The manifest is the alignment source; the accuracy
  file remains the metric payload.

## Alignment

Order alone is not sufficient. Alignment uses absolute timestamps plus frame
content when available, never per-run normalization:

1. **Timestamp gate.** Use absolute `pts_ns` values from the source (not
   relative to each run's first frame). A candidate frame matches a reference
   frame when
   `abs((candidate_pts + pts_offset_ns) - reference_pts) <= pts_tolerance_ns`
   (`eval.pts_tolerance_ns`, default: half the local reference interval). A
   missing first frame is detected because no candidate timestamp matches the
   reference's first timestamp. `eval.pts_offset_ns` is an explicit constant for
   a known container/decoder origin difference; it is never auto-estimated from
   the first frames. Runs whose `pts_source` classes differ (source PTS vs
   nominal frame timing) are marked `timing_basis_mismatch` and do not use the
   timestamp gate.
2. **Timestamp quality.** Alignment trusts PTS only when every involved run
   reports `pts_quality: "ok"` and strictly increasing timestamps. Repeated,
   decreasing or missing timestamps mark that run's affected range
   `pts_unreliable`.
3. **Index gate.** Matched PTS must preserve `source_index` order. If the
   timestamps match but the ordinals imply cross-order, mark the range
   `alignment_ambiguous`.
4. **Fallback.** When timestamps are unavailable or unreliable, pair by
   `source_index` only if `--verify-frames` confirms the same frame content;
   otherwise mark the pair `alignment_unverified` and exclude it from accuracy
   metrics. Silence is never treated as a match.
5. **Gaps.** A PTS jump larger than 1.5 local frame intervals, a missing index,
   or a missing manifest record marks the affected range `missing` for that
   approach; boundary frames are excluded rather than paired across the gap.
   For variable frame rate the local interval is used, and the report records
   `timing_basis: "pts" | "nominal_fps"`.
6. **Coverage.** The evaluator reports the intersection of aligned frames and
   excludes non-intersecting ranges.

### Frame-content verification

`--verify-frames` re-runs with `deliver_frames` and timing disabled:

- compute a 64-bit dHash of a 64x64 grayscale downsample;
- also compute mean RGB per channel and a coarse 8-bin channel histogram to
  report color differences (grayscale alone cannot);
- compare hashes with a configurable Hamming tolerance for adjacent-frame
  similarity, and color summaries with a configurable threshold.

A gross hash mismatch means the frames differ; such runs are not used for
accuracy. A hash match does not prove identity for near-identical adjacent
frames, so it is corroborating evidence, not a replacement for PTS.

The geometric precondition is equal processed dimensions. The orchestrator sets
`deepstream.output_width/height` to the source size for evaluation; a run whose
`width/height` differ from the reference is labeled `scaled` and excluded from
landmark/box metrics (timing still reported). `--verify-frames` covers the
remaining decoder/color differences.

## MediaPipe reference

- Model: `models.face_landmarker_task` from the shared config.
- `running_mode=VIDEO`, `num_faces=1`, monotonic timestamps from source PTS
  (`CAP_PROP_POS_MSEC`) or `round(index * 1000 / fps)`, forced strictly
  increasing; record which basis was used.
- Confidence settings: `face.min_detection_confidence` (fallback
  `face.min_score`), `face.min_face_presence_confidence`,
  `face.min_tracking_confidence`. `face.nms_iou` does not apply to the task and
  is documented; warn when it differs from the default.
- Report **overall detect-for-video time only**; no detector/landmark split.
  The timing summary maps it to `overall` and marks `capture`, `detect` and
  `landmark` unavailable.
- `score`, `presence`, `keypoints` and `box` are null in the accuracy schema;
  the evaluator derives a landmark box only when needed for matching, with
  `box_source:"landmarks"`.
- MediaPipe landmarks are normalized to the input image; the runner multiplies
  `x` and `y` by the processed width and height before serializing pixels.
  Landmark z is kept in MediaPipe's normalized form and is not used in metrics.
- Never reset the landmarker between frames: tracking and smoothing are the
  reference behavior.
- Warm-up: the first `detect_for_video` call is the first processed frame. With
  `warmup > 0` it belongs to warm-up; with `warmup == 0` it is the first
  steady-state frame flagged `first_call: true`, never initialization.

## Matching and metrics

Both C++ backends return at most the largest face and MediaPipe returns one
tracked face:

- Matching uses a box derived from the 478 landmarks (min/max x and y) for every
  approach, so the geometry is like-for-like even when a backend also exposes a
  detector box. Match when that landmark-box `IoU >= 0.3` **or** its centroid
  distance is `<= 0.25 x reference inter-ocular distance` (configurable; the
  rule and thresholds are printed). The detector box is used only for the
  same-source box-IoU metric, never for cross-backend matching.
- Mismatch with both faces present → `different_face`, no landmark error.
- One side missing → `face_presence_disagreement`.
- MediaPipe may track a different person than the largest face; that is
  reported, never silently resolved.
- The report never claims per-backend multi-face counts beyond the one face the
  API returns.

Metrics: agreement confusion (`both`, `ref_only`, `candidate_only`, `neither`);
matched 2D landmark error mean/median/p95 in pixels and normalized by reference
inter-ocular distance (landmarks 33/263, degenerate denominators excluded);
same-source box IoU; worst per-landmark indices; coverage counts. These are
agreement with a reference, not ground truth.

## Bounded statistics (FIFO 1024)

`face::eval_fifo` (C++) and `eval/collector.py` implement the same contract and
are used by the runners and the GTK app; nothing is added to the backend
libraries:

```cpp
collector.begin_phase(Phase::kWarmup);
collector.add(const FrameTiming&, std::uint64_t frame_index);
collector.begin_phase(Phase::kSteady);   // clears/resets steady storage
Summary s = collector.summary();          // window, per-field availability
```

- One FIFO of at most **1024 records per phase**; insertion evicts the oldest.
- Warm-up has its own FIFO (same cap), is summarized separately, then cleared
  before steady state. If `warmup > 1024`, the summary covers the last 1024 and
  says so.
- The steady window is labeled with `start_frame..end_frame` and count.
- Latency percentiles come from the FIFO; throughput comes from the full
  steady-state wall-clock span.
- Fields are reported per tri-state; `active` is the latency metric,
  `consumer_wait` is reported separately.
- `timing_summary.json` is written by each runner and includes `init_ms`, the
  steady window, per-field statistics, availability, and the DeepStream
  observed-active caveat. Accuracy JSONL carries no timing, so the 1024 cap is
  never bypassed.
- Warm-up counts against the same frame sequence used for accuracy: warm-up
  frames are also excluded from accuracy metrics and gaps are reported.

## Timing protocol and throughput

- Runners enable `runtime.timing`; accuracy serialization happens outside the
  measured window and is not included in throughput.
- Two separate modes are reported:
  - **Observed run**: consumer loop as fast as the backend allows; report
    observed `active`, `consumer_wait`, and processed fps.
  - **Paced run** (optional, GTK): playback fps separately; observed `active`
    may include upstream backpressure when queues fill, and is labeled as such.
  - **Benchmark mode**: saturated consumer, no accuracy writing during the timed
    span, no frame delivery; report benchmark throughput.
- No claim is made that paced and unpaced `active` are equal.

## Orchestration and report

```bash
python -m eval.run --config eval/configs/eval.json --video clip.mp4 \
    --approaches mp,py_ort,cpp_ort,cpp_ds --warmup 30
```

Runs sequentially, fails with per-run logs if a backend fails, writes
`runs/<run_id>/{approach}.jsonl`, `{approach}.frames.jsonl`,
`{approach}.timing.json`, `summary.json`, `summary.md`.

Report: versions/providers/precision; accuracy matrix vs MediaPipe with
exclusions; alignment quality (`pts_quality`, `timing_basis_mismatch`,
`alignment_ambiguous`, `alignment_unverified`, `missing` counts); init time;
warm-up summary; steady window label and latency (p50/p95/max of `active`, plus
`consumer_wait`);
benchmark throughput; timing availability matrix; caveats (tracked vs per-frame,
short-range detector, scaling/color preconditions, non-configurable MediaPipe
NMS, observed-active backpressure). The report also states that `total` spans
are not directly comparable across backends: ORT starts at the source read,
DeepStream starts at mux output, and MediaPipe reports only the overall
detect-for-video call. Stage metrics are compared only where their spans are
equivalent, and the span definitions are printed with the table.

## Acceptance checks

1. One command produces the report: `py_mp` from `.venv-eval`, others from their
   configured environments; versions match the header lines.
2. Alignment: clips with a missing first frame, a missing middle frame, repeated
   timestamps, unavailable PTS, and variable frame rate produce
   `missing`/`pts_unreliable`/`alignment_ambiguous`/`alignment_unverified`
   counts and no silent shifted pairing.
3. `--verify-frames` reports decode/color differences, fails closed on a gross
   frame mismatch, and never treats a hash-only match as proof when PTS is
   unavailable without flagging it.
4. A scaled run (`width/height` ≠ source) is excluded from geometry metrics and
   labeled; the equal-size run is included.
5. A clip where the tracked face is not the largest yields `different_face`, not
   a zero-error match; MediaPipe's null score/keypoints/box/presence are
   serialized as null, not zero.
6. No-face and multi-face clips produce correct confusion counts and no
   fabricated errors.
7. FIFO never exceeds 1024 per phase on a 3000+ frame run; the window is
   labeled; warm-up is excluded; no per-frame timing file exists.
8. `--warmup 0` flags MediaPipe's first call as the first steady frame; it is not
   counted as initialization.
9. Rotated/tilted clip: all four run and matched frames report error.
10. Unavailable/not-applicable fields appear as such in summaries; no stats code
    is linked into `face_ort` or `face_ds`.
11. A deliberately slow consumer produces a higher `consumer_wait`, and the
    report labels observed `active` as potentially including upstream
    backpressure instead of claiming equal latency with the saturated run.
12. `--verify-frames` uses iteration 1's delivered frames and confirms that
    returned pixels match the corresponding result identity after the next
    `process()` call.
