# Four-way evaluation

Compare the project pipelines against native MediaPipe on the same video. Each
approach runs in a separate process in the project image. Docker is not nested.

| Approach | Implementation |
|---|---|
| `py_mp` | MediaPipe Face Landmarker in video mode; always the reference |
| `py_ort` | Python ONNX Runtime pipeline |
| `cpp_ort` | C++ ONNX Runtime backend |
| `cpp_ds` | C++ DeepStream backend |

```mermaid
flowchart LR
    V[Video] --> R[Run reference and candidates]
    R --> F[Frame manifests]
    R --> T[Timing summaries]
    R -.-> C[Optional verification reruns]
    C -.-> A[Align and compare frames]
    F --> A
    A --> S[Summary report]
    T --> S
```

## Reference results

Measured on one host with one clip (1280×720, 30 fps, 2311 frames, warm-up 30).
Results come from one run.

- **Host:**
  - CPU: Intel Core i5-12600K, 10 cores (6P + 4E), 16 threads, up to 4.9 GHz, 20 MiB L3.
  - GPU: NVIDIA RTX 3060, driver 590.48.01.
  - DRAM: 31 GiB DDR4-2400 (ASUS TUF GAMING B660M-PLUS WIFI D4).
  - Theoretical bandwidth: 19.2 GB/s per DDR4-2400 channel, 38.4 GB/s dual channel.
  - Measured bandwidth (STREAM-style triad, GCC `-O3 -fopenmp`, 1 GiB arrays):
    10.4 GB/s at 1 thread, 13.7 GB/s best at 4 threads, 12.2 GB/s at 16 threads.
  - The measured figure is close to one channel's peak. The channel count is not
    verified; `sudo dmidecode -t memory` lists the populated slots.
  - CPU-side stages (`py_mp`, `py_ort`, `cpp_ort`) run on this CPU and share this memory.
- **Alignment:** all approaches aligned on 2311/2311 frames.
- **Frame content vs MediaPipe:**
  - `py_ort` and `cpp_ort`: identical frames (dHash distance 0).
  - `cpp_ds`: mean dHash distance 0.64 (max 4), mean RGB difference max 2.08.
  - C++ runners: `buffer_stable` true for 2310/2310 frames.
- **Agreement with MediaPipe:**

  | Approach | Both | Reference only | Candidate only | Different face | Landmark error px (mean / p95) |
  |---|---|---|---|---|---|
  | `py_ort` | 1968 | 207 | 20 | 9 | 3.19 / 7.74 |
  | `cpp_ort` | 1968 | 207 | 20 | 9 | 3.19 / 7.74 |
  | `cpp_ds` | 1969 | 206 | 19 | 7 | 3.59 / 8.27 |

- **Throughput (steady state, free run):**

  | Approach | FPS | Active p50 (ms) |
  |---|---|---|
  | `py_mp` | 111.8 | — |
  | `py_ort` | 187.2 | 3.41 |
  | `cpp_ort` | 206.8 | 3.31 |
  | `cpp_ds` | 485.6 | 1.54 (observed) |

- **Init:** `cpp_ds` took about 40 s on a cold cache, mostly TensorRT engine
  builds. Warm runs reuse the cache.
- **Open item:** the reference reports 207 detections that both ONNX paths miss.
  Check this on other footage before relying on the models.
- **Scope:** accuracy measures agreement with MediaPipe, not ground truth.
  Total times are not comparable across backends.
- The full report is in `runs/<run_id>/summary.md`.

## Run

Complete [setup](setup.md), including model preparation and both backend builds.
Then select a video:

```bash
container/run.sh --eval --video /path/to/clip.mp4 \
  --approaches py_ort,cpp_ort,cpp_ds --warmup 30 --verify-frames
```

- `--approaches` selects candidates only. `py_mp` always runs.
- For an ORT-only comparison, use `--approaches cpp_ort`.
- `--verify-frames` is optional but recommended. It reruns each approach to
  check frame identity. C++ runners also check delivered-buffer stability.

## Configuration

- Default: `eval/eval.json`. Select another with `--config PATH` after `--eval`.
- The JSON sets runner environments, shared runtime config, output directory,
  timeout, alignment, matching, and verification thresholds.
- JSON paths resolve from the repository root, not the JSON file's directory.
- An explicit `--runs-dir` must be inside the repository.

## Results

Results default to `runs/<run_id>/`:

| File | Content |
|---|---|
| `<approach>.jsonl` | Accuracy header and per-frame records |
| `<approach>.frames.jsonl` | Frame manifest for alignment |
| `<approach>.timing.json` | Bounded timing summary |
| `<approach>.log` | Runner log |
| `summary.json`, `summary.md` | Combined report |

A failed backend does not stop the others. Its log tail appears in the report.

## Interpret alignment and verification

- Frames are paired by source presentation timestamp (PTS), without per-run
  timestamp normalization. The default tolerance is half the local reference
  frame interval.
- Missing or unreliable timestamps are flagged. Fallback pairing requires
  content confirmation.
- When both timestamp sets are trustworthy, the PTS gate is authoritative. A
  timestamp mismatch cannot become a content match across time.
- Verification checks fingerprints on every comparable pair. The report shows
  dHash, mean RGB, and histogram differences.
- Failed or identity-mismatched verification excludes that approach's accuracy.
- C++ runners also check buffer stability after processing the next frame.
  `buffer_stable = false` violates the delivery contract. The last frame has no
  subsequent stability check.

## Interpret accuracy

- Geometry uses the intersection of comparable frames across approaches.
- Processed-size mismatches are reported as `scaled` and excluded from geometry.
  Their timing can still be reported.
- By default, faces match if box IoU is at least 0.3 **or** centroid distance
  is at most 0.25 times the reference interocular distance. Both are configurable.
- Unmatched faces and one-sided detections are reported separately.
- Landmark error is two-dimensional; the stacks normalize depth differently.
  Missing MediaPipe values remain null, not zero.

## Interpret timing

- The collector retains at most 1024 records per phase: warm-up and steady state.
  Percentiles use this bounded sample; throughput uses the full steady wall span.
- Accuracy records contain no timing fields.
- The benchmark disables frame delivery. Verification enables delivery and
  disables timing, keeping fingerprint work out of the benchmark.
- Stage timings measure wall-clock spans, not GPU kernel time.
- `total` is not directly comparable across backends. ORT starts at source
  read; DeepStream starts at mux output. MediaPipe reports its overall task call.
- DeepStream `active` is *observed* and can include upstream backpressure.
  Use `--slow-consumer-ms N` to demonstrate it, or a GPU profiler for kernel time.
- The default run is free-running. It does not pace frames to the video FPS.
  Only the GTK app paces playback.
