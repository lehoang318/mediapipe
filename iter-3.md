# Iteration 3 — GTK example

## Goal

A GTK application that runs either C++ backend on a video file or a camera,
shows the processed frame with annotations, terminates through all required
paths, and prints a FIFO-based runtime report exactly once.

## Binaries and backend selection

Backend selection is a build-time choice expressed as two binaries that share
one UI module:

- `face_gtk_ort` links `face::ort`
- `face_gtk_ds` links `face::ds`

`container/run.sh --gtk --backend ort|ds` selects the binary; `gtk.backend` in
the config must match it, otherwise the app exits with a clear error. This keeps
the host build possible without DeepStream and avoids a plugin loader.

Toolkit: **GTK4 C API** (`gtk/gtk.h`, `glib`, `gdk`), not gtkmm. The shared UI
module uses `GtkApplication`, `GtkWindow`, `GtkPicture` +
`GdkMemoryTexture`, `GtkShortcutController`, `g_idle_add` and `GMainLoop`. No
`libgtkmm-4.0-dev` dependency; `container/*` install `libgtk-4-dev` only.

The app uses `init()`, `process()`, `configure()`, `request_stop()`,
`deinit()`, `init_ms()` and the `face::eval_fifo` collector. No backend
internals.

## Inputs

- Shared JSON config from iteration 1.
- `--video PATH` or `--camera INDEX`, `--pace/--no-pace`, `--max-frames N`,
  `--warmup N`, `--report PATH`, `--no-timing`.
- The app forces `runtime.deliver_frames = true`.
- The app forces `runtime.timing = true` unless `--no-timing` is given, because
  the exit report requires per-stage measurements. With `--no-timing` the
  report states which fields are unavailable instead of printing zeros.

## Frame delivery

`Result` carries identity (`frame_index`, `source_index`, `pts_ns`, `width`,
`height`) on every frame; `Result::frame` carries owned pixels when delivery is
enabled, so annotations always match the displayed image. Delivery is
implemented in iteration 1:

- ONNX Runtime: BGR from OpenCV, returned as a copy.
- DeepStream: the appsink caps become `video/x-raw,format=RGBA` in system
  memory (an `nvvideoconvert` after the landmarker when delivery is on); the
  library returns RGBA plus stride and dimensions. The copy is opt-in and
  documented; it changes `tail`/`active` and is excluded from benchmarks.

The app wraps pixels in `cv::Mat` according to `PixelFormat` (`kBgr8` for ORT,
`kRgba8` for DeepStream), draws the box/6 keypoints/14 overlay points with
`draw_face(const face::Face&)` and the HUD with `draw_hud` (shared
`tools/render` target), converts to RGBA when needed, and uploads to a
`GdkMemoryTexture` for `GtkPicture`. DeepStream coordinates are in the delivered
frame's space, so no rescaling is needed.

## Threading and teardown

- One worker thread owns the backend: it calls `init()`, the `process()` loop,
  and `deinit()` on that same thread.
- Results pass to the UI through a mutex-protected single slot plus
  `g_idle_add`; a newer frame overwrites an undisplayed one, while every
  processed frame reaches the statistics collector.
- `request_stop()` is called from the UI thread; the worker observes
  `Status::kCancelled` and exits. Pacing waits are interruptible: they wait on a
  condition variable with a deadline and wake on stop.
- Shutdown is asynchronous. The UI never blocks the main loop in `join()`:
  1. set the shutdown flag and call `request_stop()`;
  2. keep the main loop running, show a "stopping" state, and start a timeout
     for the expected bound (`2 x frame interval + 250 ms`, longer for camera
     drivers);
  3. the worker exits its loop, calls `deinit()` itself, sets an atomic
     `worker_done` flag, and schedules a `g_idle_add` completion callback;
  4. the UI callback joins the already-finished thread, writes the report once,
     and quits;
  5. if the timeout fires first, the UI keeps the "stopping" state and logs the
     overrun; it does not join or tear down from the wrong thread.
- `init()` is cancellable between steps (engine build polls the stop flag), but
  the SDK call itself may block. Closing during a cold TensorRT build keeps the
  UI responsive, reports the overrun if the bound passes, and exits only after
  the blocking call returns.

## Pacing and timing reporting

- File playback is paced in real time by default: the worker waits before
  consuming the next frame until the source clock reaches
  `pts_ns - first_trusted_pts` when PTS is trusted, otherwise
  `source_index / fps` (container fps, config fallback). `--no-pace` removes the
  delay. The wait is interruptible.
- Pacing happens in the application, so it must not be reported as processing
  cost:
  - `active` is the observed processing latency: ORT `total - capture`;
    DeepStream `total - consumer_wait`.
  - DeepStream's `consumer_wait` captures frames that queued at appsink, but
    once the bounded queues fill, upstream backpressure remains inside `active`.
    The report labels it **observed active**; it is not claimed to be
    pacing-free.
  - The HUD and report show playback fps (pacing), processed fps, and observed
    `active` p50 separately. Benchmark throughput is measured headlessly
    (iteration 2) with a saturated consumer and no frame delivery.
  - The HUD shows source fps, processed fps, observed `active` p50, frame index,
    backend, and score or "no face". Paused playback is not offered (no
    requirement); the camera path runs at device rate.
- DeepStream may decode ahead; appsink `max-buffers` bounds the queue.

## Statistics

- App-side `face::eval_fifo`: one FIFO of at most 1024 records per phase
  (warm-up, steady), oldest evicted; warm-up summarized separately and cleared
  before steady state. Same contract as iteration 2.
- `--warmup N` defaults to 30 for files and 10 for cameras.
- Exit report: backend, init time, warm-up summary, steady window label,
  per-field `active` p50/p95/max, `consumer_wait`, throughput split
  (processing vs playback), processed frames, display frames dropped, and
  explicit unavailable/not-applicable fields. The DeepStream observed-active
  caveat is printed with the latency table.
- With `--no-timing`, the report prints "timing disabled" for measured fields
  and still reports processed/displayed frame counts and throughput.
- `--report PATH` writes the same data as JSON.

## Termination

One `std::once_flag`-guarded path handles:

- `Ctrl+W` via a `GtkShortcutController` shortcut
- `Alt+F4` / window close (`close-request`)
- `Status::kEndOfStream`
- backend error / camera disconnect
- `Ctrl+C` via `g_unix_signal_add(SIGINT)`

Only the worker calls `deinit()`; the UI marks shutdown in progress, ignores
re-entrant events, keeps the main loop responsive while waiting, then writes the
report once after the worker's completion callback and quits.

## Camera support

ONNX Runtime: OpenCV `VideoCapture(index)`, fps from `source.camera_fps` /
`CAP_PROP_FPS`. Camera reads are not interruptible: the worker returns after the
current read or driver error, and the UI reports an overrun if the shutdown
bound is exceeded.

DeepStream: an explicit source branch instead of `nvurisrcbin`:

```
v4l2src device=/dev/videoN do-timestamp=true !
video/x-raw,width=W,height=H,framerate=F/1 !
nvvideoconvert gpu-id=G !
capsfilter caps=video/x-raw(memory:NVMM),width=OW,height=OH !
mux.sink_0
```

with `nvstreammux live-source=1` and a `batched-push-timeout` of one frame
interval; file sources keep `nvurisrcbin` + `live-source=0`. `init()` fails with
`last_error()` for a missing device or unsupported caps.

Live-source notes: wall-clock stages include device jitter; DeepStream `total`
still starts at mux output; display drops do not affect statistics; observed
`active` excludes consumer wait but includes live pacing jitter and any upstream
backpressure.

## Build and containers

GTK is not installed on the host; the example is optional:

- `FACE_BUILD_GTK` defaults ON only when GTK4 is found; otherwise skipped with a
  status message, and headless targets are unaffected.
- `container/Dockerfile.gtk`: Ubuntu + `libgtk-4-dev` + OpenCV + ONNX Runtime
  for `face_gtk_ort`.
- `container/Dockerfile.ds-gtk`: `FROM faceframework-ds:latest` +
  `libgtk-4-dev` for `face_gtk_ds`.
- `container/build.sh --gtk` builds both; `container/run.sh --gtk --backend ...`
  runs them. The run script forwards `DISPLAY` and the X11 socket (or the
  Wayland runtime directory) and fails with a clear error when no display is
  available, rather than starting a GTK app that cannot open a window.
- Install and container staging stay project-local (`build/install`), matching
  iteration 1.

## Acceptance checks

1. Video plays through both binaries with annotations aligned to displayed
   pixels; box, keypoints and 14-point overlay match the Python reference on a
   sample frame.
2. Camera input works through both; unplugging yields a clean error, and the UI
   reports an overrun if the driver blocks past the shutdown bound.
3. `Ctrl+W`, window close/`Alt+F4`, stream end and `Ctrl+C` each stop the worker,
   call `deinit()` once from the worker, and print the report once.
4. UI stays responsive on a long file and on camera input, including while a
   cold TensorRT engine build is being cancelled; dropped display frames are
   counted without corrupting statistics.
5. FIFO stays capped at 1024 per phase; the report labels the window and marks
   unavailable fields.
6. With timing enabled by default, the steady-state report contains a measured
   `active`, plus `consumer_wait` where applicable (DeepStream). With
   `--no-timing`, it prints "timing disabled" and no fabricated zeros.
7. A paced run and a saturated headless benchmark are reported separately;
   observed `active` may rise under a slow paced consumer and the report says
   so, rather than claiming equality.
8. A headless build without GTK still configures and builds libraries and CLI
   tools.
9. Missing model/camera or invalid config fails `init()`, closes cleanly, and
   prints the report at most once.
10. Closing during a cold TensorRT engine build keeps the UI responsive,
    reports an overrun if the bound passes, and exits after the blocking call
    returns with `deinit()` called on the worker.
