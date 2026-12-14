#include "ui.h"

#include <face/ini.hpp>
#include <face_eval/fifo.hpp>

#include "render.h"

#include <gtk/gtk.h>
#include <glib-unix.h>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <optional>
#include <signal.h>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace face_gtk {
namespace {

using Clock = std::chrono::steady_clock;

double duration_ms(const Clock::duration& d) {
  return std::chrono::duration<double, std::milli>(d).count();
}

std::string fmt(double value, int precision = 1) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(precision) << value;
  return os.str();
}

std::string to_str(long long value) { return std::to_string(value); }

gboolean on_worker_done(gpointer user_data);

// ---------------------------------------------------------------------------
// Command line
// ---------------------------------------------------------------------------

void usage(const char* argv0, const char* backend) {
  std::cerr
      << "usage: " << argv0 << " [options]\n"
      << "  --config PATH       INI config (default: $FACE_REPO_ROOT/config/config.ini,\n"
      << "                      then ./config/config.ini, then built-in defaults)\n"
      << "  --video PATH        input video file (overrides source.video)\n"
      << "  --camera INDEX      camera device index (overrides source.camera)\n"
      << "  --pace              pace file playback in real time\n"
      << "  --no-pace           run unpaced (full speed; undisplayed frames\n"
      << "                      are overwritten and counted)\n"
      << "  --min-score F       detector score threshold, applied via\n"
      << "                      configure() after init (overrides face.min_score)\n"
      << "  --nms-iou F         NMS IoU threshold, applied via configure()\n"
      << "                      after init (overrides face.nms_iou)\n"
      << "  --max-frames N      stop after N frames (0 = whole source)\n"
      << "  --warmup N          warm-up frames before the steady phase\n"
      << "                      (default: 30 for files, 10 for cameras)\n"
      << "  --report PATH       write the runtime report as JSON\n"
      << "  --no-timing         disable per-stage timing (the report states\n"
      << "                      which fields are unavailable)\n"
      << "\n"
      << "This binary is face_gtk_" << backend << "; gtk.backend in the config\n"
      << "must be \"" << backend << "\".\n"
      << "Ctrl+W, window close (Alt+F4), Ctrl+C, stream end and backend errors\n"
      << "stop the worker and print the runtime report exactly once.\n";
}

}  // namespace — helpers only; the public entry points below have external
// linkage.

// ---------------------------------------------------------------------------
// Public command-line entry points
// ---------------------------------------------------------------------------

Options parse_options(int argc, char** argv, const char* backend) {
  Options opt;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      auto value = [&](const char* name) -> std::string {
        if (i + 1 >= argc) {
          std::cerr << "error: " << name << " requires a value\n";
          std::exit(2);
        }
        return argv[++i];
      };
      if (arg == "--config") {
        opt.config_path = value("--config");
      } else if (arg == "--video") {
        opt.video = value("--video");
      } else if (arg == "--camera") {
        opt.camera = std::stoi(value("--camera"));
        opt.have_camera = true;
      } else if (arg == "--pace") {
        opt.have_pace = true;
        opt.pace = true;
      } else if (arg == "--no-pace") {
        opt.have_pace = true;
        opt.pace = false;
      } else if (arg == "--min-score") {
        opt.min_score = std::stof(value("--min-score"));
        opt.have_min_score = true;
      } else if (arg == "--nms-iou") {
        opt.nms_iou = std::stof(value("--nms-iou"));
        opt.have_nms_iou = true;
      } else if (arg == "--max-frames") {
        opt.max_frames = std::stol(value("--max-frames"));
      } else if (arg == "--warmup") {
        opt.warmup = std::stoi(value("--warmup"));
        opt.have_warmup = true;
      } else if (arg == "--report") {
        opt.report_path = value("--report");
      } else if (arg == "--no-timing") {
        opt.no_timing = true;
      } else if (arg == "-h" || arg == "--help") {
        usage(argv[0], backend);
        std::exit(0);
      } else {
        std::cerr << "error: unknown option " << arg << "\n";
        usage(argv[0], backend);
        std::exit(2);
      }
    }
  } catch (const std::exception& e) {
    std::cerr << "error: invalid numeric option: " << e.what() << "\n";
    std::exit(2);
  }
  if (opt.have_camera && opt.camera < 0) {
    std::cerr << "error: --camera must be >= 0\n";
    std::exit(2);
  }
  if (opt.max_frames < 0) {
    std::cerr << "error: --max-frames must be >= 0\n";
    std::exit(2);
  }
  if (opt.have_min_score &&
      !(opt.min_score > 0.0f && opt.min_score < 1.0f)) {
    std::cerr << "error: --min-score must be in (0, 1)\n";
    std::exit(2);
  }
  if (opt.have_nms_iou && !(opt.nms_iou >= 0.0f && opt.nms_iou < 1.0f)) {
    std::cerr << "error: --nms-iou must be in [0, 1)\n";
    std::exit(2);
  }
  if (opt.have_warmup && opt.warmup < 0) {
    std::cerr << "error: --warmup must be >= 0\n";
    std::exit(2);
  }
  if (opt.have_warmup && opt.warmup > 1024) {
    std::cerr << "error: --warmup must be <= 1024 (the FIFO capacity)\n";
    std::exit(2);
  }
  return opt;
}

bool prepare_config(const Options& opt, const std::string& backend,
                    face::Config* config, std::string* error) {
  if (!opt.video.empty()) config->source.video = opt.video;
  if (opt.have_camera) {
    config->source.camera = opt.camera;
    config->source.has_camera = true;
  }
  if (opt.have_pace) config->source.pace = opt.pace;

  // The app annotates delivered pixels and needs per-stage timing for the
  // exit report; both are forced.
  config->runtime.deliver_frames = true;
  config->runtime.timing = !opt.no_timing;

  if (!config->source.has_camera && config->source.video.empty()) {
    *error = "--video or --camera is required "
             "(or set source.video/source.camera in the config)";
    return false;
  }

  // gtk.backend must name this binary's backend. The shared config parser
  // does not carry GTK keys; read the raw file.
  if (config->config_path.empty()) {
    *error = "no config file found; gtk.backend must be \"" + backend +
             "\" for this binary (pass --config or create config/config.ini)";
    return false;
  }
  std::ifstream in(config->config_path);
  if (!in) {
    *error = "cannot read " + config->config_path;
    return false;
  }
  face::IniSections sections;
  std::string parse_error;
  if (!face::ParseIni(in, &sections, &parse_error)) {
    *error = "invalid config " + config->config_path + ": " + parse_error;
    return false;
  }
  std::string value;
  const auto gtk = sections.find("gtk");
  if (gtk != sections.end()) {
    const auto backend_value = gtk->second.find("backend");
    if (backend_value != gtk->second.end()) value = backend_value->second;
  }
  if (value.empty()) {
    *error = "gtk.backend is not set; set it to \"" + backend +
             "\" for this binary (face_gtk_" + backend + ")";
    return false;
  }
  if (value != backend) {
    *error = "gtk.backend is \"" + value + "\" but this binary is face_gtk_" +
             backend + "; set gtk.backend to \"" + backend + "\"";
    return false;
  }

  if (!face::ValidateConfig(*config, error)) return false;
  return true;
}

namespace {

// ---------------------------------------------------------------------------
// Runtime context
// ---------------------------------------------------------------------------

// One displayed frame: owned RGBA pixels ready for texture upload.
struct DisplayFrame {
  std::vector<std::uint8_t> rgba;
  int width = 0;
  int height = 0;
  std::uint64_t frame_index = 0;
};

// Report data produced by the worker; read once after worker_done.
struct RunRecord {
  std::string backend_description;
  std::string source;
  bool is_camera = false;
  bool paced = false;
  std::string exit_reason;
  bool init_failed = false;
  double init_ms = 0.0;
  std::string configure_note = "not used";
  bool timing_enabled = true;
  int warmup_n = 0;
  long processed = 0;
  long with_face = 0;
  long display_shown = 0;
  long display_dropped = 0;
  double src_fps = 0.0;
  double proc_fps_ema = 0.0;
  face_eval::Summary collector;
  std::vector<std::string> caveats;
};

// Interruptible pacing wait (stop wakes every waiter).
class Pacer {
 public:
  void request_stop() {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
    cv_.notify_all();
  }

  // Returns false when a stop was requested; true once the deadline passed.
  bool wait_until(Clock::time_point deadline) {
    std::unique_lock<std::mutex> lock(mutex_);
    while (!stop_) {
      if (Clock::now() >= deadline) return true;
      cv_.wait_until(lock, deadline);
    }
    return false;
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  bool stop_ = false;
};

struct RunContext {
  RunContext(face_gtk::Backend& backend, const face::Config& config,
             const Options& opt)
      : backend(backend), config(config), opt(opt) {}

  face_gtk::Backend& backend;
  const face::Config& config;
  const Options& opt;

  // Resolved setup (fixed before the threads start).
  bool is_camera = false;
  int warmup_n = 30;
  bool pace = false;          // effective pacing (files only)
  double default_fps = 30.0;  // fallback/pacing fps
  std::string backend_desc;
  std::string hud_backend;
  std::string source_desc;

  // Control (any thread).
  std::atomic<bool> stopping{false};
  std::atomic<bool> worker_done{false};
  std::atomic<bool> display_idle_queued{false};
  std::atomic<bool> report_written{false};
  std::atomic<double> live_src_fps{0.0};
  Pacer pacer;
  // Written before stopping.store() by the shutdown path; the worker reads
  // it after observing stopping (seq_cst store/load ordering).
  std::string shutdown_reason;
  guint shutdown_bound = 0;

  // Worker -> UI display slot.
  std::mutex slot_mutex;
  std::optional<DisplayFrame> pending;

  // Worker-only bookkeeping.
  face_eval::Collector collector;
  bool steady_started = false;
  Clock::time_point steady_wall_start {};
  Clock::time_point steady_wall_end {};

  // UI (main thread only).
  GtkApplication* app = nullptr;
  GtkWindow* window = nullptr;
  GtkPicture* picture = nullptr;
  std::string base_title;
  bool activated = false;
  std::once_flag shutdown_once;
  guint shutdown_timeout = 0;

  RunRecord record;
  std::thread worker_thread;
  int exit_code = 0;
};

// ---------------------------------------------------------------------------
// Display
// ---------------------------------------------------------------------------

void show_texture(RunContext& ctx, const DisplayFrame& df) {
  if (df.width <= 0 || df.height <= 0 || df.rgba.empty()) return;
  // The window keeps its fixed default size (960x540) and the picture uses
  // GTK_CONTENT_FIT_CONTAIN: gtk_window_set_default_size() has no effect once
  // the window has been presented, so the frame size cannot drive it here.
  // The texture owns a copy of the pixels through GBytes, so no manual
  // buffer lifetime management is needed (a replaced texture stays valid
  // while the renderer still references it).
  GBytes* bytes = g_bytes_new(df.rgba.data(), df.rgba.size());
  GdkTexture* texture = gdk_memory_texture_new(
      df.width, df.height, GDK_MEMORY_R8G8B8A8, bytes,
      static_cast<gssize>(df.width) * 4);
  g_bytes_unref(bytes);
  if (texture) {
    gtk_picture_set_paintable(ctx.picture, GDK_PAINTABLE(texture));
    // The picture holds its own reference; drop ours.
    g_object_unref(texture);
  }
}

gboolean display_cb(gpointer user_data) {
  RunContext* ctx = static_cast<RunContext*>(user_data);
  ctx->display_idle_queued.store(false);
  DisplayFrame df;
  {
    std::lock_guard<std::mutex> lock(ctx->slot_mutex);
    if (!ctx->pending) return G_SOURCE_REMOVE;
    df = std::move(*ctx->pending);
    ctx->pending.reset();
  }
  ++ctx->record.display_shown;
  show_texture(*ctx, df);
  return G_SOURCE_REMOVE;
}

// ---------------------------------------------------------------------------
// Worker
// ---------------------------------------------------------------------------

void annotate_and_push(RunContext& ctx, face::Result& result, double src_fps,
                       double proc_ema, const std::deque<double>& active_ring) {
  // Pixel delivery is forced on; the guard keeps the worker safe if a
  // future backend ever omits the frame.
  if (!result.frame) return;
  face::Frame& delivered = *result.frame;
  const int w = result.width;
  const int h = result.height;
  if (w <= 0 || h <= 0 || delivered.stride <= 0) return;

  const bool rgba_source = delivered.format == face::PixelFormat::kRgba8;
  cv::Mat canvas(h, w, rgba_source ? CV_8UC4 : CV_8UC3,
                 delivered.pixels.data(), delivered.stride);
  cv::Mat draw;
  if (rgba_source) {
    cv::cvtColor(canvas, draw, cv::COLOR_RGBA2BGR);
  } else {
    draw = canvas;  // shares the buffer; annotations draw in place
  }
  if (result.face) draw_face(draw, *result.face);

  // HUD: source fps, processed fps, observed active p50, score/frame/backend.
  std::vector<std::string> lines;
  char buf[192];
  char active_str[48];
  if (!active_ring.empty()) {
    std::vector<double> sorted(active_ring.begin(), active_ring.end());
    std::sort(sorted.begin(), sorted.end());
    const std::size_t rank = static_cast<std::size_t>(
        std::ceil(0.5 * static_cast<double>(sorted.size())));
    const std::size_t idx =
        rank == 0 ? 0 : std::min(rank - 1, sorted.size() - 1);
    std::snprintf(active_str, sizeof(active_str), "active p50 %.1f ms",
                  sorted[idx]);
  } else {
    std::snprintf(active_str, sizeof(active_str), "active n/a");
  }
  std::snprintf(buf, sizeof(buf), "src %.1f fps | proc %.1f fps | %s", src_fps,
                proc_ema, active_str);
  lines.emplace_back(buf);
  if (result.face) {
    std::snprintf(buf, sizeof(buf), "score %.2f | frame %llu | %s",
                  result.face->score,
                  static_cast<unsigned long long>(result.frame_index),
                  ctx.hud_backend.c_str());
  } else {
    std::snprintf(buf, sizeof(buf), "no face | frame %llu | %s",
                  static_cast<unsigned long long>(result.frame_index),
                  ctx.hud_backend.c_str());
  }
  lines.emplace_back(buf);
  draw_hud(draw, lines);

  // Convert to a fresh RGBA buffer for display (draw_face/draw_hud draw in
  // BGR space; DeepStream pixels arrive as RGBA).
  DisplayFrame df;
  df.width = w;
  df.height = h;
  df.frame_index = result.frame_index;
  df.rgba.resize(static_cast<std::size_t>(w) * h * 4);
  cv::Mat out(h, w, CV_8UC4, df.rgba.data(),
              static_cast<std::size_t>(w) * 4);
  cv::cvtColor(draw, out, cv::COLOR_BGR2RGBA);

  {
    std::lock_guard<std::mutex> lock(ctx.slot_mutex);
    // A newer frame overwrites an undisplayed one; the count stays out of
    // the statistics.
    if (ctx.pending) ++ctx.record.display_dropped;
    ctx.pending = std::move(df);
  }
  bool expected = false;
  if (ctx.display_idle_queued.compare_exchange_strong(expected, true)) {
    g_idle_add(display_cb, &ctx);
  }
}

// Final worker step: span bookkeeping, deinit on the worker thread, then
// hand over to the UI (which joins, reports once and quits).
void finish_worker(RunContext& ctx, std::string exit_reason) {
  if (ctx.steady_started) {
    ctx.collector.set_steady_wall_ms(
        duration_ms(ctx.steady_wall_end - ctx.steady_wall_start));
  }
  ctx.record.collector = ctx.collector.summary();
  ctx.record.exit_reason = std::move(exit_reason);
  ctx.backend.deinit();  // owner-thread teardown, exactly once
  ctx.worker_done.store(true);
  g_idle_add(on_worker_done, &ctx);
}

void worker_main(RunContext& ctx) {
  if (!ctx.backend.init(ctx.config)) {
    ctx.record.init_failed = true;
    finish_worker(ctx, "init failed: " + ctx.backend.last_error());
    return;
  }
  ctx.record.init_ms = ctx.backend.init_ms();
  // describe() carries the provider description after init() ("onnxruntime
  // (CUDA)"); the report shows the live one.
  ctx.record.backend_description = ctx.backend.describe();

  // Runtime-safe thresholds go through configure(): init() applied the
  // config values; CLI overrides supersede them from the next frame on.
  if (ctx.opt.have_min_score || ctx.opt.have_nms_iou) {
    face::RuntimeConfig runtime{ctx.config.face.min_score,
                                ctx.config.face.nms_iou};
    if (ctx.opt.have_min_score) runtime.min_score = ctx.opt.min_score;
    if (ctx.opt.have_nms_iou) runtime.nms_iou = ctx.opt.nms_iou;
    const face::ConfigureResult cr = ctx.backend.configure(runtime);
    if (cr.ok) {
      ctx.record.configure_note =
          "revision " + std::to_string(cr.revision) + " applied (min_score " +
          fmt(runtime.min_score, 2) + ", nms_iou " + fmt(runtime.nms_iou, 2) +
          ", first affected " +
          (cr.domain == face::IdentityDomain::kSourceIndex ? "source index "
                                                           : "frame index ") +
          std::to_string(cr.first_affected_index) + ")";
    } else {
      ctx.record.configure_note = "rejected: " + cr.error;
    }
  }

  const auto run_start = Clock::now();
  // Pacing reference: the moment the first frame became available. The
  // first process() call can be far slower than later ones (CUDA warm-up),
  // so deadlines relative to run_start would already be in the past and
  // never wait. Offsets are measured from this point instead.
  Clock::time_point first_frame_wall {};
  bool have_first_frame_wall = false;
  std::int64_t first_pts = -1;
  std::int64_t last_pts = -1;
  bool have_first_pts = false;
  // Timestamp of the next frame to consume (estimated one interval after the
  // frame just processed). Waiting on the previous frame's own PTS would
  // consume every frame one interval early and display the first two
  // together.
  double next_wait_ms = 0.0;
  bool have_next_wait = false;
  double pacing_interval_ms = 0.0;
  double proc_ema = 0.0;
  Clock::time_point prev_proc_start {};
  bool have_prev_proc_start = false;
  double src_fps = ctx.default_fps;
  std::deque<double> active_ring;  // last 64 measured active samples (HUD)
  long frames = 0;
  std::string reason;

  while (true) {
    if (ctx.stopping.load()) {
      reason = ctx.shutdown_reason.empty() ? "cancelled" : ctx.shutdown_reason;
      break;
    }
    if (ctx.opt.max_frames > 0 && frames >= ctx.opt.max_frames) {
      reason = "max frames reached (" + to_str(ctx.opt.max_frames) + ")";
      break;
    }
    // Pacing: wait until the source clock reaches this frame's presentation
    // offset before consuming the next one (files only; interruptible).
    if (ctx.pace && have_next_wait) {
      const Clock::time_point deadline =
          first_frame_wall +
          std::chrono::duration_cast<Clock::duration>(
              std::chrono::duration<double, std::milli>(next_wait_ms));
#ifdef FACE_GTK_PACE_DEBUG
      std::cerr << "[pace] next_wait_ms=" << next_wait_ms << " now="
                << duration_ms(Clock::now() - run_start) << "\n";
#endif
      if (!ctx.pacer.wait_until(deadline) || ctx.stopping.load()) {
        reason = ctx.shutdown_reason.empty() ? "cancelled"
                                             : ctx.shutdown_reason;
        break;
      }
    }

    const auto proc_start = Clock::now();
    face::Result result = ctx.backend.process();
    const auto proc_end = Clock::now();

    if (result.status != face::Status::kOk) {
      switch (result.status) {
        case face::Status::kEndOfStream:
          reason = "end of stream";
          break;
        case face::Status::kCancelled:
          reason = ctx.shutdown_reason.empty() ? "cancelled"
                                               : ctx.shutdown_reason;
          break;
        case face::Status::kError:
          reason = "error: " + result.error;
          break;
        default:
          reason = "unknown status";
          break;
      }
      break;
    }

    ++frames;
    ctx.record.processed = frames;
    if (result.face) ++ctx.record.with_face;

    if (!have_first_frame_wall) {
      first_frame_wall = proc_end;
      have_first_frame_wall = true;
    }

    // Phase bookkeeping: the first frame past the warm-up count opens the
    // steady window; begin_phase clears the steady storage.
    const bool steady_now = frames > ctx.warmup_n;
    if (steady_now && !ctx.steady_started) {
      ctx.steady_started = true;
      ctx.steady_wall_start = proc_start;
      ctx.collector.begin_phase(face_eval::Phase::kSteady);
    }
    ctx.collector.add(result.timing, result.frame_index);
    if (steady_now) ctx.steady_wall_end = proc_end;

    // Pacing target and source-fps estimate for the NEXT frame. The target is
    // this frame's presentation offset plus one interval, so frame N+1 is
    // consumed then (and a slow process simply misses its deadline).
    if (ctx.pace) {
      double frame_offset_ms = 0.0;
      if (result.pts_ns >= 0) {
        if (!have_first_pts) {
          first_pts = result.pts_ns;
          have_first_pts = true;
        }
        if (last_pts >= 0 && result.pts_ns > last_pts) {
          const double interval_ms =
              static_cast<double>(result.pts_ns - last_pts) / 1e6;
          if (interval_ms > 0.5 && interval_ms < 10000.0) {
            pacing_interval_ms = interval_ms;
            const double inst = 1000.0 / interval_ms;
            src_fps = src_fps > 0.0 ? 0.9 * src_fps + 0.1 * inst : inst;
          }
        }
        last_pts = result.pts_ns;
        frame_offset_ms = static_cast<double>(result.pts_ns - first_pts) / 1e6;
      } else {
        // No trusted PTS: pace by the source ordinal at the configured rate.
        const double fps = src_fps > 0.0 ? src_fps : ctx.default_fps;
        frame_offset_ms =
            static_cast<double>(result.source_index) * 1000.0 / fps;
      }
      const double interval_ms = pacing_interval_ms > 0.0
                                     ? pacing_interval_ms
                                     : 1000.0 / (src_fps > 0.0
                                                     ? src_fps
                                                     : ctx.default_fps);
      next_wait_ms = frame_offset_ms + interval_ms;
      have_next_wait = true;
      ctx.live_src_fps.store(src_fps);
      ctx.record.src_fps = src_fps;
    }

    // Processed-frame rate: the interval between process() call starts, not
    // the call duration. DeepStream returns queued buffers in ~1 ms while the
    // pipeline runs ahead, so a duration-based rate would report hundreds of
    // "fps" that mean nothing; the start-to-start interval is what the user
    // actually sees (pacing rate when paced, capacity when unpaced).
    if (have_prev_proc_start) {
      const double interval_ms = duration_ms(proc_start - prev_proc_start);
      if (interval_ms > 0.0) {
        const double inst = 1000.0 / interval_ms;
        proc_ema = proc_ema > 0.0 ? 0.9 * proc_ema + 0.1 * inst : inst;
      }
    }
    prev_proc_start = proc_start;
    have_prev_proc_start = true;
    if (result.timing.active.state == face::TimeState::kMeasured) {
      active_ring.push_back(result.timing.active.ms);
      if (active_ring.size() > 64) active_ring.pop_front();
    }
    ctx.record.proc_fps_ema = proc_ema;
#ifdef FACE_GTK_PACE_DEBUG
    std::cerr << "[pace] frame=" << frames << " pts=" << result.pts_ns
              << " src_idx=" << result.source_index
              << " next_wait=" << next_wait_ms << " now="
              << duration_ms(Clock::now() - run_start) << "\n";
#endif

    annotate_and_push(ctx, result, src_fps, proc_ema, active_ring);
  }

  finish_worker(ctx, std::move(reason));
}

// ---------------------------------------------------------------------------
// Shutdown and report
// ---------------------------------------------------------------------------

guint shutdown_bound_ms(const RunContext& ctx) {
  double fps = ctx.live_src_fps.load();
  if (!(fps > 1.0)) fps = ctx.default_fps > 0.0 ? ctx.default_fps : 30.0;
  const double interval_ms = 1000.0 / fps;
  // Expected bound: 2 x frame interval + 250 ms; camera drivers get more
  // slack. An overrun is logged, never forced.
  const double extra = ctx.is_camera ? 2000.0 : 250.0;
  return static_cast<guint>(std::ceil(2.0 * interval_ms + extra));
}

gboolean on_shutdown_timeout(gpointer user_data) {
  RunContext* ctx = static_cast<RunContext*>(user_data);
  ctx->shutdown_timeout = 0;
  if (ctx->worker_done.load()) return G_SOURCE_REMOVE;
  std::cerr << "[gtk] shutdown bound exceeded (" << ctx->shutdown_bound
            << " ms); the worker is still inside a blocking call — the UI "
               "stays responsive and waits for it\n";
  return G_SOURCE_REMOVE;  // log once; keep the main loop alive
}

void initiate_shutdown(RunContext& ctx, const std::string& reason) {
  std::call_once(ctx.shutdown_once, [&] {
    ctx.shutdown_reason = reason;
    ctx.stopping.store(true);
    ctx.pacer.request_stop();
    ctx.backend.request_stop();
    if (ctx.window) {
      gtk_window_set_title(ctx.window,
                           (ctx.base_title + " — stopping (" + reason + ")")
                               .c_str());
    }
    std::cerr << "[gtk] stopping: " << reason << "\n";
    ctx.shutdown_bound = shutdown_bound_ms(ctx);
    ctx.shutdown_timeout =
        g_timeout_add(ctx.shutdown_bound, on_shutdown_timeout, &ctx);
  });
}

// Named lookup into the summary's positional field arrays. FieldSummary is
// stored in face_eval::kFields order; looking the field up by name keeps the
// report correct if that order ever changes.
const face_eval::FieldSummary* find_field(const face_eval::Summary& s,
                                          std::string_view name) {
  for (std::size_t i = 0; i < face_eval::kFields.size(); ++i) {
    if (face_eval::kFields[i].name == name) return &s.steady_fields[i];
  }
  return nullptr;
}

std::string json_string(const std::string& value) {
  std::string out = "\"";
  for (const unsigned char c : value) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char escaped[8];
          std::snprintf(escaped, sizeof escaped, "\\u%04x", c);
          out += escaped;
        } else {
          out += static_cast<char>(c);
        }
    }
  }
  return out + "\"";
}

const char* json_bool(bool value) { return value ? "true" : "false"; }

std::string json_number(bool available, double value) {
  if (!available || !std::isfinite(value)) return "null";
  std::ostringstream os;
  os << std::setprecision(17) << value;
  return os.str();
}

bool write_report(RunContext& ctx) {
  if (ctx.report_written.exchange(true)) return true;
  const RunRecord& r = ctx.record;
  const face_eval::Summary& s = r.collector;

  std::cout << "\n== runtime report ==\n";
  const auto line = [](const char* key, const std::string& value) {
    std::cout << std::left << std::setw(18) << key << ": " << value << "\n";
  };
  line("backend", r.backend_description);
  std::string source = r.source;
  if (r.is_camera) {
    source += "  (device rate)";
  } else {
    source += r.paced ? "  (paced)" : "  (unpaced)";
  }
  line("source", source);
  line("exit", r.exit_reason);
  line("init",
       r.init_failed ? std::string("failed") : fmt(r.init_ms) + " ms");
  line("configure", r.configure_note);
  line("frames",
       to_str(r.processed) + " processed, " + to_str(r.with_face) +
           " with face");
  line("display",
       to_str(r.display_shown) + " shown, " + to_str(r.display_dropped) +
           " dropped (overwritten before display)");

  if (s.warmup.has_frames) {
    line("warm-up",
         "n=" + to_str(static_cast<long long>(s.warmup.total_added)) +
             "  window " + to_str(s.warmup.first_frame) + ".." +
             to_str(s.warmup.last_frame) + "  retained " +
             to_str(static_cast<long long>(s.warmup.retained)) +
             (s.warmup.truncated ? ", truncated" : ", not truncated"));
  } else {
    line("warm-up", "no frames");
  }
  if (s.steady.has_frames) {
    line("steady",
         "n=" + to_str(static_cast<long long>(s.steady.total_added)) +
             "  window " + to_str(s.steady.first_frame) + ".." +
             to_str(s.steady.last_frame) + "  retained " +
             to_str(static_cast<long long>(s.steady.retained)) +
             (s.steady.truncated
                  ? ", TRUNCATED (percentiles cover the last " +
                        to_str(s.capacity) + " records only)"
                  : ", not truncated"));
  } else if (!r.init_failed) {
    line("steady", "no steady-state frames");
  }

  if (!r.timing_enabled) {
    line("timing", "disabled (--no-timing); per-stage fields are not "
                   "measured");
  } else if (s.steady.has_frames || s.warmup.has_frames) {
    face_eval::write_timing_table(std::cout, s);
  } else {
    line("timing", "no frames were processed");
  }

  // Throughput split: playback (paced wall span), process() call rate and
  // processing capacity (observed active). They are reported separately on
  // purpose.
  const double playback_fps = s.steady_throughput_fps();
  if (s.steady_wall_valid && playback_fps > 0.0) {
    line("playback",
         fmt(playback_fps) + " fps (" +
             to_str(static_cast<long long>(s.steady.total_added)) +
             " frames / " + fmt(s.steady_wall_ms, 0) + " ms steady wall)");
  } else {
    line("playback", "not reported (no valid steady wall span)");
  }
  if (r.proc_fps_ema > 0.0) {
    line("processed",
         fmt(r.proc_fps_ema) + " fps (processed frame rate" +
             (r.paced ? ", bounded by pacing" : "") + ")");
  } else {
    line("processed", "not reported (no frames were processed)");
  }
  const face_eval::FieldSummary* active = find_field(s, "active");
  const bool have_active = active && active->measured > 0 && active->p50 > 0.0;
  if (have_active) {
    line("processing",
         "~" + fmt(1000.0 / active->p50) + " fps capacity (1000 / observed "
         "active p50 " + fmt(active->p50) +
         " ms; observed value, not a saturated benchmark)");
  } else {
    line("processing", "not reported (no measured active samples)");
  }

  if (!r.caveats.empty()) {
    std::cout << "caveats:\n";
    for (const std::string& caveat : r.caveats) {
      std::cout << "  - " << caveat << "\n";
    }
  }
  std::cout << std::defaultfloat;

  if (!ctx.opt.report_path.empty()) {
    std::ofstream out(ctx.opt.report_path);
    if (!out) {
      std::cerr
          << "error: cannot write report " << ctx.opt.report_path << "\n";
      return false;
    }
    std::ostringstream collector_os;
    face_eval::write_summary_json(collector_os, s);
    const bool playback_ok = s.steady_wall_valid && playback_fps > 0.0;
    // Unavailable values are null, never a fabricated 0 or -1.
    out << "{\"collector\":" << collector_os.str()
        << ",\"backend_description\":" << json_string(r.backend_description)
        << ",\"source\":" << json_string(r.source)
        << ",\"is_camera\":" << json_bool(r.is_camera)
        << ",\"paced\":" << json_bool(r.paced)
        << ",\"exit_reason\":" << json_string(r.exit_reason)
        << ",\"init_failed\":" << json_bool(r.init_failed)
        << ",\"init_ms\":" << json_number(!r.init_failed, r.init_ms)
        << ",\"configure\":" << json_string(r.configure_note)
        << ",\"timing_enabled\":" << json_bool(r.timing_enabled)
        << ",\"warmup_n\":" << r.warmup_n
        << ",\"processed\":" << r.processed
        << ",\"with_face\":" << r.with_face
        << ",\"display_shown\":" << r.display_shown
        << ",\"display_dropped\":" << r.display_dropped
        << ",\"src_fps\":" << json_number(true, r.src_fps)
        << ",\"proc_fps_ema\":" << json_number(true, r.proc_fps_ema)
        << ",\"playback_fps\":" << json_number(playback_ok, playback_fps)
        << ",\"processing_capacity_fps\":"
        << json_number(have_active, have_active ? 1000.0 / active->p50 : 0.0)
        << ",\"caveats\":[";
    for (size_t i = 0; i < r.caveats.size(); ++i) {
      if (i) out << ",";
      out << json_string(r.caveats[i]);
    }
    out << "]}\n";
    std::cout << "report: " << ctx.opt.report_path << "\n";
  }
  return true;
}

void finalize_run(RunContext& ctx) {
  const bool report_ok = write_report(ctx);
  ctx.exit_code =
      (ctx.record.init_failed || !report_ok ||
       ctx.record.exit_reason.rfind("error:", 0) == 0)
          ? 1
          : 0;
}

gboolean on_worker_done(gpointer user_data) {
  RunContext* ctx = static_cast<RunContext*>(user_data);
  if (ctx->shutdown_timeout) {
    g_source_remove(ctx->shutdown_timeout);
    ctx->shutdown_timeout = 0;
  }
  // The worker sets worker_done after deinit(); the join returns at once.
  if (ctx->worker_thread.joinable()) ctx->worker_thread.join();
  finalize_run(*ctx);
  if (ctx->app) g_application_quit(G_APPLICATION(ctx->app));
  return G_SOURCE_REMOVE;
}

// ---------------------------------------------------------------------------
// UI wiring
// ---------------------------------------------------------------------------

// Ctrl+W shortcut callback (GtkShortcutFunc).
gboolean on_face_close_action(GtkWidget*, GVariant*, gpointer user_data) {
  initiate_shutdown(*static_cast<RunContext*>(user_data), "ctrl+w");
  return TRUE;
}

gboolean on_close_request(GtkWindow*, gpointer user_data) {
  // Alt+F4 / WM close arrives here. Prevent the default destroy; the app
  // quits after the worker's completion callback.
  initiate_shutdown(*static_cast<RunContext*>(user_data), "window close");
  return TRUE;
}

// g_unix_signal sources carry no signal number in the callback; one source
// per signal distinguishes them.
gboolean on_sigint(gpointer user_data) {
  initiate_shutdown(*static_cast<RunContext*>(user_data), "SIGINT (ctrl+c)");
  return TRUE;
}

gboolean on_sigterm(gpointer user_data) {
  initiate_shutdown(*static_cast<RunContext*>(user_data), "SIGTERM");
  return TRUE;
}

void on_activate(GtkApplication* app, gpointer user_data) {
  RunContext* ctx = static_cast<RunContext*>(user_data);
  if (ctx->activated) return;
  ctx->activated = true;
  ctx->app = app;

  ctx->window = GTK_WINDOW(gtk_application_window_new(app));
  ctx->base_title = ctx->config.display.window + " — " + ctx->backend_desc +
                    " — " + ctx->source_desc;
  gtk_window_set_title(ctx->window, ctx->base_title.c_str());
  ctx->picture = GTK_PICTURE(gtk_picture_new());
  gtk_picture_set_content_fit(ctx->picture, GTK_CONTENT_FIT_CONTAIN);
  gtk_window_set_child(ctx->window, GTK_WIDGET(ctx->picture));
  gtk_window_set_default_size(ctx->window, 960, 540);

  // Ctrl+W closes the run through the same path as every other trigger.
  GtkShortcutController* controller =
      GTK_SHORTCUT_CONTROLLER(gtk_shortcut_controller_new());
  gtk_shortcut_controller_set_scope(controller, GTK_SHORTCUT_SCOPE_GLOBAL);
  GtkShortcut* shortcut = gtk_shortcut_new(
      gtk_shortcut_trigger_parse_string("<Control>w"),
      gtk_callback_action_new(on_face_close_action, ctx, nullptr));
  gtk_shortcut_controller_add_shortcut(controller, shortcut);
  gtk_widget_add_controller(GTK_WIDGET(ctx->window),
                            GTK_EVENT_CONTROLLER(controller));

  g_signal_connect(ctx->window, "close-request", G_CALLBACK(on_close_request),
                   ctx);
  g_unix_signal_add(SIGINT, on_sigint, ctx);
  g_unix_signal_add(SIGTERM, on_sigterm, ctx);

  gtk_window_present(ctx->window);

  // One worker thread owns the backend: init(), the process() loop with
  // pacing and annotation, and deinit() all run on it.
  ctx->worker_thread = std::thread(worker_main, std::ref(*ctx));
}

}  // namespace — internals; run() below is the public entry point.

int run(face_gtk::Backend& backend, const Options& opt,
        const face::Config& config) {
  RunContext ctx(backend, config, opt);
  ctx.is_camera = config.source.has_camera;
  ctx.warmup_n = opt.have_warmup ? opt.warmup : (ctx.is_camera ? 10 : 30);
  // File playback honours source.pace (CLI --pace/--no-pace override); the
  // camera path runs at the device rate and never paces.
  ctx.pace = config.source.pace && !ctx.is_camera;
  ctx.default_fps =
      ctx.is_camera ? config.source.camera_fps : config.source.fallback_fps;
  ctx.backend_desc = backend.describe();
  const std::size_t space = ctx.backend_desc.find_first_of(" (");
  ctx.hud_backend = ctx.backend_desc.substr(0, space);
  ctx.source_desc = ctx.is_camera
                        ? "camera " + std::to_string(config.source.camera)
                        : config.source.video;
  ctx.record.backend_description = ctx.backend_desc;
  ctx.record.source = ctx.source_desc;
  ctx.record.is_camera = ctx.is_camera;
  ctx.record.paced = ctx.pace;
  ctx.record.timing_enabled = config.runtime.timing;
  ctx.record.warmup_n = ctx.warmup_n;
  ctx.record.src_fps = ctx.default_fps;

  if (ctx.is_camera) {
    ctx.record.caveats.push_back(
        "camera source: wall-clock stages include device jitter; display "
        "drops do not affect statistics.");
  }
  if (ctx.pace) {
    ctx.record.caveats.push_back(
        "paced playback: the observed active latency includes pacing jitter "
        "and any upstream backpressure; it is not the saturated headless "
        "benchmark number.");
  }
  if (ctx.backend_desc.find("deepstream") != std::string::npos) {
    ctx.record.caveats.push_back(
        "DeepStream: active is observed (total - consumer_wait) and capture "
        "is unavailable by design.");
  }
  ctx.record.caveats.push_back(
      "pixel delivery is enabled: the delivered-pixel conversion is inside "
      "total/active.");
  if (ctx.warmup_n > 0) {
    ctx.record.caveats.push_back(
        "warm-up frames are summarized separately and excluded from the "
        "steady window.");
  }

  const std::string app_id = "org.faceframework.gtk." + ctx.hud_backend;
  GtkApplication* app =
      gtk_application_new(app_id.c_str(), G_APPLICATION_DEFAULT_FLAGS);
  g_signal_connect(app, "activate", G_CALLBACK(on_activate), &ctx);

  char* argv[] = {const_cast<char*>("face_gtk")};
  const guint run_rc = g_application_run(G_APPLICATION(app), 1, argv);

  // Safety net: if the application exited without the worker completion
  // path (e.g. an abnormal window teardown that quits GTK while the worker is
  // still finishing), stop and join the worker so deinit() still runs on its
  // thread and the report prints once. The join must happen whenever the
  // thread is joinable — even when worker_done is already set but the queued
  // completion callback never ran — or ~std::thread would terminate.
  if (ctx.worker_thread.joinable()) {
    if (!ctx.worker_done.load()) initiate_shutdown(ctx, "application exit");
    ctx.worker_thread.join();
    finalize_run(ctx);  // write_report() dedups if it already ran
  }

  g_object_unref(app);
  // A startup failure (no display) returns before activate ever ran.
  return run_rc != 0 && !ctx.activated ? static_cast<int>(run_rc)
                                       : ctx.exit_code;
}

}  // namespace face_gtk