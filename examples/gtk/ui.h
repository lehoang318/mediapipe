#pragma once

// Shared GTK4 UI module for the two backend binaries (face_gtk_ort,
// face_gtk_ds). Backend selection is a build-time choice: each binary links
// one backend and implements Backend over it; gtk.backend in the config must
// name the same backend or the app refuses to start.
//
// The module owns everything except the backend itself: command-line
// parsing, config preparation (forced deliver_frames/timing, gtk.backend
// check), the worker thread that runs init()/process()/deinit(), pacing,
// the bounded statistics collector, the annotated display, the asynchronous
// shutdown protocol and the exit report.

#include <face/config.hpp>
#include <face/face.hpp>

#include <string>

namespace face_gtk {

// Command-line options shared by both binaries.
struct Options {
  std::string config_path;
  std::string video;      // "" = not given
  bool have_camera = false;
  int camera = -1;
  bool have_pace = false;  // --pace/--no-pace given
  bool pace = false;       // effective value when have_pace
  bool have_min_score = false;
  float min_score = 0.0f;  // applied via configure() after init()
  bool have_nms_iou = false;
  float nms_iou = 0.0f;
  long max_frames = 0;     // 0 = whole source
  bool have_warmup = false;  // --warmup given (0 is a valid value)
  int warmup = 0;            // warm-up frames when have_warmup
  std::string report_path;
  bool no_timing = false;
};

// Parses the shared options from argv. Exits with status 2 on a usage error
// and 0 for --help. `backend` ("ort" or "ds") only appears in the usage text.
Options parse_options(int argc, char** argv, const char* backend);

// Applies the CLI overrides and the app's forced runtime settings (pixel
// delivery is always on; timing is on unless --no-timing), checks gtk.backend
// against `backend`, requires a source and validates the result. Returns
// false with *error set on any problem.
bool prepare_config(const Options& opt, const std::string& backend,
                    face::Config* config, std::string* error);

// Backend handle over one of the two C++ backends. init()/process()/deinit()
// run on the worker thread; request_stop() may be called from any thread.
class Backend {
 public:
  virtual ~Backend() = default;
  virtual bool init(const face::Config& config) = 0;
  virtual face::Result process() = 0;
  // Runtime-safe detection parameters; safe from any thread.
  virtual face::ConfigureResult configure(const face::RuntimeConfig& runtime) = 0;
  virtual void request_stop() = 0;
  virtual void deinit() = 0;
  virtual double init_ms() const = 0;
  virtual const std::string& last_error() const = 0;
  // One-line description for the HUD and report ("onnxruntime (CUDA)").
  virtual std::string describe() const = 0;
};

// Runs the GTK application (blocks until the run ends). The worker calls
// deinit() on the backend itself; the report is printed exactly once.
// Returns the process exit code.
int run(Backend& backend, const Options& opt, const face::Config& config);

}  // namespace face_gtk