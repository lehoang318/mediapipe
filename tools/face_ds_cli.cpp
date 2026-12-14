// face_ds_cli — headless DeepStream backend runner.
//
// Runs the face::ds backend over a video file or camera with the shared JSON
// configuration, optionally writing parity-baseline JSON records and
// printing a timing summary and the per-frame state map statistics.

#include <face/config.hpp>
#include <face/face.hpp>
#include <face_ds/face_ds.hpp>
#include <face_eval/fifo.hpp>

#include "baseline_meta.h"
#include "baseline_record.h"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

namespace {

struct Options {
  std::string config_path;
  std::string video;
  bool have_camera = false;
  int camera = -1;
  std::string detector;
  std::string min_score;
  std::string nms_iou;
  int gpu_id = -1;
  int output_width = -1;
  int output_height = -1;
  bool no_rotate = false;
  std::string preprocess_lib;
  long max_frames = 0;
  std::string json_path;
  long sample_every = 0;
  bool timing = false;
  bool debug_timing = false;
  bool deliver_frames = false;
};

void usage(const char* argv0) {
  std::cerr
      << "usage: " << argv0 << " [options]\n"
      << "  --config PATH       JSON config (default: $FACE_REPO_ROOT/config.json,"
      << " then ./config.json, then built-in defaults)\n"
      << "  --video PATH        input video file (overrides source.video)\n"
      << "  --camera INDEX      camera device index (overrides source.camera)\n"
      << "  --detector near|far detector variant (overrides detector.variant)\n"
      << "  --min-score F       detector score threshold (overrides face.min_score)\n"
      << "  --nms-iou F         NMS IoU threshold (overrides face.nms_iou)\n"
      << "  --gpu-id N          GPU id (overrides runtime.gpu_id)\n"
      << "  --output-width N    mux output width (overrides deepstream.output_width)\n"
      << "  --output-height N   mux output height (overrides deepstream.output_height)\n"
      << "  --no-rotate         axis-aligned square landmark crop (overrides\n"
      << "                      deepstream.rotate_landmarks)\n"
      << "  --preprocess-lib P  libface_ds_preprocess.so (overrides\n"
      << "                      deepstream.preprocess_lib_path)\n"
      << "  --max-frames N      stop after N frames (0 = whole source)\n"
      << "  --json PATH         write per-frame baseline records as JSON\n"
      << "  --sample-every N    write landmarks only every Nth frame (0 = all)\n"
      << "  --timing            enable runtime.timing and print a summary\n"
      << "  --debug-timing      enable runtime.debug_timing (needs --timing)\n"
      << "  --deliver-frames    enable runtime.deliver_frames\n";
}

// Best-effort DeepStream SDK version string for the baseline meta.
std::string deepstream_version() {
  for (const char* path : {"/opt/nvidia/deepstream/deepstream/version"}) {
    std::ifstream in(path);
    std::string line;
    if (in && std::getline(in, line) && !line.empty()) {
      while (!line.empty() && (line.back() == '\n' || line.back() == '\r' ||
                               line.back() == ' ')) {
        line.pop_back();
      }
      if (!line.empty()) return line;
    }
  }
  return "unknown";
}

}  // namespace

int main(int argc, char** argv) {
  Options opt;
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
    } else if (arg == "--detector") {
      opt.detector = value("--detector");
    } else if (arg == "--min-score") {
      opt.min_score = value("--min-score");
    } else if (arg == "--nms-iou") {
      opt.nms_iou = value("--nms-iou");
    } else if (arg == "--gpu-id") {
      opt.gpu_id = std::stoi(value("--gpu-id"));
    } else if (arg == "--output-width") {
      opt.output_width = std::stoi(value("--output-width"));
    } else if (arg == "--output-height") {
      opt.output_height = std::stoi(value("--output-height"));
    } else if (arg == "--no-rotate") {
      opt.no_rotate = true;
    } else if (arg == "--preprocess-lib") {
      opt.preprocess_lib = value("--preprocess-lib");
    } else if (arg == "--max-frames") {
      opt.max_frames = std::stol(value("--max-frames"));
    } else if (arg == "--json") {
      opt.json_path = value("--json");
    } else if (arg == "--sample-every") {
      opt.sample_every = std::stol(value("--sample-every"));
    } else if (arg == "--timing") {
      opt.timing = true;
    } else if (arg == "--debug-timing") {
      opt.debug_timing = true;
    } else if (arg == "--deliver-frames") {
      opt.deliver_frames = true;
    } else if (arg == "-h" || arg == "--help") {
      usage(argv[0]);
      return 0;
    } else {
      std::cerr << "error: unknown option " << arg << "\n";
      usage(argv[0]);
      return 2;
    }
  }

  face::LoadResult loaded = face::LoadConfig(opt.config_path);
  if (!loaded.ok) {
    std::cerr << "error: " << loaded.error << "\n";
    return 1;
  }
  face::Config config = std::move(loaded.config);
  for (const std::string& warning : config.warnings) {
    std::cerr << "[config] " << warning << "\n";
  }

  // CLI overrides. A camera setting takes priority over a video setting.
  if (!opt.video.empty()) config.source.video = opt.video;
  if (opt.have_camera) {
    config.source.camera = opt.camera;
    config.source.has_camera = true;
  }
  if (!opt.detector.empty()) config.detector.variant = opt.detector;
  if (!opt.min_score.empty()) config.face.min_score = std::stof(opt.min_score);
  if (!opt.nms_iou.empty()) config.face.nms_iou = std::stof(opt.nms_iou);
  if (opt.gpu_id >= 0) config.runtime.gpu_id = opt.gpu_id;
  if (opt.output_width > 0) config.deepstream.output_width = opt.output_width;
  if (opt.output_height > 0) config.deepstream.output_height = opt.output_height;
  if (opt.no_rotate) config.deepstream.rotate_landmarks = false;
  if (!opt.preprocess_lib.empty()) {
    config.deepstream.preprocess_lib_path = opt.preprocess_lib;
  }
  config.runtime.timing = config.runtime.timing || opt.timing;
  config.runtime.debug_timing =
      config.runtime.debug_timing || (opt.debug_timing && config.runtime.timing);
  if (opt.debug_timing && !config.runtime.timing) {
    std::cerr << "[config] --debug-timing requires --timing; debug stages "
                 "stay empty\n";
  }
  config.runtime.deliver_frames =
      config.runtime.deliver_frames || opt.deliver_frames;

  std::string validation_error;
  if (!face::ValidateConfig(config, &validation_error)) {
    std::cerr << "error: " << validation_error << "\n";
    return 1;
  }
  if (!config.source.has_camera && config.source.video.empty()) {
    std::cerr << "error: --video or --camera is required "
                 "(or set source.video/source.camera in the config)\n";
    return 2;
  }

  std::ofstream json;
  if (!opt.json_path.empty()) {
    json.open(opt.json_path);
    if (!json) {
      std::cerr << "error: cannot write " << opt.json_path << "\n";
      return 1;
    }
    json << std::setprecision(9);
  }

  face_ds::FaceDs backend;
  if (!backend.init(config)) {
    std::cerr << "error: init failed: " << backend.last_error() << "\n";
    if (json) json << "]}";
    return 1;
  }
  std::cout << "backend: deepstream  detector: " << config.detector.variant
            << "-range  rotate: "
            << (config.deepstream.rotate_landmarks ? "yes" : "no") << "\n"
            << "source: "
            << (config.source.has_camera
                    ? "camera " + std::to_string(config.source.camera)
                    : config.source.video)
            << "  init: " << std::fixed << std::setprecision(1)
            << backend.init_ms() << " ms\n";

  if (json) {
    json << "{\"meta\":{\"backend\":\"ds\",\"detector\":\""
         << config.detector.variant << "\",\"video\":\""
         << baseline_meta::json_escape(config.source.video)
         << "\",\"camera\":" << (config.source.has_camera ? config.source.camera
                                                          : -1)
         << ",\"sample_every\":" << opt.sample_every
         << ",\"units\":\"pixels\",\"precision\":\"fp32\""
         << ",\"rotate_landmarks\":"
         << (config.deepstream.rotate_landmarks ? "true" : "false")
         << ",\"output_width\":" << config.deepstream.output_width
         << ",\"output_height\":" << config.deepstream.output_height
         << ",\"gpu_id\":" << config.runtime.gpu_id
         << ",\"ds_version\":\"" << baseline_meta::json_escape(deepstream_version())
         << "\",";
    baseline_meta::write_models_meta(
        json, {{"detector",
               (config.detector.variant == "far" ? config.detector_far
                                                : config.detector_near)
                   .string()},
               {"landmarker", config.landmarker.string()}});
    json << "},\"frames\":[";
  }

  const auto run_start = std::chrono::steady_clock::now();
  // Bounded collector (1024-record FIFO per phase); the CLI has no warm-up
  // phase, so every frame lands in the steady window.
  face_eval::Collector collector;
  collector.begin_phase(face_eval::Phase::kSteady);
  long frames = 0, faces = 0;
  bool wrote_record = false;
  int exit_code = 0;

  while (opt.max_frames == 0 || frames < opt.max_frames) {
    const face::Result result = backend.process();
    if (result.status == face::Status::kEndOfStream) break;
    if (result.status == face::Status::kCancelled) {
      std::cerr << "cancelled\n";
      break;
    }
    if (result.status == face::Status::kError) {
      std::cerr << "error: frame " << result.frame_index << ": " << result.error
                << "\n";
      exit_code = 1;
      break;
    }
    ++frames;
    collector.add(result.timing, result.frame_index);
    if (result.face) ++faces;
    if (json) {
      if (wrote_record) json << ",";
      baseline_meta::write_result_record(json, result, opt.sample_every);
      wrote_record = true;
    }
  }

  const double run_ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - run_start)
          .count();
  const face_ds::FrameStateStats state_stats = backend.frame_state_stats();
  backend.deinit();
  if (json) {
    json << "]}";
    json.close();
  }

  std::cout << std::fixed << std::setprecision(2);
  std::cout << "frames: " << frames << "  with_face: " << faces
            << "  no_face: " << (frames - faces) << "\n";
  std::cout << "process: " << run_ms << " ms";
  if (run_ms > 0.0) {
    std::cout << "  (" << (frames * 1000.0 / run_ms) << " fps)";
  }
  std::cout << "\n";
  if (config.runtime.timing) {
    face_eval::write_timing_table(std::cout, collector.summary());
  }
  std::cout << "frame state map: entries " << state_stats.entries
            << ", evictions " << state_stats.evictions << ", cap trims "
            << state_stats.cap_trims << "\n";
  return exit_code;
}
