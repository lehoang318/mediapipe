// face_ort_cli — headless ONNX Runtime backend runner.
//
// Runs the face::ort backend over a video file or camera with the shared
// JSON configuration, optionally writing parity-baseline JSON records and
// printing a timing summary. Interactive display is the GTK example
// (examples/gtk, iteration 3); the Python app (main.py) keeps the OpenCV
// preview.

#include <face/config.hpp>
#include <face/face.hpp>
#include <face_eval/fifo.hpp>
#include <face_ort/face_ort.hpp>

#include <onnxruntime_cxx_api.h>  // OrtGetApiBase()->GetVersionString()

#include "baseline_meta.h"
#include "baseline_record.h"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct Options {
  std::string config_path;
  std::string video;
  bool have_camera = false;
  int camera = -1;
  std::string detector;       // "" = keep config
  std::string min_score;      // "" = keep config
  std::string nms_iou;
  int gpu_id = -1;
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
      << "  --max-frames N      stop after N frames (0 = whole source)\n"
      << "  --json PATH         write per-frame baseline records as JSON\n"
      << "  --sample-every N    write landmarks only every Nth frame (0 = all)\n"
      << "  --timing            enable runtime.timing and print a summary\n"
      << "  --debug-timing      enable runtime.debug_timing (needs --timing)\n"
      << "  --deliver-frames    enable runtime.deliver_frames\n";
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

  // CLI overrides.
  if (!opt.video.empty()) config.source.video = opt.video;
  if (opt.have_camera) {
    config.source.camera = opt.camera;
    config.source.has_camera = true;
  }
  if (!opt.detector.empty()) config.detector.variant = opt.detector;
  if (!opt.min_score.empty()) config.face.min_score = std::stof(opt.min_score);
  if (!opt.nms_iou.empty()) config.face.nms_iou = std::stof(opt.nms_iou);
  if (opt.gpu_id >= 0) config.runtime.gpu_id = opt.gpu_id;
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

  face_ort::FaceOrt backend;
  if (!backend.init(config)) {
    std::cerr << "error: init failed: " << backend.last_error() << "\n";
    if (json) json << "]}";
    return 1;
  }
  std::cout << "backend: onnxruntime (" << backend.provider_description()
            << ")  detector: " << config.detector.variant << "-range\n"
            << "source: "
            << (config.source.has_camera
                    ? "camera " + std::to_string(config.source.camera)
                    : config.source.video)
            << "  init: " << std::fixed << std::setprecision(1)
            << backend.init_ms() << " ms\n";

  if (json) {
    json << "{\"meta\":{\"backend\":\"ort\",\"detector\":\""
         << config.detector.variant << "\",\"video\":\""
         << baseline_meta::json_escape(config.source.video)
         << "\",\"camera\":" << (config.source.has_camera ? config.source.camera
                                                          : -1)
         << ",\"sample_every\":" << opt.sample_every
         << ",\"units\":\"pixels\",\"precision\":\"fp32\",\"provider\":\""
         << baseline_meta::json_escape(backend.provider_description())
         << "\",\"ort_version\":\""
         << OrtGetApiBase()->GetVersionString() << "\",";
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
  return exit_code;
}
