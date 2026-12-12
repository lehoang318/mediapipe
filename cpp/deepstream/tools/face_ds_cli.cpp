#include "face_ds/face_processor.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

void usage(const char* argv0) {
  std::cerr
      << "usage: " << argv0
      << " --video PATH [--pretrained DIR] [--far] [--gpu-id N]\n"
      << "       [--output-width N] [--output-height N] [--max-frames N]\n"
      << "       [--min-score F] [--nms-iou F] [--json PATH] [--verbose]\n"
      << "       [--timing] [--warmup N] [--no-rotate]\n"
      << "       [--preprocess-lib PATH]\n"
      << "  --video PATH        input video file (DeepStream decodes it)\n"
      << "  --pretrained DIR    directory with ONNX models (default pretrained)\n"
      << "  --far               use the far-range detector\n"
      << "  --gpu-id N          GPU used by the pipeline (default 0)\n"
      << "  --output-width N    mux output width in pixels (default 1280)\n"
      << "  --output-height N   mux output height in pixels (default 720)\n"
      << "  --max-frames N      stop after N frames (0 = all, default 0)\n"
      << "  --min-score F       detector score threshold (default 0.7)\n"
      << "  --nms-iou F         NMS IoU threshold (default 0.5)\n"
      << "  --json PATH         write per-frame results as JSON\n"
      << "  --verbose           print every frame\n"
      << "  --timing            collect per-stage frame timings and print a\n"
      << "                      latency summary at the end\n"
      << "  --warmup N          exclude the first N frames from timing stats\n"
      << "  --no-rotate         use the axis-aligned square landmark crop\n"
      << "  --preprocess-lib P  path to libface_ds_preprocess.so\n";
}

std::string json_escape(const std::string& value) {
  std::ostringstream out;
  for (unsigned char c : value) {
    switch (c) {
      case '"':
        out << "\\\"";
        break;
      case '\\':
        out << "\\\\";
        break;
      case '\n':
        out << "\\n";
        break;
      case '\r':
        out << "\\r";
        break;
      case '\t':
        out << "\\t";
        break;
      default:
        if (c < 0x20) {
          out << "\\u" << std::hex << std::setw(4) << std::setfill('0')
              << static_cast<int>(c) << std::dec << std::setfill(' ');
        } else {
          out << static_cast<char>(c);
        }
    }
  }
  return out.str();
}

bool finite(const face_ds::Face& face) {
  if (!std::isfinite(face.score) || !std::isfinite(face.presence)) return false;
  for (float v : face.box)
    if (!std::isfinite(v)) return false;
  for (const auto& p : face.keypoints)
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) return false;
  for (const auto& p : face.landmarks)
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
      return false;
  return face.landmarks.size() == 478;
}

void write_timing_json(std::ostream& out, const face_ds::FrameTiming& timing) {
  out << ",\"timing\":{\"total_ms\":" << timing.total_ms
      << ",\"detector_ms\":" << timing.detector_ms
      << ",\"detection_ms\":" << timing.detection_ms
      << ",\"convert_ms\":" << timing.convert_ms
      << ",\"queue_ms\":" << timing.queue_ms
      << ",\"preprocess_ms\":" << timing.preprocess_ms
      << ",\"landmarker_ms\":" << timing.landmarker_ms
      << ",\"tail_ms\":" << timing.tail_ms
      << ",\"sink_wait_ms\":" << timing.sink_wait_ms
      << ",\"parse_ms\":" << timing.parse_ms
      << ",\"process_ms\":" << timing.process_ms << "}";
}

void write_json_face(std::ostream& out, const face_ds::Result& result) {
  out << "{\"frame\":" << result.frame_index;
  if (!result.face) {
    out << ",\"face\":null";
  } else {
    const auto& face = *result.face;
    out << ",\"face\":{\"score\":" << face.score
        << ",\"presence\":" << face.presence << ",\"box\":[" << face.box[0]
        << "," << face.box[1] << "," << face.box[2] << "," << face.box[3]
        << "],\"keypoints\":[";
    for (std::size_t i = 0; i < face.keypoints.size(); ++i) {
      if (i) out << ",";
      out << "[" << face.keypoints[i].x << "," << face.keypoints[i].y << "]";
    }
    out << "],\"landmarks\":[";
    for (std::size_t i = 0; i < face.landmarks.size(); ++i) {
      if (i) out << ",";
      out << "[" << face.landmarks[i].x << "," << face.landmarks[i].y << ","
          << face.landmarks[i].z << "]";
    }
    out << "]}";
  }
  if (result.timing.measured) write_timing_json(out, result.timing);
  out << "}";
}

struct Stats {
  std::size_t count = 0;
  double mean = 0.0;
  double p50 = 0.0;
  double p95 = 0.0;
  double p99 = 0.0;
  double max = 0.0;
};

// Nearest-rank percentile over a sorted sample.
double percentile(const std::vector<double>& sorted, double fraction) {
  if (sorted.empty()) return 0.0;
  const std::size_t rank = static_cast<std::size_t>(
      std::ceil(fraction * static_cast<double>(sorted.size())));
  const std::size_t index =
      rank == 0 ? 0 : std::min(rank - 1, sorted.size() - 1);
  return sorted[index];
}

Stats summarize(std::vector<double> values) {
  Stats stats;
  stats.count = values.size();
  if (values.empty()) return stats;
  double sum = 0.0;
  for (double value : values) sum += value;
  stats.mean = sum / static_cast<double>(values.size());
  std::sort(values.begin(), values.end());
  stats.p50 = percentile(values, 0.50);
  stats.p95 = percentile(values, 0.95);
  stats.p99 = percentile(values, 0.99);
  stats.max = values.back();
  return stats;
}

void print_timing_row(const char* name,
                      const std::vector<face_ds::FrameTiming>& samples,
                      double face_ds::FrameTiming::*field) {
  std::vector<double> values;
  values.reserve(samples.size());
  for (const auto& sample : samples) values.push_back(sample.*field);
  const Stats stats = summarize(std::move(values));
  std::cout << "  " << std::left << std::setw(12) << name << std::right
            << std::fixed << std::setprecision(3) << std::setw(9) << stats.mean
            << std::setw(9) << stats.p50 << std::setw(9) << stats.p95
            << std::setw(9) << stats.p99 << std::setw(9) << stats.max
            << "\n";
}

void print_timing_table(
    const std::string& label,
    const std::vector<face_ds::FrameTiming>& samples) {
  if (samples.empty()) return;
  std::cout << "\ntiming: " << label << " (ms, n=" << samples.size() << ")\n";
  std::cout << "  " << std::left << std::setw(12) << "stage" << std::right
            << std::setw(9) << "mean" << std::setw(9) << "p50" << std::setw(9)
            << "p95" << std::setw(9) << "p99" << std::setw(9) << "max" << "\n";
  print_timing_row("total", samples, &face_ds::FrameTiming::total_ms);
  print_timing_row("process", samples, &face_ds::FrameTiming::process_ms);
  print_timing_row("detector", samples, &face_ds::FrameTiming::detector_ms);
  print_timing_row("detection", samples, &face_ds::FrameTiming::detection_ms);
  print_timing_row("convert", samples, &face_ds::FrameTiming::convert_ms);
  print_timing_row("queue", samples, &face_ds::FrameTiming::queue_ms);
  print_timing_row("preprocess", samples, &face_ds::FrameTiming::preprocess_ms);
  print_timing_row("landmarker", samples, &face_ds::FrameTiming::landmarker_ms);
  print_timing_row("tail", samples, &face_ds::FrameTiming::tail_ms);
  print_timing_row("sink_wait", samples, &face_ds::FrameTiming::sink_wait_ms);
  print_timing_row("parse", samples, &face_ds::FrameTiming::parse_ms);
}

}  // namespace

int main(int argc, char** argv) {
  face_ds::Config config;
  long max_frames = 0;
  long warmup_frames = 0;
  bool verbose = false;
  std::string json_path;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&](const char* name) -> const char* {
      if (i + 1 >= argc) {
        std::cerr << "error: " << name << " requires a value\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--video") {
      config.video_path = value("--video");
    } else if (arg == "--pretrained") {
      config.pretrained_dir = value("--pretrained");
    } else if (arg == "--far") {
      config.detector = face_ds::DetectorVariant::kFarRange;
    } else if (arg == "--gpu-id") {
      config.gpu_id = std::stoi(value("--gpu-id"));
    } else if (arg == "--output-width") {
      config.output_width = std::stoi(value("--output-width"));
    } else if (arg == "--output-height") {
      config.output_height = std::stoi(value("--output-height"));
    } else if (arg == "--max-frames") {
      max_frames = std::stol(value("--max-frames"));
    } else if (arg == "--min-score") {
      config.min_score = std::stof(value("--min-score"));
    } else if (arg == "--nms-iou") {
      config.nms_iou = std::stof(value("--nms-iou"));
    } else if (arg == "--json") {
      json_path = value("--json");
    } else if (arg == "--timing") {
      config.collect_timing = true;
    } else if (arg == "--warmup") {
      warmup_frames = std::stol(value("--warmup"));
    } else if (arg == "--no-rotate") {
      config.rotate_landmarks = false;
    } else if (arg == "--preprocess-lib") {
      config.preprocess_lib_path = value("--preprocess-lib");
    } else if (arg == "--verbose") {
      verbose = true;
    } else if (arg == "-h" || arg == "--help") {
      usage(argv[0]);
      return 0;
    } else {
      std::cerr << "error: unknown option " << arg << "\n";
      usage(argv[0]);
      return 2;
    }
  }
  if (config.video_path.empty()) {
    std::cerr << "error: --video is required\n";
    usage(argv[0]);
    return 2;
  }
  if (max_frames < 0) {
    std::cerr << "error: --max-frames must be >= 0\n";
    return 2;
  }
  if (warmup_frames < 0) {
    std::cerr << "error: --warmup must be >= 0\n";
    return 2;
  }
  if (warmup_frames > 0 && !config.collect_timing) {
    std::cerr << "error: --warmup requires --timing\n";
    return 2;
  }

  std::ofstream json;
  if (!json_path.empty()) {
    json.open(json_path);
    if (!json) {
      std::cerr << "error: cannot write " << json_path << "\n";
      return 1;
    }
    json << std::setprecision(6);
    json << "{\"video\":\"" << json_escape(config.video_path)
         << "\",\"detector\":\""
         << (config.detector == face_ds::DetectorVariant::kFarRange ? "far"
                                                                   : "near")
         << "\",\"frames\":[";
  }

  face_ds::FaceProcessor processor;
  const auto init_start = std::chrono::steady_clock::now();
  if (!processor.init(config)) {
    std::cerr << "error: init failed: " << processor.last_error() << "\n";
    if (json) json << "]}";
    return 1;
  }
  const double init_ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - init_start)
          .count();
  std::cout << "detector: "
            << (config.detector == face_ds::DetectorVariant::kFarRange ? "far"
                                                                       : "near")
            << "  video: " << config.video_path << "\n"
            << "init: " << std::fixed << std::setprecision(1) << init_ms
            << " ms\n";

  const auto run_start = std::chrono::steady_clock::now();
  long frames = 0, faces = 0, invalid = 0;
  double score_sum = 0.0, presence_sum = 0.0;
  float score_min = std::numeric_limits<float>::infinity();
  float score_max = -std::numeric_limits<float>::infinity();
  bool wrote_json = false;
  std::vector<face_ds::FrameTiming> face_timings;
  std::vector<face_ds::FrameTiming> no_face_timings;
  long window_frames = 0;  // frames counted in the throughput window
  std::chrono::steady_clock::time_point measured_start{};
  std::chrono::steady_clock::time_point measured_end{};

  while (max_frames == 0 || frames < max_frames) {
    if (config.collect_timing && frames == warmup_frames) {
      measured_start = std::chrono::steady_clock::now();
    }
    face_ds::Result result = processor.process();
    if (result.status == face_ds::Status::kEndOfStream) break;
    if (result.status == face_ds::Status::kError) {
      std::cerr << "error: frame " << result.frame_index << ": " << result.error
                << "\n";
      if (json) json << "]}";
      processor.deinit();
      return 1;
    }
    ++frames;
    const bool in_warmup = frames <= warmup_frames;
    if (result.timing.measured && !in_warmup) {
      (result.face ? face_timings : no_face_timings)
          .push_back(result.timing);
    }
    if (json) {
      if (wrote_json) json << ",";
      write_json_face(json, result);
      wrote_json = true;
    }
    if (result.face) {
      ++faces;
      score_sum += result.face->score;
      presence_sum += result.face->presence;
      score_min = std::min(score_min, result.face->score);
      score_max = std::max(score_max, result.face->score);
      if (!finite(*result.face)) ++invalid;
      if (verbose) {
        const auto& face = *result.face;
        std::cout << "frame " << result.frame_index << " face score="
                  << std::setprecision(3) << face.score
                  << " presence=" << face.presence << " box=(" << face.box[0]
                  << "," << face.box[1] << "," << face.box[2] << ","
                  << face.box[3] << ") landmarks=" << face.landmarks.size()
                  << "\n";
      }
    } else if (verbose) {
      std::cout << "frame " << result.frame_index << " no face\n";
    }
    if (verbose && result.timing.measured) {
      const auto& t = result.timing;
      std::cout << "  timing: total=" << std::setprecision(3) << t.total_ms
                << " det=" << t.detector_ms << " decode=" << t.detection_ms
                << " conv=" << t.convert_ms << " queue=" << t.queue_ms
                << " pre=" << t.preprocess_ms << " lmk=" << t.landmarker_ms
                << " tail=" << t.tail_ms << " sink=" << t.sink_wait_ms
                << " parse=" << t.parse_ms << " process=" << t.process_ms
                << " ms\n";
    }
    if (!in_warmup) {
      ++window_frames;
      // Excludes the trailing end-of-stream call.
      measured_end = std::chrono::steady_clock::now();
    }
  }

  const double run_ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - run_start)
          .count();
  processor.deinit();
  if (json) json << "]}";
  if (json) json.close();

  std::cout << std::fixed << std::setprecision(2);
  std::cout << "frames: " << frames << "  with_face: " << faces
            << "  no_face: " << (frames - faces) << "  invalid: " << invalid
            << "\n";
  if (faces > 0) {
    std::cout << "score: mean " << (score_sum / faces) << " min " << score_min
              << " max " << score_max << "  presence mean "
              << (presence_sum / faces) << "\n";
  }
  std::cout << "process: " << run_ms << " ms";
  if (run_ms > 0.0)
    std::cout << "  (" << (frames * 1000.0 / run_ms) << " fps)";
  std::cout << "\n";

  if (config.collect_timing) {
    if (warmup_frames > 0)
      std::cout << "warmup: first " << warmup_frames
                << " frames excluded from timing\n";
    print_timing_table("frames with face", face_timings);
    print_timing_table("frames without face", no_face_timings);
    const double window_ms = std::chrono::duration<double, std::milli>(
                                 measured_end - measured_start)
                                 .count();
    if (window_frames > 0 && window_ms > 0.0) {
      std::cout << "measured throughput: "
                << (window_frames * 1000.0 / window_ms) << " fps ("
                << window_frames << " frames after warm-up)\n";
    } else {
      std::cout << "timing: no measured frames\n";
    }
  }
  return invalid == 0 ? 0 : 1;
}
