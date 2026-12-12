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

namespace {

void usage(const char* argv0) {
  std::cerr
      << "usage: " << argv0
      << " --video PATH [--pretrained DIR] [--far] [--gpu-id N]\n"
      << "       [--output-width N] [--output-height N] [--max-frames N]\n"
      << "       [--min-score F] [--nms-iou F] [--json PATH] [--verbose]\n"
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
      << "  --verbose           print every frame\n";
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

void write_json_face(std::ostream& out, const face_ds::Result& result) {
  out << "{\"frame\":" << result.frame_index;
  if (!result.face) {
    out << ",\"face\":null}";
    return;
  }
  const auto& face = *result.face;
  out << ",\"face\":{\"score\":" << face.score
      << ",\"presence\":" << face.presence << ",\"box\":[" << face.box[0] << ","
      << face.box[1] << "," << face.box[2] << "," << face.box[3] << "]"
      << ",\"keypoints\":[";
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
  out << "]}}";
}

}  // namespace

int main(int argc, char** argv) {
  face_ds::Config config;
  long max_frames = 0;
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

  while (max_frames == 0 || frames < max_frames) {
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
  return invalid == 0 ? 0 : 1;
}
