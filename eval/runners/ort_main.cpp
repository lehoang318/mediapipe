// eval_runner_ort — C++ ONNX Runtime evaluation runner.
//
// Runs the face::ort backend over a video with runtime.timing forced on and
// writes the evaluation artifacts (accuracy JSONL, frame manifest, bounded
// timing summary) into --out-dir. Statistics live here, never in the backend
// library. See runner_common.h for the artifact schemas.
//
//   eval_runner_ort --config config.json --video clip.mp4 --out-dir runs/X \
//       [--warmup 30] [--max-frames N] [--verify-frames] [--slow-consumer-ms N]

#include <face/config.hpp>
#include <face_ort/face_ort.hpp>

#include <onnxruntime_cxx_api.h>  // OrtGetApiBase()->GetVersionString()
#include <opencv2/core/version.hpp>

#include "runner_common.h"

#include <iostream>
#include <string>

namespace {

std::string provider_of(face_ort::FaceOrt& backend) {
  return backend.provider_description();
}

face_eval::RunnerMeta make_meta(const face::Config& config) {
  face_eval::RunnerMeta meta;
  meta.approach = "cpp_ort";
  meta.backend_name = "onnxruntime-cpp";
  meta.source_index_domain = "frame_index";
  meta.pts_source = "source_pts_pos_msec";
  meta.detector_variant = config.detector.variant;
  meta.models = {
      {"detector",
       (config.detector.variant == "far" ? config.detector_far
                                         : config.detector_near)
           .string()},
      {"landmarker", config.landmarker.string()}};
  meta.versions = {
      {"onnxruntime", OrtGetApiBase()->GetVersionString()},
      {"opencv",
       std::to_string(CV_VERSION_MAJOR) + "." + std::to_string(CV_VERSION_MINOR) +
           "." + std::to_string(CV_VERSION_REVISION)}};
  meta.spans = {
      {"total", "source read start -> result return"},
      {"capture", "the OpenCV source read"},
      {"detect", "detector pre + inference + decode/NMS"},
      {"landmark", "landmark ROI prep + inference + projection; not "
                   "applicable on no-face frames"},
      {"consumer_wait",
       "not applicable: the source read is synchronous inside process()"},
      {"active", "total - capture (both measured)"}};
  meta.notes = {
      "timing fields are wall-clock stage spans, not GPU kernel times",
      "total starts at the source read; DeepStream starts at mux output and "
      "MediaPipe reports only the overall detect_for_video call, so total "
      "spans are not directly comparable across backends"};
  meta.config_snapshot = face_eval::config_snapshot_json(config);
  return meta;
}

}  // namespace

int main(int argc, char** argv) {
  face_eval::RunOptions opt;
  if (!face_eval::ParseRunOptions(argc, argv, &opt, {}, argv[0])) return 2;
  if (opt.config_path.empty() || opt.video.empty() || opt.out_dir.empty()) {
    std::cerr << "error: --config, --video and --out-dir are required\n";
    return 2;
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
  config.source.video = opt.video;
  config.source.has_camera = false;
  if (!opt.detector.empty()) config.detector.variant = opt.detector;
  if (opt.gpu_id >= 0) config.runtime.gpu_id = opt.gpu_id;
  // Main runs are the no-delivery benchmark; only the verification re-run
  // needs owned pixels. This overrides a shared config that enables delivery.
  config.runtime.deliver_frames = opt.verify_frames;

  std::string validation_error;
  if (!face::ValidateConfig(config, &validation_error)) {
    std::cerr << "error: " << validation_error << "\n";
    return 1;
  }

  face_ort::FaceOrt backend;
  return face_eval::RunEvalMain(opt, backend, config, make_meta(config),
                                &provider_of);
}