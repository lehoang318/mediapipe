// eval_runner_ds — C++ DeepStream evaluation runner.
//
// Same contract as eval_runner_ort (runner_common.h), linked against
// face::ds. DeepStream-specific overrides the orchestrator passes:
// --output-width/--output-height (source size, so geometry metrics are not
// excluded as "scaled"), --no-rotate, --preprocess-lib.
//
//   eval_runner_ds --config config.json --video clip.mp4 --out-dir runs/X \
//       --output-width 1920 --output-height 1080 [--warmup 30] ...

#include <face/config.hpp>
#include <face_ds/face_ds.hpp>
#include <nvds_version.h>  // NVDS_VERSION_MAJOR/MINOR/MICRO (DeepStream SDK)

#include "runner_common.h"

#include <iostream>
#include <string>

namespace {

struct DsOptions {
  int output_width = 0;
  int output_height = 0;
  bool no_rotate = false;
  std::string preprocess_lib;
};

std::string provider_of(face_ds::FaceDs&) {
  // nvinfer runs both models through TensorRT engines.
  return "nvinfer (TensorRT)";
}

face_eval::RunnerMeta make_meta(const face::Config& config) {
  face_eval::RunnerMeta meta;
  meta.approach = "cpp_ds";
  meta.backend_name = "deepstream-cpp";
  meta.source_index_domain = "source_index";
  meta.pts_source = "source_pts_mux";
  meta.detector_variant = config.detector.variant;
  meta.models = {
      {"detector",
       (config.detector.variant == "far" ? config.detector_far
                                         : config.detector_near)
           .string()},
      {"landmarker", config.landmarker.string()}};
  meta.versions = {
      {"deepstream",
       std::to_string(NVDS_VERSION_MAJOR) + "." +
           std::to_string(NVDS_VERSION_MINOR) + "." +
           std::to_string(NVDS_VERSION_MICRO)},
      {"python", "n/a"}};
  meta.spans = {
      {"total", "mux output observed -> result return"},
      {"capture",
       "unavailable by design: decode/demux happen before the observed span"},
      {"detect", "convert + detector inference + decode/metadata"},
      {"landmark",
       "rotation preprocess (shared path) + landmarker inference; not "
       "applicable on no-face frames"},
      {"consumer_wait",
       "appsink queue wait: buffer arrival at the appsink -> pull inside "
       "process()"},
      {"active",
       "total - consumer_wait: *observed* active latency; excludes appsink "
       "wait but includes upstream backpressure when bounded queues fill"}};
  meta.notes = {
      "timing fields are wall-clock stage spans, not GPU kernel times",
      "capture is structurally unavailable for DeepStream",
      "active is observed, not intrinsic: a slow consumer or filled queues "
      "add upstream backpressure to it; never claim paced and saturated "
      "runs have equal active latency",
      "total starts at mux output; ONNX Runtime starts at the source read "
      "and MediaPipe reports only the overall detect_for_video call, so "
      "total spans are not directly comparable across backends",
      "init_ms includes the TensorRT engine build on a cold cache"};
  meta.config_snapshot = face_eval::config_snapshot_json(config);
  return meta;
}

}  // namespace

int main(int argc, char** argv) {
  DsOptions ds;
  auto extra = [&ds](face_eval::ExtraOptionContext& ctx) -> bool {
    const std::string token = ctx.argv[ctx.i];
    if (token == "--output-width") {
      ds.output_width = std::stoi(ctx.next("--output-width"));
      return true;
    }
    if (token == "--output-height") {
      ds.output_height = std::stoi(ctx.next("--output-height"));
      return true;
    }
    if (token == "--no-rotate") {
      ds.no_rotate = true;
      return true;
    }
    if (token == "--preprocess-lib") {
      ds.preprocess_lib = ctx.next("--preprocess-lib");
      return true;
    }
    return false;
  };

  face_eval::RunOptions opt;
  if (!face_eval::ParseRunOptions(argc, argv, &opt, extra, argv[0])) return 2;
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
  // Evaluation geometry: the orchestrator passes the source size so landmark
  // boxes are like-for-like with the reference (a differing size would be
  // labeled "scaled" and excluded from geometry metrics).
  if (ds.output_width > 0) config.deepstream.output_width = ds.output_width;
  if (ds.output_height > 0) config.deepstream.output_height = ds.output_height;
  if (ds.no_rotate) config.deepstream.rotate_landmarks = false;
  if (!ds.preprocess_lib.empty()) {
    config.deepstream.preprocess_lib_path = ds.preprocess_lib;
  }

  std::string validation_error;
  if (!face::ValidateConfig(config, &validation_error)) {
    std::cerr << "error: " << validation_error << "\n";
    return 1;
  }

  face_ds::FaceDs backend;
  return face_eval::RunEvalMain(opt, backend, config, make_meta(config),
                                &provider_of);
}