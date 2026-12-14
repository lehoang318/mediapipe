#pragma once

#include <face/face.hpp>

#include <onnxruntime_cxx_api.h>

#include <opencv2/core.hpp>

#include <chrono>
#include <optional>
#include <string>
#include <vector>

#include "decode.h"

namespace face_ort {
namespace detail {

// Wall-clock duration (ms) of every pipeline sub-stage for one frame. This
// is internal; face_ort.cpp maps it onto face::FrameTiming.
struct PipelineStages {
  double det_pre = 0.0;    // BGR->RGB, letterbox to det_size, /127.5-1
  double det_infer = 0.0;  // detector Run()
  double det_post = 0.0;   // anchor decode, sigmoid, threshold, NMS, project
  double lmk_pre = 0.0;    // ROI + rotate/crop 256x256, /255
  double lmk_infer = 0.0;  // landmarker Run()
  double lmk_post = 0.0;   // presence, letterbox removal, projection
};

// Biggest-face detection + 478-point landmarks, mirroring
// faceframework/pipeline.py (BiggestFacePipeline over face_pipeline.py).
// The detection/landmark math is byte-identical to the pre-restructure
// cpp/src/face_pipeline.cpp; the parity baseline gate in tools/
// compare_baseline.py proves it. The detector variant (near 128 / far 192)
// is inferred from the ONNX input shape, which also selects the anchor set
// (896 / 2304).
class FacePipeline {
 public:
  FacePipeline(const std::string& detector_onnx,
               const std::string& landmarker_onnx,
               const std::vector<std::string>& providers, int gpu_id,
               float min_score, float nms_iou);

  // Runtime-safe threshold update (configure()); owner thread between frames.
  void SetThresholds(float min_score, float nms_iou) {
    min_score_ = min_score;
    nms_iou_ = nms_iou;
  }

  // When false the sub-stage timers are skipped (runtime.timing off).
  void set_time_stages(bool enabled) { time_stages_ = enabled; }

  // Detects all faces with score >= min_score_, keeps the largest by box
  // area and runs the landmarker on it. Returns nullopt when no face is
  // found.
  std::optional<face::Face> process(const cv::Mat& bgr, PipelineStages& st);

  const std::string& provider_description() const { return provider_desc_; }
  int det_size() const { return det_size_; }

 private:
  std::vector<Detection> detect(const cv::Mat& rgb, PipelineStages& st);
  void run_landmarker(const cv::Mat& rgb, const Detection& det,
                      face::Face& res, PipelineStages& st);

  template <class F>
  void run_timed(bool enabled, double* acc, F&& f) {
    if (enabled) {
      const auto t0 = std::chrono::steady_clock::now();
      f();
      *acc += std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t0)
                  .count();
    } else {
      f();
    }
  }

  Ort::Env env_;
  Ort::Session det_session_{nullptr};
  Ort::Session lmk_session_{nullptr};
  std::string det_in_name_, lmk_in_name_;
  std::vector<std::string> det_out_names_, lmk_out_names_;
  Ort::MemoryInfo mem_info_{nullptr};

  int det_size_ = 0;       // 128 (near) or 192 (far), from the ONNX input
  size_t num_anchors_ = 0; // 896 / 2304
  std::vector<float> anchors_;  // x_center, y_center pairs, normalized
  float min_score_, nms_iou_;
  bool time_stages_ = true;
  std::string provider_desc_;
};

}  // namespace detail
}  // namespace face_ort
