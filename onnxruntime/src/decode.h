#pragma once

#include <array>
#include <cstddef>
#include <vector>

namespace face_ort {
namespace detail {

struct Detection {
  float score = 0.0f;
  // Normalized x, y, w, h in the full image.
  std::array<float, 4> box{0.0f, 0.0f, 0.0f, 0.0f};
  // Six normalized keypoints (x0, y0, ..., x5, y5).
  std::array<float, 12> keypoints{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                  0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
};

// Anchor decode, sigmoid, threshold, weighted NMS and projection out of the
// detector's float affine letterbox. Extracted verbatim from the pre-
// restructure cpp/src/face_pipeline.cpp post-processing block; the parity
// baseline gate proves the numbers did not move.
//
//   regressors:  [num_anchors, 16]
//   classificators: [num_anchors]
//   anchors:     [num_anchors * 2], x/y centers normalized [0, 1]
//   ox, oy, s:  letterbox offsets (network pixels) and uniform scale
//   width, height: full-image size used for the normalized projection
std::vector<Detection> decode_detector_output(
    const float* regressors, const float* classificators,
    std::size_t num_anchors, const std::vector<float>& anchors, int det_size,
    float ox, float oy, float s, int width, int height, float min_score,
    float nms_iou);

}  // namespace detail
}  // namespace face_ort
