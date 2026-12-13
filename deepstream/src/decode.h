#pragma once

#include <array>
#include <cstddef>
#include <vector>

namespace face_ds::detail {

struct Detection {
  float score = 0.0f;
  // Normalized x, y, w, h in the full (mux output) image.
  std::array<float, 4> box{0.0f, 0.0f, 0.0f, 0.0f};
  // Six normalized keypoints (x0, y0, ..., x5, y5).
  std::array<float, 12> keypoints{};
};

// Decodes BlazeFace tensors, thresholds, applies weighted NMS, and projects
// boxes/keypoints into image pixel space. Inputs:
//   regressors: [num_anchors, 16], classificators: [num_anchors]
//   anchors:    [num_anchors * 2], x/y centers normalized [0, 1]
//   scale_x, scale_y, offset_x, offset_y: nvinfer's integer letterbox transform.
//     The offsets are in network pixels; scales are dest/src ratios.
std::vector<Detection> decode_detections(
    const float* regressors, const float* classificators, std::size_t num_anchors,
    const std::vector<float>& anchors, int det_size, int image_width,
    int image_height, float scale_x, float scale_y, float offset_x,
    float offset_y, float min_score, float nms_iou);

}  // namespace face_ds::detail
