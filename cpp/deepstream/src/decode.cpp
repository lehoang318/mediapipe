#include "decode.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace face_ds::detail {
namespace {

float sigmoid(float x) {
  x = std::clamp(x, -60.0f, 60.0f);
  return 1.0f / (1.0f + std::exp(-x));
}

float iou(const std::array<float, 4>& a, const std::array<float, 4>& b) {
  const float ix0 = std::max(a[0], b[0]), iy0 = std::max(a[1], b[1]);
  const float ix1 = std::min(a[2], b[2]), iy1 = std::min(a[3], b[3]);
  const float inter = std::max(0.0f, ix1 - ix0) * std::max(0.0f, iy1 - iy0);
  const float area_a = std::max(0.0f, a[2] - a[0]) * std::max(0.0f, a[3] - a[1]);
  const float area_b = std::max(0.0f, b[2] - b[0]) * std::max(0.0f, b[3] - b[1]);
  const float uni = area_a + area_b - inter;
  return uni > 0.0f ? inter / uni : 0.0f;
}

struct Kept {
  std::array<float, 4> box{0.0f, 0.0f, 0.0f, 0.0f};
  std::size_t top = 0;
  std::vector<std::size_t> group;
};

// Greedy weighted NMS, matching MediaPipe's IoU/WEIGHTED mode.
std::vector<Kept> weighted_nms(const std::vector<std::array<float, 4>>& boxes,
                               const std::vector<float>& scores, float threshold) {
  std::vector<std::size_t> candidates(boxes.size());
  std::iota(candidates.begin(), candidates.end(), 0);
  std::sort(candidates.begin(), candidates.end(),
            [&](std::size_t a, std::size_t b) {
              return scores[a] > scores[b];
            });

  std::vector<Kept> kept;
  while (!candidates.empty()) {
    const std::size_t top = candidates.front();
    Kept k;
    k.top = top;
    k.group.push_back(top);
    std::vector<std::size_t> rest;
    for (std::size_t c = 1; c < candidates.size(); ++c) {
      const std::size_t j = candidates[c];
      if (iou(boxes[top], boxes[j]) > threshold) {
        k.group.push_back(j);
      } else {
        rest.push_back(j);
      }
    }
    float weight_sum = 0.0f;
    for (std::size_t j : k.group) {
      const float w = scores[j];
      weight_sum += w;
      for (int t = 0; t < 4; ++t) k.box[t] += boxes[j][t] * w;
    }
    for (float& v : k.box) v /= weight_sum;
    kept.push_back(std::move(k));
    candidates = std::move(rest);
  }
  return kept;
}

}  // namespace

std::vector<Detection> decode_detections(
    const float* regressors, const float* classificators, std::size_t num_anchors,
    const std::vector<float>& anchors, int det_size, int image_width,
    int image_height, float scale_x, float scale_y, float offset_x,
    float offset_y, float min_score, float nms_iou) {
  std::vector<std::array<float, 4>> boxes;
  std::vector<std::array<float, 12>> keypoints;
  std::vector<float> scores;
  boxes.reserve(num_anchors);
  keypoints.reserve(num_anchors);
  scores.reserve(num_anchors);

  for (std::size_t a = 0; a < num_anchors; ++a) {
    const float score = sigmoid(classificators[a]);
    if (score < min_score) continue;
    const float* r = regressors + a * 16;
    const float ax = anchors[2 * a], ay = anchors[2 * a + 1];
    const float xc = r[0] / det_size + ax;
    const float yc = r[1] / det_size + ay;
    const float bw = r[2] / det_size;
    const float bh = r[3] / det_size;
    boxes.push_back({xc - bw / 2.0f, yc - bh / 2.0f, xc + bw / 2.0f,
                     yc + bh / 2.0f});
    std::array<float, 12> kp;
    for (int k = 0; k < 6; ++k) {
      kp[2 * k] = r[4 + 2 * k] / det_size + ax;
      kp[2 * k + 1] = r[5 + 2 * k] / det_size + ay;
    }
    keypoints.push_back(kp);
    scores.push_back(score);
  }

  const auto kept = weighted_nms(boxes, scores, nms_iou);
  std::vector<Detection> detections;
  detections.reserve(kept.size());
  auto to_x = [&](float px) { return (px - offset_x) / scale_x; };
  auto to_y = [&](float py) { return (py - offset_y) / scale_y; };

  for (const auto& k : kept) {
    float weight_sum = 0.0f;
    std::array<float, 12> averaged{};
    for (std::size_t j : k.group) {
      const float w = scores[j];
      weight_sum += w;
      for (int t = 0; t < 12; ++t) averaged[t] += keypoints[j][t] * w;
    }
    for (float& v : averaged) v /= weight_sum;

    Detection d;
    d.score = scores[k.top];
    const float x0 = to_x(k.box[0] * det_size);
    const float y0 = to_y(k.box[1] * det_size);
    const float x1 = to_x(k.box[2] * det_size);
    const float y1 = to_y(k.box[3] * det_size);
    d.box = {x0 / image_width, y0 / image_height, (x1 - x0) / image_width,
             (y1 - y0) / image_height};
    for (int kk = 0; kk < 6; ++kk) {
      d.keypoints[2 * kk] = to_x(averaged[2 * kk] * det_size) / image_width;
      d.keypoints[2 * kk + 1] =
          to_y(averaged[2 * kk + 1] * det_size) / image_height;
    }
    detections.push_back(d);
  }
  return detections;
}

}  // namespace face_ds::detail
