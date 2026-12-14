#include "decode.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace face_ort {
namespace detail {
namespace {

float sigmoid(float x) {
  x = std::clamp(x, -60.0f, 60.0f);
  return 1.0f / (1.0f + std::exp(-x));
}

float iou(const std::array<float, 4>& a, const std::array<float, 4>& b) {
  const float ix0 = std::max(a[0], b[0]), iy0 = std::max(a[1], b[1]);
  const float ix1 = std::min(a[2], b[2]), iy1 = std::min(a[3], b[3]);
  const float inter = std::max(0.f, ix1 - ix0) * std::max(0.f, iy1 - iy0);
  const float area_a = std::max(0.f, a[2] - a[0]) * std::max(0.f, a[3] - a[1]);
  const float area_b = std::max(0.f, b[2] - b[0]) * std::max(0.f, b[3] - b[1]);
  const float uni = area_a + area_b - inter;
  return uni > 0.f ? inter / uni : 0.f;
}

struct Kept {
  std::array<float, 4> box;  // score-weighted average, tensor space
  size_t top;                // index of the top-scoring detection
  std::vector<size_t> group; // overlapping detections (incl. top)
};

// Greedy weighted NMS (mediapipe NonMaxSuppressionCalculator, IoU/WEIGHTED).
std::vector<Kept> weighted_nms(const std::vector<std::array<float, 4>>& boxes,
                               const std::vector<float>& scores, float thr) {
  std::vector<size_t> cand(boxes.size());
  std::iota(cand.begin(), cand.end(), 0);
  std::sort(cand.begin(), cand.end(),
            [&](size_t a, size_t b) { return scores[a] > scores[b]; });

  std::vector<Kept> kept;
  while (!cand.empty()) {
    const size_t i = cand.front();
    Kept k{{0.f, 0.f, 0.f, 0.f}, i, {i}};
    std::vector<size_t> rest;
    for (size_t c = 1; c < cand.size(); ++c) {
      const size_t j = cand[c];
      if (iou(boxes[i], boxes[j]) > thr)
        k.group.push_back(j);
      else
        rest.push_back(j);
    }
    float sw = 0.f;
    for (size_t j : k.group) {
      const float w = scores[j];
      sw += w;
      for (int t = 0; t < 4; ++t) k.box[t] += boxes[j][t] * w;
    }
    for (auto& v : k.box) v /= sw;
    kept.push_back(std::move(k));
    cand = std::move(rest);
  }
  return kept;
}

}  // namespace

std::vector<Detection> decode_detector_output(
    const float* reg, const float* cls, std::size_t num_anchors,
    const std::vector<float>& anchors, int det_size, float ox, float oy,
    float s, int width, int height, float min_score, float nms_iou) {
  std::vector<std::array<float, 4>> boxes;
  std::vector<std::array<float, 12>> kpts;
  std::vector<float> scores;
  boxes.reserve(num_anchors);
  kpts.reserve(num_anchors);
  scores.reserve(num_anchors);
  for (std::size_t a = 0; a < num_anchors; ++a) {
    const float sc = sigmoid(cls[a]);
    if (sc < min_score) continue;
    const float* r = reg + a * 16;
    const float ax = anchors[2 * a], ay = anchors[2 * a + 1];
    const float xc = r[0] / det_size + ax, yc = r[1] / det_size + ay;
    const float bw = r[2] / det_size, bh = r[3] / det_size;
    boxes.push_back({xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2});
    std::array<float, 12> kp;
    for (int k = 0; k < 6; ++k) {
      kp[2 * k] = r[4 + 2 * k] / det_size + ax;
      kp[2 * k + 1] = r[5 + 2 * k] / det_size + ay;
    }
    kpts.push_back(kp);
    scores.push_back(sc);
  }

  const auto kept = weighted_nms(boxes, scores, nms_iou);
  std::vector<Detection> dets;
  dets.reserve(kept.size());
  auto to_x = [&](float px) { return (px - ox) / s / width; };
  auto to_y = [&](float py) { return (py - oy) / s / height; };
  for (const auto& k : kept) {
    // Weighted NMS weight-averages the keypoints too.
    float sw = 0.f;
    std::array<float, 12> kw{};
    for (size_t j : k.group) {
      const float wj = scores[j];
      sw += wj;
      for (int t = 0; t < 12; ++t) kw[t] += kpts[j][t] * wj;
    }
    for (auto& v : kw) v /= sw;

    Detection d;
    d.score = scores[k.top];
    const float x0 = to_x(k.box[0] * det_size), y0 = to_y(k.box[1] * det_size);
    const float x1 = to_x(k.box[2] * det_size), y1 = to_y(k.box[3] * det_size);
    d.box[0] = x0;
    d.box[1] = y0;
    d.box[2] = x1 - x0;
    d.box[3] = y1 - y0;
    for (int kk = 0; kk < 6; ++kk) {
      d.keypoints[2 * kk] = to_x(kw[2 * kk] * det_size);
      d.keypoints[2 * kk + 1] = to_y(kw[2 * kk + 1] * det_size);
    }
    dets.push_back(std::move(d));
  }
  return dets;
}

}  // namespace detail
}  // namespace face_ort
