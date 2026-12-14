#include "render.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstdio>

namespace {

constexpr int kRightEye[] = {33, 133, 159, 145};   // outer, inner, upper, lower
constexpr int kLeftEye[] = {263, 362, 386, 374};   // outer, inner, upper, lower
constexpr int kRightIris[] = {468};                // right iris center
constexpr int kLeftIris[] = {473};                 // left iris center
constexpr int kMouth[] = {61, 291, 0, 17};         // corners + top/bottom center

const cv::Scalar kBoxColor(0, 200, 0);        // green
const cv::Scalar kEyeColor(0, 200, 255);      // amber
const cv::Scalar kRightIrisColor(0, 0, 255);  // red
const cv::Scalar kLeftIrisColor(255, 0, 0);   // blue
const cv::Scalar kLipColor(255, 0, 200);      // pink

void draw_points(cv::Mat& bgr, const face::Face& face, const int* idx, size_t n,
                 const cv::Scalar& color) {
  for (size_t i = 0; i < n; ++i) {
    const auto& lm = face.landmarks.at(size_t(idx[i]));
    cv::circle(bgr, {cvRound(lm.x), cvRound(lm.y)}, 2, color, -1);
  }
}

}  // namespace

void draw_face(cv::Mat& bgr, const face::Face& face) {
  const int x = cvRound(face.box[0]), y = cvRound(face.box[1]);
  const int bw = cvRound(face.box[2]), bh = cvRound(face.box[3]);
  cv::rectangle(bgr, {x, y}, {x + bw, y + bh}, kBoxColor, 2);

  char score[16];
  std::snprintf(score, sizeof score, "%.2f", face.score);
  cv::putText(bgr, score, {x, std::max(12, y - 6)}, cv::FONT_HERSHEY_SIMPLEX,
              0.5, kBoxColor, 1);

  if (face.landmarks.size() < 478) return;
  draw_points(bgr, face, kRightEye, 4, kEyeColor);
  draw_points(bgr, face, kLeftEye, 4, kEyeColor);
  draw_points(bgr, face, kMouth, 4, kLipColor);
  draw_points(bgr, face, kRightIris, 1, kRightIrisColor);
  draw_points(bgr, face, kLeftIris, 1, kLeftIrisColor);
}

void draw_hud(cv::Mat& bgr, const std::vector<std::string>& lines) {
  for (size_t i = 0; i < lines.size(); ++i) {
    const cv::Point org(8, 20 + static_cast<int>(i) * 18);
    cv::putText(bgr, lines[i], org, cv::FONT_HERSHEY_SIMPLEX, 0.5, {0, 0, 0}, 3);
    cv::putText(bgr, lines[i], org, cv::FONT_HERSHEY_SIMPLEX, 0.5,
                {0, 255, 0}, 1);
  }
}
