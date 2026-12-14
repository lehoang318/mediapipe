#include "source.h"

#include <cmath>
#include <stdexcept>

namespace face_ort {
namespace detail {
namespace {

double deduce_fps(const cv::VideoCapture& cap, double fallback,
                  bool* used_fallback) {
  const double fps = cap.get(cv::CAP_PROP_FPS);
  const bool ok = std::isfinite(fps) && 1.0 <= fps && fps <= 1000.0;
  if (used_fallback) *used_fallback = !ok;
  return ok ? fps : fallback;
}

std::int64_t pos_msec_to_ns(double msec) {
  if (!std::isfinite(msec) || msec < 0.0) return -1;
  return static_cast<std::int64_t>(std::llround(msec * 1e6));
}

class VideoFileSource : public Source {
 public:
  explicit VideoFileSource(const std::string& path, double fallback_fps)
      : path_(path) {
    cap_.open(path);
    if (!cap_.isOpened()) {
      throw std::runtime_error("cannot open video " + path);
    }
    fps_ = deduce_fps(cap_, fallback_fps, &used_fallback_);
    fallback_ = fallback_fps;
  }

  ReadStatus Read(cv::Mat& frame, std::int64_t* pts_ns) override {
    *pts_ns = -1;
    if (!cap_.read(frame)) return ReadStatus::kEndOfFile;
    *pts_ns = pos_msec_to_ns(cap_.get(cv::CAP_PROP_POS_MSEC));
    return ReadStatus::kOk;
  }

  double fps() const override { return fps_; }
  bool is_camera() const override { return false; }
  void Release() override { cap_.release(); }

  std::string describe() const override {
    std::ostringstream os;
    os << "video " << path_ << "  fps " << fps_;
    if (used_fallback_) os << " (fallback " << fallback_ << ")";
    return os.str();
  }

 private:
  std::string path_;
  cv::VideoCapture cap_;
  double fps_ = 0.0, fallback_ = 0.0;
  bool used_fallback_ = false;
};

class CameraSource : public Source {
 public:
  CameraSource(int index, double fps) : index_(index), fps_(fps) {
    cap_.open(index);
    if (!cap_.isOpened()) {
      throw std::runtime_error("cannot open camera " + std::to_string(index));
    }
    cap_.set(cv::CAP_PROP_FPS, fps);
    device_fps_ = cap_.get(cv::CAP_PROP_FPS);
  }

  ReadStatus Read(cv::Mat& frame, std::int64_t* pts_ns) override {
    *pts_ns = -1;
    if (!cap_.read(frame)) {
      return ReadStatus::kError;
    }
    *pts_ns = pos_msec_to_ns(cap_.get(cv::CAP_PROP_POS_MSEC));
    return ReadStatus::kOk;
  }

  double fps() const override { return fps_; }
  bool is_camera() const override { return true; }
  void Release() override { cap_.release(); }

  std::string describe() const override {
    std::ostringstream os;
    os << "camera " << index_ << "  fps " << fps_ << " (config)";
    if (device_fps_ > 0.0) os << "  device reports " << device_fps_ << " fps";
    return os.str();
  }

 private:
  int index_;
  cv::VideoCapture cap_;
  double fps_, device_fps_ = 0.0;
};

}  // namespace

std::unique_ptr<Source> OpenSource(const face::SourceConfig& source,
                                   std::string* error) {
  try {
    if (source.has_camera) {
      return std::make_unique<CameraSource>(source.camera, source.camera_fps);
    }
    if (!source.video.empty()) {
      return std::make_unique<VideoFileSource>(source.video,
                                               source.fallback_fps);
    }
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return nullptr;
  }
  if (error) *error = "source.video or source.camera must be set";
  return nullptr;
}

}  // namespace detail
}  // namespace face_ort
