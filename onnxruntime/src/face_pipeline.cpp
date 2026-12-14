#include "face_pipeline.h"

#include "anchors.h"
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace face_ort {
namespace detail {
namespace {

constexpr int kLmkSize = 256;
constexpr float kRoiScale = 1.5f;
constexpr double kPi = 3.14159265358979323846;

// SsdAnchorsCalculator options shared by both detector variants.
constexpr float kMinScale = 0.1484375f, kMaxScale = 0.75f;

double sigmoid(double x) {
  x = std::clamp(x, -60.0, 60.0);
  return 1.0 / (1.0 + std::exp(-x));
}

// normalize_radians, same as mediapipe
double normalize_radians(double angle) {
  return angle - 2.0 * kPi * std::floor((angle - (-kPi)) / (2.0 * kPi));
}

size_t elem_count(const Ort::Value& v) {
  return v.GetTensorTypeAndShapeInfo().GetElementCount();
}

}  // namespace

FacePipeline::FacePipeline(const std::string& detector_onnx,
                           const std::string& landmarker_onnx,
                           const std::vector<std::string>& providers,
                           int gpu_id, float min_score, float nms_iou)
    : env_(ORT_LOGGING_LEVEL_WARNING, "face_ort"),
      min_score_(min_score),
      nms_iou_(nms_iou) {
  Ort::SessionOptions so;
  so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

  // Providers are tried in the configured order. CPU is the implicit fallback
  // that ONNX Runtime always keeps; listing it before CUDA therefore means
  // "run on CPU", not "attach CUDA anyway". A CUDA provider that cannot be
  // attached (no GPU/driver) is recorded and the session runs on CPU,
  // matching the pre-restructure behavior of --cpu / automatic fallback.
  bool cuda_requested = false;
  for (const std::string& provider : providers) {
    if (provider == "CUDAExecutionProvider") {
      cuda_requested = true;
      break;
    }
    if (provider == "CPUExecutionProvider") break;  // CPU listed first wins
  }
  if (cuda_requested) {
    try {
      OrtCUDAProviderOptions opts{};
      opts.device_id = gpu_id;  // runtime.gpu_id / --gpu-id
      so.AppendExecutionProvider_CUDA(opts);
      provider_desc_ = "CUDA (device " + std::to_string(gpu_id) + ")";
    } catch (const Ort::Exception& e) {
      provider_desc_ =
          std::string("CPU (CUDA unavailable: ") + e.what() + ")";
    }
  } else {
    provider_desc_ = "CPU";
  }

  det_session_ = Ort::Session(env_, detector_onnx.c_str(), so);
  lmk_session_ = Ort::Session(env_, landmarker_onnx.c_str(), so);
  mem_info_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  // Infer the detector variant from the ONNX input shape. The TensorFlow Lite
  // models declare a fixed square input: [1, 128, 128, 3] selects the
  // near-range anchors and [1, 192, 192, 3] the far-range ones
  // (face_pipeline.py DETECTOR_CONFIGS).
  const auto in_shape =
      det_session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
  if (in_shape.size() != 4 || in_shape[1] != in_shape[2]) {
    throw std::runtime_error("unsupported detector input shape for " +
                             detector_onnx);
  }
  det_size_ = static_cast<int>(in_shape[1]);
  int num_layers = 0;
  std::vector<int> strides;
  float interp_ar = 0.0f;
  if (det_size_ == 128) {
    num_layers = 4;
    strides = {8, 16, 16, 16};
    interp_ar = 1.0f;
  } else if (det_size_ == 192) {
    num_layers = 1;
    strides = {4};
    interp_ar = 0.0f;
  } else {
    std::ostringstream os;
    os << "unsupported detector input size " << det_size_ << " for "
       << detector_onnx << "; known sizes: 128, 192";
    throw std::runtime_error(os.str());
  }
  anchors_ = gen_ssd_anchors(det_size_, num_layers, strides.data(), kMinScale,
                             kMaxScale, interp_ar);
  num_anchors_ = anchors_.size() / 2;

  Ort::AllocatorWithDefaultOptions alloc;
  det_in_name_ = det_session_.GetInputNameAllocated(0, alloc).get();
  lmk_in_name_ = lmk_session_.GetInputNameAllocated(0, alloc).get();
  for (size_t i = 0; i < det_session_.GetOutputCount(); ++i)
    det_out_names_.emplace_back(det_session_.GetOutputNameAllocated(i, alloc).get());
  for (size_t i = 0; i < lmk_session_.GetOutputCount(); ++i)
    lmk_out_names_.emplace_back(lmk_session_.GetOutputNameAllocated(i, alloc).get());
}

std::vector<Detection> FacePipeline::detect(const cv::Mat& rgb,
                                            PipelineStages& st) {
  const int w = rgb.cols, h = rgb.rows;
  const int size = det_size_;

  // Letterbox params (shared by pre-processing and post-projection).
  const float s = std::min(size / float(w), size / float(h));
  const float ox = (size - w * s) / 2.f;
  const float oy = (size - h * s) / 2.f;

  // ---- pre: float affine letterbox (zero padding), /127.5 - 1 ----
  cv::Mat f32;
  run_timed(time_stages_, &st.det_pre, [&] {
    cv::Mat canvas;
    const cv::Mat M = (cv::Mat_<double>(2, 3) << s, 0.0, ox, 0.0, s, oy);
    cv::warpAffine(rgb, canvas, M, {size, size}, cv::INTER_LINEAR,
                   cv::BORDER_CONSTANT, cv::Scalar::all(0));
    canvas.convertTo(f32, CV_32F, 1.0 / 127.5, -1.0);  // x / 127.5 - 1
  });

  // ---- infer ----
  std::vector<Ort::Value> outs;
  run_timed(time_stages_, &st.det_infer, [&] {
    const std::array<int64_t, 4> shape{1, size, size, 3};
    Ort::Value in = Ort::Value::CreateTensor<float>(
        mem_info_, reinterpret_cast<float*>(f32.data),
        size_t(size) * size * 3, shape.data(), 4);
    const char* in_names[] = {det_in_name_.c_str()};
    std::vector<const char*> out_names;
    for (const auto& n : det_out_names_) out_names.push_back(n.c_str());
    outs = det_session_.Run(Ort::RunOptions{}, in_names, &in, 1, out_names.data(),
                            out_names.size());
  });

  if (outs.size() < 2 || elem_count(outs[0]) != num_anchors_ * 16 ||
      elem_count(outs[1]) != num_anchors_) {
    throw std::runtime_error("unexpected detector output layout");
  }
  const float* reg = outs[0].GetTensorData<float>();  // [num_anchors, 16]
  const float* cls = outs[1].GetTensorData<float>();  // [num_anchors, 1]

  // ---- post: decode, sigmoid, threshold, weighted NMS, project ----
  std::vector<Detection> dets;
  run_timed(time_stages_, &st.det_post, [&] {
    dets = decode_detector_output(reg, cls, num_anchors_, anchors_, det_size_,
                                  ox, oy, s, w, h, min_score_, nms_iou_);
  });
  return dets;
}

void FacePipeline::run_landmarker(const cv::Mat& rgb, const Detection& det,
                                  face::Face& res, PipelineStages& st) {
  const int w = rgb.cols, h = rgb.rows;

  // ---- pre: detection -> ROI (1.5x, eye-keypoint rotation) -> rotated crop ----
  double rotation = 0.0, cx = 0.0, cy = 0.0, rw = 0.0, rh = 0.0;
  cv::Mat f32;
  run_timed(time_stages_, &st.lmk_pre, [&] {
    // keypoints[0..1] left eye, [2..3] right eye (normalized).
    const float p0x = det.keypoints[0], p0y = det.keypoints[1];
    const float p1x = det.keypoints[2], p1y = det.keypoints[3];
    rotation = normalize_radians(
        std::atan2((p1y - p0y) * h, (p1x - p0x) * w) - 0.0);
    const float x = det.box[0], y = det.box[1];
    const float bw = det.box[2], bh = det.box[3];
    cx = (x + bw / 2.0) * w;
    cy = (y + bh / 2.0) * h;
    rw = bw * kRoiScale * w;
    rh = bh * kRoiScale * h;

    const double s = std::min(kLmkSize / rw, kLmkSize / rh);
    const double left = (kLmkSize - rw * s) / 2.0;
    const double top = (kLmkSize - rh * s) / 2.0;
    const double cs = std::cos(rotation), sn = std::sin(rotation);
    // Affine map: dst tensor pixel (tx, ty) -> src image pixel.
    const cv::Mat M = (cv::Mat_<double>(2, 3) <<
        cs / s, -sn / s,
        cx - left * cs / s + top * sn / s - cs * rw / 2 + sn * rh / 2,
        sn / s, cs / s,
        cy - left * sn / s - top * cs / s - (sn * rw + cs * rh) / 2);
    cv::Mat crop;
    cv::warpAffine(rgb, crop, M, {kLmkSize, kLmkSize},
                   cv::INTER_LINEAR | cv::WARP_INVERSE_MAP,
                   cv::BORDER_CONSTANT, cv::Scalar::all(0));
    crop.convertTo(f32, CV_32F, 1.0 / 255.0);
  });

  // ---- infer ----
  std::vector<Ort::Value> outs;
  run_timed(time_stages_, &st.lmk_infer, [&] {
    const std::array<int64_t, 4> shape{1, kLmkSize, kLmkSize, 3};
    Ort::Value in = Ort::Value::CreateTensor<float>(
        mem_info_, reinterpret_cast<float*>(f32.data),
        size_t(kLmkSize) * kLmkSize * 3, shape.data(), 4);
    const char* in_names[] = {lmk_in_name_.c_str()};
    std::vector<const char*> out_names;
    for (const auto& n : lmk_out_names_) out_names.push_back(n.c_str());
    outs = lmk_session_.Run(Ort::RunOptions{}, in_names, &in, 1, out_names.data(),
                            out_names.size());
  });

  if (outs.size() < 2 || elem_count(outs[0]) != 478 * 3) {
    throw std::runtime_error("unexpected landmarker output layout");
  }

  // ---- post: presence, letterbox removal, projection ----
  run_timed(time_stages_, &st.lmk_post, [&] {
    const float* lmk_raw = outs[0].GetTensorData<float>();   // [1434]
    const float* pres_raw = outs[1].GetTensorData<float>();  // [1]
    res.presence = static_cast<float>(sigmoid(double(pres_raw[0])));

    const double s = std::min(kLmkSize / rw, kLmkSize / rh);
    const double left = (kLmkSize - rw * s) / 2.0;
    const double top = (kLmkSize - rh * s) / 2.0;
    const double ln = left / kLmkSize, tn = top / kLmkSize;
    const double cs = std::cos(rotation), sn = std::sin(rotation);

    res.landmarks.resize(478);
    for (int i = 0; i < 478; ++i) {
      double x = double(lmk_raw[3 * i]) / kLmkSize;
      double y = double(lmk_raw[3 * i + 1]) / kLmkSize;
      double z = double(lmk_raw[3 * i + 2]) / kLmkSize;
      // LandmarkLetterboxRemovalCalculator
      x = (x - ln) / (1.0 - 2.0 * ln);
      y = (y - tn) / (1.0 - 2.0 * tn);
      z = z / (1.0 - 2.0 * ln);
      // LandmarkProjectionCalculator (z scales as x)
      const double xu = x - 0.5, yu = y - 0.5;
      const double px = (cs * xu - sn * yu) * rw + cx;
      const double py = (sn * xu + cs * yu) * rh + cy;
      const double pz = z * rw;
      res.landmarks[i] = {float(px), float(py), float(pz)};
    }
  });
}

std::optional<face::Face> FacePipeline::process(const cv::Mat& bgr,
                                                PipelineStages& st) {
  const int w = bgr.cols, h = bgr.rows;

  cv::Mat rgb;
  run_timed(time_stages_, &st.det_pre, [&] {
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
  });

  const auto dets = detect(rgb, st);

  // Biggest face by box area (BiggestFacePipeline).
  const Detection* best = nullptr;
  for (const auto& d : dets) {
    if (!best || d.box[2] * d.box[3] > best->box[2] * best->box[3]) best = &d;
  }
  if (!best) return std::nullopt;

  face::Face res;
  res.score = best->score;
  res.box = {best->box[0] * w, best->box[1] * h, best->box[2] * w,
            best->box[3] * h};
  // The selected detection's six pixel-space keypoints.
  res.keypoints.resize(6);
  for (int k = 0; k < 6; ++k) {
    res.keypoints[k] = {best->keypoints[2 * k] * w, best->keypoints[2 * k + 1] * h};
  }
  run_landmarker(rgb, *best, res, st);
  return res;
}

}  // namespace detail
}  // namespace face_ort
