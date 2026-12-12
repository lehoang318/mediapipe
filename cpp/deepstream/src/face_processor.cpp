#include "face_ds/face_processor.hpp"

#include "anchors.h"
#include "decode.hpp"

#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <gst/gstutils.h>
#include <gstnvdsinfer.h>
#include <gstnvdsmeta.h>
#include <nvdsmeta.h>
#include <nvdspreprocess_meta.h>

#include <fcntl.h>
#include <sys/file.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace face_ds {
namespace {

constexpr guint kDetectorUniqueId = 1;
constexpr guint kLandmarkerUniqueId = 2;
constexpr guint kPreprocessUniqueId = 6;
constexpr int kLandmarkSize = 256;
constexpr int kLandmarkProcessingSize = 512;
constexpr float kRoiScale = 1.5f;
constexpr double kPi = 3.14159265358979323846;
constexpr auto kEngineBuildTimeout = std::chrono::seconds(180);
std::once_flag g_gst_init_once;

// The landmark ROI in full-frame pixels. width/height are already expanded by
// kRoiScale; rotation is the detector eye-line angle in radians.
struct LandmarkRoi {
  float center_x = 0.0f;
  float center_y = 0.0f;
  float width = 0.0f;
  float height = 0.0f;
  float rotation = 0.0f;
};

struct DetectionMeta {
  float score = 0.0f;
  std::array<float, 4> box{};         // x, y, w, h in output-frame pixels
  std::array<float, 12> keypoints{};  // six (x, y) pairs in pixels
  LandmarkRoi roi;
};

// Even-aligned integer rectangle, always inside [0, width] x [0, height].
struct PixelRect {
  int left = 0;
  int top = 0;
  int width = 0;
  int height = 0;
};

PixelRect rotated_roi_bounds(const LandmarkRoi& roi, int image_width,
                             int image_height) {
  PixelRect rect;
  if (image_width < 2 || image_height < 2) return rect;
  const double c = std::abs(std::cos(roi.rotation));
  const double s = std::abs(std::sin(roi.rotation));
  // The reference warps a square of side max(width, height): FIT-scaling into
  // the landmarker's square input samples a square even when the ROI itself is
  // not square. Cover that whole square so the extra strips are not black.
  const double side = std::max(double(roi.width), double(roi.height));
  const double extent = 0.5 * side * (c + s);
  double left = std::clamp(double(roi.center_x) - extent, 0.0,
                           double(image_width));
  double right = std::clamp(double(roi.center_x) + extent, 0.0,
                            double(image_width));
  double top = std::clamp(double(roi.center_y) - extent, 0.0,
                          double(image_height));
  double bottom = std::clamp(double(roi.center_y) + extent, 0.0,
                             double(image_height));

  int l = static_cast<int>(std::floor(left)) & ~1;
  int t = static_cast<int>(std::floor(top)) & ~1;
  // Round the far edges up so the even-aligned crop still covers the ROI.
  int r = std::min((static_cast<int>(std::ceil(right)) + 1) & ~1,
                   image_width & ~1);
  int b = std::min((static_cast<int>(std::ceil(bottom)) + 1) & ~1,
                   image_height & ~1);
  int w = r - l;
  int h = b - t;
  if (w < 2) {
    w = 2;
    l = std::clamp(l, 0, std::max(0, image_width - 2)) & ~1;
  }
  if (h < 2) {
    h = 2;
    t = std::clamp(t, 0, std::max(0, image_height - 2)) & ~1;
  }
  rect.left = std::clamp(l, 0, std::max(0, image_width - w)) & ~1;
  rect.top = std::clamp(t, 0, std::max(0, image_height - h)) & ~1;
  rect.width = w;
  rect.height = h;
  return rect;
}

std::filesystem::path resolve_preprocess_lib(const std::string& configured,
                                             std::string* error) {
  std::error_code ec;
  auto usable = [&](const std::filesystem::path& path,
                    std::filesystem::path* resolved) {
    if (path.empty()) return false;
    const auto absolute = std::filesystem::absolute(path, ec);
    if (ec) return false;
    ec.clear();
    if (!std::filesystem::is_regular_file(absolute, ec) || ec) return false;
    *resolved = absolute;
    return true;
  };

  std::filesystem::path resolved;
  if (!configured.empty()) {
    if (usable(configured, &resolved)) return resolved;
    *error = "cannot use preprocessing library " + configured;
    return {};
  }
  if (const char* env = std::getenv("FACE_DS_PREPROCESS_LIB"); env && *env) {
    if (usable(env, &resolved)) return resolved;
    *error = "cannot use preprocessing library " + std::string(env) +
             " from FACE_DS_PREPROCESS_LIB";
    return {};
  }
  std::vector<std::filesystem::path> candidates;
  std::error_code exe_ec;
  const auto exe = std::filesystem::read_symlink("/proc/self/exe", exe_ec);
  if (!exe_ec) {
    candidates.push_back(exe.parent_path() / "libface_ds_preprocess.so");
  }
#ifdef FACE_DS_DEFAULT_PREPROCESS_LIB
  candidates.emplace_back(FACE_DS_DEFAULT_PREPROCESS_LIB);
#endif

  for (const auto& candidate : candidates) {
    if (usable(candidate, &resolved)) return resolved;
  }
  *error =
      "cannot find libface_ds_preprocess.so; set Config::preprocess_lib_path "
      "or FACE_DS_PREPROCESS_LIB";
  return {};
}

float sigmoid(float x) {
  x = std::clamp(x, -60.0f, 60.0f);
  return 1.0f / (1.0f + std::exp(-x));
}

bool write_text_file(const std::filesystem::path& path, const std::string& text,
                     std::string* error) {
  std::ofstream out(path);
  if (!out) {
    *error = "cannot write " + path.string();
    return false;
  }
  out << text;
  if (!out) {
    *error = "failed writing " + path.string();
    return false;
  }
  return true;
}

bool check_models(const std::filesystem::path& pretrained,
                  const std::string& detector_onnx,
                  const std::string& landmarker_onnx, std::string* error) {
  for (const std::string& name : {detector_onnx, landmarker_onnx}) {
    const std::filesystem::path path = pretrained / name;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || ec) {
      *error = ec ? "cannot stat model " + path.string() + ": " + ec.message()
                  : "missing model: " + path.string();
      return false;
    }
  }
  return true;
}

std::string engine_path(const std::filesystem::path& onnx, int gpu_id) {
  return onnx.string() + "_b1_gpu" + std::to_string(gpu_id) + "_fp32.engine";
}

// DeepStream 8/9 serialize rebuilt ONNX engines to this canonical path even
// when model-engine-file points elsewhere. Pair that path with a sidecar
// fingerprint instead of trying to control the serializer's filename.
std::filesystem::path engine_stamp_path(const std::filesystem::path& engine) {
  return engine.string() + ".model-fingerprint";
}

bool read_text_file(const std::filesystem::path& path, std::string* text) {
  std::ifstream in(path);
  if (!in) return false;
  std::ostringstream os;
  os << in.rdbuf();
  if (in.bad()) return false;
  *text = os.str();
  return true;
}

bool engine_cache_valid(const std::filesystem::path& engine,
                        const std::string& fingerprint) {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(engine, ec) || ec) return false;
  std::string stamp;
  return read_text_file(engine_stamp_path(engine), &stamp) &&
         stamp == fingerprint + "\n";
}

// FNV-1a over the model bytes. A sidecar fingerprint lets us invalidate a
// cached engine when the ONNX file is replaced or reconverted.
bool model_fingerprint(const std::filesystem::path& path, std::string* out,
                       std::string* error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    *error = "cannot read model " + path.string();
    return false;
  }
  std::uint64_t hash = 14695981039346656037ULL;
  std::array<char, 64 * 1024> block{};
  while (in) {
    in.read(block.data(), static_cast<std::streamsize>(block.size()));
    const std::streamsize count = in.gcount();
    for (std::streamsize i = 0; i < count; ++i) {
      hash ^= static_cast<unsigned char>(block[static_cast<std::size_t>(i)]);
      hash *= 1099511628211ULL;
    }
  }
  if (in.bad()) {
    *error = "failed reading model " + path.string();
    return false;
  }
  std::ostringstream os;
  os << std::hex << std::setw(16) << std::setfill('0') << hash;
  *out = os.str();
  return true;
}

// Serializes TensorRT engine creation across processes sharing pretrained/.
class EngineLock {
 public:
  EngineLock() = default;
  ~EngineLock() { release(); }
  EngineLock(const EngineLock&) = delete;
  EngineLock& operator=(const EngineLock&) = delete;

  bool acquire(const std::filesystem::path& path,
               std::chrono::milliseconds timeout, std::string* error) {
    fd_ = ::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0644);
    if (fd_ < 0) {
      *error = "cannot open engine lock " + path.string() + ": " +
               std::strerror(errno);
      return false;
    }
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
      if (errno != EWOULDBLOCK && errno != EINTR) {
        *error = "cannot lock " + path.string() + ": " +
                 std::strerror(errno);
        ::close(fd_);
        fd_ = -1;
        return false;
      }
      if (std::chrono::steady_clock::now() >= deadline) {
        *error = "timed out waiting for TensorRT engine lock " + path.string();
        ::close(fd_);
        fd_ = -1;
        return false;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    locked_ = true;
    return true;
  }

  void release() {
    if (fd_ < 0) return;
    if (locked_) ::flock(fd_, LOCK_UN);
    ::close(fd_);
    fd_ = -1;
    locked_ = false;
  }

 private:
  int fd_ = -1;
  bool locked_ = false;
};

bool write_detector_config(const std::filesystem::path& path,
                           const std::filesystem::path& onnx,
                           const std::filesystem::path& engine,
                           const std::filesystem::path& labels, int gpu_id,
                           int det_size, std::string* error) {
  std::ostringstream os;
  os << "[property]\n"
     << "gpu-id=" << gpu_id << "\n"
     << "model-color-format=0\n"
     << "onnx-file=" << onnx.string() << "\n"
     << "model-engine-file=" << engine.string() << "\n"
     << "labelfile-path=" << labels.string() << "\n"
     << "batch-size=1\n"
     << "network-mode=0\n"
     << "gie-unique-id=" << kDetectorUniqueId << "\n"
     << "process-mode=1\n"
     << "network-type=100\n"
     << "output-tensor-meta=1\n"
     << "network-input-order=1\n"
     << "infer-dims=3;" << det_size << ";" << det_size << "\n"
     << "cluster-mode=4\n"
     << "maintain-aspect-ratio=1\n"
     << "symmetric-padding=1\n"
     << "net-scale-factor=0.00784313725\n"
     << "offsets=127.5;127.5;127.5\n";
  return write_text_file(path, os.str(), error);
}

bool write_landmarker_config(const std::filesystem::path& path,
                             const std::filesystem::path& onnx,
                             const std::filesystem::path& engine, int gpu_id,
                             bool input_from_meta, std::string* error) {
  std::ostringstream os;
  os << "[property]\n"
     << "gpu-id=" << gpu_id << "\n"
     << "model-color-format=0\n"
     << "onnx-file=" << onnx.string() << "\n"
     << "model-engine-file=" << engine.string() << "\n"
     << "batch-size=1\n"
     << "network-mode=0\n"
     << "gie-unique-id=" << kLandmarkerUniqueId << "\n"
     << "process-mode=2\n"
     << "operate-on-gie-id=" << kDetectorUniqueId << "\n"
     << "operate-on-class-ids=0\n"
     << "network-type=100\n"
     << "output-tensor-meta=1\n"
     << "network-input-order=1\n"
     << "infer-dims=3;" << kLandmarkSize << ";" << kLandmarkSize << "\n";
  if (input_from_meta) {
    // nvdspreprocess provides the exact NHWC float tensor; nvinfer must not
    // run its own crop/normalization path.
    os << "input-tensor-from-meta=1\n"
       << "tensor-meta-pool-size=4\n";
  } else {
    os << "maintain-aspect-ratio=0\n"
       << "symmetric-padding=0\n"
       << "net-scale-factor=0.00392156862745098\n"
       << "offsets=0;0;0\n"
       << "input-object-min-width=1\n"
       << "input-object-min-height=1\n";
  }
  return write_text_file(path, os.str(), error);
}

bool write_preprocess_config(const std::filesystem::path& path,
                             const std::filesystem::path& custom_lib,
                             const std::string& input_name, int gpu_id,
                             std::string* error) {
  std::ostringstream os;
  os << "[property]\n"
     << "enable=1\n"
     << "unique-id=" << kPreprocessUniqueId << "\n"
     << "gpu-id=" << gpu_id << "\n"
     << "target-unique-ids=" << kLandmarkerUniqueId << "\n"
     << "operate-on-gie-id=" << kDetectorUniqueId << "\n"
     << "process-on-frame=0\n"
     << "network-input-order=2\n"
     << "network-input-shape=1;" << kLandmarkSize << ";" << kLandmarkSize
     << ";3\n"
     << "processing-width=" << kLandmarkProcessingSize << "\n"
     << "processing-height=" << kLandmarkProcessingSize << "\n"
     << "maintain-aspect-ratio=0\n"
     << "symmetric-padding=0\n"
     << "scaling-buf-pool-size=6\n"
     << "tensor-buf-pool-size=6\n"
     << "network-color-format=0\n"
     << "tensor-data-type=0\n"
     << "tensor-name=" << input_name << "\n"
     << "scaling-pool-memory-type=2\n"
     << "scaling-pool-compute-hw=1\n"
     << "scaling-filter=1\n"
     << "custom-lib-path=" << custom_lib.string() << "\n"
     << "custom-tensor-preparation-function=CustomTensorPreparation\n"
     << "[user-configs]\n"
     << "landmark-size=" << kLandmarkSize << "\n"
     << "roi-scale=" << kRoiScale << "\n"
     << "[group-0]\n"
     << "src-ids=0\n"
     << "operate-on-class-ids=0\n"
     << "process-on-all-objects=1\n"
     << "input-object-min-width=2\n"
     << "input-object-min-height=2\n";
  return write_text_file(path, os.str(), error);
}

const float* host_layer(const NvDsInferTensorMeta* meta, guint index) {
  if (!meta || !meta->out_buf_ptrs_host || index >= meta->num_output_layers) {
    return nullptr;
  }
  return static_cast<const float*>(meta->out_buf_ptrs_host[index]);
}

unsigned layer_elements(const NvDsInferTensorMeta* meta, guint index) {
  if (!meta || !meta->output_layers_info || index >= meta->num_output_layers) {
    return 0;
  }
  return meta->output_layers_info[index].inferDims.numElements;
}

const char* layer_name(const NvDsInferTensorMeta* meta, guint index) {
  if (!meta || !meta->output_layers_info || index >= meta->num_output_layers) {
    return "";
  }
  const char* name = meta->output_layers_info[index].layerName;
  return name ? name : "";
}

}  // namespace

struct FaceProcessor::Impl {
  Config config;
  bool initialized = false;
  std::string last_error;
  std::filesystem::path config_dir;

  GstElement* pipeline = nullptr;
  GstElement* detector = nullptr;
  GstElement* preprocess = nullptr;
  GstElement* landmarker = nullptr;
  GstElement* sink = nullptr;
  GstPad* detector_src = nullptr;
  gulong detector_probe = 0;

  std::vector<float> anchors;
  int det_size = 0;
  std::size_t num_anchors = 0;

  std::atomic<bool> eos{false};
  std::atomic<bool> failed{false};
  mutable std::mutex error_mutex;
  std::string pipeline_error;

  mutable std::mutex detection_mutex;
  mutable std::unordered_map<std::uint64_t, DetectionMeta> detections;

  using Clock = std::chrono::steady_clock;

  // Timestamps captured on the GStreamer streaming threads and consumed by
  // process(). Only maintained when config.collect_timing is set.
  struct TimingEntry {
    Clock::time_point mux;
    Clock::time_point det_in;
    Clock::time_point det_out;
    Clock::time_point decode_start;
    Clock::time_point decode_end;
    Clock::time_point pre_in;
    Clock::time_point lmk_in;
    Clock::time_point lmk_out;
    Clock::time_point sink;
  };
  mutable std::mutex timing_mutex;
  mutable std::unordered_map<std::uint64_t, TimingEntry> timings;
  struct PadProbe {
    GstPad* pad = nullptr;
    gulong id = 0;
  };
  std::vector<PadProbe> timing_probes;

  static double ms_between(Clock::time_point begin, Clock::time_point end) {
    const Clock::time_point unset{};
    if (begin == unset || end == unset || end < begin) return 0.0;
    return std::chrono::duration<double, std::milli>(end - begin).count();
  }

  void timing_begin(std::uint64_t frame_num, Clock::time_point now) {
    if (!config.collect_timing) return;
    std::lock_guard<std::mutex> lock(timing_mutex);
    timings[frame_num].mux = now;
  }

  void timing_mark(std::uint64_t frame_num, Clock::time_point TimingEntry::*field,
                   Clock::time_point now) {
    if (!config.collect_timing) return;
    std::lock_guard<std::mutex> lock(timing_mutex);
    auto it = timings.find(frame_num);
    if (it != timings.end()) it->second.*field = now;
  }

  std::optional<TimingEntry> take_timing(std::uint64_t frame_num) const {
    std::lock_guard<std::mutex> lock(timing_mutex);
    auto it = timings.find(frame_num);
    if (it == timings.end()) return std::nullopt;
    TimingEntry entry = it->second;
    timings.erase(it);
    return entry;
  }

  void set_error(const std::string& message) {
    std::lock_guard<std::mutex> lock(error_mutex);
    if (pipeline_error.empty()) pipeline_error = message;
    failed.store(true);
  }

  std::string error_text() const {
    std::lock_guard<std::mutex> lock(error_mutex);
    return pipeline_error;
  }

  void on_bus_message(GstMessage* message) {
    if (GST_MESSAGE_TYPE(message) == GST_MESSAGE_ERROR) {
      GError* err = nullptr;
      gchar* debug = nullptr;
      gst_message_parse_error(message, &err, &debug);
      std::string text = "DeepStream pipeline error";
      if (err && err->message) text += std::string(": ") + err->message;
      if (debug && debug[0]) text += std::string(" (") + debug + ")";
      if (err) g_error_free(err);
      if (debug) g_free(debug);
      set_error(text);
    } else if (GST_MESSAGE_TYPE(message) == GST_MESSAGE_EOS) {
      eos.store(true);
    }
  }

  static GstBusSyncReply bus_sync(GstBus*, GstMessage* message, gpointer data) {
    static_cast<Impl*>(data)->on_bus_message(message);
    return GST_BUS_DROP;
  }

  void teardown() {
    for (PadProbe& probe : timing_probes) {
      if (probe.pad && probe.id != 0) {
        gst_pad_remove_probe(probe.pad, probe.id);
      }
      if (probe.pad) gst_object_unref(probe.pad);
    }
    timing_probes.clear();
    {
      std::lock_guard<std::mutex> lock(timing_mutex);
      timings.clear();
    }
    if (pipeline) {
      if (detector_src && detector_probe != 0) {
        gst_pad_remove_probe(detector_src, detector_probe);
        detector_probe = 0;
      }
      if (detector_src) {
        gst_object_unref(detector_src);
        detector_src = nullptr;
      }

      GstBus* bus = gst_element_get_bus(pipeline);
      if (bus) {
        gst_bus_set_sync_handler(bus, nullptr, nullptr, nullptr);
        gst_object_unref(bus);
      }

      gst_element_set_state(pipeline, GST_STATE_NULL);
      if (detector) gst_object_unref(detector);
      if (preprocess) gst_object_unref(preprocess);
      if (landmarker) gst_object_unref(landmarker);
      if (sink) gst_object_unref(sink);
      detector = nullptr;
      preprocess = nullptr;
      landmarker = nullptr;
      sink = nullptr;
      gst_object_unref(pipeline);
      pipeline = nullptr;
    }
    initialized = false;
    eos.store(false);
    failed.store(false);
    {
      std::lock_guard<std::mutex> lock(error_mutex);
      pipeline_error.clear();
    }
    {
      std::lock_guard<std::mutex> lock(detection_mutex);
      detections.clear();
    }
    if (!config_dir.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(config_dir, ec);
      config_dir.clear();
    }
  }

  const NvDsInferTensorMeta* find_detector_tensors(
      NvDsFrameMeta* frame_meta) const {
    for (NvDsMetaList* item = frame_meta->frame_user_meta_list; item;
         item = item->next) {
      auto* user = static_cast<NvDsUserMeta*>(item->data);
      if (user->base_meta.meta_type != NVDSINFER_TENSOR_OUTPUT_META) continue;
      auto* tensors =
          static_cast<const NvDsInferTensorMeta*>(user->user_meta_data);
      if (tensors && tensors->unique_id == kDetectorUniqueId) return tensors;
    }
    return nullptr;
  }

  void store_detection(std::uint64_t frame_num,
                       const DetectionMeta& detection) {
    std::lock_guard<std::mutex> lock(detection_mutex);
    detections[frame_num] = detection;
  }

  std::optional<DetectionMeta> take_detection(std::uint64_t frame_num) const {
    std::lock_guard<std::mutex> lock(detection_mutex);
    auto it = detections.find(frame_num);
    if (it == detections.end()) return std::nullopt;
    DetectionMeta detection = it->second;
    detections.erase(it);
    return detection;
  }

  NvDsObjectMeta* find_face_object(NvDsFrameMeta* frame_meta) const {
    for (NvDsMetaList* item = frame_meta->obj_meta_list; item;
         item = item->next) {
      auto* object = static_cast<NvDsObjectMeta*>(item->data);
      if (object && object->unique_component_id == kDetectorUniqueId) {
        return object;
      }
    }
    return nullptr;
  }

  const NvDsInferTensorMeta* find_landmark_tensors(
      NvDsBatchMeta* batch_meta, NvDsFrameMeta* frame_meta,
      NvDsObjectMeta* object) const {
    // With input-tensor-from-meta, nvinfer attaches the landmarker output to
    // the NvDsRoiMeta entry created by nvdspreprocess, not to the object.
    if (config.rotate_landmarks && batch_meta) {
      for (NvDsMetaList* item = batch_meta->batch_user_meta_list; item;
           item = item->next) {
        auto* user = static_cast<NvDsUserMeta*>(item->data);
        if (user->base_meta.meta_type != NVDS_PREPROCESS_BATCH_META) continue;
        auto* preprocess =
            static_cast<const GstNvDsPreProcessBatchMeta*>(user->user_meta_data);
        if (!preprocess) continue;
        for (const auto& roi : preprocess->roi_vector) {
          if (roi.object_meta != object &&
              (!roi.frame_meta ||
               roi.frame_meta->frame_num != frame_meta->frame_num)) {
            continue;
          }
          for (NvDsMetaList* roi_item = roi.roi_user_meta_list; roi_item;
               roi_item = roi_item->next) {
            auto* roi_user = static_cast<NvDsUserMeta*>(roi_item->data);
            if (roi_user->base_meta.meta_type != NVDSINFER_TENSOR_OUTPUT_META) {
              continue;
            }
            auto* tensors = static_cast<const NvDsInferTensorMeta*>(
                roi_user->user_meta_data);
            if (tensors && tensors->unique_id == kLandmarkerUniqueId) {
              return tensors;
            }
          }
        }
      }
    }

    for (NvDsMetaList* item = object->obj_user_meta_list; item;
         item = item->next) {
      auto* user = static_cast<NvDsUserMeta*>(item->data);
      if (user->base_meta.meta_type != NVDSINFER_TENSOR_OUTPUT_META) continue;
      auto* tensors =
          static_cast<const NvDsInferTensorMeta*>(user->user_meta_data);
      if (tensors && tensors->unique_id == kLandmarkerUniqueId) return tensors;
    }
    // Defensive fallback: some nvinfer builds attach secondary tensors to the
    // frame rather than the object.
    for (NvDsMetaList* item = frame_meta->frame_user_meta_list; item;
         item = item->next) {
      auto* user = static_cast<NvDsUserMeta*>(item->data);
      if (user->base_meta.meta_type != NVDSINFER_TENSOR_OUTPUT_META) continue;
      auto* tensors =
          static_cast<const NvDsInferTensorMeta*>(user->user_meta_data);
      if (tensors && tensors->unique_id == kLandmarkerUniqueId) return tensors;
    }
    return nullptr;
  }

  std::optional<DetectionMeta> decode_detector(
      NvDsFrameMeta* frame_meta, int image_width, int image_height) const {
    const NvDsInferTensorMeta* tensors = find_detector_tensors(frame_meta);
    if (!tensors) {
      throw std::runtime_error(
          "detector attached no tensor metadata (check output-tensor-meta=1)");
    }

    const float* regressors = nullptr;
    const float* classificators = nullptr;
    for (guint i = 0; i < tensors->num_output_layers; ++i) {
      const unsigned count = layer_elements(tensors, i);
      const float* data = host_layer(tensors, i);
      if (!data) continue;
      if (count == num_anchors * 16) {
        regressors = data;
      } else if (count == num_anchors) {
        classificators = data;
      }
    }
    if (!regressors || !classificators) {
      throw std::runtime_error("unexpected detector output tensor layout");
    }

    // Mirror nvinfer's integer letterbox: it rounds the source crop down to
    // even pixels, truncates the scaled destination size, and centers that
    // integer destination in the square network input.
    const int src_width = image_width - (image_width & 1);
    const int src_height = image_height - (image_height & 1);
    if (src_width <= 0 || src_height <= 0) {
      throw std::runtime_error("invalid detector input dimensions");
    }
    const double hdest = double(det_size) * src_height / src_width;
    const double wdest = double(det_size) * src_width / src_height;
    int dest_width = det_size;
    int dest_height = det_size;
    if (hdest <= det_size) {
      dest_height = static_cast<int>(hdest);
    } else {
      dest_width = static_cast<int>(wdest);
    }
    if (dest_width <= 0 || dest_height <= 0) {
      throw std::runtime_error("invalid nvinfer letterbox dimensions");
    }
    const int offset_x = (det_size - dest_width) / 2;
    const int offset_y = (det_size - dest_height) / 2;
    const float scale_x = dest_width / float(src_width);
    const float scale_y = dest_height / float(src_height);

    const auto detections = detail::decode_detections(
        regressors, classificators, num_anchors, anchors, det_size, image_width,
        image_height, scale_x, scale_y, offset_x, offset_y, config.min_score,
        config.nms_iou);
    if (detections.empty()) return std::nullopt;

    const detail::Detection* best = nullptr;
    for (const auto& detection : detections) {
      const float area = detection.box[2] * detection.box[3];
      if (!best || area > best->box[2] * best->box[3]) best = &detection;
    }

    DetectionMeta meta;
    meta.score = best->score;
    meta.box = {best->box[0] * image_width, best->box[1] * image_height,
                best->box[2] * image_width, best->box[3] * image_height};
    for (int k = 0; k < 6; ++k) {
      meta.keypoints[2 * k] = best->keypoints[2 * k] * image_width;
      meta.keypoints[2 * k + 1] = best->keypoints[2 * k + 1] * image_height;
    }
    if (meta.box[2] <= 0.0f || meta.box[3] <= 0.0f) return std::nullopt;

    // MediaPipe DetectionsToRectsCalculator: 1.5x the detector box and a
    // rotation from the eye keypoints (left eye 0, right eye 1).
    const double dx = double(meta.keypoints[2]) - double(meta.keypoints[0]);
    const double dy = double(meta.keypoints[3]) - double(meta.keypoints[1]);
    double rotation = std::atan2(dy, dx);
    rotation = std::remainder(rotation, 2.0 * kPi);
    meta.roi.center_x = meta.box[0] + meta.box[2] * 0.5f;
    meta.roi.center_y = meta.box[1] + meta.box[3] * 0.5f;
    meta.roi.width = meta.box[2] * kRoiScale;
    meta.roi.height = meta.box[3] * kRoiScale;
    meta.roi.rotation = static_cast<float>(rotation);
    return meta;
  }

  bool add_face_metadata(NvDsBatchMeta* batch_meta, NvDsFrameMeta* frame_meta,
                         const DetectionMeta& detection, int image_width,
                         int image_height) {
    PixelRect bounds;
    if (config.rotate_landmarks) {
      // nvdspreprocess needs a valid axis-aligned object rectangle. It is the
      // bounding rectangle of the rotated 1.5x ROI, clipped to the frame. The
      // custom tensor preparation resamples the true rotated ROI from the
      // resulting processing surface, so this rectangle only sets the
      // intermediate resolution.
      bounds = rotated_roi_bounds(detection.roi, image_width, image_height);
      if (bounds.width < 2 || bounds.height < 2) return false;
    } else {
      // Legacy path: axis-aligned square of up to 1.5x the longest side.
      const float box_w = detection.box[2];
      const float box_h = detection.box[3];
      const float center_x = detection.box[0] + box_w / 2.0f;
      const float center_y = detection.box[1] + box_h / 2.0f;
      float side = 1.5f * std::max(box_w, box_h);
      side = std::max(side, 16.0f);
      side = std::min(side, float(std::min(image_width, image_height)));
      int square = static_cast<int>(std::floor(side * 0.5f)) * 2;
      square = std::max(square, 2);
      int left = static_cast<int>(std::lround(center_x - square * 0.5f));
      int top = static_cast<int>(std::lround(center_y - square * 0.5f));
      left = std::clamp(left, 0, image_width - square);
      top = std::clamp(top, 0, image_height - square);
      bounds.left = left & ~1;
      bounds.top = top & ~1;
      bounds.width = square;
      bounds.height = square;
    }

    NvDsObjectMeta* object = nvds_acquire_obj_meta_from_pool(batch_meta);
    if (!object) throw std::runtime_error("failed to allocate object metadata");
    object->unique_component_id = kDetectorUniqueId;
    object->class_id = 0;
    object->object_id = UNTRACKED_OBJECT_ID;
    object->confidence = detection.score;
    object->tracker_confidence = -0.1f;
    g_strlcpy(object->obj_label, "face", MAX_LABEL_SIZE);

    NvOSD_RectParams rect{};
    rect.left = static_cast<float>(bounds.left);
    rect.top = static_cast<float>(bounds.top);
    rect.width = static_cast<float>(bounds.width);
    rect.height = static_cast<float>(bounds.height);
    rect.rotation_angle =
        config.rotate_landmarks
            ? static_cast<float>(detection.roi.rotation * 180.0 / kPi)
            : 0.0f;
    rect.border_width = 0;
    object->rect_params = rect;

    if (config.rotate_landmarks) {
      // The custom preprocessing library reads the true detector box and the
      // eye-line angle from these fields.
      object->detector_bbox_info.org_bbox_coords.left = detection.box[0];
      object->detector_bbox_info.org_bbox_coords.top = detection.box[1];
      object->detector_bbox_info.org_bbox_coords.width = detection.box[2];
      object->detector_bbox_info.org_bbox_coords.height = detection.box[3];
    } else {
      object->detector_bbox_info.org_bbox_coords.left = rect.left;
      object->detector_bbox_info.org_bbox_coords.top = rect.top;
      object->detector_bbox_info.org_bbox_coords.width = rect.width;
      object->detector_bbox_info.org_bbox_coords.height = rect.height;
    }
    object->tracker_bbox_info.org_bbox_coords.left = rect.left;
    object->tracker_bbox_info.org_bbox_coords.top = rect.top;
    object->tracker_bbox_info.org_bbox_coords.width = rect.width;
    object->tracker_bbox_info.org_bbox_coords.height = rect.height;
    nvds_add_obj_meta_to_frame(frame_meta, object, nullptr);
    return true;
  }

  Face decode_landmarks(NvDsBatchMeta* batch_meta, NvDsFrameMeta* frame_meta,
                        NvDsObjectMeta* object,
                        const DetectionMeta& detection) const {
    const NvDsInferTensorMeta* tensors =
        find_landmark_tensors(batch_meta, frame_meta, object);
    if (!tensors) {
      throw std::runtime_error(
          "landmarker attached no tensor metadata; check that the secondary "
          "nvinfer processed the face object");
    }

    int landmark_index = -1;
    int presence_index = -1;
    for (guint i = 0; i < tensors->num_output_layers; ++i) {
      if (layer_elements(tensors, i) == 478 * 3) {
        landmark_index = static_cast<int>(i);
        break;
      }
    }
    for (guint i = 0; i < tensors->num_output_layers; ++i) {
      if (static_cast<int>(i) == landmark_index) continue;
      if (layer_elements(tensors, i) != 1) continue;
      if (std::string(layer_name(tensors, i)) == "Identity_1") {
        presence_index = static_cast<int>(i);
        break;
      }
    }
    if (presence_index < 0) {
      for (guint i = 0; i < tensors->num_output_layers; ++i) {
        if (static_cast<int>(i) == landmark_index) continue;
        if (layer_elements(tensors, i) == 1) {
          presence_index = static_cast<int>(i);
          break;
        }
      }
    }
    if (landmark_index < 0 || presence_index < 0) {
      throw std::runtime_error("unexpected landmarker output tensor layout");
    }

    const float* raw = host_layer(tensors, landmark_index);
    const float* presence = host_layer(tensors, presence_index);
    if (!raw || !presence) {
      throw std::runtime_error("landmarker output host buffers are missing");
    }

    Face face;
    face.score = detection.score;
    face.presence = sigmoid(presence[0]);
    face.box = detection.box;
    face.keypoints.reserve(6);
    for (int k = 0; k < 6; ++k) {
      face.keypoints.push_back(
          {detection.keypoints[2 * k], detection.keypoints[2 * k + 1]});
    }

    face.landmarks.resize(478);
    if (config.rotate_landmarks) {
      // LandmarkLetterboxRemovalCalculator + LandmarkProjectionCalculator for
      // the rotated 1.5x ROI. The landmarker tensor is a FIT-scaled 256x256
      // image with zero padding when the ROI is not square.
      const LandmarkRoi& roi = detection.roi;
      const double rw = roi.width;
      const double rh = roi.height;
      const double scale =
          std::min(double(kLandmarkSize) / rw, double(kLandmarkSize) / rh);
      const double left = (kLandmarkSize - rw * scale) * 0.5;
      const double top = (kLandmarkSize - rh * scale) * 0.5;
      const double ln = left / kLandmarkSize;
      const double tn = top / kLandmarkSize;
      const double cs = std::cos(roi.rotation);
      const double sn = std::sin(roi.rotation);
      for (int i = 0; i < 478; ++i) {
        double x = double(raw[3 * i]) / kLandmarkSize;
        double y = double(raw[3 * i + 1]) / kLandmarkSize;
        double z = double(raw[3 * i + 2]) / kLandmarkSize;
        x = (x - ln) / (1.0 - 2.0 * ln);
        y = (y - tn) / (1.0 - 2.0 * tn);
        z = z / (1.0 - 2.0 * ln);
        const double xu = x - 0.5;
        const double yu = y - 0.5;
        const double px = (cs * xu - sn * yu) * rw + roi.center_x;
        const double py = (sn * xu + cs * yu) * rh + roi.center_y;
        face.landmarks[i] = {float(px), float(py), float(z * rw)};
      }
    } else {
      const NvOSD_RectParams& roi = object->rect_params;
      for (int i = 0; i < 478; ++i) {
        const float nx = raw[3 * i] / float(kLandmarkSize);
        const float ny = raw[3 * i + 1] / float(kLandmarkSize);
        const float nz = raw[3 * i + 2] / float(kLandmarkSize);
        face.landmarks[i] = {roi.left + nx * roi.width,
                             roi.top + ny * roi.height, nz * roi.width};
      }
    }
    return face;
  }

  Result parse_sample(GstSample* sample) const {
    Result result;
    GstBuffer* buffer = gst_sample_get_buffer(sample);
    if (!buffer) {
      result.status = Status::kError;
      result.error = "appsink returned a sample without a buffer";
      return result;
    }
    NvDsBatchMeta* batch_meta = gst_buffer_get_nvds_batch_meta(buffer);
    if (!batch_meta) {
      result.status = Status::kError;
      result.error = "buffer has no NvDsBatchMeta";
      return result;
    }

    NvDsFrameMeta* frame_meta = nullptr;
    if (batch_meta->frame_meta_list) {
      frame_meta =
          static_cast<NvDsFrameMeta*>(batch_meta->frame_meta_list->data);
    }
    if (!frame_meta) {
      result.status = Status::kError;
      result.error = "batch has no frame metadata";
      return result;
    }
    result.frame_index = static_cast<std::uint64_t>(frame_meta->frame_num);

    const std::uint64_t frame_num =
        static_cast<std::uint64_t>(frame_meta->frame_num);
    const std::optional<DetectionMeta> detection = take_detection(frame_num);
    if (!detection) return result;  // no face in this frame

    NvDsObjectMeta* object = find_face_object(frame_meta);
    if (!object) {
      result.status = Status::kError;
      result.error = "face metadata exists but the SGIE object is missing";
      return result;
    }
    result.face = decode_landmarks(batch_meta, frame_meta, object, *detection);
    return result;
  }

  // Converts the timestamps captured by the pad probes into Result::timing.
  // A timing entry may be missing if a frame was dropped upstream; the derived
  // fields then stay 0.
  void finalize_timing(Result& result, Clock::time_point call_start,
                       Clock::time_point pull_done,
                       Clock::time_point end) const {
    if (!config.collect_timing) return;
    if (result.status == Status::kError) return;
    const std::optional<TimingEntry> entry = take_timing(result.frame_index);
    if (!entry) return;
    FrameTiming timing;
    timing.measured = true;
    timing.detector_ms = ms_between(entry->det_in, entry->det_out);
    timing.detection_ms = ms_between(entry->decode_start, entry->decode_end);
    timing.convert_ms = ms_between(entry->mux, entry->det_in);
    if (config.rotate_landmarks) {
      timing.queue_ms = ms_between(entry->decode_end, entry->pre_in);
      timing.preprocess_ms = ms_between(entry->pre_in, entry->lmk_in);
    } else {
      timing.queue_ms = ms_between(entry->decode_end, entry->lmk_in);
    }
    timing.landmarker_ms = ms_between(entry->lmk_in, entry->lmk_out);
    timing.tail_ms = ms_between(entry->lmk_out, entry->sink);
    timing.sink_wait_ms = ms_between(entry->sink, pull_done);
    timing.parse_ms = ms_between(pull_done, end);
    timing.process_ms = ms_between(call_start, end);
    timing.total_ms = ms_between(entry->mux, end);
    result.timing = timing;
  }

  GstPadProbeReturn on_mux_buffer(GstPadProbeInfo* info) {
    GstBuffer* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
    if (!buffer) return GST_PAD_PROBE_OK;
    NvDsBatchMeta* batch_meta = gst_buffer_get_nvds_batch_meta(buffer);
    if (!batch_meta) return GST_PAD_PROBE_OK;
    const Clock::time_point now = Clock::now();
    for (NvDsMetaList* item = batch_meta->frame_meta_list; item;
         item = item->next) {
      auto* frame_meta = static_cast<NvDsFrameMeta*>(item->data);
      if (!frame_meta) continue;
      timing_begin(static_cast<std::uint64_t>(frame_meta->frame_num), now);
    }
    return GST_PAD_PROBE_OK;
  }

  GstPadProbeReturn mark_buffer_time(GstPadProbeInfo* info,
                                     Clock::time_point TimingEntry::*field) {
    GstBuffer* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
    if (!buffer) return GST_PAD_PROBE_OK;
    NvDsBatchMeta* batch_meta = gst_buffer_get_nvds_batch_meta(buffer);
    if (!batch_meta) return GST_PAD_PROBE_OK;
    const Clock::time_point now = Clock::now();
    for (NvDsMetaList* item = batch_meta->frame_meta_list; item;
         item = item->next) {
      auto* frame_meta = static_cast<NvDsFrameMeta*>(item->data);
      if (!frame_meta) continue;
      timing_mark(static_cast<std::uint64_t>(frame_meta->frame_num), field, now);
    }
    return GST_PAD_PROBE_OK;
  }

  static GstPadProbeReturn mux_probe_cb(GstPad*, GstPadProbeInfo* info,
                                        gpointer data) {
    return static_cast<Impl*>(data)->on_mux_buffer(info);
  }

  static GstPadProbeReturn det_sink_probe_cb(GstPad*, GstPadProbeInfo* info,
                                             gpointer data) {
    return static_cast<Impl*>(data)->mark_buffer_time(
        info, &TimingEntry::det_in);
  }

  static GstPadProbeReturn pre_sink_probe_cb(GstPad*, GstPadProbeInfo* info,
                                             gpointer data) {
    return static_cast<Impl*>(data)->mark_buffer_time(
        info, &TimingEntry::pre_in);
  }

  static GstPadProbeReturn lmk_sink_probe_cb(GstPad*, GstPadProbeInfo* info,
                                             gpointer data) {
    return static_cast<Impl*>(data)->mark_buffer_time(
        info, &TimingEntry::lmk_in);
  }

  static GstPadProbeReturn lmk_src_probe_cb(GstPad*, GstPadProbeInfo* info,
                                            gpointer data) {
    return static_cast<Impl*>(data)->mark_buffer_time(
        info, &TimingEntry::lmk_out);
  }

  static GstPadProbeReturn sink_probe_cb(GstPad*, GstPadProbeInfo* info,
                                         gpointer data) {
    return static_cast<Impl*>(data)->mark_buffer_time(
        info, &TimingEntry::sink);
  }

  // Attaches a per-frame timestamp probe and records it for teardown.
  bool attach_timing_probe(GstElement* element, const char* pad_name,
                           GstPadProbeCallback callback) {
    GstPad* pad = gst_element_get_static_pad(element, pad_name);
    if (!pad) {
      last_error = std::string("timing: element has no ") + pad_name + " pad";
      return false;
    }
    const gulong id =
        gst_pad_add_probe(pad, GST_PAD_PROBE_TYPE_BUFFER, callback, this,
                          nullptr);
    if (id == 0) {
      gst_object_unref(pad);
      last_error = std::string("timing: cannot attach ") + pad_name + " probe";
      return false;
    }
    timing_probes.push_back({pad, id});
    return true;
  }

  GstPadProbeReturn on_detector_buffer(GstPadProbeInfo* info) {
    GstBuffer* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
    if (!buffer) return GST_PAD_PROBE_OK;
    NvDsBatchMeta* batch_meta = gst_buffer_get_nvds_batch_meta(buffer);
    if (!batch_meta) {
      set_error("detector buffer has no NvDsBatchMeta");
      return GST_PAD_PROBE_DROP;
    }

    try {
      for (NvDsMetaList* item = batch_meta->frame_meta_list; item;
           item = item->next) {
        auto* frame_meta = static_cast<NvDsFrameMeta*>(item->data);
        if (!frame_meta) continue;
        const std::uint64_t frame_num =
            static_cast<std::uint64_t>(frame_meta->frame_num);
        // All CPU work between the detector src pad and the landmarker sink
        // belongs to detection_ms, including width resolution and ROI
        // construction.
        const Clock::time_point decode_start = Clock::now();
        timing_mark(frame_num, &TimingEntry::det_out, decode_start);
        timing_mark(frame_num, &TimingEntry::decode_start, decode_start);
        const int width = frame_meta->pipeline_width
                              ? static_cast<int>(frame_meta->pipeline_width)
                              : config.output_width;
        const int height = frame_meta->pipeline_height
                               ? static_cast<int>(frame_meta->pipeline_height)
                               : config.output_height;
        const auto detection = decode_detector(frame_meta, width, height);
        if (detection &&
            add_face_metadata(batch_meta, frame_meta, *detection, width, height)) {
          store_detection(frame_num, *detection);
        }
        timing_mark(frame_num, &TimingEntry::decode_end, Clock::now());
      }
    } catch (const std::exception& e) {
      set_error(std::string("detector probe: ") + e.what());
      return GST_PAD_PROBE_DROP;
    }
    return GST_PAD_PROBE_OK;
  }

  static GstPadProbeReturn detector_probe_cb(GstPad*, GstPadProbeInfo* info,
                                             gpointer data) {
    return static_cast<Impl*>(data)->on_detector_buffer(info);
  }

  bool initialize(const Config& cfg) {
    last_error.clear();
    if (initialized) {
      last_error = "FaceProcessor is already initialized";
      return false;
    }
    config = cfg;
    if (config.video_path.empty()) {
      last_error = "video_path is empty";
      return false;
    }
    if (config.pretrained_dir.empty()) {
      last_error = "pretrained_dir is empty";
      return false;
    }
    if (config.output_width < 2 || config.output_height < 2) {
      last_error = "output_width/output_height must be at least 2";
      return false;
    }
    if (config.stall_timeout_ms <= 0) {
      last_error = "stall_timeout_ms must be positive";
      return false;
    }
    if (config.gpu_id < 0) {
      last_error = "gpu_id must be non-negative";
      return false;
    }
    if (config.landmark_input_name.empty()) {
      last_error = "landmark_input_name is empty";
      return false;
    }

    std::filesystem::path preprocess_lib;
    if (config.rotate_landmarks) {
      preprocess_lib =
          resolve_preprocess_lib(config.preprocess_lib_path, &last_error);
      if (preprocess_lib.empty()) return false;
    }

    const bool far = config.detector == DetectorVariant::kFarRange;
    const std::string variant = far ? "far" : "near";
    const std::string detector_onnx =
        far ? "blaze_face_full_range.onnx" : "blaze_face_short_range.onnx";
    det_size = far ? 192 : 128;

    std::error_code ec;
    const auto pretrained =
        std::filesystem::absolute(config.pretrained_dir, ec);
    if (ec) {
      last_error = "cannot resolve pretrained_dir: " + ec.message();
      return false;
    }
    if (!check_models(pretrained, detector_onnx, "face_landmarks_detector.onnx",
                      &last_error)) {
      return false;
    }

    const auto runtime_dir =
        config.runtime_dir.empty()
            ? pretrained / "deepstream" / "cpp"
            : std::filesystem::absolute(config.runtime_dir, ec);
    if (ec) {
      last_error = "cannot resolve runtime_dir: " + ec.message();
      return false;
    }
    std::filesystem::create_directories(runtime_dir, ec);
    if (ec) {
      last_error = "cannot create " + runtime_dir.string() + ": " + ec.message();
      return false;
    }

    std::string detector_fingerprint;
    std::string landmarker_fingerprint;
    const auto detector_model = pretrained / detector_onnx;
    const auto landmarker_model = pretrained / "face_landmarks_detector.onnx";
    if (!model_fingerprint(detector_model, &detector_fingerprint, &last_error) ||
        !model_fingerprint(landmarker_model, &landmarker_fingerprint,
                           &last_error)) {
      return false;
    }
    const auto detector_engine = engine_path(detector_model, config.gpu_id);
    const auto landmarker_engine =
        engine_path(landmarker_model, config.gpu_id);

    // Every instance gets its own config directory. mkdtemp is atomic across
    // processes, including containers where in-container PIDs collide.
    std::string config_template =
        (runtime_dir / ("instance_" + variant + "_XXXXXX")).string();
    std::vector<char> config_buffer(config_template.begin(),
                                    config_template.end());
    config_buffer.push_back('\0');
    if (!::mkdtemp(config_buffer.data())) {
      last_error = "cannot create instance config directory under " +
                   runtime_dir.string() + ": " + std::strerror(errno);
      teardown();
      return false;
    }
    config_dir = config_buffer.data();

    const auto labels = config_dir / "detector_labels.txt";
    const auto detector_config = config_dir / "face_detector.txt";
    const auto landmarker_config = config_dir / "face_landmarker.txt";
    const auto preprocess_config = config_dir / "face_preprocess.txt";
    if (!write_text_file(labels, "face\n", &last_error)) {
      teardown();
      return false;
    }
    if (!write_detector_config(detector_config, detector_model, detector_engine,
                               labels, config.gpu_id, det_size, &last_error)) {
      teardown();
      return false;
    }
    if (!write_landmarker_config(landmarker_config, landmarker_model,
                                 landmarker_engine, config.gpu_id,
                                 config.rotate_landmarks, &last_error)) {
      teardown();
      return false;
    }
    if (config.rotate_landmarks &&
        !write_preprocess_config(preprocess_config, preprocess_lib,
                                 config.landmark_input_name, config.gpu_id,
                                 &last_error)) {
      teardown();
      return false;
    }

    // TensorRT builds the engine during the transition to PLAYING. Serialize
    // that build when an engine is missing, including across processes.
    EngineLock engine_lock;
    bool detector_cached =
        engine_cache_valid(detector_engine, detector_fingerprint);
    bool landmarker_cached =
        engine_cache_valid(landmarker_engine, landmarker_fingerprint);
    if (!detector_cached || !landmarker_cached) {
      if (!engine_lock.acquire(
              pretrained / ".face_ds_engines.lock",
              std::chrono::duration_cast<std::chrono::milliseconds>(
                  kEngineBuildTimeout),
              &last_error)) {
        teardown();
        return false;
      }
      // Another process may have populated the cache while we waited.
      detector_cached =
          engine_cache_valid(detector_engine, detector_fingerprint);
      landmarker_cached =
          engine_cache_valid(landmarker_engine, landmarker_fingerprint);

      auto remove_stale_engine = [&](const std::filesystem::path& engine) {
        std::error_code rm_ec;
        std::filesystem::remove(engine, rm_ec);
        if (rm_ec) {
          last_error = "cannot remove stale engine " + engine.string() + ": " +
                       rm_ec.message();
          return false;
        }
        std::filesystem::remove(engine_stamp_path(engine), rm_ec);
        if (rm_ec) {
          last_error = "cannot remove engine fingerprint: " + rm_ec.message();
          return false;
        }
        return true;
      };
      if (!detector_cached && !remove_stale_engine(detector_engine)) {
        teardown();
        return false;
      }
      if (!landmarker_cached && !remove_stale_engine(landmarker_engine)) {
        teardown();
        return false;
      }
    }

    int layers = 0;
    std::vector<int> strides;
    float interp = 0.0f;
    if (det_size == 128) {
      layers = 4;
      strides = {8, 16, 16, 16};
      interp = 1.0f;
    } else {
      layers = 1;
      strides = {4};
      interp = 0.0f;
    }
    anchors = gen_ssd_anchors(det_size, layers, strides.data(), 0.1484375f,
                              0.75f, interp);
    num_anchors = anchors.size() / 2;
    if (num_anchors != (det_size == 128 ? 896u : 2304u)) {
      last_error = "generated an unexpected number of detector anchors";
      teardown();
      return false;
    }

    std::call_once(g_gst_init_once, [] { gst_init(nullptr, nullptr); });

    std::error_code uri_ec;
    const auto video_abs = std::filesystem::absolute(config.video_path, uri_ec);
    if (uri_ec) {
      last_error = "cannot resolve video_path: " + uri_ec.message();
      teardown();
      return false;
    }
    std::error_code video_ec;
    if (!std::filesystem::is_regular_file(video_abs, video_ec) || video_ec) {
      last_error = video_ec
                       ? "cannot stat video " + video_abs.string() + ": " +
                             video_ec.message()
                       : "video not found: " + video_abs.string();
      teardown();
      return false;
    }
    GError* uri_error = nullptr;
    gchar* uri = gst_filename_to_uri(video_abs.string().c_str(), &uri_error);
    if (!uri) {
      last_error = "invalid video path: " +
                   std::string(uri_error ? uri_error->message : "unknown");
      if (uri_error) g_error_free(uri_error);
      teardown();
      return false;
    }

    std::ostringstream launch;
    launch << "nvurisrcbin uri=" << uri << " gpu-id=" << config.gpu_id
           << " ! "
           << "nvvideoconvert gpu-id=" << config.gpu_id << " ! "
           << "capsfilter caps=video/x-raw(memory:NVMM),width="
           << config.output_width << ",height=" << config.output_height
           << " ! "
           << "mux.sink_0 nvstreammux name=mux batch-size=1 width="
           << config.output_width << " height=" << config.output_height
           << " gpu-id=" << config.gpu_id
           << " live-source=0 batched-push-timeout=40000 ! "
           << "nvvideoconvert gpu-id=" << config.gpu_id << " ! "
           << "capsfilter caps=video/x-raw(memory:NVMM),format=RGBA,width="
           << config.output_width << ",height=" << config.output_height
           << " ! "
           << "nvinfer name=det config-file-path=\"" << detector_config.string()
           << "\" ! "
           << "queue max-size-buffers=2 max-size-bytes=0 max-size-time=0 ! ";
    if (config.rotate_landmarks) {
      launch << "nvdspreprocess name=pre config-file=\""
             << preprocess_config.string() << "\" ! ";
    }
    launch << "nvinfer name=lmk config-file-path=\""
           << landmarker_config.string() << "\" ! "
           << "appsink name=sink sync=false max-buffers=2 drop=false";
    g_free(uri);

    GError* parse_error = nullptr;
    pipeline = gst_parse_launch(launch.str().c_str(), &parse_error);
    if (!pipeline) {
      last_error = "cannot create DeepStream pipeline: " +
                   std::string(parse_error ? parse_error->message : "unknown");
      if (parse_error) g_error_free(parse_error);
      teardown();
      return false;
    }
    if (parse_error) {
      last_error = "DeepStream pipeline warning: " +
                   std::string(parse_error->message);
      g_error_free(parse_error);
      teardown();
      return false;
    }

    detector = gst_bin_get_by_name(GST_BIN(pipeline), "det");
    if (config.rotate_landmarks) {
      preprocess = gst_bin_get_by_name(GST_BIN(pipeline), "pre");
    }
    landmarker = gst_bin_get_by_name(GST_BIN(pipeline), "lmk");
    sink = gst_bin_get_by_name(GST_BIN(pipeline), "sink");
    if (!detector || !landmarker || !sink ||
        (config.rotate_landmarks && !preprocess)) {
      last_error = "pipeline is missing nvinfer/nvdspreprocess/appsink elements";
      teardown();
      return false;
    }

    GstBus* bus = gst_element_get_bus(pipeline);
    if (!bus) {
      last_error = "pipeline has no bus";
      teardown();
      return false;
    }
    gst_bus_set_sync_handler(bus, &Impl::bus_sync, this, nullptr);
    gst_object_unref(bus);

    detector_src = gst_element_get_static_pad(detector, "src");
    if (!detector_src) {
      last_error = "detector has no src pad";
      teardown();
      return false;
    }
    detector_probe = gst_pad_add_probe(
        detector_src, GST_PAD_PROBE_TYPE_BUFFER, &Impl::detector_probe_cb, this,
        nullptr);
    if (detector_probe == 0) {
      last_error = "cannot attach detector probe";
      teardown();
      return false;
    }

    if (config.collect_timing) {
      GstElement* mux = gst_bin_get_by_name(GST_BIN(pipeline), "mux");
      if (!mux) {
        last_error = "timing: pipeline is missing the nvstreammux element";
        teardown();
        return false;
      }
      bool attached =
          attach_timing_probe(mux, "src", &Impl::mux_probe_cb) &&
          attach_timing_probe(detector, "sink", &Impl::det_sink_probe_cb) &&
          attach_timing_probe(landmarker, "sink", &Impl::lmk_sink_probe_cb) &&
          attach_timing_probe(landmarker, "src", &Impl::lmk_src_probe_cb) &&
          attach_timing_probe(sink, "sink", &Impl::sink_probe_cb);
      if (attached && config.rotate_landmarks) {
        attached = attach_timing_probe(preprocess, "sink",
                                       &Impl::pre_sink_probe_cb);
      }
      gst_object_unref(mux);
      if (!attached) {
        teardown();
        return false;
      }
    }

    const auto timeout_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(kEngineBuildTimeout)
            .count();
    const GstStateChangeReturn state_ret = gst_element_set_state(
        pipeline, GST_STATE_PLAYING);
    if (state_ret == GST_STATE_CHANGE_FAILURE) {
      last_error = error_text().empty() ? "failed to start DeepStream pipeline"
                                        : error_text();
      teardown();
      return false;
    }
    GstState state = GST_STATE_NULL;
    GstState pending = GST_STATE_NULL;
    const GstStateChangeReturn wait_ret =
        gst_element_get_state(pipeline, &state, &pending, timeout_ns);
    if (wait_ret == GST_STATE_CHANGE_FAILURE || failed.load()) {
      last_error = error_text().empty()
                       ? "DeepStream pipeline failed to reach PLAYING"
                       : error_text();
      teardown();
      return false;
    }
    if (wait_ret == GST_STATE_CHANGE_ASYNC || state != GST_STATE_PLAYING) {
      last_error =
          "DeepStream pipeline did not reach PLAYING within 180 s "
          "(TensorRT engine build may have failed)";
      teardown();
      return false;
    }

    std::error_code engine_check_ec;
    if (!std::filesystem::is_regular_file(detector_engine, engine_check_ec) ||
        !std::filesystem::is_regular_file(landmarker_engine, engine_check_ec)) {
      last_error =
          "TensorRT engine was not created at the configured model-engine-file";
      teardown();
      return false;
    }

    if (!detector_cached &&
        !write_text_file(engine_stamp_path(detector_engine),
                         detector_fingerprint + "\n", &last_error)) {
      teardown();
      return false;
    }
    if (!landmarker_cached &&
        !write_text_file(engine_stamp_path(landmarker_engine),
                         landmarker_fingerprint + "\n", &last_error)) {
      teardown();
      return false;
    }

    initialized = true;
    return true;
  }
};

FaceProcessor::FaceProcessor() : impl_(std::make_unique<Impl>()) {}

FaceProcessor::~FaceProcessor() { deinit(); }

bool FaceProcessor::init(const Config& config) {
  if (!impl_) impl_ = std::make_unique<Impl>();
  return impl_->initialize(config);
}

bool FaceProcessor::init(const std::string& video_path,
                         DetectorVariant detector) {
  Config config;
  config.video_path = video_path;
  config.detector = detector;
  return init(config);
}

Result FaceProcessor::process() {
  Result result;
  if (!impl_ || !impl_->initialized || !impl_->sink) {
    result.status = Status::kError;
    result.error = "FaceProcessor is not initialized";
    return result;
  }

  const auto start = std::chrono::steady_clock::now();
  while (true) {
    if (impl_->failed.load()) {
      result.status = Status::kError;
      result.error = impl_->error_text();
      return result;
    }

    GstSample* sample = gst_app_sink_try_pull_sample(
        GST_APP_SINK(impl_->sink), 100 * GST_MSECOND);
    if (sample) {
      const auto pull_done = std::chrono::steady_clock::now();
      try {
        result = impl_->parse_sample(sample);
      } catch (const std::exception& e) {
        result.status = Status::kError;
        result.error = std::string("frame parse: ") + e.what();
      }
      gst_sample_unref(sample);
      const auto end = std::chrono::steady_clock::now();
      impl_->finalize_timing(result, start, pull_done, end);
      return result;
    }

    if (impl_->failed.load()) {
      result.status = Status::kError;
      result.error = impl_->error_text();
      return result;
    }
    if (impl_->eos.load() || gst_app_sink_is_eos(GST_APP_SINK(impl_->sink))) {
      result.status = Status::kEndOfStream;
      return result;
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start);
    if (elapsed.count() >= impl_->config.stall_timeout_ms) {
      result.status = Status::kError;
      result.error = "timed out waiting for the next frame";
      return result;
    }
  }
}

void FaceProcessor::deinit() {
  if (impl_) impl_->teardown();
}

bool FaceProcessor::initialized() const {
  return impl_ && impl_->initialized;
}

const std::string& FaceProcessor::last_error() const {
  static const std::string empty;
  return impl_ ? impl_->last_error : empty;
}

}  // namespace face_ds
