#include <face_ds/face_ds.hpp>

#include "anchors.h"
#include "decode.h"
#include "source.h"

#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <gst/gstutils.h>
#include <gst/video/gstvideometa.h>
#include <gstnvdsinfer.h>
#include <gstnvdsmeta.h>
#include <nvdsmeta.h>
#include <nvdspreprocess_meta.h>
#include <nvds_version.h>
#include <NvInferVersion.h>

#include <dlfcn.h>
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

const char* BuildId() { return "face_ds 1.0"; }

namespace {

constexpr guint kDetectorUniqueId = 1;
constexpr guint kLandmarkerUniqueId = 2;
constexpr guint kPreprocessUniqueId = 6;
constexpr int kLandmarkSize = 256;
constexpr int kLandmarkProcessingSize = 512;
constexpr float kRoiScale = 1.5f;
constexpr double kPi = 3.14159265358979323846;
constexpr auto kEngineBuildTimeout = std::chrono::seconds(180);
// Input layer name of the landmarker ONNX model (unchanged from the legacy
// library; the model is part of the shared pretrained/ set).
constexpr const char* kLandmarkInputName = "input_12";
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

// Plugin discovery, in order:
//   1. an explicit deepstream.preprocess_lib_path (a bad explicit path fails
//      instead of falling back);
//   2. FACE_DS_PREPROCESS_LIB;
//   3. the directory of the shared face_ds library via dladdr on an exported
//      symbol (shared builds only);
//   4. ${libdir}/face_ds relative to the executable (shared builds only);
//   5. the build-tree default, only when FACE_DS_UNINSTALLED is defined
//      (a development fallback; installed builds never point into the tree).
// A static face_ds build cannot identify an installed backend through steps
// 3 and 4 and fails with a clear message unless an explicit path or the
// environment variable is set. Installed shared builds resolve through steps
// 3/4 and never depend on the source tree.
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

#ifdef FACE_DS_SHARED_BUILD
  const bool face_ds_shared = true;
#else
  const bool face_ds_shared = false;
#endif

  std::vector<std::filesystem::path> candidates;
  if (face_ds_shared) {
    Dl_info info {};
    if (dladdr(reinterpret_cast<const void*>(&face_ds::BuildId), &info) &&
        info.dli_fname) {
      const std::filesystem::path self = info.dli_fname;
      candidates.push_back(
          self.parent_path() / "face_ds" / "libface_ds_preprocess.so");
      candidates.push_back(self.parent_path() / "libface_ds_preprocess.so");
    }
    std::error_code exe_ec;
    const auto exe = std::filesystem::read_symlink("/proc/self/exe", exe_ec);
    if (!exe_ec) {
      candidates.push_back(
          exe.parent_path() / "face_ds" / "libface_ds_preprocess.so");
      candidates.push_back(exe.parent_path().parent_path() / "lib" / "face_ds" /
                           "libface_ds_preprocess.so");
    }
  }
#ifdef FACE_DS_DEFAULT_PREPROCESS_LIB
  candidates.emplace_back(FACE_DS_DEFAULT_PREPROCESS_LIB);
#endif

  for (const auto& candidate : candidates) {
    if (usable(candidate, &resolved)) return resolved;
  }
  *error = face_ds_shared
               ? "cannot find libface_ds_preprocess.so; set "
                 "deepstream.preprocess_lib_path or FACE_DS_PREPROCESS_LIB"
               : "cannot find libface_ds_preprocess.so; a static face_ds build "
                 "cannot discover an installed plugin - set "
                 "deepstream.preprocess_lib_path or FACE_DS_PREPROCESS_LIB";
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
// The wait polls the stop flag: a cancelled init() stops waiting between
// 100 ms slices. The engine build inside the pipeline state transition is a
// blocking SDK call and is not interruptible.
class EngineLock {
 public:
  EngineLock() = default;
  ~EngineLock() { release(); }
  EngineLock(const EngineLock&) = delete;
  EngineLock& operator=(const EngineLock&) = delete;

  bool acquire(const std::filesystem::path& path,
              std::chrono::milliseconds timeout,
              const std::atomic<bool>* stop, std::string* error) {
    fd_ = ::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0644);
    if (fd_ < 0) {
      *error = "cannot open engine lock " + path.string() + ": " +
               std::strerror(errno);
      return false;
    }
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
      if (errno != EWOULDBLOCK && errno != EINTR) {
        *error = "cannot lock " + path.string() + ": " + std::strerror(errno);
        ::close(fd_);
        fd_ = -1;
        return false;
      }
      if (stop && stop->load()) {
        *error = "cancelled";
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

struct FaceDs::Impl {
  using Clock = std::chrono::steady_clock;

  face::Config config;
  std::atomic<bool> initialized{false};
  std::string last_error;
  double init_ms = 0.0;
  std::filesystem::path config_dir;

  GstElement* pipeline = nullptr;
  GstElement* detector = nullptr;
  GstElement* preprocess = nullptr;
  GstElement* landmarker = nullptr;
  GstElement* sink = nullptr;

  std::vector<float> anchors;
  int det_size = 0;
  std::size_t num_anchors = 0;

  std::atomic<bool> eos{false};
  std::atomic<bool> failed{false};
  std::atomic<bool> stop_requested{false};
  mutable std::mutex error_mutex;
  std::string pipeline_error;

  // Runtime-safe configuration snapshot plus configure() bookkeeping. One
  // mutex guards publication and the boundary computation together. The
  // identity domain is kSourceIndex (NvDsFrameMeta::frame_num).
  mutable std::mutex config_mutex;
  float cur_min_score = 0.7f;
  float cur_nms_iou = 0.5f;
  std::uint32_t revision = 0;
  std::optional<std::uint64_t> last_snapshotted_source_index;

  // Timestamps captured on the GStreamer streaming threads. Only maintained
  // when runtime.timing is enabled.
  struct TimingEntry {
    Clock::time_point mux {};
    Clock::time_point det_in {};
    Clock::time_point det_out {};
    Clock::time_point decode_start {};
    Clock::time_point decode_end {};
    Clock::time_point pre_in {};
    Clock::time_point lmk_in {};
    Clock::time_point lmk_out {};
    Clock::time_point sink {};
    std::uint64_t buf_pts = 0;  // NvDsFrameMeta::buf_pts, 0 = unavailable
    bool buf_pts_valid = false;
  };

  // One bounded record per in-flight frame, keyed by source_index. It
  // replaces the legacy detection/timing maps and carries the no-face marker,
  // the applied revision and the captured PTS. A record is created at the
  // first observation of the frame (the mux src probe; PTS capture needs the
  // mux-side probe unconditionally), updated by the detector probe, and
  // erased when the result is consumed.
  struct FrameState {
    bool seen_by_detector = false;
    bool has_face = false;  // distinguishes no-face from missing
    std::optional<DetectionMeta> detection;
    // Landmarks are decoded at the landmarker's src probe: with frame
    // delivery on, the appsink buffer has been converted to system memory
    // and the preprocess/tensor metadata is gone by then. decode_error is
    // a frame-local error (the identity is kept, the pipeline continues).
    std::optional<face::Face> decoded_face;
    std::string decode_error;
    std::optional<TimingEntry> timing;
    std::optional<std::int64_t> pts_raw;
    std::uint32_t revision = 0;
    std::uint64_t seq = 0;  // insertion order, for cap trims
  };
  mutable std::mutex state_mutex;
  std::unordered_map<std::uint64_t, FrameState> states;
  std::uint64_t latest_frame_num = 0;
  bool have_latest_frame_num = false;
  std::uint64_t state_seq = 0;
  std::atomic<std::uint64_t> state_evictions{0};
  std::atomic<std::uint64_t> state_cap_trims{0};
  std::atomic<bool> overflow_logged{false};

  detail::PtsTracker pts_tracker;

  // Frame identity state (owner thread only).
  std::uint64_t frame_counter = 0;  // frame_index of the next frame result
  std::int64_t last_pts_ns = -1;
  bool have_last_pts = false;

  struct PadProbe {
    GstPad* pad = nullptr;
    gulong id = 0;
  };
  std::vector<PadProbe> probes;

  static double ms_between(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
  }

  static std::optional<double> ms_if(Clock::time_point begin,
                                     Clock::time_point end) {
    const Clock::time_point unset {};
    if (begin == unset || end == unset || end < begin) return std::nullopt;
    return ms_between(begin, end);
  }

  static face::StageTime measured(double ms) {
    return face::StageTime{face::TimeState::kMeasured, ms};
  }
  static face::StageTime unavailable() {
    return face::StageTime{face::TimeState::kUnavailable, 0.0};
  }
  static face::StageTime not_applicable() {
    return face::StageTime{face::TimeState::kNotApplicable, 0.0};
  }

  bool take_stop() { return stop_requested.exchange(false); }

  // ---------------------------------------------------------------------
  // Per-frame state map
  // ---------------------------------------------------------------------

  void log_overflow_once(const char* what) {
    bool expected = false;
    if (overflow_logged.compare_exchange_strong(expected, true)) {
      std::fprintf(stderr,
                   "[face_ds] per-frame state map %s (bounds: age < %d, "
                   "entries <= %zu); counts in frame_state_stats()\n",
                   what, config.deepstream.inflight_max_age_frames,
                   static_cast<size_t>(config.deepstream.inflight_max_entries));
    }
  }

  // Must be called with state_mutex held.
  void evict_states_locked() {
    const std::int64_t max_age = config.deepstream.inflight_max_age_frames;
    if (have_latest_frame_num) {
      for (auto it = states.begin(); it != states.end();) {
        const std::int64_t age =
            static_cast<std::int64_t>(latest_frame_num) -
            static_cast<std::int64_t>(it->first);
        if (age >= max_age) {
          it = states.erase(it);
          state_evictions.fetch_add(1, std::memory_order_relaxed);
          log_overflow_once("evicted aged records");
        } else {
          ++it;
        }
      }
    }
    const std::size_t cap =
        static_cast<std::size_t>(config.deepstream.inflight_max_entries);
    while (states.size() > cap) {
      auto oldest = states.begin();
      for (auto it = states.begin(); it != states.end(); ++it) {
        if (it->second.seq < oldest->second.seq) oldest = it;
      }
      states.erase(oldest);
      state_cap_trims.fetch_add(1, std::memory_order_relaxed);
      log_overflow_once("trimmed records at the entry cap");
    }
  }

  // Mux src probe: first observation of a frame. Creates the record (even
  // when timing is disabled, because it carries the PTS, the no-face marker
  // and the applied revision), records the mux timestamp when timing is on,
  // and runs the eviction/cap pass.
  void mux_frame_observed(std::uint64_t frame_num, Clock::time_point now,
                          std::optional<std::int64_t> pts_raw,
                          std::uint64_t buf_pts) {
    std::lock_guard<std::mutex> lock(state_mutex);
    auto it = states.find(frame_num);
    if (it == states.end()) {
      it = states.emplace(frame_num, FrameState{}).first;
      it->second.seq = state_seq++;
    }
    FrameState& state = it->second;
    if (!have_latest_frame_num || frame_num > latest_frame_num) {
      latest_frame_num = frame_num;
      have_latest_frame_num = true;
    }
    if (pts_raw) state.pts_raw = *pts_raw;
    if (config.runtime.timing) {
      if (!state.timing) state.timing = TimingEntry {};
      state.timing->mux = now;
      if (buf_pts != GST_CLOCK_TIME_NONE) {
        state.timing->buf_pts = buf_pts;
        state.timing->buf_pts_valid = true;
      }
    }
    evict_states_locked();
  }

  // Detector probe, before decoding: snapshot the runtime configuration and
  // record the applied revision on the frame's state.
  struct ConfigSnapshot {
    float min_score = 0.7f;
    float nms_iou = 0.5f;
    std::uint32_t revision = 0;
  };
  ConfigSnapshot snapshot_config(std::uint64_t frame_num) {
    ConfigSnapshot snap;
    std::lock_guard<std::mutex> lock(config_mutex);
    snap.min_score = cur_min_score;
    snap.nms_iou = cur_nms_iou;
    snap.revision = revision;
    last_snapshotted_source_index = frame_num;
    return snap;
  }

  void detector_state_revision(std::uint64_t frame_num,
                               std::uint32_t revision) {
    std::lock_guard<std::mutex> lock(state_mutex);
    auto it = states.find(frame_num);
    if (it == states.end()) {
      it = states.emplace(frame_num, FrameState{}).first;
      it->second.seq = state_seq++;
    }
    it->second.revision = revision;
  }

  void detector_state_result(std::uint64_t frame_num,
                             const DetectionMeta* detection) {
    std::lock_guard<std::mutex> lock(state_mutex);
    auto it = states.find(frame_num);
    if (it == states.end()) {
      it = states.emplace(frame_num, FrameState{}).first;
      it->second.seq = state_seq++;
    }
    it->second.seen_by_detector = true;
    it->second.has_face = static_cast<bool>(detection);
    if (detection) it->second.detection = *detection;
  }

  std::optional<FrameState> take_state(std::uint64_t frame_num) {
    std::lock_guard<std::mutex> lock(state_mutex);
    auto it = states.find(frame_num);
    if (it == states.end()) return std::nullopt;
    FrameState state = it->second;
    states.erase(it);
    return state;
  }

  std::uint32_t published_revision() const {
    std::lock_guard<std::mutex> lock(config_mutex);
    return revision;
  }

  void timing_mark(std::uint64_t frame_num,
                   Clock::time_point TimingEntry::*field,
                   Clock::time_point now) {
    if (!config.runtime.timing) return;
    std::lock_guard<std::mutex> lock(state_mutex);
    auto it = states.find(frame_num);
    if (it == states.end() || !it->second.timing) return;
    TimingEntry& entry = *it->second.timing;
    entry.*field = now;
  }

  // ---------------------------------------------------------------------
  // Errors
  // ---------------------------------------------------------------------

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

  // ---------------------------------------------------------------------
  // Probe plumbing
  // ---------------------------------------------------------------------

  // Attaches a per-frame buffer probe and records it for teardown.
  bool attach_probe(GstElement* element, const char* pad_name,
                    GstPadProbeCallback callback) {
    GstPad* pad = gst_element_get_static_pad(element, pad_name);
    if (!pad) {
      last_error = std::string("pipeline: element has no ") + pad_name + " pad";
      return false;
    }
    const gulong id =
        gst_pad_add_probe(pad, GST_PAD_PROBE_TYPE_BUFFER, callback, this,
                          nullptr);
    if (id == 0) {
      gst_object_unref(pad);
      last_error = std::string("pipeline: cannot attach ") + pad_name + " probe";
      return false;
    }
    probes.push_back({pad, id});
    return true;
  }

  GstPadProbeReturn on_mux_sink_buffer(GstPadProbeInfo* info) {
    // Pre-mux PTS capture. Every buffer pushes exactly one entry (its PTS or
    // a -1 sentinel for a missing timestamp) so the pop at the mux src pad
    // stays aligned with frames even when a buffer has no PTS.
    GstBuffer* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
    if (!buffer) return GST_PAD_PROBE_OK;
    std::int64_t pts = -1;
    if (GST_BUFFER_PTS_IS_VALID(buffer)) {
      const guint64 value = GST_BUFFER_PTS(buffer);
      if (value != GST_CLOCK_TIME_NONE && value <= uint64_t(INT64_MAX)) {
        pts = static_cast<std::int64_t>(value);
      }
    }
    pts_tracker.Push(pts);
    return GST_PAD_PROBE_OK;
  }

  GstPadProbeReturn on_mux_src_buffer(GstPadProbeInfo* info) {
    GstBuffer* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
    if (!buffer) return GST_PAD_PROBE_OK;
    NvDsBatchMeta* batch_meta = gst_buffer_get_nvds_batch_meta(buffer);
    if (!batch_meta) return GST_PAD_PROBE_OK;
    const Clock::time_point now = Clock::now();
    for (NvDsMetaList* item = batch_meta->frame_meta_list; item;
         item = item->next) {
      auto* frame_meta = static_cast<NvDsFrameMeta*>(item->data);
      if (!frame_meta) continue;
      const std::uint64_t frame_num =
          static_cast<std::uint64_t>(frame_meta->frame_num);
      // batch-size=1 with a single source: sink order and frame order are
      // 1:1, so one popped timestamp belongs to this frame.
      std::optional<std::int64_t> pts = pts_tracker.Pop();
      mux_frame_observed(frame_num, now, pts, frame_meta->buf_pts);
    }
    return GST_PAD_PROBE_OK;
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
        // Snapshot the runtime configuration for this frame and record the
        // applied revision; configure() boundaries are computed against the
        // last frame that reached the detector.
        const ConfigSnapshot snap = snapshot_config(frame_num);
        detector_state_revision(frame_num, snap.revision);

        // All CPU work between the detector src pad and the landmarker sink
        // belongs to the detection stage, including width resolution and ROI
        // construction.
        const Clock::time_point decode_start = Clock::now();
        timing_mark(frame_num, &TimingEntry::det_out, decode_start);
        timing_mark(frame_num, &TimingEntry::decode_start, decode_start);
        const int width = frame_meta->pipeline_width
                              ? static_cast<int>(frame_meta->pipeline_width)
                              : config.deepstream.output_width;
        const int height = frame_meta->pipeline_height
                               ? static_cast<int>(frame_meta->pipeline_height)
                               : config.deepstream.output_height;
        const auto detection =
            decode_detector(frame_meta, width, height, snap.min_score,
                            snap.nms_iou);
        if (detection &&
            add_face_metadata(batch_meta, frame_meta, *detection, width,
                              height)) {
          detector_state_result(frame_num, &*detection);
        } else {
          // An explicit no-face marker: the frame reached the detector and
          // no face cleared the threshold.
          detector_state_result(frame_num, nullptr);
        }
        timing_mark(frame_num, &TimingEntry::decode_end, Clock::now());
      }
    } catch (const std::exception& e) {
      set_error(std::string("detector probe: ") + e.what());
      return GST_PAD_PROBE_DROP;
    }
    return GST_PAD_PROBE_OK;
  }

  static GstPadProbeReturn mux_sink_probe_cb(GstPad*, GstPadProbeInfo* info,
                                             gpointer data) {
    return static_cast<Impl*>(data)->on_mux_sink_buffer(info);
  }
  static GstPadProbeReturn mux_src_probe_cb(GstPad*, GstPadProbeInfo* info,
                                            gpointer data) {
    return static_cast<Impl*>(data)->on_mux_src_buffer(info);
  }
  static GstPadProbeReturn detector_probe_cb(GstPad*, GstPadProbeInfo* info,
                                             gpointer data) {
    return static_cast<Impl*>(data)->on_detector_buffer(info);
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
      timing_mark(static_cast<std::uint64_t>(frame_meta->frame_num), field,
                  now);
    }
    return GST_PAD_PROBE_OK;
  }

  static GstPadProbeReturn det_sink_probe_cb(GstPad*, GstPadProbeInfo* info,
                                             gpointer data) {
    return static_cast<Impl*>(data)->mark_buffer_time(info, &TimingEntry::det_in);
  }
  static GstPadProbeReturn pre_sink_probe_cb(GstPad*, GstPadProbeInfo* info,
                                             gpointer data) {
    return static_cast<Impl*>(data)->mark_buffer_time(info, &TimingEntry::pre_in);
  }
  static GstPadProbeReturn lmk_sink_probe_cb(GstPad*, GstPadProbeInfo* info,
                                             gpointer data) {
    return static_cast<Impl*>(data)->mark_buffer_time(info, &TimingEntry::lmk_in);
  }
  static GstPadProbeReturn sink_probe_cb(GstPad*, GstPadProbeInfo* info,
                                         gpointer data) {
    return static_cast<Impl*>(data)->mark_buffer_time(info, &TimingEntry::sink);
  }

  // ---------------------------------------------------------------------
  // Detector decode + metadata (ported unchanged from the legacy library)
  // ---------------------------------------------------------------------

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
    if (config.deepstream.rotate_landmarks && batch_meta) {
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
      NvDsFrameMeta* frame_meta, int image_width, int image_height,
      float min_score, float nms_iou) const {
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
        image_height, scale_x, scale_y, offset_x, offset_y, min_score, nms_iou);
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
    if (config.deepstream.rotate_landmarks) {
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

    NvOSD_RectParams rect {};
    rect.left = static_cast<float>(bounds.left);
    rect.top = static_cast<float>(bounds.top);
    rect.width = static_cast<float>(bounds.width);
    rect.height = static_cast<float>(bounds.height);
    rect.rotation_angle =
        config.deepstream.rotate_landmarks
            ? static_cast<float>(detection.roi.rotation * 180.0 / kPi)
            : 0.0f;
    rect.border_width = 0;
    object->rect_params = rect;

    if (config.deepstream.rotate_landmarks) {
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

  face::Face decode_landmarks(NvDsBatchMeta* batch_meta,
                              NvDsFrameMeta* frame_meta,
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

    face::Face face_out;
    face_out.score = detection.score;
    face_out.presence = sigmoid(presence[0]);
    face_out.box = detection.box;
    face_out.keypoints.reserve(6);
    for (int k = 0; k < 6; ++k) {
      face_out.keypoints.push_back(
          {detection.keypoints[2 * k], detection.keypoints[2 * k + 1]});
    }

    face_out.landmarks.resize(478);
    if (config.deepstream.rotate_landmarks) {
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
        face_out.landmarks[i] = {float(px), float(py), float(z * rw)};
      }
    } else {
      const NvOSD_RectParams& roi = object->rect_params;
      for (int i = 0; i < 478; ++i) {
        const float nx = raw[3 * i] / float(kLandmarkSize);
        const float ny = raw[3 * i + 1] / float(kLandmarkSize);
        const float nz = raw[3 * i + 2] / float(kLandmarkSize);
        face_out.landmarks[i] = {roi.left + nx * roi.width,
                                 roi.top + ny * roi.height, nz * roi.width};
      }
    }
    return face_out;
  }

  // Decodes the landmarks at the landmarker's src probe, while the NVMM
  // buffer still carries the preprocess/tensor metadata. With frame
  // delivery on, the appsink buffer has been converted to system memory and
  // that metadata is gone; decoding early keeps one code path for both.
  // Failures are frame-local (stored on the state), not pipeline errors.
  void decode_face_at_probe(NvDsBatchMeta* batch_meta,
                            NvDsFrameMeta* frame_meta,
                            std::uint64_t frame_num) {
    DetectionMeta detection;
    {
      std::lock_guard<std::mutex> lock(state_mutex);
      auto it = states.find(frame_num);
      if (it == states.end()) return;
      FrameState& state = it->second;
      if (!state.has_face || state.decoded_face || !state.decode_error.empty()) {
        return;
      }
      if (!state.detection) {
        state.decode_error = "detection metadata missing at the landmarker";
        return;
      }
      detection = *state.detection;
    }

    NvDsObjectMeta* object = find_face_object(frame_meta);
    try {
      if (!object) {
        throw std::runtime_error(
            "face metadata exists but the SGIE object is missing at the "
            "landmarker output");
      }
      face::Face decoded = decode_landmarks(batch_meta, frame_meta, object,
                                            detection);
      std::lock_guard<std::mutex> lock(state_mutex);
      auto it = states.find(frame_num);
      if (it != states.end()) it->second.decoded_face = std::move(decoded);
    } catch (const std::exception& e) {
      std::lock_guard<std::mutex> lock(state_mutex);
      auto it = states.find(frame_num);
      if (it != states.end() && it->second.decode_error.empty()) {
        it->second.decode_error = std::string("landmark decode: ") + e.what();
      }
    }
  }

  GstPadProbeReturn on_lmk_src_buffer(GstPadProbeInfo* info) {
    GstBuffer* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
    if (!buffer) return GST_PAD_PROBE_OK;
    NvDsBatchMeta* batch_meta = gst_buffer_get_nvds_batch_meta(buffer);
    if (!batch_meta) return GST_PAD_PROBE_OK;
    const Clock::time_point now = Clock::now();
    for (NvDsMetaList* item = batch_meta->frame_meta_list; item;
         item = item->next) {
      auto* frame_meta = static_cast<NvDsFrameMeta*>(item->data);
      if (!frame_meta) continue;
      const std::uint64_t frame_num =
          static_cast<std::uint64_t>(frame_meta->frame_num);
      timing_mark(frame_num, &TimingEntry::lmk_out, now);
      decode_face_at_probe(batch_meta, frame_meta, frame_num);
    }
    return GST_PAD_PROBE_OK;
  }

  static GstPadProbeReturn lmk_src_probe_cb(GstPad*, GstPadProbeInfo* info,
                                            gpointer data) {
    return static_cast<Impl*>(data)->on_lmk_src_buffer(info);
  }

  // ---------------------------------------------------------------------
  // Sample parsing
  // ---------------------------------------------------------------------

  // Establishes the frame identity, consumes the state record and decodes
  // the face. A missing/incomplete record is an error, never a fabricated
  // no-face result. The timing entry is handed back separately because the
  // caller still measures the parse/total span.
  face::Result parse_sample_inner(GstSample* sample,
                                  std::optional<TimingEntry>* timing_out) {
    face::Result result;
    *timing_out = std::nullopt;
    GstBuffer* buffer = gst_sample_get_buffer(sample);
    if (!buffer) {
      result.status = face::Status::kError;
      result.error = "appsink returned a sample without a buffer";
      return result;
    }
    NvDsBatchMeta* batch_meta = gst_buffer_get_nvds_batch_meta(buffer);
    if (!batch_meta) {
      result.status = face::Status::kError;
      result.error = "buffer has no NvDsBatchMeta";
      return result;
    }

    NvDsFrameMeta* frame_meta = nullptr;
    if (batch_meta->frame_meta_list) {
      frame_meta =
          static_cast<NvDsFrameMeta*>(batch_meta->frame_meta_list->data);
    }
    if (!frame_meta) {
      result.status = face::Status::kError;
      result.error = "batch has no frame metadata";
      return result;
    }

    // Identity established: this is a frame-bearing result.
    const std::uint64_t frame_num =
        static_cast<std::uint64_t>(frame_meta->frame_num);
    result.has_frame = true;
    result.frame_index = frame_counter++;
    result.source_index = frame_num;
    result.width = frame_meta->pipeline_width
                       ? static_cast<int>(frame_meta->pipeline_width)
                       : config.deepstream.output_width;
    result.height = frame_meta->pipeline_height
                        ? static_cast<int>(frame_meta->pipeline_height)
                        : config.deepstream.output_height;

    const std::optional<FrameState> state = take_state(frame_num);
    if (!state) {
      // The record was evicted before the result was consumed. Report the
      // error; do not invent a no-face result. The applied revision is no
      // longer recoverable, so the published revision is carried as a
      // best-effort value.
      result.status = face::Status::kError;
      result.error = "frame state evicted";
      result.config_revision = published_revision();
      return result;
    }
    result.config_revision = state->revision;
    result.pts_ns = detail::ApplyPtsRule(state->pts_raw.value_or(-1),
                                         &last_pts_ns, &have_last_pts);
    *timing_out = state->timing;

    if (!state->seen_by_detector) {
      result.status = face::Status::kError;
      result.error = "frame state incomplete";
      return result;
    }
    if (!state->has_face) {
      result.status = face::Status::kOk;  // explicit no-face marker
      return result;
    }
    // The landmarks were decoded at the landmarker's src probe; the
    // appsink buffer only assembles the result and (optionally) the pixels.
    if (!state->decode_error.empty()) {
      result.status = face::Status::kError;
      result.error = state->decode_error;
      return result;
    }
    if (!state->decoded_face) {
      result.status = face::Status::kError;
      result.error = "landmarker output was not decoded at the probe";
      return result;
    }
    result.face = *state->decoded_face;
    result.status = face::Status::kOk;
    return result;
  }

  // Delivered pixels: an owned RGBA copy from the system-memory appsink
  // buffer, for every frame-bearing result (no-face frames included).
  // Excluded from benchmark runs; it changes tail/active.
  void attach_delivered_pixels(GstSample* sample, face::Result& result) const {
    GstBuffer* buffer = gst_sample_get_buffer(sample);
    if (!buffer || !result.has_frame || result.width <= 0 ||
        result.height <= 0) {
      return;
    }
    GstMapInfo map {};
    if (!gst_buffer_map(buffer, &map, GST_MAP_READ)) {
      if (result.status == face::Status::kOk) {
        result.status = face::Status::kError;
        result.error = "frame delivery: cannot map the output buffer";
        result.face.reset();
      }
      return;
    }
    face::Frame delivered;
    delivered.format = face::PixelFormat::kRgba8;
    GstVideoMeta* video_meta = gst_buffer_get_video_meta(buffer);
    const int row_bytes = result.width * 4;
    delivered.stride =
        video_meta ? static_cast<int>(video_meta->stride[0]) : row_bytes;
    const std::size_t offset = video_meta ? video_meta->offset[0] : 0;
    delivered.pixels.resize(
        static_cast<size_t>(delivered.stride) * (result.height - 1) +
        row_bytes);
    const std::uint8_t* base = map.data + offset;
    for (int r = 0; r < result.height; ++r) {
      std::memcpy(&delivered.pixels[static_cast<size_t>(r) *
                                    delivered.stride],
                  base + static_cast<size_t>(r) * delivered.stride,
                  row_bytes);
    }
    gst_buffer_unmap(buffer, &map);
    result.frame = std::move(delivered);
  }

  face::Result parse_sample(GstSample* sample,
                            std::optional<TimingEntry>* timing_out) {
    face::Result result = parse_sample_inner(sample, timing_out);
    if (config.runtime.deliver_frames) {
      attach_delivered_pixels(sample, result);
    }
    return result;
  }

  // Maps the probe timestamps onto face::FrameTiming. With timing on, only
  // kOk results with a timing entry get measured fields; with timing off,
  // only the structural states are set. A missing entry leaves the fields
  // unavailable (never a measured zero).
  void finalize_timing(face::Result& result,
                       const std::optional<TimingEntry>& entry,
                       Clock::time_point call_start,
                       Clock::time_point pull_done,
                       Clock::time_point end) const {
    if (!config.runtime.timing) {
      // No stage is measured, but structural states still apply so a no-face
      // frame is not reported as an unavailable landmark stage.
      if (result.status != face::Status::kOk) return;
      result.timing.capture = unavailable();
      result.timing.consumer_wait = unavailable();
      if (!result.face) result.timing.landmark = not_applicable();
      return;
    }
    if (result.status != face::Status::kOk || !entry) return;
    const TimingEntry& te = *entry;

    face::FrameTiming timing;
    // DeepStream capture is unavailable: decode and demux happen before the
    // observed span starts.
    timing.capture = unavailable();
    timing.consumer_wait = unavailable();

    const std::optional<double> total = ms_if(te.mux, end);
    if (total) timing.total = measured(*total);

    const std::optional<double> sink_wait = ms_if(te.sink, pull_done);
    if (sink_wait) timing.consumer_wait = measured(*sink_wait);

    // Observed active: total - consumer_wait. It excludes appsink wait but
    // still includes upstream backpressure when bounded queues fill.
    if (total && sink_wait) timing.active = measured(*total - *sink_wait);

    const std::optional<double> convert = ms_if(te.mux, te.det_in);
    const std::optional<double> detector = ms_if(te.det_in, te.det_out);
    const std::optional<double> detection = ms_if(te.decode_start, te.decode_end);
    if (convert && detector && detection) {
      timing.detect = measured(*convert + *detector + *detection);
    }

    const std::optional<double> landmarker = ms_if(te.lmk_in, te.lmk_out);
    if (!result.face) {
      // The landmark stage did not run; no measured zero.
      timing.landmark = not_applicable();
    } else {
      const std::optional<double> preprocess =
          config.deepstream.rotate_landmarks ? ms_if(te.pre_in, te.lmk_in)
                                             : std::optional<double> {};
      if (landmarker &&
          (!config.deepstream.rotate_landmarks || preprocess)) {
        timing.landmark =
            measured(*landmarker + (preprocess ? *preprocess : 0.0));
      }
    }

    if (config.runtime.debug_timing) {
      auto add = [&](const char* name, const std::optional<double>& value) {
        if (value) timing.debug.push_back({name, measured(*value)});
      };
      add("convert", convert);
      add("detector", detector);
      add("detection", detection);
      add("queue", config.deepstream.rotate_landmarks
                       ? ms_if(te.decode_end, te.pre_in)
                       : ms_if(te.decode_end, te.lmk_in));
      add("preprocess", ms_if(te.pre_in, te.lmk_in));
      add("landmarker", landmarker);
      add("tail", ms_if(te.lmk_out, te.sink));
      add("sink_wait", sink_wait);
      add("parse", ms_if(pull_done, end));
      add("process", ms_if(call_start, end));
      if (te.buf_pts_valid) {
        // NvDsFrameMeta::buf_pts is a timestamp, exposed as a debug value
        // only; it is not the source PTS.
        add("mux_buf_pts_ms",
            std::optional<double>(double(te.buf_pts) / 1e6));
      }
    }
    result.timing = timing;
  }

  void teardown() {
    for (PadProbe& probe : probes) {
      if (probe.pad && probe.id != 0) {
        gst_pad_remove_probe(probe.pad, probe.id);
      }
      if (probe.pad) gst_object_unref(probe.pad);
    }
    probes.clear();
    {
      std::lock_guard<std::mutex> lock(state_mutex);
      states.clear();
      latest_frame_num = 0;
      have_latest_frame_num = false;
      state_seq = 0;
    }
    state_evictions.store(0);
    state_cap_trims.store(0);
    overflow_logged = false;
    pts_tracker.Clear();
    frame_counter = 0;
    last_pts_ns = -1;
    have_last_pts = false;
    {
      std::lock_guard<std::mutex> lock(config_mutex);
      last_snapshotted_source_index.reset();
    }
    if (pipeline) {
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
    initialized.store(false);
    eos.store(false);
    failed.store(false);
    {
      std::lock_guard<std::mutex> lock(error_mutex);
      pipeline_error.clear();
    }
    if (!config_dir.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(config_dir, ec);
      config_dir.clear();
    }
  }

  bool initialize(const face::Config& cfg) {
    last_error.clear();
    if (initialized.load()) {
      last_error = "FaceDs is already initialized";
      return false;
    }
    config = cfg;
    {
      // Apply the configured runtime-safe thresholds and start a fresh
      // revision for this run, like FaceOrt::init(). Without this, the
      // detector would silently use the struct defaults and a re-init would
      // inherit the previous run's configure() values.
      std::lock_guard<std::mutex> lock(config_mutex);
      cur_min_score = cfg.face.min_score;
      cur_nms_iou = cfg.face.nms_iou;
      revision = 0;
      last_snapshotted_source_index.reset();
    }
    if (take_stop()) {
      last_error = "cancelled";
      return false;
    }

    // A source is required; a camera setting takes priority over a video
    // setting (matching the ONNX Runtime backend and the legacy CLIs).
    if (cfg.source.video.empty() && !cfg.source.has_camera) {
      last_error = "source.video or source.camera must be set";
      return false;
    }

    // The library API validates the supplied config itself; a direct caller
    // must not silently run with an invalid threshold or detector variant.
    std::string validation_error;
    if (!face::ValidateConfig(cfg, &validation_error)) {
      last_error = validation_error;
      return false;
    }

    const bool far = cfg.detector.variant == "far";
    det_size = far ? 192 : 128;
    const std::filesystem::path& detector_model =
        far ? cfg.detector_far : cfg.detector_near;
    const std::filesystem::path& landmarker_model = cfg.landmarker;
    std::error_code ec;
    for (const auto& model : {detector_model, landmarker_model}) {
      if (!std::filesystem::is_regular_file(model, ec) || ec) {
        last_error = ec
                         ? "cannot stat model " + model.string() + ": " + ec.message()
                         : "missing model: " + model.string();
        return false;
      }
    }

    std::filesystem::path preprocess_lib;
    if (cfg.deepstream.rotate_landmarks) {
      preprocess_lib =
          resolve_preprocess_lib(cfg.deepstream.preprocess_lib_path, &last_error);
      if (preprocess_lib.empty()) return false;
    }

    const std::string variant = far ? "far" : "near";
    const std::filesystem::path pretrained = cfg.pretrained_dir_resolved;
    const auto runtime_dir = pretrained / "deepstream" / "cpp";
    std::filesystem::create_directories(runtime_dir, ec);
    if (ec) {
      last_error = "cannot create " + runtime_dir.string() + ": " + ec.message();
      return false;
    }

    std::string detector_fingerprint;
    std::string landmarker_fingerprint;
    if (!model_fingerprint(detector_model, &detector_fingerprint, &last_error) ||
        !model_fingerprint(landmarker_model, &landmarker_fingerprint,
                           &last_error)) {
      return false;
    }
    // TensorRT engines are tied to the TensorRT and DeepStream builds that
    // serialized them, so a cache from another image must not be reused.
    const std::string runtime_stamp =
        "|ds" + std::to_string(NVDS_VERSION_MAJOR) + "." +
        std::to_string(NVDS_VERSION_MINOR) + "." +
        std::to_string(NVDS_VERSION_MICRO) + "|trt" +
        std::to_string(NV_TENSORRT_MAJOR) + "." +
        std::to_string(NV_TENSORRT_MINOR) + "." +
        std::to_string(NV_TENSORRT_PATCH);
    detector_fingerprint += runtime_stamp;
    landmarker_fingerprint += runtime_stamp;
    const auto detector_engine = engine_path(detector_model, cfg.runtime.gpu_id);
    const auto landmarker_engine =
        engine_path(landmarker_model, cfg.runtime.gpu_id);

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
                               labels, cfg.runtime.gpu_id, det_size,
                               &last_error)) {
      teardown();
      return false;
    }
    if (!write_landmarker_config(landmarker_config, landmarker_model,
                                 landmarker_engine, cfg.runtime.gpu_id,
                                 cfg.deepstream.rotate_landmarks, &last_error)) {
      teardown();
      return false;
    }
    if (cfg.deepstream.rotate_landmarks &&
        !write_preprocess_config(preprocess_config, preprocess_lib,
                                 kLandmarkInputName, cfg.runtime.gpu_id,
                                 &last_error)) {
      teardown();
      return false;
    }

    if (take_stop()) {
      teardown();
      last_error = "cancelled";
      return false;
    }

    // TensorRT builds the engine during the transition to PLAYING. Serialize
    // that build when an engine is missing, including across processes. The
    // lock wait polls the stop flag; the build itself is not interruptible.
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
              &stop_requested, &last_error)) {
        // A cancelled wait reports last_error() == "cancelled".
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

    const int out_w = cfg.deepstream.output_width;
    const int out_h = cfg.deepstream.output_height;

    // Source segment (everything upstream of mux.sink_0) plus the mux live
    // mode. File sources go through nvurisrcbin (live-source=0); camera
    // sources use an explicit V4L2 branch (live-source=1 and a
    // batched-push-timeout of one frame interval). The camera geometry and
    // format are best-effort probe results: a failed G_FMT query leaves the
    // constraints out and the pipeline negotiates the format itself.
    std::ostringstream source_segment;
    const char* mux_live = "0";
    long push_timeout_us = 40000;
    if (cfg.source.has_camera) {
      detail::CameraProbe cam;
      if (!detail::ProbeCamera(cfg.source.camera, &cam, &last_error)) {
        teardown();
        return false;
      }
      // Prefer the rate the device already runs at (VIDIOC_G_PARM): a
      // capsfilter for a rate the device cannot produce would fail
      // negotiation. source.camera_fps is the fallback when the probe has no
      // frame rate. The exact V4L2 rational is preserved (30000/1001 stays
      // fractional); rounding it to 30/1 is not a rate every camera accepts.
      int fps_num = cam.fps_numerator;
      int fps_den = cam.fps_denominator;
      double probe_fps = cam.fps;
      if (!(fps_num > 0 && fps_den > 0 && probe_fps > 0.0)) {
        probe_fps = std::min(240.0, std::max(1.0, cfg.source.camera_fps));
        fps_num = static_cast<int>(std::lround(probe_fps));
        fps_den = 1;
      }
      if (!std::isfinite(probe_fps) || probe_fps <= 0.0) {
        probe_fps = static_cast<double>(fps_num) / fps_den;
      }
      source_segment << "v4l2src device=/dev/video" << cfg.source.camera
                     << " do-timestamp=true ! video/x-raw";
      if (!cam.format.empty()) source_segment << ",format=" << cam.format;
      if (cam.width > 0) source_segment << ",width=" << cam.width;
      if (cam.height > 0) source_segment << ",height=" << cam.height;
      source_segment << ",framerate=" << fps_num << "/" << fps_den << " ! "
                     << "nvvideoconvert gpu-id=" << cfg.runtime.gpu_id << " ! "
                     << "capsfilter caps=video/x-raw(memory:NVMM),width="
                     << out_w << ",height=" << out_h << " ! "
                     << "mux.sink_0 ";
      mux_live = "1";
      push_timeout_us = std::max(
          1000L, static_cast<long>(std::lround(1000000.0 / probe_fps)));
    } else {
      std::error_code uri_ec;
      const auto video_abs =
          std::filesystem::absolute(cfg.source.video, uri_ec);
      if (uri_ec) {
        last_error = "cannot resolve video path: " + uri_ec.message();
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
      source_segment << "nvurisrcbin uri=" << uri << " gpu-id="
                     << cfg.runtime.gpu_id << " ! "
                     << "nvvideoconvert gpu-id=" << cfg.runtime.gpu_id << " ! "
                     << "capsfilter caps=video/x-raw(memory:NVMM),width="
                     << out_w << ",height=" << out_h << " ! "
                     << "mux.sink_0 ";
      g_free(uri);
    }

    std::ostringstream launch;
    launch << source_segment.str()
           << "nvstreammux name=mux batch-size=1 width=" << out_w
           << " height=" << out_h << " gpu-id=" << cfg.runtime.gpu_id
           << " live-source=" << mux_live << " batched-push-timeout="
           << push_timeout_us << " ! "
           << "nvvideoconvert gpu-id=" << cfg.runtime.gpu_id << " ! "
           << "capsfilter caps=video/x-raw(memory:NVMM),format=RGBA,width="
           << out_w << ",height=" << out_h << " ! "
           << "nvinfer name=det config-file-path=\""
           << detector_config.string() << "\" ! "
           << "queue max-size-buffers=2 max-size-bytes=0 max-size-time=0 ! ";
    if (cfg.deepstream.rotate_landmarks) {
      launch << "nvdspreprocess name=pre config-file=\""
             << preprocess_config.string() << "\" ! ";
    }
    launch << "nvinfer name=lmk config-file-path=\""
           << landmarker_config.string() << "\" ! ";
    if (cfg.runtime.deliver_frames) {
      // Opt-in pixel delivery: convert to system-memory RGBA for appsink.
      launch << "nvvideoconvert gpu-id=" << cfg.runtime.gpu_id << " ! "
             << "capsfilter caps=video/x-raw,format=RGBA,width=" << out_w
             << ",height=" << out_h << " ! ";
    }
    launch << "appsink name=sink sync=false max-buffers=2 drop=false";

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
    if (cfg.deepstream.rotate_landmarks) {
      preprocess = gst_bin_get_by_name(GST_BIN(pipeline), "pre");
    }
    landmarker = gst_bin_get_by_name(GST_BIN(pipeline), "lmk");
    sink = gst_bin_get_by_name(GST_BIN(pipeline), "sink");
    GstElement* mux = gst_bin_get_by_name(GST_BIN(pipeline), "mux");
    if (!detector || !landmarker || !sink || !mux ||
        (cfg.deepstream.rotate_landmarks && !preprocess)) {
      last_error = "pipeline is missing nvinfer/nvdspreprocess/appsink elements";
      if (mux) gst_object_unref(mux);
      teardown();
      return false;
    }

    GstBus* bus = gst_element_get_bus(pipeline);
    if (!bus) {
      last_error = "pipeline has no bus";
      gst_object_unref(mux);
      teardown();
      return false;
    }
    gst_bus_set_sync_handler(bus, &Impl::bus_sync, this, nullptr);
    gst_object_unref(bus);

    // Detector probe: always attached. It carries detection, the no-face
    // marker and the per-frame configuration snapshot.
    if (!attach_probe(detector, "src", &Impl::detector_probe_cb)) {
      gst_object_unref(mux);
      teardown();
      return false;
    }
    // Landmarker src probe: always attached. It marks the timing span and
    // decodes the landmarks while the buffer's metadata is intact (the
    // delivery conversion downstream drops it).
    if (!attach_probe(landmarker, "src", &Impl::lmk_src_probe_cb)) {
      gst_object_unref(mux);
      teardown();
      return false;
    }
    // Pre-mux PTS probes: always attached (identity, not timing).
    if (!attach_probe(mux, "sink_0", &Impl::mux_sink_probe_cb) ||
        !attach_probe(mux, "src", &Impl::mux_src_probe_cb)) {
      gst_object_unref(mux);
      teardown();
      return false;
    }
    gst_object_unref(mux);

    if (cfg.runtime.timing) {
      const bool attached =
          attach_probe(detector, "sink", &Impl::det_sink_probe_cb) &&
          attach_probe(landmarker, "sink", &Impl::lmk_sink_probe_cb) &&
          attach_probe(sink, "sink", &Impl::sink_probe_cb);
      if (attached && cfg.deepstream.rotate_landmarks) {
        attach_probe(preprocess, "sink", &Impl::pre_sink_probe_cb);
      }
      if (!attached) {
        teardown();
        return false;
      }
    }

    if (take_stop()) {
      teardown();
      last_error = "cancelled";
      return false;
    }

    const auto timeout_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(kEngineBuildTimeout)
            .count();
    const GstStateChangeReturn state_ret =
        gst_element_set_state(pipeline, GST_STATE_PLAYING);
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
    if (take_stop()) {
      // request_stop() arrived during the blocking state transition / engine
      // build. Clean up and report the cancellation, so a later init() starts
      // from a clean state.
      teardown();
      last_error = "cancelled";
      return false;
    }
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

    pts_tracker.set_capacity(
        static_cast<size_t>(cfg.deepstream.inflight_max_entries) * 2);
    initialized.store(true);
    return true;
  }
};

FaceDs::FaceDs() : impl_(std::make_unique<Impl>()) {}

FaceDs::~FaceDs() { deinit(); }

bool FaceDs::init(const face::Config& config) {
  if (!impl_) impl_ = std::make_unique<Impl>();
  // A remembered request_stop() fails this init. It is consumed before the
  // cleanup below (deinit() clears the flag for the next run), so a later
  // init() succeeds.
  const bool stopped = impl_->take_stop();
  deinit();  // idempotent; guarantees a clean previous run
  if (stopped) {
    impl_->last_error = "cancelled";
    return false;
  }
  const auto t0 = Impl::Clock::now();
  const bool ok = impl_->initialize(config);
  impl_->init_ms =
      std::chrono::duration<double, std::milli>(Impl::Clock::now() - t0).count();
  return ok;
}

face::Result FaceDs::process() {
  face::Result result;
  if (!impl_ || !impl_->initialized.load() || !impl_->sink) {
    result.status = face::Status::kError;
    result.error = "FaceDs is not initialized";
    return result;
  }
  Impl& im = *impl_;

  const auto start = Impl::Clock::now();
  while (true) {
    if (im.stop_requested.load()) {
      result.status = face::Status::kCancelled;
      return result;
    }
    if (im.failed.load()) {
      result.status = face::Status::kError;
      result.error = im.error_text();
      return result;
    }

    GstSample* sample = gst_app_sink_try_pull_sample(
        GST_APP_SINK(im.sink), 100 * GST_MSECOND);
    if (sample) {
      const auto pull_done = Impl::Clock::now();
      std::optional<Impl::TimingEntry> timing_entry;
      try {
        result = im.parse_sample(sample, &timing_entry);
      } catch (const std::exception& e) {
        result = face::Result {};
        result.status = face::Status::kError;
        result.error = std::string("frame parse: ") + e.what();
      }
      gst_sample_unref(sample);
      const auto end = Impl::Clock::now();
      im.finalize_timing(result, timing_entry, start, pull_done, end);
      return result;
    }

    if (im.failed.load()) {
      result.status = face::Status::kError;
      result.error = im.error_text();
      return result;
    }
    if (im.eos.load() || gst_app_sink_is_eos(GST_APP_SINK(im.sink))) {
      result.status = face::Status::kEndOfStream;
      return result;
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        Impl::Clock::now() - start);
    if (elapsed.count() >= im.config.deepstream.stall_timeout_ms) {
      result.status = face::Status::kError;
      result.error = "timed out waiting for the next frame";
      return result;
    }
  }
}

face::ConfigureResult FaceDs::configure(const face::RuntimeConfig& runtime) {
  face::ConfigureResult cr;
  if (!impl_ || !impl_->initialized.load()) {
    cr.error = "FaceDs is not initialized";
    return cr;
  }
  Impl& im = *impl_;
  if (!(runtime.min_score > 0.0f && runtime.min_score < 1.0f) ||
      !(runtime.nms_iou >= 0.0f && runtime.nms_iou < 1.0f)) {
    cr.error = "min_score must be in (0, 1) and nms_iou in [0, 1)";
    std::lock_guard<std::mutex> lock(im.config_mutex);
    cr.revision = im.revision;  // unchanged by a rejected update
    return cr;
  }
  std::lock_guard<std::mutex> lock(im.config_mutex);
  im.cur_min_score = runtime.min_score;
  im.cur_nms_iou = runtime.nms_iou;
  ++im.revision;
  cr.ok = true;
  cr.revision = im.revision;
  cr.domain = face::IdentityDomain::kSourceIndex;
  // Frames already past the detector may still use the old revision; frames
  // that reach the detector with source_index >= first_affected_index use
  // the new revision. No stronger claim is made.
  cr.first_affected_index = im.last_snapshotted_source_index
                                ? *im.last_snapshotted_source_index + 1
                                : 0;
  return cr;
}

void FaceDs::request_stop() {
  if (impl_) impl_->stop_requested.store(true);
}

void FaceDs::deinit() {
  if (!impl_) return;
  impl_->teardown();
  // A finished run does not carry its stop flag into the next one.
  impl_->stop_requested.store(false);
}

bool FaceDs::initialized() const {
  return impl_ && impl_->initialized.load();
}

const std::string& FaceDs::last_error() const {
  static const std::string empty;
  return impl_ ? impl_->last_error : empty;
}

double FaceDs::init_ms() const {
  return impl_ ? impl_->init_ms : 0.0;
}

bool FaceDs::stop_requested() const {
  return impl_ && impl_->stop_requested.load();
}

FrameStateStats FaceDs::frame_state_stats() const {
  FrameStateStats stats;
  if (!impl_) return stats;
  std::lock_guard<std::mutex> lock(impl_->state_mutex);
  stats.entries = impl_->states.size();
  stats.evictions =
      impl_->state_evictions.load(std::memory_order_relaxed);
  stats.cap_trims =
      impl_->state_cap_trims.load(std::memory_order_relaxed);
  return stats;
}

}  // namespace face_ds
