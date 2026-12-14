#include <face_ort/face_ort.hpp>

#include "face_pipeline.h"
#include "source.h"

#include <opencv2/core.hpp>

#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <optional>
#include <stdexcept>

namespace face_ort {

struct FaceOrt::Impl {
  using Clock = std::chrono::steady_clock;

  face::Config config;
  std::atomic<bool> initialized{false};
  std::string last_error;
  double init_ms = 0.0;

  std::unique_ptr<detail::FacePipeline> pipeline;
  std::unique_ptr<detail::Source> source;

  // Runtime-safe configuration snapshot plus configure() bookkeeping. One
  // mutex guards publication and the boundary computation together.
  mutable std::mutex config_mutex;
  float cur_min_score = 0.7f;
  float cur_nms_iou = 0.5f;
  std::uint32_t revision = 0;
  std::optional<std::uint64_t> in_flight_index;
  std::optional<std::uint64_t> last_returned_frame;

  std::atomic<bool> stop_requested{false};

  // Frame identity state (owner thread only).
  std::uint64_t frame_counter = 0;  // frame_index of the frame being read
  std::uint64_t read_ordinal = 0;   // source_index of the next successful read
  std::int64_t last_pts_ns = -1;
  bool have_last_pts = false;

  static face::StageTime measured(double ms) {
    return face::StageTime{face::TimeState::kMeasured, ms};
  }
  static face::StageTime unavailable() {
    return face::StageTime{face::TimeState::kUnavailable, 0.0};
  }
  static face::StageTime not_applicable() {
    return face::StageTime{face::TimeState::kNotApplicable, 0.0};
  }

  static double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  }

  // Consumes and clears a remembered request_stop().
  bool take_stop() { return stop_requested.exchange(false); }
};

FaceOrt::FaceOrt() : impl_(std::make_unique<Impl>()) {}

FaceOrt::~FaceOrt() { deinit(); }

bool FaceOrt::init(const face::Config& config) {
  if (!impl_) impl_ = std::make_unique<Impl>();
  Impl& im = *impl_;
  // A remembered request_stop() fails this init. It is consumed before the
  // cleanup below (deinit() clears the flag for the next run), so a later
  // init() succeeds.
  const bool stopped = im.take_stop();
  deinit();  // idempotent; guarantees a clean previous run
  im.last_error.clear();
  const auto t0 = Impl::Clock::now();

  if (stopped) {
    im.last_error = "cancelled";
    return false;
  }

  if (!config.source.has_camera && config.source.video.empty()) {
    im.last_error = "source.video or source.camera must be set";
    return false;
  }

  // The library API validates the supplied config itself; a direct caller
  // must not silently run with an invalid threshold or detector variant.
  std::string validation_error;
  if (!face::ValidateConfig(config, &validation_error)) {
    im.last_error = validation_error;
    return false;
  }

  std::error_code ec;
  const auto& detector_model =
      config.detector.variant == "far" ? config.detector_far
                                       : config.detector_near;
  for (const auto& model : {detector_model, config.landmarker}) {
    if (!std::filesystem::is_regular_file(model, ec) || ec) {
      im.last_error = ec
                         ? "cannot stat model " + model.string() + ": " + ec.message()
                         : "missing model: " + model.string();
      return false;
    }
  }

  // Session creation is a blocking ONNX Runtime call; it is checked before
  // and after, not during.
  try {
    im.pipeline = std::make_unique<detail::FacePipeline>(
        detector_model.string(), config.landmarker.string(),
        config.runtime.providers, config.runtime.gpu_id, config.face.min_score,
        config.face.nms_iou);
  } catch (const Ort::Exception& e) {
    im.last_error = std::string("onnxruntime: ") + e.what();
    return false;
  } catch (const std::exception& e) {
    im.last_error = e.what();
    return false;
  }
  im.pipeline->set_time_stages(config.runtime.timing);

  if (im.take_stop()) {
    im.pipeline.reset();
    im.last_error = "cancelled";
    return false;
  }

  im.source = detail::OpenSource(config.source, &im.last_error);
  if (!im.source) {
    // A failed init leaves no resources: release the sessions now instead of
    // keeping them until the next init()/deinit()/destructor.
    im.pipeline.reset();
    return false;
  }

  if (im.take_stop()) {
    im.source->Release();
    im.source.reset();
    im.pipeline.reset();
    im.last_error = "cancelled";
    return false;
  }

  im.config = config;
  {
    std::lock_guard<std::mutex> lock(im.config_mutex);
    im.cur_min_score = config.face.min_score;
    im.cur_nms_iou = config.face.nms_iou;
    im.revision = 0;
    im.in_flight_index.reset();
    im.last_returned_frame.reset();
  }
  im.frame_counter = 0;
  im.read_ordinal = 0;
  im.last_pts_ns = -1;
  im.have_last_pts = false;
  im.initialized.store(true);
  im.init_ms = Impl::ms_between(t0, Impl::Clock::now());
  return true;
}

face::Result FaceOrt::process() {
  face::Result result;
  if (!impl_ || !impl_->initialized.load()) {
    result.status = face::Status::kError;
    result.error = "FaceOrt is not initialized";
    return result;
  }
  Impl& im = *impl_;
  const auto t_start = Impl::Clock::now();

  if (im.stop_requested.load()) {
    result.status = face::Status::kCancelled;
    return result;
  }

  // ---- capture (inside the total span) ----
  cv::Mat frame;
  std::int64_t pts_raw = -1;
  const auto read_status = im.source->Read(frame, &pts_raw);
  const auto t_read_done = Impl::Clock::now();
  if (read_status == detail::ReadStatus::kEndOfFile) {
    result.status = face::Status::kEndOfStream;
    return result;
  }
  if (read_status == detail::ReadStatus::kError) {
    result.status = face::Status::kError;
    // A failed camera read is a device error, not end-of-stream.
    result.error = "camera read failed (" + im.source->describe() + ")";
    return result;
  }
  // The source read was the blocking operation. If request_stop() arrived
  // while it ran, cancel instead of starting inference; the next call also
  // observes the flag.
  if (im.stop_requested.load()) {
    result.status = face::Status::kCancelled;
    return result;
  }
  const std::uint64_t source_index = im.read_ordinal++;
  const double capture_ms = Impl::ms_between(t_start, t_read_done);

  // ---- snapshot the runtime configuration at frame start ----
  // One identity domain: frame_index. A configure() published after this
  // point sets first_affected_index = frame_index + 1, so this frame keeps
  // the revision it snapshotted.
  std::uint64_t frame_index = 0;
  float min_score = 0.7f, nms_iou = 0.5f;
  std::uint32_t revision = 0;
  {
    std::lock_guard<std::mutex> lock(im.config_mutex);
    frame_index = im.frame_counter++;
    im.in_flight_index = frame_index;
    min_score = im.cur_min_score;
    nms_iou = im.cur_nms_iou;
    revision = im.revision;
  }

  // ---- run the pipeline ----
  detail::PipelineStages st;
  std::optional<face::Face> face_out;
  std::string pipeline_error;
  bool ran = false;
  try {
    im.pipeline->SetThresholds(min_score, nms_iou);
    face_out = im.pipeline->process(frame, st);
    ran = true;
  } catch (const Ort::Exception& e) {
    pipeline_error = std::string("onnxruntime: ") + e.what();
  } catch (const std::exception& e) {
    pipeline_error = e.what();
  }

  {
    std::lock_guard<std::mutex> lock(im.config_mutex);
    im.last_returned_frame = frame_index;
    im.in_flight_index.reset();
  }

  // ---- PTS validity: finite, non-negative, strictly increasing ----
  std::int64_t pts_ns = -1;
  if (pts_raw >= 0) {
    if (!im.have_last_pts || pts_raw > im.last_pts_ns) {
      pts_ns = pts_raw;
      im.last_pts_ns = pts_raw;
      im.have_last_pts = true;
    }
  }

  // ---- assemble the result ----
  result.has_frame = true;  // frame-bearing: identity and revision apply
  result.frame_index = frame_index;
  result.source_index = source_index;
  result.pts_ns = pts_ns;
  result.width = frame.cols;
  result.height = frame.rows;
  result.config_revision = revision;
  if (!pipeline_error.empty()) {
    // Frame-local error: the identity of the frame that failed is kept.
    result.status = face::Status::kError;
    result.error = pipeline_error;
  } else {
    result.status = face::Status::kOk;
    result.face = std::move(face_out);
  }

  // ---- delivered pixels (owned copy; never aliases the capture buffer) ----
  if (im.config.runtime.deliver_frames && ran && pipeline_error.empty()) {
    face::Frame delivered;
    delivered.format = face::PixelFormat::kBgr8;
    delivered.stride = static_cast<int>(frame.step[0]);
    const size_t row_bytes = frame.step[0];
    delivered.pixels.resize(row_bytes * static_cast<size_t>(frame.rows));
    for (int r = 0; r < frame.rows; ++r) {
      std::memcpy(&delivered.pixels[static_cast<size_t>(r) * row_bytes],
                  frame.ptr(r), row_bytes);
    }
    result.frame = std::move(delivered);
  }

  // ---- timing (total ends after pixel delivery: its documented span is
  // read start -> result return, so the owned-copy cost is inside it) ----
  const auto t_finish = Impl::Clock::now();
  const bool timing = im.config.runtime.timing;
  result.timing.consumer_wait = Impl::not_applicable();  // ORT: structural
  if (timing && ran && pipeline_error.empty()) {
    const double total_ms = Impl::ms_between(t_start, t_finish);
    result.timing.total = Impl::measured(total_ms);
    result.timing.capture = Impl::measured(capture_ms);
    result.timing.detect = Impl::measured(
        st.det_pre + st.det_infer + st.det_post);
    result.timing.landmark =
        result.face ? Impl::measured(st.lmk_pre + st.lmk_infer + st.lmk_post)
                    : Impl::not_applicable();
    // ORT active = total - capture (observed processing latency).
    result.timing.active = Impl::measured(total_ms - capture_ms);
    if (im.config.runtime.debug_timing) {
      result.timing.debug = {
          {"det_pre", Impl::measured(st.det_pre)},
          {"det_infer", Impl::measured(st.det_infer)},
          {"det_post", Impl::measured(st.det_post)},
          {"lmk_pre", Impl::measured(st.lmk_pre)},
          {"lmk_infer", Impl::measured(st.lmk_infer)},
          {"lmk_post", Impl::measured(st.lmk_post)},
          {"process", Impl::measured(total_ms)},
      };
    }
  } else {
    // Timing disabled or a frame-local error: nothing is measured, but the
    // structural states still apply.
    result.timing.capture = Impl::unavailable();
    result.timing.detect = Impl::unavailable();
    result.timing.landmark =
        result.face ? Impl::unavailable() : Impl::not_applicable();
    result.timing.active = Impl::unavailable();
    result.timing.total = Impl::unavailable();
  }
  return result;
}

face::ConfigureResult FaceOrt::configure(const face::RuntimeConfig& runtime) {
  face::ConfigureResult cr;
  if (!impl_ || !impl_->initialized.load()) {
    cr.error = "FaceOrt is not initialized";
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
  cr.domain = face::IdentityDomain::kFrameIndex;
  // A frame can only start after the lock is released, so it observes the
  // new revision; the boundary is the first frame that can still miss it.
  cr.first_affected_index = im.in_flight_index
                                ? *im.in_flight_index + 1
                                : (im.last_returned_frame
                                       ? *im.last_returned_frame + 1
                                       : 0);
  return cr;
}

void FaceOrt::request_stop() {
  if (impl_) impl_->stop_requested.store(true);
}

void FaceOrt::deinit() {
  if (!impl_) return;
  Impl& im = *impl_;
  if (im.source) {
    im.source->Release();
    im.source.reset();
  }
  im.pipeline.reset();
  im.initialized.store(false);
  {
    std::lock_guard<std::mutex> lock(im.config_mutex);
    im.in_flight_index.reset();
    im.last_returned_frame.reset();
  }
  im.frame_counter = 0;
  im.read_ordinal = 0;
  im.last_pts_ns = -1;
  im.have_last_pts = false;
  // A finished run does not carry its stop flag into the next one.
  im.stop_requested.store(false);
}

bool FaceOrt::initialized() const {
  return impl_ && impl_->initialized.load();
}

const std::string& FaceOrt::last_error() const {
  static const std::string empty;
  return impl_ ? impl_->last_error : empty;
}

double FaceOrt::init_ms() const {
  return impl_ ? impl_->init_ms : 0.0;
}

bool FaceOrt::stop_requested() const {
  return impl_ && impl_->stop_requested.load();
}

const std::string& FaceOrt::provider_description() const {
  static const std::string empty;
  if (!impl_ || !impl_->pipeline) return empty;
  return impl_->pipeline->provider_description();
}

}  // namespace face_ort
