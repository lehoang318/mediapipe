// DeepStream consumer test: builds against the installed prefix via
// find_package(face_ds) and exercises the library contract end to end:
//
//   * init/process/deinit repeatability, failed init leaves no resources;
//   * configure() boundaries in the kSourceIndex domain: a result whose
//     source_index is at/after the boundary that reached the detector
//     reports the new revision;
//   * timing states: capture kUnavailable, consumer_wait measured,
//     landmark kNotApplicable on no-face frames, active = total -
//     consumer_wait when both are measured (observed active);
//   * deliver_frames returns owned RGBA pixels with stride and dimensions;
//   * the bounded per-frame state map stays within its entry cap;
//   * request_stop() -> kCancelled, and a later init() succeeds;
//   * PTS validity: stored only when finite, non-negative, strictly
//     increasing.
//
// Usage: ds_consumer VIDEO [CONFIG]   (CONFIG defaults to ./config.json)

#include <face/config.hpp>
#include <face/face.hpp>
#include <face_ds/face_ds.hpp>

#include <chrono>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::cerr << "FAIL: " << what << "\n";
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: ds_consumer VIDEO [CONFIG]\n";
    return 2;
  }
  const std::string video = argv[1];
  const std::string config_path = argc > 2 ? argv[2] : "";

  face::LoadResult loaded = face::LoadConfig(config_path);
  if (!loaded.ok) {
    std::cerr << "error: " << loaded.error << "\n";
    return 1;
  }
  face::Config config = std::move(loaded.config);
  config.source.video = video;
  config.source.has_camera = false;
  config.runtime.timing = true;
  config.runtime.deliver_frames = true;

  face_ds::FaceDs backend;

  // --- configure() before init() fails; request_stop() is remembered ---
  {
    const face::ConfigureResult cr = backend.configure({0.6f, 0.5f});
    check(!cr.ok, "configure() before init() must fail");
  }
  backend.request_stop();
  check(backend.stop_requested(), "request_stop() before init() is remembered");
  check(!backend.init(config), "init() after a remembered request_stop() fails");
  check(backend.last_error() == "cancelled",
        "cancelled init reports last_error() == \"cancelled\"");
  check(backend.init(config), "init() succeeds after a cancelled init");
  check(backend.last_error().empty(), "successful init clears last_error()");
  check(backend.init_ms() > 0.0, "init_ms() is positive (includes engine build)");

  // --- run frames ---
  std::optional<face::Result> held;
  std::vector<std::uint8_t> held_pixels;
  std::uint64_t expected_frame_index = 0;
  std::uint64_t last_source_index = 0;
  bool have_last_source = false;
  std::int64_t last_pts = -1;
  bool have_last_pts = false;
  std::uint32_t expected_revision = 0;
  long frames = 0, faces = 0, no_faces = 0;
  bool configured_mid_run = false;
  std::uint64_t configure_boundary = 0;

  while (true) {
    const face::Result result = backend.process();
    if (result.status == face::Status::kEndOfStream) break;
    if (result.status != face::Status::kOk) {
      check(false, "unexpected process() status: " + result.error);
      break;
    }
    check(result.has_frame, "kOk results carry a frame");
    check(result.frame_index == expected_frame_index,
          "frame_index is the returned-result ordinal");
    if (have_last_source) {
      check(result.source_index > last_source_index,
            "source_index (mux frame_num) increases");
    }
    last_source_index = result.source_index;
    have_last_source = true;
    check(result.width > 0 && result.height > 0, "processed size is set");
    // Before configure(), every result carries the initial revision. After
    // it, the pipeline runs ahead of the consumer: frames that reached the
    // detector before the publish may legitimately carry the old revision.
    // The documented claim is only for frames at/after the boundary.
    if (!configured_mid_run) {
      check(result.config_revision == expected_revision,
            "has_frame results carry the applied revision");
    }

    // Timing states.
    check(result.timing.capture.state == face::TimeState::kUnavailable,
          "DeepStream capture is kUnavailable");
    check(result.timing.total.state == face::TimeState::kMeasured,
          "DeepStream total is measured with timing on");
    check(result.timing.detect.state == face::TimeState::kMeasured,
          "DeepStream detect is measured");
    check(result.timing.consumer_wait.state == face::TimeState::kMeasured,
          "DeepStream consumer_wait is measured with timing on");
    if (result.timing.active.state == face::TimeState::kMeasured &&
        result.timing.total.state == face::TimeState::kMeasured &&
        result.timing.consumer_wait.state == face::TimeState::kMeasured) {
      const double expected_active =
          result.timing.total.ms - result.timing.consumer_wait.ms;
      check(result.timing.active.ms <= expected_active + 1e-6,
            "active = total - consumer_wait (observed active)");
    } else {
      check(false, "DeepStream active is measured");
    }
    if (result.face) {
      check(result.timing.landmark.state == face::TimeState::kMeasured,
            "landmark is measured on a face frame");
      ++faces;
    } else {
      check(result.timing.landmark.state == face::TimeState::kNotApplicable,
            "landmark is kNotApplicable on a no-face frame");
      ++no_faces;
    }

    // PTS validity rule.
    if (result.pts_ns >= 0) {
      check(!have_last_pts || result.pts_ns > last_pts,
            "stored PTS are strictly increasing");
      last_pts = result.pts_ns;
      have_last_pts = true;
    }

    // Delivered pixels: owned RGBA copy with stride and dimensions.
    check(result.frame.has_value(), "deliver_frames returns pixels");
    if (result.frame) {
      check(result.frame->format == face::PixelFormat::kRgba8, "RGBA delivery");
      check(result.frame->stride >= result.width * 4, "stride covers a row");
      check(result.frame->pixels.size() >=
                static_cast<size_t>(result.frame->stride) *
                        (result.height - 1) +
                static_cast<size_t>(result.width) * 4,
            "pixel buffer covers every row");
      if (frames == 0) {
        held = result;
        held_pixels = result.frame->pixels;
      }
      if (frames == 1 && held && held->frame) {
        check(held->frame->pixels == held_pixels,
              "delivered pixels outlive the next process() call");
        held.reset();
      }
    }

    // configure() mid-run: the boundary is recomputed from the latest
    // detector snapshot, which runs ahead of the consumer.
    if (!configured_mid_run && frames >= 2) {
      face::RuntimeConfig rc;
      rc.min_score = 0.6f;
      rc.nms_iou = 0.5f;
      const face::ConfigureResult cr = backend.configure(rc);
      check(cr.ok, "configure() mid-run succeeds");
      check(cr.domain == face::IdentityDomain::kSourceIndex,
            "DeepStream identity domain is kSourceIndex");
      configure_boundary = cr.first_affected_index;
      check(configure_boundary >= result.source_index + 1,
            "boundary is at/after last_snapshotted+1");
      expected_revision = cr.revision;
      configured_mid_run = true;

      face::RuntimeConfig bad;
      bad.min_score = 1.5f;
      bad.nms_iou = 0.5f;
      const face::ConfigureResult bad_cr = backend.configure(bad);
      check(!bad_cr.ok, "invalid configure() is rejected");
      check(bad_cr.revision == expected_revision,
            "invalid configure() leaves the revision untouched");
    }
    // Documented claim: a frame that reached the detector with
    // source_index >= boundary reports the new revision. Every result
    // consumed here has reached the detector before being returned.
    if (configured_mid_run && result.source_index >= configure_boundary) {
      check(result.config_revision == expected_revision,
            "no result at/after the boundary reports an older revision");
    }

    ++expected_frame_index;
    ++frames;
    if (frames >= 25) break;  // enough for the contract checks
  }

  check(frames >= 3, "processed frames");

  // --- bounded per-frame state map ---
  const face_ds::FrameStateStats stats = backend.frame_state_stats();
  check(stats.entries <=
            static_cast<std::uint64_t>(config.deepstream.inflight_max_entries),
        "per-frame state map stays within the entry cap");
  std::cout << "frames " << frames << " (faces " << faces << ", no-face "
            << no_faces << "); state map entries " << stats.entries
            << ", evictions " << stats.evictions << ", cap trims "
            << stats.cap_trims << "\n";

  // --- cancellation ---
  backend.request_stop();
  const face::Result cancelled = backend.process();
  check(cancelled.status == face::Status::kCancelled,
        "process() returns kCancelled after request_stop()");
  check(!cancelled.has_frame, "cancelled results carry no frame");

  // --- deinit is idempotent and resets the run ---
  backend.deinit();
  backend.deinit();
  check(!backend.initialized(), "deinit() clears initialized()");
  check(backend.init(config), "re-init after deinit() succeeds");
  const face::Result again = backend.process();
  check(again.status == face::Status::kOk && again.has_frame,
        "a fresh run processes frames");
  check(again.frame_index == 0, "frame ordinals restart after re-init");
  check(again.config_revision == 0, "config revision restarts after re-init");
  backend.deinit();

  // --- init() applies the configured thresholds, not the struct defaults ---
  // Fixture faces score at most ~0.87, so a 0.95 threshold must produce an
  // explicit no-face result. Before the fix the detector used the built-in
  // 0.7 default and returned a face here.
  {
    face::Config strict = config;
    strict.face.min_score = 0.95f;
    strict.face.nms_iou = 0.5f;
    face_ds::FaceDs strict_backend;
    check(strict_backend.init(strict), "init() with a strict min_score");
    const face::Result first = strict_backend.process();
    check(first.status == face::Status::kOk && first.has_frame,
          "strict-threshold run returns a frame");
    check(!first.face,
          "init() applies face.min_score (fixture scores are below 0.95)");
    check(first.config_revision == 0, "a fresh init() starts at revision 0");
    strict_backend.deinit();
  }

  // --- failed init leaves no resources; a later init succeeds ---
  {
    face::Config broken = config;
    broken.source.video = "/nonexistent/video.mp4";
    face_ds::FaceDs other;
    check(!other.init(broken), "init() fails for a missing video");
    check(!other.last_error().empty(), "failed init sets last_error()");
    check(!other.initialized(), "failed init leaves initialized() false");
    check(other.init(config), "init() succeeds after a failed init");
    other.deinit();
  }

  // --- camera sources are rejected with a clear message ---
  {
    face::Config cam_config = config;
    cam_config.source.video.clear();
    cam_config.source.has_camera = true;
    cam_config.source.camera = 0;
    face_ds::FaceDs cam_backend;
    check(!cam_backend.init(cam_config), "camera-only init fails");
    check(cam_backend.last_error().find("camera") != std::string::npos,
          "camera rejection mentions camera sources");
  }

  if (g_failures == 0) {
    std::cout << "ds_consumer: PASS (" << g_checks << " checks)\n";
    return 0;
  }
  std::cerr << "ds_consumer: FAIL (" << g_failures << " of " << g_checks
            << ")\n";
  return 1;
}
