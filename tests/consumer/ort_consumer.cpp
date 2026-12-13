// ONNX Runtime consumer test: builds against the installed prefix via
// find_package(face_ort) and exercises the library contract end to end:
//
//   * init/process/deinit repeatability, failed init leaves no resources;
//   * configure() boundaries in the kFrameIndex domain, invalid updates
//     leave the revision untouched, every has_frame result carries the
//     applied revision;
//   * timing states: consumer_wait kNotApplicable, landmark kNotApplicable
//     on no-face frames, active <= total when both are measured;
//   * deliver_frames returns owned pixels that outlive the next process();
//   * request_stop() -> kCancelled, and a later init() succeeds;
//   * PTS validity: stored only when finite, non-negative, strictly
//     increasing.
//
// Usage: ort_consumer VIDEO [CONFIG]   (CONFIG defaults to ./config.json)

#include <face/config.hpp>
#include <face/face.hpp>
#include <face_ort/face_ort.hpp>

#include <chrono>
#include <cstdint>
#include <cstring>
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

std::string state_name(face::TimeState state) {
  switch (state) {
    case face::TimeState::kMeasured: return "measured";
    case face::TimeState::kUnavailable: return "unavailable";
    case face::TimeState::kNotApplicable: return "not_applicable";
  }
  return "?";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: ort_consumer VIDEO [CONFIG]\n";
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

  face_ort::FaceOrt backend;

  // --- configure() before init() fails; request_stop() is remembered ---
  {
    face::ConfigureResult cr = backend.configure({0.6f, 0.5f});
    check(!cr.ok, "configure() before init() must fail");
  }
  backend.request_stop();
  check(backend.stop_requested(), "request_stop() before init() is remembered");
  check(!backend.init(config), "init() after a remembered request_stop() fails");
  check(backend.last_error() == "cancelled",
        "cancelled init reports last_error() == \"cancelled\"");
  // A later init() must succeed (the flag was consumed).
  check(backend.init(config), "init() succeeds after a cancelled init");
  check(backend.last_error().empty(), "successful init clears last_error()");
  check(backend.init_ms() > 0.0, "init_ms() is positive");
  check(!backend.provider_description().empty(), "provider description is set");

  // --- run frames ---
  // Ownership check: hold the first frame's Result (with its delivered
  // pixels) while the backend processes the next one; the buffer must stay
  // valid and unchanged.
  std::optional<face::Result> held;
  std::vector<std::uint8_t> held_pixels;
  std::uint64_t expected_frame_index = 0;
  std::uint64_t expected_source_index = 0;
  std::int64_t last_pts = -1;
  bool have_last_pts = false;
  std::uint32_t expected_revision = 0;  // initial config revision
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
    check(result.source_index == expected_source_index,
          "source_index is the OpenCV read ordinal");
    check(result.width > 0 && result.height > 0, "processed size is set");
    check(result.config_revision == expected_revision,
          "has_frame results carry the applied revision");

    // Timing states.
    check(result.timing.consumer_wait.state == face::TimeState::kNotApplicable,
          "ORT consumer_wait is kNotApplicable");
    check(result.timing.capture.state == face::TimeState::kMeasured,
          "ORT capture is measured with timing on");
    check(result.timing.total.state == face::TimeState::kMeasured,
          "ORT total is measured with timing on");
    check(result.timing.detect.state == face::TimeState::kMeasured,
          "ORT detect is measured");
    if (result.face) {
      check(result.timing.landmark.state == face::TimeState::kMeasured,
            "landmark is measured on a face frame");
      ++faces;
    } else {
      check(result.timing.landmark.state == face::TimeState::kNotApplicable,
            "landmark is kNotApplicable on a no-face frame");
      ++no_faces;
    }
    if (result.timing.active.state == face::TimeState::kMeasured &&
        result.timing.total.state == face::TimeState::kMeasured) {
      check(result.timing.active.ms <= result.timing.total.ms + 1e-9,
            "active <= total");
    } else {
      check(false, "ORT active/total are measured with timing on");
    }

    // PTS validity rule.
    if (result.pts_ns >= 0) {
      check(!have_last_pts || result.pts_ns > last_pts,
            "stored PTS are strictly increasing");
      last_pts = result.pts_ns;
      have_last_pts = true;
    }

    // Delivered pixels.
    check(result.frame.has_value(), "deliver_frames returns pixels");
    if (result.frame) {
      check(result.frame->format == face::PixelFormat::kBgr8, "BGR delivery");
      check(result.frame->stride >= result.width * 3, "stride covers a row");
      check(result.frame->pixels.size() ==
                static_cast<size_t>(result.frame->stride) * result.height,
            "pixel buffer covers every row");
      if (frames == 0) {
        held = result;  // keep frame 0's owned buffer across the next call
        held_pixels = result.frame->pixels;
      }
      if (frames == 1 && held && held->frame) {
        check(held->frame->pixels == held_pixels,
              "delivered pixels outlive the next process() call");
        held.reset();
      }
    }

    // configure() mid-run: boundary must account for the in-flight/last
    // returned frame, and later results must carry the new revision.
    if (!configured_mid_run && frames >= 2) {
      face::RuntimeConfig rc;
      rc.min_score = 0.6f;
      rc.nms_iou = 0.5f;
      const face::ConfigureResult cr = backend.configure(rc);
      check(cr.ok, "configure() mid-run succeeds");
      check(cr.domain == face::IdentityDomain::kFrameIndex,
            "ORT identity domain is kFrameIndex");
      configure_boundary = cr.first_affected_index;
      check(configure_boundary == result.frame_index + 1,
            "boundary is last_returned+1 between frames");
      expected_revision = cr.revision;
      configured_mid_run = true;

      // Invalid update: rejected, revision untouched.
      face::RuntimeConfig bad;
      bad.min_score = 1.5f;
      bad.nms_iou = 0.5f;
      const face::ConfigureResult bad_cr = backend.configure(bad);
      check(!bad_cr.ok, "invalid configure() is rejected");
      check(bad_cr.revision == expected_revision,
            "invalid configure() leaves the revision untouched");
      face::RuntimeConfig neg;
      neg.min_score = 0.6f;
      neg.nms_iou = -0.1f;
      check(!backend.configure(neg).ok, "negative nms_iou is rejected");
    }
    // Boundary rule for later frames.
    if (configured_mid_run) {
      check(result.frame_index < configure_boundary ||
                result.config_revision == expected_revision,
            "no result at/after the boundary reports an older revision");
    }

    ++expected_frame_index;
    ++expected_source_index;
    ++frames;
    if (frames >= 25) break;  // enough for the contract checks
  }

  check(frames >= 3, "processed frames");

  std::cout << "frames " << frames << " (faces " << faces << ", no-face "
            << no_faces << ")\n";

  // --- cancellation ---
  backend.request_stop();
  check(backend.stop_requested(), "stop flag is set");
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
  backend.deinit();

  // --- failed init leaves no resources; a later init succeeds ---
  {
    face::Config broken = config;
    broken.source.video = "/nonexistent/video.mp4";
    face_ort::FaceOrt other;
    check(!other.init(broken), "init() fails for a missing video");
    check(!other.last_error().empty(), "failed init sets last_error()");
    check(!other.initialized(), "failed init leaves initialized() false");
    check(other.init(config), "init() succeeds after a failed init");
    other.deinit();
  }

  if (g_failures == 0) {
    std::cout << "ort_consumer: PASS (" << g_checks << " checks)\n";
    return 0;
  }
  std::cerr << "ort_consumer: FAIL (" << g_failures << " of " << g_checks
            << ")\n";
  return 1;
}
