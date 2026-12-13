#pragma once

#include <face/timing.hpp>

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace face {

enum class Status {
  kOk,           // a frame was processed; face is empty when none was found
  kEndOfStream,  // the source ended (video EOF); no frame
  kCancelled,    // request_stop() was observed; no frame
  kError,        // pipeline/source/inference failed; error is set
};

enum class PixelFormat {
  kBgr8,   // ONNX Runtime delivered frames (OpenCV BGR)
  kBgra8,  // reserved
  kRgba8,  // DeepStream delivered frames (appsink system memory)
};

// Delivered pixels. Present on a Result only when runtime.deliver_frames is
// enabled. The buffer is owned by the Result and stays valid after the next
// process() call; backends never alias a reusable capture buffer.
struct Frame {
  int stride = 0;  // bytes per row
  PixelFormat format = PixelFormat::kBgr8;
  std::vector<std::uint8_t> pixels;
};

struct Point2f {
  float x = 0.0f;
  float y = 0.0f;
};

struct Point3f {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

// The biggest face and its 478 landmarks. Coordinates are pixels in the
// processed frame (Result::width x Result::height). z uses the same scale as
// x/y and is relative to the landmark ROI, matching the reference pipelines.
struct Face {
  float score = 0.0f;     // detector confidence
  float presence = 0.0f;  // sigmoid of the landmarker presence logit
  std::array<float, 4> box{0.0f, 0.0f, 0.0f, 0.0f};  // x, y, w, h (detector box)
  std::vector<Point2f> keypoints;   // six detector keypoints (pixels)
  std::vector<Point3f> landmarks;   // 478 points
};

// One process() outcome. Identity rules:
//
// - frame_index advances for every frame-bearing result (has_frame), whether
//   kOk or a frame-local error; it is the returned-result ordinal.
// - source_index is the source-stage ordinal: the OpenCV read ordinal for
//   ONNX Runtime (incremented only after a successful read), the
//   NvDsFrameMeta::frame_num observed on the mux buffer for DeepStream.
// - pts_ns is the source presentation timestamp in nanoseconds, -1 when
//   unavailable. A timestamp is stored only when it is finite, non-negative
//   and strictly greater than the previously stored timestamp; repeated,
//   decreasing or missing timestamps produce -1 for that frame.
// - Terminal results (kEndOfStream, kCancelled, pre-frame errors) set
//   has_frame = false. Their config_revision is the revision published when
//   the result was produced, but revision boundary checks apply only to
//   has_frame results.
// - width/height are the pixels actually processed (source size for ONNX
//   Runtime, mux output size for DeepStream).
struct Result {
  Status status = Status::kOk;
  bool has_frame = false;
  std::uint64_t frame_index = 0;
  std::uint64_t source_index = 0;
  std::int64_t pts_ns = -1;
  int width = 0;
  int height = 0;
  std::uint32_t config_revision = 0;
  std::optional<Face> face;
  std::string error;
  FrameTiming timing;
  std::optional<Frame> frame;
};

// Runtime-adjustable detection parameters (configure()).
struct RuntimeConfig {
  float min_score = 0.7f;
  float nms_iou = 0.5f;
};

// Configuration identity domain. ONNX Runtime publishes boundaries against
// the returned-result ordinal (kFrameIndex); DeepStream publishes them
// against the mux input ordinal (kSourceIndex).
enum class IdentityDomain {
  kFrameIndex,
  kSourceIndex,
};

// Result of configure(). first_affected_index is a per-call lower bound in
// the backend's identity domain: frames at or beyond it observe the new
// revision when they snapshot the configuration. Consecutive updates
// recompute the boundary from the latest snapshot; a later call may
// supersede an earlier boundary. Invalid updates leave the revision and
// configuration untouched (ok = false).
struct ConfigureResult {
  bool ok = false;
  std::string error;
  std::uint32_t revision = 0;
  IdentityDomain domain = IdentityDomain::kFrameIndex;
  std::uint64_t first_affected_index = 0;
};

}  // namespace face
