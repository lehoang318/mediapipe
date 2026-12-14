#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>

namespace face_ds {
namespace detail {

// Pre-mux PTS capture. Buffers arriving at the mux sink pad always push one
// entry: their valid PTS, or -1 when the buffer carries none. Each frame
// observed at the mux src pad pops one entry, so a missing timestamp yields
// pts_ns = -1 for that frame instead of shifting every later timestamp.
// With batch-size=1 and a single source, sink order and frame order are 1:1.
// The queue is bounded so a stalled consumer cannot grow it without limit.
//
// GStreamer runs the mux sink and src pads on different streaming threads, so
// every access is serialized here. The probes are also removed during
// teardown while a streaming thread may still be delivering.
class PtsTracker {
 public:
  void Push(std::int64_t pts_ns);
  std::optional<std::int64_t> Pop();
  void Clear();
  void set_capacity(std::size_t cap);

 private:
  mutable std::mutex mutex_;
  std::deque<std::int64_t> queue_;
  std::size_t cap_ = 4096;
};

// Strictly-increasing PTS rule: a timestamp is stored only when it is
// non-negative and strictly greater than the previously stored one. Returns
// the value to expose (-1 when rejected) and updates the run state.
std::int64_t ApplyPtsRule(std::int64_t raw_pts_ns, std::int64_t* last_pts_ns,
                          bool* have_last);

// V4L2 camera probe for the live-source pipeline branch. Queries the device
// without starting a stream: capabilities (must be a streaming video capture
// device), then the current format and frame rate as a best effort.
// width/height stay 0, format stays empty and fps stays 0 when the queries
// fail; the caller then omits those constraints from the capsfilter and lets
// the pipeline negotiate (fps falls back to source.camera_fps).
struct CameraProbe {
  int width = 0;
  int height = 0;
  // GStreamer name of the probed pixel format (e.g. "YUY2"), empty when the
  // format is unknown or not one the pipeline can constrain.
  std::string format;
  // Current capture rate from VIDIOC_G_PARM; 0 when the device does not
  // report one. The caller prefers this over the configured rate so a device
  // that cannot produce exactly source.camera_fps still negotiates.
  // fps_numerator/fps_denominator keep the exact frame-rate rational (e.g.
  // 30000/1001) so a fractional-rate camera does not get a rounded 30/1
  // capsfilter it cannot satisfy. They are inverted from V4L2's
  // timeperframe (interval numerator/denominator) on purpose.
  double fps = 0.0;
  int fps_numerator = 0;
  int fps_denominator = 0;
};

// Returns false and sets *error when the device cannot be opened or is not a
// streaming video capture device. Format and frame rate are best effort.
// The device path is /dev/video<index>.
bool ProbeCamera(int index, CameraProbe* probe, std::string* error);

}  // namespace detail
}  // namespace face_ds
