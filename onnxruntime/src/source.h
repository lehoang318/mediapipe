#pragma once

#include <face/config.hpp>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include <cstdint>
#include <memory>
#include <string>

namespace face_ort {
namespace detail {

enum class ReadStatus {
  kOk,
  kEndOfFile,  // video source reached its end (a failed file read is EOF)
  kError,      // camera/device error; error is set
};

// Frame source abstraction mirroring faceframework/sources.py. Read() fills
// `frame` with the BGR pixels and, when available, `pts_ns` with the source
// presentation timestamp (raw, before the library's validity rules).
class Source {
 public:
  virtual ~Source() = default;
  virtual ReadStatus Read(cv::Mat& frame, std::int64_t* pts_ns) = 0;
  virtual double fps() const = 0;
  virtual std::string describe() const = 0;
  virtual void Release() = 0;
  // Camera reads are not interruptible and a failed read is a device error,
  // not end-of-stream.
  virtual bool is_camera() const = 0;
};

// Opens the configured source. `error` receives a device/open message.
// A camera setting takes priority over a video setting (matching the legacy
// CLI behavior).
std::unique_ptr<Source> OpenSource(const face::SourceConfig& source,
                                   std::string* error);

}  // namespace detail
}  // namespace face_ort
