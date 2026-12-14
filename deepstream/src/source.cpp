#include "source.h"

#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <linux/videodev2.h>

#include <cerrno>
#include <climits>
#include <cstring>

namespace face_ds {
namespace detail {
namespace {
// Maps the V4L2 raw pixel formats GStreamer in the DS image knows about to
// their GStreamer name. Anything else (compressed formats, Bayer, ...)
// returns an empty string: the capsfilter then constrains only
// geometry/framerate and the pipeline negotiates the rest. Note that this
// GStreamer build has no Bayer formats (gst_video_format_from_string("RGGB")
// is UNKNOWN), so naming them here would make gst_parse_launch fail.
std::string RawFormatToGst(std::uint32_t fourcc) {
  switch (fourcc) {
    case v4l2_fourcc('Y', 'U', 'Y', 'V'): return "YUY2";
    case v4l2_fourcc('U', 'Y', 'V', 'Y'): return "UYVY";
    case v4l2_fourcc('N', 'V', '1', '2'): return "NV12";
    case v4l2_fourcc('N', 'V', '2', '1'): return "NV21";
    case v4l2_fourcc('N', 'V', '1', '6'): return "NV16";
    case v4l2_fourcc('N', 'V', '6', '1'): return "NV61";
    case v4l2_fourcc('R', 'G', 'B', '3'): return "RGB";
    case v4l2_fourcc('B', 'G', 'R', '3'): return "BGR";
    default: return "";
  }
}

}  // namespace

void PtsTracker::Push(std::int64_t pts_ns) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (queue_.size() >= cap_) queue_.pop_front();  // bounded: drop the oldest
  queue_.push_back(pts_ns);
}

std::optional<std::int64_t> PtsTracker::Pop() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (queue_.empty()) return std::nullopt;
  const std::int64_t value = queue_.front();
  queue_.pop_front();
  return value;
}

void PtsTracker::Clear() {
  std::lock_guard<std::mutex> lock(mutex_);
  queue_.clear();
}

void PtsTracker::set_capacity(std::size_t cap) {
  std::lock_guard<std::mutex> lock(mutex_);
  cap_ = cap;
}

std::int64_t ApplyPtsRule(std::int64_t raw_pts_ns, std::int64_t* last_pts_ns,
                          bool* have_last) {
  if (raw_pts_ns < 0) return -1;
  if (*have_last && raw_pts_ns <= *last_pts_ns) return -1;
  *last_pts_ns = raw_pts_ns;
  *have_last = true;
  return raw_pts_ns;
}

bool ProbeCamera(int index, CameraProbe* probe, std::string* error) {
  const std::string path = "/dev/video" + std::to_string(index);
  int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK);
  if (fd < 0) {
    *error = "cannot open " + path + ": " + std::strerror(errno);
    return false;
  }
  // Close on every return path.
  struct Closer {
    int* fd;
    ~Closer() { ::close(*fd); }
  } closer{&fd};

  struct v4l2_capability cap {};
  if (::ioctl(fd, VIDIOC_QUERYCAP, &cap) != 0) {
    *error = "cannot query " + path + ": " + std::strerror(errno);
    return false;
  }
  // Per the V4L2 spec, device_caps describes this node when the driver
  // reports per-device capabilities; capabilities is the union for the whole
  // device (a UVC camera also exposes a metadata node).
  const std::uint32_t caps =
      (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps
                                               : cap.capabilities;
  if (!(caps & V4L2_CAP_VIDEO_CAPTURE)) {
    *error = path + " is not a video capture device";
    return false;
  }
  if (!(caps & V4L2_CAP_STREAMING)) {
    *error = path + " does not support streaming capture";
    return false;
  }

  // Best-effort format query: the current device format constrains the
  // capsfilter; a failure leaves the constraints out.
  struct v4l2_format fmt {};
  fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  if (::ioctl(fd, VIDIOC_G_FMT, &fmt) == 0 && fmt.fmt.pix.width > 0 &&
      fmt.fmt.pix.height > 0) {
    probe->width = fmt.fmt.pix.width;
    probe->height = fmt.fmt.pix.height;
    probe->format = RawFormatToGst(fmt.fmt.pix.pixelformat);
  }

  // Best-effort current frame rate: using the rate the device already runs
  // at avoids a capsfilter that the device cannot satisfy. Devices without
  // V4L2_CAP_TIMEPERFRAME (or without G_PARM) report 0 and the caller falls
  // back to source.camera_fps.
  struct v4l2_streamparm parm {};
  parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  if (::ioctl(fd, VIDIOC_G_PARM, &parm) == 0 &&
      (parm.parm.capture.capability & V4L2_CAP_TIMEPERFRAME) &&
      parm.parm.capture.timeperframe.numerator > 0 &&
      parm.parm.capture.timeperframe.denominator > 0) {
    const auto numerator = parm.parm.capture.timeperframe.numerator;
    const auto denominator = parm.parm.capture.timeperframe.denominator;
    const double rate = static_cast<double>(denominator) /
                        static_cast<double>(numerator);
    // Keep only a representable, plausible rate; anything else leaves the
    // probe fields at zero so the caller uses source.camera_fps.
    if (numerator <= INT_MAX && denominator <= INT_MAX &&
        rate >= 1.0 && rate <= 240.0) {
      // V4L2 stores the frame interval (e.g. 1001/30000 for 29.97 fps);
      // expose the rate rational (30000/1001) for the GStreamer capsfilter.
      probe->fps_numerator = static_cast<int>(denominator);
      probe->fps_denominator = static_cast<int>(numerator);
      probe->fps = rate;
    }
  }
  return true;
}

}  // namespace detail
}  // namespace face_ds
