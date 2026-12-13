#include "source.h"

namespace face_ds {
namespace detail {

void PtsTracker::Push(std::int64_t pts_ns) {
  if (queue_.size() >= cap_) queue_.pop_front();  // bounded: drop the oldest
  queue_.push_back(pts_ns);
}

std::optional<std::int64_t> PtsTracker::Pop() {
  if (queue_.empty()) return std::nullopt;
  const std::int64_t value = queue_.front();
  queue_.pop_front();
  return value;
}

void PtsTracker::Clear() { queue_.clear(); }

std::int64_t ApplyPtsRule(std::int64_t raw_pts_ns, std::int64_t* last_pts_ns,
                          bool* have_last) {
  if (raw_pts_ns < 0) return -1;
  if (*have_last && raw_pts_ns <= *last_pts_ns) return -1;
  *last_pts_ns = raw_pts_ns;
  *have_last = true;
  return raw_pts_ns;
}

}  // namespace detail
}  // namespace face_ds
