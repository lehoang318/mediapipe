#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>

namespace face_ds {
namespace detail {

// Pre-mux PTS capture. Buffers arriving at the mux sink pad always push one
// entry: their valid PTS, or -1 when the buffer carries none. Each frame
// observed at the mux src pad pops one entry, so a missing timestamp yields
// pts_ns = -1 for that frame instead of shifting every later timestamp.
// With batch-size=1 and a single source, sink order and frame order are 1:1.
// The queue is bounded so a stalled consumer cannot grow it without limit.
class PtsTracker {
 public:
  void Push(std::int64_t pts_ns);
  std::optional<std::int64_t> Pop();
  void Clear();
  void set_capacity(std::size_t cap) { cap_ = cap; }

 private:
  std::deque<std::int64_t> queue_;
  std::size_t cap_ = 4096;
};

// Strictly-increasing PTS rule: a timestamp is stored only when it is
// non-negative and strictly greater than the previously stored one. Returns
// the value to expose (-1 when rejected) and updates the run state.
std::int64_t ApplyPtsRule(std::int64_t raw_pts_ns, std::int64_t* last_pts_ns,
                          bool* have_last);

}  // namespace detail
}  // namespace face_ds
