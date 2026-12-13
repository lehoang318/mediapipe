#pragma once

#include <string>
#include <vector>

namespace face {

// Tri-state availability for one timing field. Nothing ever defaults to a
// measured 0.0: kMeasured means the interval was timed, kUnavailable means
// the backend cannot separate or measure it, and kNotApplicable means the
// stage did not run for this frame (e.g. the landmarker on a no-face frame,
// consumer_wait for ONNX Runtime).
enum class TimeState {
  kMeasured,
  kUnavailable,
  kNotApplicable,
};

struct StageTime {
  TimeState state = TimeState::kUnavailable;
  double ms = 0.0;
};

struct NamedTime {
  std::string name;
  StageTime value;
};

// Per-frame wall-clock stage timings in milliseconds. Populated only when
// runtime.timing is enabled (core fields) and runtime.debug_timing is enabled
// (the debug list). All values are wall-clock, not GPU kernel times.
//
// Span definitions per backend:
//   ONNX Runtime: total = source read start -> result return;
//                 capture = the source read;
//                 active = total - capture (both measured).
//   DeepStream:   total = mux output -> result return;
//                 capture = kUnavailable (decode/demux happen before the
//                 observed span);
//                 active = total - consumer_wait, the *observed* active
//                 latency: it excludes appsink wait but still includes
//                 upstream backpressure when bounded queues fill.
struct FrameTiming {
  StageTime capture;
  StageTime detect;
  StageTime landmark;
  StageTime consumer_wait;
  StageTime active;
  StageTime total;
  std::vector<NamedTime> debug;
};

}  // namespace face
