#pragma once

// face::eval_fifo — the bounded statistics collector shared by the eval
// runners (eval/runners/) and, from iteration 3 on, the GTK example.
//
// Contract (mirrored by eval/collector.py for the Python runners):
//
//   collector.begin_phase(face_eval::Phase::kWarmup);
//   collector.add(result.timing, result.frame_index);   // warm-up frames
//   collector.begin_phase(face_eval::Phase::kSteady);   // clears steady storage
//   collector.add(result.timing, result.frame_index);   // steady frames
//   face_eval::Summary s = collector.summary();
//
// One FIFO of at most `capacity` records (default 1024) per phase; insertion
// evicts the oldest record. Warm-up has its own FIFO with the same cap, is
// summarized separately, and the runner clears/resets it by calling
// begin_phase(kSteady) before the first steady frame. If more records were
// added to a phase than the cap, `truncated` is true and the summary covers
// the last `capacity` records — it never claims to cover more.
//
// Latency percentiles come from the FIFO (nearest-rank, like the old
// tools/cli_stats.h). Throughput comes from the full steady-state wall-clock
// span the runner records with set_steady_wall_ms(); the collector adds no
// wall-clock timing of its own.
//
// Fields are tri-state per record (face::TimeState). A field with no measured
// record reports its availability state (unavailable / not_applicable), never
// a fabricated zero. This header is tool-side: nothing in common/, backends/onnxruntime/
// or backends/deepstream/ links it.

#include <face/face.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <deque>
#include <iomanip>
#include <ios>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

namespace face_eval {

enum class Phase {
  kWarmup,
  kSteady,
};

// The core face::FrameTiming fields, in report order. "overall" (the
// MediaPipe-only single-call latency) exists in the Python collector only.
// (A plain struct, not std::pair: GCC 13 rejects brace-initialized pairs in
// an aggregate std::array with "too many initializers".)
using StageTimeMember = face::StageTime face::FrameTiming::*;
struct FieldEntry {
  std::string_view name;
  StageTimeMember member;
};
inline constexpr std::array<FieldEntry, 6> kFields = {
    FieldEntry{"capture", &face::FrameTiming::capture},
    FieldEntry{"detect", &face::FrameTiming::detect},
    FieldEntry{"landmark", &face::FrameTiming::landmark},
    FieldEntry{"consumer_wait", &face::FrameTiming::consumer_wait},
    FieldEntry{"active", &face::FrameTiming::active},
    FieldEntry{"total", &face::FrameTiming::total},
};

struct FieldSummary {
  std::size_t measured = 0;
  std::size_t unavailable = 0;
  std::size_t not_applicable = 0;
  double min = 0.0;
  double mean = 0.0;
  double p50 = 0.0;
  double p95 = 0.0;
  double max = 0.0;

  // Availability label for reports/JSON. Never "measured" without samples.
  std::string_view state() const {
    if (measured > 0) return "measured";
    if (unavailable > 0) return "unavailable";
    if (not_applicable > 0) return "not_applicable";
    return "no_data";
  }
};

struct PhaseSummary {
  std::size_t retained = 0;       // records held in the FIFO right now
  std::uint64_t total_added = 0;  // records added to this phase (all of them)
  bool truncated = false;         // total_added exceeded the capacity
  std::uint64_t first_frame = 0;  // frame_index label of the retained window
  std::uint64_t last_frame = 0;
  bool has_frames = false;
};

struct Summary {
  std::size_t capacity = 0;
  PhaseSummary warmup;
  PhaseSummary steady;
  std::array<FieldSummary, kFields.size()> warmup_fields;
  std::array<FieldSummary, kFields.size()> steady_fields;
  double steady_wall_ms = 0.0;
  bool steady_wall_valid = false;
  // Steady throughput: total steady records / full steady wall span.
  double steady_throughput_fps() const {
    if (!steady_wall_valid || steady_wall_ms <= 0.0) return 0.0;
    return static_cast<double>(steady.total_added) * 1000.0 / steady_wall_ms;
  }
};

namespace detail {

// Nearest-rank percentile over a sorted sample (same rule as the retired
// tools/cli_stats.h): rank = ceil(fraction * n), clamped to the last element.
inline double percentile(std::vector<double> sorted, double fraction) {
  if (sorted.empty()) return 0.0;
  const std::size_t rank = static_cast<std::size_t>(
      std::ceil(fraction * static_cast<double>(sorted.size())));
  const std::size_t index = rank == 0 ? 0 : std::min(rank - 1, sorted.size() - 1);
  return sorted[index];
}

inline FieldSummary summarize_field(const std::vector<double>& samples,
                                    std::size_t unavailable,
                                    std::size_t not_applicable) {
  FieldSummary summary;
  summary.unavailable = unavailable;
  summary.not_applicable = not_applicable;
  if (samples.empty()) return summary;
  summary.measured = samples.size();
  double sum = 0.0;
  for (double value : samples) sum += value;
  summary.mean = sum / static_cast<double>(samples.size());
  std::vector<double> sorted = samples;
  std::sort(sorted.begin(), sorted.end());
  summary.min = sorted.front();
  summary.p50 = percentile(sorted, 0.50);
  summary.p95 = percentile(sorted, 0.95);
  summary.max = sorted.back();
  return summary;
}

}  // namespace detail

class Collector {
 public:
  explicit Collector(std::size_t capacity = 1024) : capacity_(capacity) {
    begin_phase(Phase::kWarmup);
  }

  // Resets the storage of `phase` (both counters, the window labels and the
  // FIFO). Calling begin_phase(kSteady) is what separates warm-up from steady
  // state: warm-up records stay out of the steady window and vice versa.
  void begin_phase(Phase phase) {
    current_phase_ = phase;
    if (phase == Phase::kWarmup) {
      warmup_.clear();
      warmup_added_ = 0;
      warmup_truncated_ = false;
    } else {
      steady_.clear();
      steady_added_ = 0;
      steady_truncated_ = false;
      steady_wall_ms_ = 0.0;
      steady_wall_valid_ = false;
    }
  }

  // Records one frame's timing into the current phase. Evicts the oldest
  // record when the phase FIFO is at capacity (truncated = true).
  void add(const face::FrameTiming& timing, std::uint64_t frame_index) {
    auto& fifo = (current_phase_ == Phase::kWarmup) ? warmup_ : steady_;
    auto& added = (current_phase_ == Phase::kWarmup) ? warmup_added_
                                                     : steady_added_;
    auto& truncated =
        (current_phase_ == Phase::kWarmup) ? warmup_truncated_ : steady_truncated_;
    fifo.push_back(Record{timing, frame_index});
    ++added;
    if (fifo.size() > capacity_) {
      fifo.pop_front();
      truncated = true;
    }
  }

  // The full steady-state wall-clock span in milliseconds (measured by the
  // runner around the steady loop, excluding accuracy serialization).
  // Throughput is derived from it; without a valid span no fps is reported.
  void set_steady_wall_ms(double ms) {
    steady_wall_ms_ = ms;
    steady_wall_valid_ = ms > 0.0 && std::isfinite(ms);
  }

  std::size_t capacity() const { return capacity_; }
  Phase current_phase() const { return current_phase_; }

  Summary summary() const {
    Summary summary;
    summary.capacity = capacity_;
    summary.warmup = phase_summary(warmup_, warmup_added_, warmup_truncated_);
    summary.steady = phase_summary(steady_, steady_added_, steady_truncated_);
    summary.warmup_fields = fields(warmup_);
    summary.steady_fields = fields(steady_);
    summary.steady_wall_ms = steady_wall_ms_;
    summary.steady_wall_valid = steady_wall_valid_;
    return summary;
  }

 private:
  struct Record {
    face::FrameTiming timing;
    std::uint64_t frame_index;
  };

  static PhaseSummary phase_summary(const std::deque<Record>& fifo,
                                    std::uint64_t added, bool truncated) {
    PhaseSummary summary;
    summary.retained = fifo.size();
    summary.total_added = added;
    summary.truncated = truncated;
    summary.has_frames = !fifo.empty();
    if (!fifo.empty()) {
      summary.first_frame = fifo.front().frame_index;
      summary.last_frame = fifo.back().frame_index;
    }
    return summary;
  }

  std::array<FieldSummary, kFields.size()> fields(
      const std::deque<Record>& fifo) const {
    std::array<FieldSummary, kFields.size()> out;
    for (std::size_t f = 0; f < kFields.size(); ++f) {
      std::vector<double> samples;
      samples.reserve(fifo.size());
      std::size_t unavailable = 0;
      std::size_t not_applicable = 0;
      for (const Record& record : fifo) {
        const face::StageTime& time = record.timing.*(kFields[f].member);
        switch (time.state) {
          case face::TimeState::kMeasured:
            samples.push_back(time.ms);
            break;
          case face::TimeState::kUnavailable:
            ++unavailable;
            break;
          case face::TimeState::kNotApplicable:
            ++not_applicable;
            break;
        }
      }
      out[f] = detail::summarize_field(samples, unavailable, not_applicable);
    }
    return out;
  }

  std::size_t capacity_;
  Phase current_phase_ = Phase::kWarmup;
  std::deque<Record> warmup_;
  std::deque<Record> steady_;
  std::uint64_t warmup_added_ = 0;
  std::uint64_t steady_added_ = 0;
  bool warmup_truncated_ = false;
  bool steady_truncated_ = false;
  double steady_wall_ms_ = 0.0;
  bool steady_wall_valid_ = false;
};

// --- JSON serialization (schema shared with eval/collector.py) ------------

inline void write_field_json(std::ostream& os, std::string_view name,
                             const FieldSummary& field) {
  os << "\"" << name << "\":{\"state\":\"" << field.state()
     << "\",\"count\":" << field.measured
     << ",\"unavailable\":" << field.unavailable
     << ",\"not_applicable\":" << field.not_applicable;
  if (field.measured > 0) {
    os << ",\"min\":" << field.min << ",\"mean\":" << field.mean
       << ",\"p50\":" << field.p50 << ",\"p95\":" << field.p95
       << ",\"max\":" << field.max;
  }
  os << "}";
}

inline void write_phase_json(std::ostream& os, const char* key,
                             const PhaseSummary& phase,
                             const std::array<FieldSummary,
                                              kFields.size()>& fields) {
  os << "\"" << key << "\":{\"retained\":" << phase.retained
     << ",\"total_added\":" << phase.total_added
     << ",\"truncated\":" << (phase.truncated ? "true" : "false")
     << ",\"first_frame\":" << phase.first_frame
     << ",\"last_frame\":" << phase.last_frame
     << ",\"has_frames\":" << (phase.has_frames ? "true" : "false")
     << ",\"fields\":{";
  for (std::size_t f = 0; f < fields.size(); ++f) {
    if (f) os << ",";
    write_field_json(os, kFields[f].name, fields[f]);
  }
  os << "}}";
}

// Writes the collector summary object. Callers add approach/init_ms/notes
// around it. Set the stream precision (e.g. << std::setprecision(6)) first.
inline void write_summary_json(std::ostream& os, const Summary& summary) {
  os << "{\"capacity\":" << summary.capacity << ",";
  write_phase_json(os, "warmup", summary.warmup, summary.warmup_fields);
  os << ",";
  write_phase_json(os, "steady", summary.steady, summary.steady_fields);
  os << ",\"steady_wall_ms\":" << (summary.steady_wall_valid ? summary.steady_wall_ms : -1.0)
     << ",\"steady_wall_valid\":" << (summary.steady_wall_valid ? "true" : "false")
     << ",\"steady_throughput_fps\":" << summary.steady_throughput_fps()
     << "}";
}

// Fixed-width console table for the steady phase (the format of the retired
// tools/cli_stats.h): mean/p50/p95/max of the measured samples plus the
// availability counts. Unmeasured fields print their tri-state, never a
// fabricated zero.
inline void write_timing_table(std::ostream& os, const Summary& summary) {
  // Report order: total, capture, detect, landmark, consumer_wait, active.
  static constexpr std::array<std::size_t, kFields.size()> kOrder = {
      5, 0, 1, 2, 3, 4};
  os << "\ntiming (ms, wall-clock; measured samples only):\n";
  os << "  " << std::left << std::setw(14) << "stage" << std::right
     << std::setw(9) << "mean" << std::setw(9) << "p50" << std::setw(9)
     << "p95" << std::setw(9) << "max\n";
  for (const std::size_t f : kOrder) {
    const FieldSummary& field = summary.steady_fields[f];
    os << "  " << std::left << std::setw(14) << kFields[f].name << std::right;
    if (field.measured == 0) {
      os << "not measured (" << field.unavailable << " unavailable, "
         << field.not_applicable << " not applicable)\n";
      continue;
    }
    os << std::fixed << std::setprecision(3) << std::setw(9) << field.mean
       << std::setw(9) << field.p50 << std::setw(9) << field.p95
       << std::setw(9) << field.max << "  (n=" << field.measured;
    if (field.unavailable || field.not_applicable) {
      os << ", " << field.unavailable << " unavailable, "
         << field.not_applicable << " not applicable";
    }
    os << ")\n";
  }
}

}  // namespace face_eval