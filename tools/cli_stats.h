#pragma once

// Small in-tool summary helpers for the CLIs. Statistics live OUTSIDE the
// backend libraries (common/, onnxruntime/, deepstream/ never accumulate);
// these headers are tool-side only. The bounded FIFO collector and the
// warm-up/steady protocol belong to eval/ (iteration 2).

#include <face/face.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace cli_stats {

struct Stats {
  size_t count = 0;
  double mean = 0.0;
  double p50 = 0.0;
  double p95 = 0.0;
  double max = 0.0;
};

// Nearest-rank percentile over a sorted sample.
inline double percentile(const std::vector<double>& sorted, double fraction) {
  if (sorted.empty()) return 0.0;
  const size_t rank = static_cast<size_t>(
      std::ceil(fraction * static_cast<double>(sorted.size())));
  const size_t index = rank == 0 ? 0 : std::min(rank - 1, sorted.size() - 1);
  return sorted[index];
}

inline Stats summarize(std::vector<double> values) {
  Stats stats;
  stats.count = values.size();
  if (values.empty()) return stats;
  double sum = 0.0;
  for (double value : values) sum += value;
  stats.mean = sum / static_cast<double>(values.size());
  std::sort(values.begin(), values.end());
  stats.p50 = percentile(values, 0.50);
  stats.p95 = percentile(values, 0.95);
  stats.max = values.back();
  return stats;
}

// Per-field availability across a run: measured samples plus the counts of
// unavailable / not-applicable states. Unavailable fields are reported as
// such, never as zeros.
struct FieldSamples {
  std::vector<double> measured;
  size_t unavailable = 0;
  size_t not_applicable = 0;
};

inline void add_sample(FieldSamples& field, const face::StageTime& time) {
  switch (time.state) {
    case face::TimeState::kMeasured:
      field.measured.push_back(time.ms);
      break;
    case face::TimeState::kUnavailable:
      ++field.unavailable;
      break;
    case face::TimeState::kNotApplicable:
      ++field.not_applicable;
      break;
  }
}

struct RunTimingSamples {
  FieldSamples capture, detect, landmark, consumer_wait, active, total;
};

inline void collect(RunTimingSamples& into, const face::FrameTiming& timing) {
  add_sample(into.capture, timing.capture);
  add_sample(into.detect, timing.detect);
  add_sample(into.landmark, timing.landmark);
  add_sample(into.consumer_wait, timing.consumer_wait);
  add_sample(into.active, timing.active);
  add_sample(into.total, timing.total);
}

inline void print_field(const char* name, const FieldSamples& field) {
  std::cout << "  " << std::left << std::setw(14) << name << std::right;
  if (field.measured.empty()) {
    std::cout << "not measured (" << field.unavailable << " unavailable, "
              << field.not_applicable << " not applicable)\n";
    return;
  }
  const Stats stats = summarize(field.measured);
  std::cout << std::fixed << std::setprecision(3) << std::setw(9) << stats.mean
            << std::setw(9) << stats.p50 << std::setw(9) << stats.p95
            << std::setw(9) << stats.max
            << "  (n=" << stats.count;
  if (field.unavailable || field.not_applicable) {
    std::cout << ", " << field.unavailable << " unavailable, "
              << field.not_applicable << " not applicable";
  }
  std::cout << ")\n";
}

inline void print_timing_table(const RunTimingSamples& samples) {
  std::cout << "\ntiming (ms, wall-clock; measured samples only):\n";
  std::cout << "  " << std::left << std::setw(14) << "stage" << std::right
            << std::setw(9) << "mean" << std::setw(9) << "p50" << std::setw(9)
            << "p95" << std::setw(9) << "max\n";
  print_field("total", samples.total);
  print_field("capture", samples.capture);
  print_field("detect", samples.detect);
  print_field("landmark", samples.landmark);
  print_field("consumer_wait", samples.consumer_wait);
  print_field("active", samples.active);
}

}  // namespace cli_stats
