#pragma once

#include <face/config.hpp>
#include <face/face.hpp>

#include <cstdint>
#include <memory>
#include <string>

namespace face_ds {

// Exported so installed shared-library consumers can locate
// libface_ds_preprocess.so with dladdr (plugin discovery step 3). Its
// address, not its value, is what matters.
const char* BuildId();

// Diagnostics for the bounded per-frame state map. Overflow/eviction counts
// are per-run counters, not stage timings.
struct FrameStateStats {
  std::uint64_t entries = 0;
  std::uint64_t evictions = 0;  // age-based evictions at the mux probe
  std::uint64_t cap_trims = 0;  // entry-cap trims at the mux probe
};

// Video/camera biggest-face + 478-point landmark pipeline on DeepStream:
// nvinfer detector (primary) + nvdspreprocess/custom CUDA rotation +
// nvinfer landmarker (secondary) + appsink. init()/process()/deinit() run on
// one owner thread; configure()/request_stop() may be called from any thread.
//
// Sources: a camera setting takes priority over a video setting. File sources
// use nvurisrcbin (live-source=0); camera sources use an explicit V4L2 branch
// (v4l2src do-timestamp + nvstreammux live-source=1, one-frame batched push
// timeout). init() fails with last_error() for a missing camera device or
// caps the device cannot provide. Live wall-clock stages include device
// jitter; DeepStream total still starts at mux output.
//
// Cancellation is best effort: request_stop() returns immediately and
// process() returns kCancelled once the current blocking operation
// (TensorRT engine build inside the pipeline state transition, SDK calls)
// completes. No hard cancellation bound is promised.
//
// Identity domain: kSourceIndex (NvDsFrameMeta::frame_num observed on the
// mux buffer). The detector probe snapshots the runtime configuration per
// frame; every has_frame result carries the revision applied at its
// snapshot point. A delivered frame whose state record is missing or was
// never seen by the detector returns kError ("frame state evicted" /
// "frame state incomplete") instead of a fabricated no-face result.
class FaceDs {
 public:
  FaceDs();
  ~FaceDs();

  FaceDs(const FaceDs&) = delete;
  FaceDs& operator=(const FaceDs&) = delete;

  // Validates the models, resolves the preprocessing plugin, writes the
  // generated nvinfer/nvdspreprocess configs, builds the pipeline and starts
  // decoding. The first run may build TensorRT engines; init_ms() includes
  // that build. Fails (and cleans up) when the config is invalid, a model or
  // plugin is missing, or request_stop() was observed.
  bool init(const face::Config& config);

  // Returns the next frame result, or an end-of-stream/cancelled result.
  // Parameterless; the source and config come from init()/configure().
  face::Result process();

  // Publishes runtime-safe detection parameters. Any thread. Invalid values
  // leave the revision and configuration untouched.
  face::ConfigureResult configure(const face::RuntimeConfig& runtime);

  // Immediate, idempotent, any thread.
  void request_stop();

  // Owner thread only; idempotent. Stops the pipeline, releases every
  // resource, removes the per-instance config directories and resets the
  // per-run state.
  void deinit();

  bool initialized() const;
  // Error from the most recent failed init(); process() errors are in
  // Result::error.
  const std::string& last_error() const;
  double init_ms() const;
  bool stop_requested() const;

  FrameStateStats frame_state_stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace face_ds
