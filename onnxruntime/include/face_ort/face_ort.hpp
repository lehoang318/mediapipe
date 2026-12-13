#pragma once

#include <face/config.hpp>
#include <face/face.hpp>

#include <memory>
#include <string>

namespace face_ort {

// Video/camera biggest-face + 478-point landmark pipeline on ONNX Runtime.
//
// Threading: init()/process()/deinit() run on one owner thread;
// configure()/request_stop() may be called from any thread. configure()
// before a successful init() fails; request_stop() before init() is
// remembered and the next init() fails with last_error() == "cancelled";
// deinit() before init() is a no-op.
//
// Cancellation is best effort: request_stop() returns immediately and
// process() returns kCancelled once the current blocking operation (source
// read, session inference) completes. No hard cancellation bound is
// promised; callers that need one must isolate the backend in a child
// process. A cancelled init() cleans up and permits a later successful
// init().
//
// Identity domain: kFrameIndex. configure() publishes
// first_affected_index against the returned-result ordinal; every
// has_frame result carries the config_revision applied at its snapshot
// point.
class FaceOrt {
 public:
  FaceOrt();
  ~FaceOrt();

  FaceOrt(const FaceOrt&) = delete;
  FaceOrt& operator=(const FaceOrt&) = delete;

  // Builds the sessions, opens the source and starts the run. Fails (and
  // cleans up) when the config is invalid, a model/source is missing, or
  // request_stop() was observed. init_ms() reports the wall-clock init
  // duration afterwards.
  bool init(const face::Config& config);

  // Returns the next frame result. Parameterless; the source and config
  // come from init()/configure(). Terminal results (kEndOfStream,
  // kCancelled) carry has_frame = false.
  face::Result process();

  // Publishes runtime-safe detection parameters. Any thread. Invalid values
  // leave the revision and configuration untouched.
  face::ConfigureResult configure(const face::RuntimeConfig& runtime);

  // Immediate, idempotent, any thread.
  void request_stop();

  // Owner thread only; idempotent. Releases every resource and resets the
  // per-run state (frame ordinals, PTS validity, revision bookkeeping).
  void deinit();

  bool initialized() const;
  // Error from the most recent failed init(); process() errors are in
  // Result::error.
  const std::string& last_error() const;
  double init_ms() const;
  bool stop_requested() const;
  // The provider description of the live sessions ("CUDA", "CPU", or the
  // CPU-fallback note); empty before init() / after deinit().
  const std::string& provider_description() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace face_ort
