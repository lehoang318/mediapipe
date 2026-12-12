#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace face_ds {

enum class DetectorVariant {
  kNearRange,  // blaze_face_short_range.onnx, 128x128, 896 anchors
  kFarRange,   // blaze_face_full_range.onnx, 192x192, 2304 anchors
};

struct Config {
  // Video file decoded by DeepStream.
  std::string video_path;
  // Directory containing the ONNX models from the repository's pretrained/.
  // Relative paths resolve from the current working directory.
  std::string pretrained_dir = "pretrained";
  DetectorVariant detector = DetectorVariant::kNearRange;
  float min_score = 0.7f;
  float nms_iou = 0.5f;
  // Applied to the decoder, converters, mux, preprocessing and both inference
  // elements.
  int gpu_id = 0;
  // Parent directory for per-instance generated nvinfer/nvdspreprocess
  // configs. Empty -> <pretrained>/deepstream/cpp.
  std::string runtime_dir;
  // Frames are scaled to this size by nvstreammux; coordinates are in this
  // space. The default matches the 720p input this library is built for.
  int output_width = 1280;
  int output_height = 720;
  // Rotate the landmark crop to align the detector eye line, matching the
  // MediaPipe landmark graph. This inserts nvdspreprocess and a custom CUDA
  // preprocessing library before the landmarker. When false, the older
  // axis-aligned square crop path is used.
  bool rotate_landmarks = true;
  // Path to libface_ds_preprocess.so. Empty resolves FACE_DS_PREPROCESS_LIB,
  // then a copy next to the executable, then the build-tree default. A
  // non-empty path (or environment variable) must exist and is not silently
  // replaced by a fallback.
  std::string preprocess_lib_path;
  // Input layer name of the landmarker ONNX model.
  std::string landmark_input_name = "input_12";
  // process() fails if the pipeline produces neither a frame nor an error for
  // this long.
  int stall_timeout_ms = 30000;
  // Populate Result::timing with per-stage wall-clock measurements. This adds
  // pad probes to the pipeline and is intended for benchmarking; leave it off
  // for maximum throughput.
  bool collect_timing = false;
};

struct Point2f {
  float x = 0.0f;
  float y = 0.0f;
};

struct Landmark {
  // Full-frame pixel coordinates. z uses the same scale as x/y and is relative
  // to the landmark ROI, matching the existing Python/C++ pipelines.
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

struct Face {
  float score = 0.0f;     // detector confidence
  float presence = 0.0f;  // sigmoid of the landmarker presence logit
  // x, y, width, height in output-frame pixels. This is the detector box, not
  // the expanded crop sent to the landmarker.
  std::array<float, 4> box{0.0f, 0.0f, 0.0f, 0.0f};
  // Detector keypoints (left eye, right eye, nose, mouth, left ear, right ear),
  // in output-frame pixels.
  std::vector<Point2f> keypoints;
  std::vector<Landmark> landmarks;  // 478 points
};

enum class Status {
  kOk,          // a frame was processed; face is empty when none was found
  kEndOfStream,  // the video ended
  kError        // pipeline/inference failed; error is set
};

// Per-frame wall-clock stage timings in milliseconds. Populated only when
// Config::collect_timing is true. The stage intervals are disjoint, but they are
// not pure GPU kernel times: nvinfer stages include scheduling, preprocessing
// and output handling. A stage that was not measured stays 0.
struct FrameTiming {
  bool measured = false;
  // nvstreammux output -> process() return. End-to-end latency through the
  // detector, landmarker and appsink. Excludes demux and video decode.
  double total_ms = 0.0;
  // Detector nvinfer sink -> src (preprocessing + inference + output).
  double detector_ms = 0.0;
  // CPU tensor decode + weighted NMS + largest-box selection + landmark crop
  // construction, measured inside the detector pad probe.
  double detection_ms = 0.0;
  // nvstreammux output -> detector sink: nvvideoconvert, RGBA capsfilter and
  // scheduling before the detector sees the frame.
  double convert_ms = 0.0;
  // End of CPU detection -> nvdspreprocess sink, including the pipeline queue.
  double queue_ms = 0.0;
  // nvdspreprocess sink -> landmarker sink: ROI transform, custom tensor
  // preparation and handoff to nvinfer. Zero when rotate_landmarks is false.
  double preprocess_ms = 0.0;
  // Landmarker nvinfer sink -> src.
  double landmarker_ms = 0.0;
  // Landmarker src -> appsink arrival.
  double tail_ms = 0.0;
  // Appsink arrival -> process() pulled the sample.
  double sink_wait_ms = 0.0;
  // decode_landmarks() and sample release: landmark projection, result
  // assembly and buffer unref.
  double parse_ms = 0.0;
  // Whole process() call, including waiting for a sample and sample release.
  double process_ms = 0.0;
};

struct Result {
  Status status = Status::kOk;
  std::optional<Face> face;
  std::uint64_t frame_index = 0;  // source frame number (0-based)
  std::string error;              // set only when status is kError
  FrameTiming timing;             // measured only with Config::collect_timing

  bool ok() const { return status != Status::kError; }
};

// Video-backed DeepStream face pipeline. `process()` returns one result per
// decoded frame, in order, until kEndOfStream. init/process/deinit are not
// thread-safe; call them from one thread.
class FaceProcessor {
 public:
  FaceProcessor();
  ~FaceProcessor();

  FaceProcessor(const FaceProcessor&) = delete;
  FaceProcessor& operator=(const FaceProcessor&) = delete;

  // Validates the models, writes the generated nvinfer configs, builds the
  // pipeline, and starts decoding. The first run may build TensorRT engines.
  bool init(const Config& config);
  bool init(const std::string& video_path, DetectorVariant detector);

  // Returns the next frame result, or an end-of-stream result. On a pipeline
  // failure the returned result has a non-empty error.
  Result process();

  // Stops the pipeline and releases all resources. Safe to call repeatedly.
  void deinit();

  bool initialized() const;
  // Error from the most recent failed init(); process() errors are in Result.
  const std::string& last_error() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace face_ds
