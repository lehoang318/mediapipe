#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace face {

// Shared JSON configuration (repo-root config.json schema). Relative paths
// inside a config file resolve against the config file's directory;
// models.* resolve against pretrained_dir. The default config.json at the
// repo root keeps the historical behavior.
//
// Legacy keys are migrated explicitly (video.fallback_fps ->
// source.fallback_fps, camera.fps -> source.camera_fps,
// deepstream.timing_max_age_frames -> deepstream.inflight_max_age_frames).
// New and legacy keys may coexist; the new key wins and a warning is
// recorded. Identical values are accepted silently.

struct ModelsConfig {
  std::string detector_near = "blaze_face_short_range.onnx";
  std::string detector_far = "blaze_face_full_range.onnx";
  std::string landmarker = "face_landmarks_detector.onnx";
  std::string face_landmarker_task = "face_landmarker.task";
};

struct DetectorConfig {
  std::string variant = "near";  // "near" | "far"
};

struct FaceConfig {
  float min_score = 0.7f;
  float nms_iou = 0.5f;
  // MediaPipe task settings (iteration 2 runner). When
  // has_min_detection_confidence is false the fallback is min_score.
  bool has_min_detection_confidence = false;
  float min_detection_confidence = 0.0f;
  float min_face_presence_confidence = 0.5f;
  float min_tracking_confidence = 0.5f;
};

struct SourceConfig {
  std::string video;  // empty = unset (JSON null)
  bool has_camera = false;
  int camera = -1;
  double fallback_fps = 30.0;
  double camera_fps = 30.0;
  bool pace = true;  // file playback pacing in the GTK example
};

struct RuntimeSection {
  int gpu_id = 0;
  std::vector<std::string> providers = {
      "CUDAExecutionProvider", "CPUExecutionProvider"};
  bool timing = false;
  bool debug_timing = false;
  bool deliver_frames = false;
};

struct DeepStreamSection {
  int output_width = 1280;
  int output_height = 720;
  bool rotate_landmarks = true;
  std::string preprocess_lib_path;
  int stall_timeout_ms = 30000;
  int inflight_max_age_frames = 64;
  int inflight_max_entries = 256;
};

struct DisplayConfig {
  std::string window = "face_framework";
};

struct Config {
  std::string pretrained_dir = "pretrained";
  ModelsConfig models;
  DetectorConfig detector;
  FaceConfig face;
  SourceConfig source;
  RuntimeSection runtime;
  DeepStreamSection deepstream;
  DisplayConfig display;

  // Resolved at load time.
  std::string config_path;  // "" = built-in defaults only
  std::filesystem::path pretrained_dir_resolved;
  std::filesystem::path detector_near;
  std::filesystem::path detector_far;
  std::filesystem::path landmarker;
  std::filesystem::path face_landmarker_task;

  // Legacy-migration warnings, printed by the tools.
  std::vector<std::string> warnings;
};

struct LoadResult {
  bool ok = false;
  std::string error;
  Config config;
};

// `path` is an explicit --config value, resolved against the CWD. An empty
// path triggers the default lookup: $FACE_REPO_ROOT/config.json, then
// ./config.json, then built-in defaults. There is no compiled-in repository
// root, so installed binaries work from any prefix.
LoadResult LoadConfig(const std::string& path);

// Validates ranges and known names. Callers apply their own overrides before
// validating; both must pass before init().
bool ValidateConfig(const Config& config, std::string* error);

}  // namespace face
