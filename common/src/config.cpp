#include <face/config.hpp>

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <fstream>

namespace face {
namespace {

using json = nlohmann::json;

// ---------------------------------------------------------------------------
// Legacy migration. New keys win; identical values are silent, differing
// values record a warning. The legacy keys are dropped from the tree so the
// rest of the parser only sees the new schema.
// ---------------------------------------------------------------------------
void move_key(json& root, const char* from_sec, const char* from_key,
              const char* to_sec, const char* to_key,
              std::vector<std::string>* warnings) {
  if (!root.contains(from_sec) || !root[from_sec].is_object()) return;
  if (!root[from_sec].contains(from_key)) return;
  const json value = root[from_sec][from_key];
  root[from_sec].erase(from_key);
  if (!root.contains(to_sec) || !root[to_sec].is_object()) {
    root[to_sec] = json::object();
  }
  if (root[to_sec].contains(to_key)) {
    if (root[to_sec][to_key] == value) return;  // identical: accepted silently
    warnings->push_back(std::string(to_sec) + "." + to_key +
                        " overrides legacy " + from_sec + "." + from_key);
    return;  // new key wins
  }
  root[to_sec][to_key] = value;
}

void migrate_legacy(json& root, std::vector<std::string>* warnings) {
  move_key(root, "video", "fallback_fps", "source", "fallback_fps", warnings);
  move_key(root, "camera", "fps", "source", "camera_fps", warnings);
  move_key(root, "deepstream", "timing_max_age_frames", "deepstream",
           "inflight_max_age_frames", warnings);
}

// ---------------------------------------------------------------------------
// Typed extraction. A missing key keeps the default; a present key with the
// wrong type is a load error.
// ---------------------------------------------------------------------------
class Parser {
 public:
  Parser(const json& root, std::string* error)
      : root_(root), error_(error) {}

  bool fail(const std::string& message) {
    if (error_ && error_->empty()) *error_ = message;
    return false;
  }

  bool section(const char* name, const json** out) {
    *out = nullptr;
    if (!root_.contains(name)) return true;
    if (!root_[name].is_object()) {
      return fail(std::string("config section \"") + name + "\" must be an object");
    }
    *out = &root_[name];
    return true;
  }

  bool string_field(const json& obj, const char* name, std::string* out) {
    if (!obj.contains(name)) return true;
    if (!obj[name].is_string()) {
      return fail(std::string("\"") + name + "\" must be a string");
    }
    *out = obj[name].get<std::string>();
    return true;
  }

  // JSON null leaves *out untouched and reports "absent" through *set.
  bool nullable_string_field(const json& obj, const char* name, std::string* out,
                             bool* set) {
    *set = false;
    if (!obj.contains(name) || obj[name].is_null()) return true;
    if (!obj[name].is_string()) {
      return fail(std::string("\"") + name + "\" must be a string or null");
    }
    *out = obj[name].get<std::string>();
    *set = true;
    return true;
  }

  bool bool_field(const json& obj, const char* name, bool* out) {
    if (!obj.contains(name)) return true;
    if (!obj[name].is_boolean()) {
      return fail(std::string("\"") + name + "\" must be a boolean");
    }
    *out = obj[name].get<bool>();
    return true;
  }

  bool int_field(const json& obj, const char* name, int* out) {
    if (!obj.contains(name)) return true;
    if (!obj[name].is_number_integer()) {
      return fail(std::string("\"") + name + "\" must be an integer");
    }
    *out = obj[name].get<int>();
    return true;
  }

  bool number_field(const json& obj, const char* name, double* out) {
    if (!obj.contains(name)) return true;
    if (!obj[name].is_number()) {
      return fail(std::string("\"") + name + "\" must be a number");
    }
    *out = obj[name].get<double>();
    return true;
  }

  bool float_field(const json& obj, const char* name, float* out) {
    double value = 0.0;
    if (!number_field(obj, name, &value)) return false;
    if (obj.contains(name)) *out = static_cast<float>(value);
    return true;
  }

  // Integer-or-null; sets *set when a non-null integer is present.
  bool nullable_int_field(const json& obj, const char* name, int* out,
                          bool* set) {
    *set = false;
    if (!obj.contains(name) || obj[name].is_null()) return true;
    if (!obj[name].is_number_integer()) {
      return fail(std::string("\"") + name + "\" must be an integer or null");
    }
    *out = obj[name].get<int>();
    *set = true;
    return true;
  }

  // Float-or-null; sets *set when a non-null number is present.
  bool nullable_number_field(const json& obj, const char* name, double* out,
                             bool* set) {
    *set = false;
    if (!obj.contains(name) || obj[name].is_null()) return true;
    if (!obj[name].is_number()) {
      return fail(std::string("\"") + name + "\" must be a number or null");
    }
    *out = obj[name].get<double>();
    *set = true;
    return true;
  }

  bool string_array_field(const json& obj, const char* name,
                          std::vector<std::string>* out) {
    if (!obj.contains(name)) return true;
    if (!obj[name].is_array()) {
      return fail(std::string("\"") + name + "\" must be an array of strings");
    }
    std::vector<std::string> values;
    for (const json& item : obj[name]) {
      if (!item.is_string()) {
        return fail(std::string("\"") + name + "\" must be an array of strings");
      }
      values.push_back(item.get<std::string>());
    }
    *out = std::move(values);
    return true;
  }

 private:
  const json& root_;
  std::string* error_;
};

std::string describe(const std::string& path) {
  return path.empty() ? std::string("config") : "config " + path;
}

bool parse_stream(std::istream& in, json* root, std::string* error,
                  const std::string& path) {
  try {
    *root = json::parse(in);
  } catch (const json::parse_error& e) {
    *error = describe(path) + ": invalid JSON: " + e.what();
    return false;
  }
  if (!root->is_object()) {
    *error = describe(path) + ": root must be a JSON object";
    return false;
  }
  return true;
}

}  // namespace

bool ValidateConfig(const Config& config, std::string* error) {
  auto fail = [&](const std::string& message) {
    if (error) *error = message;
    return false;
  };
  if (config.pretrained_dir.empty()) {
    return fail("pretrained_dir must not be empty");
  }
  const char* model_names[] = {"models.detector_near", "models.detector_far",
                              "models.landmarker", "models.face_landmarker_task"};
  const std::string* model_values[] = {
      &config.models.detector_near, &config.models.detector_far,
      &config.models.landmarker, &config.models.face_landmarker_task};
  for (size_t i = 0; i < 4; ++i) {
    if (model_values[i]->empty()) return fail(std::string(model_names[i]) + " must not be empty");
  }
  if (config.detector.variant != "near" && config.detector.variant != "far") {
    return fail("detector.variant must be \"near\" or \"far\"");
  }
  if (!(config.face.min_score > 0.0f && config.face.min_score < 1.0f)) {
    return fail("face.min_score must be in (0, 1)");
  }
  if (!(config.face.nms_iou >= 0.0f && config.face.nms_iou < 1.0f)) {
    return fail("face.nms_iou must be in [0, 1)");
  }
  if (config.face.has_min_detection_confidence &&
      !(config.face.min_detection_confidence >= 0.0f &&
        config.face.min_detection_confidence <= 1.0f)) {
    return fail("face.min_detection_confidence must be in [0, 1]");
  }
  if (!(config.face.min_face_presence_confidence >= 0.0f &&
        config.face.min_face_presence_confidence <= 1.0f)) {
    return fail("face.min_face_presence_confidence must be in [0, 1]");
  }
  if (!(config.face.min_tracking_confidence >= 0.0f &&
        config.face.min_tracking_confidence <= 1.0f)) {
    return fail("face.min_tracking_confidence must be in [0, 1]");
  }
  if (config.source.has_camera && config.source.camera < 0) {
    return fail("source.camera must be >= 0");
  }
  if (!(config.source.fallback_fps > 0.0)) {
    return fail("source.fallback_fps must be > 0");
  }
  if (!(config.source.camera_fps > 0.0)) {
    return fail("source.camera_fps must be > 0");
  }
  if (config.runtime.gpu_id < 0) {
    return fail("runtime.gpu_id must be >= 0");
  }
  if (config.runtime.providers.empty()) {
    return fail("runtime.providers must not be empty");
  }
  for (const std::string& provider : config.runtime.providers) {
    if (provider != "CUDAExecutionProvider" &&
        provider != "CPUExecutionProvider") {
      return fail("unknown execution provider \"" + provider +
                  "\"; known: CUDAExecutionProvider, CPUExecutionProvider");
    }
  }
  if (config.deepstream.output_width <= 0 || config.deepstream.output_height <= 0) {
    return fail("deepstream.output_width/output_height must be positive");
  }
  if (config.deepstream.stall_timeout_ms <= 0) {
    return fail("deepstream.stall_timeout_ms must be positive");
  }
  if (config.deepstream.inflight_max_age_frames <= 0) {
    return fail("deepstream.inflight_max_age_frames must be positive");
  }
  if (config.deepstream.inflight_max_entries <= 0) {
    return fail("deepstream.inflight_max_entries must be positive");
  }
  return true;
}

LoadResult LoadConfig(const std::string& path) {
  LoadResult result;
  json root = json::object();
  std::string config_path;

  if (!path.empty()) {
    std::error_code ec;
    const auto resolved = std::filesystem::absolute(path, ec);
    if (ec) {
      result.error = "cannot resolve config path " + path + ": " + ec.message();
      return result;
    }
    config_path = resolved.string();
    std::ifstream in(resolved);
    if (!in) {
      result.error = "cannot read " + config_path;
      return result;
    }
    if (!parse_stream(in, &root, &result.error, config_path)) return result;
  } else {
    // Default lookup: $FACE_REPO_ROOT/config.json, then ./config.json, then
    // built-in defaults. There is no compiled-in repository root.
    std::error_code ec;
    if (const char* repo_root = std::getenv("FACE_REPO_ROOT");
        repo_root && *repo_root) {
      const auto candidate =
          std::filesystem::path(repo_root) / "config.json";
      if (std::filesystem::is_regular_file(candidate, ec) && !ec) {
        config_path = candidate.string();
      }
    }
    if (config_path.empty() &&
        std::filesystem::is_regular_file("config.json", ec) && !ec) {
      config_path = std::filesystem::absolute("config.json", ec).string();
    }
    if (!config_path.empty()) {
      std::ifstream in(config_path);
      if (!in) {
        result.error = "cannot read " + config_path;
        return result;
      }
      if (!parse_stream(in, &root, &result.error, config_path)) return result;
    }
  }

  Config& config = result.config;
  migrate_legacy(root, &config.warnings);
  Parser parser(root, &result.error);

  const json* section = nullptr;
  if (!parser.section("models", &section)) return result;
  const json models = section ? *section : json::object();
  if (!parser.string_field(models, "detector_near", &config.models.detector_near) ||
      !parser.string_field(models, "detector_far", &config.models.detector_far) ||
      !parser.string_field(models, "landmarker", &config.models.landmarker) ||
      !parser.string_field(models, "face_landmarker_task",
                           &config.models.face_landmarker_task)) {
    return result;
  }
  if (!parser.section("detector", &section)) return result;
  const json detector = section ? *section : json::object();
  if (!parser.string_field(detector, "variant", &config.detector.variant)) {
    return result;
  }
  if (!parser.section("face", &section)) return result;
  const json face = section ? *section : json::object();
  double confidence = 0.0;
  bool confidence_set = false;
  if (!parser.float_field(face, "min_score", &config.face.min_score) ||
      !parser.float_field(face, "nms_iou", &config.face.nms_iou) ||
      !parser.nullable_number_field(face, "min_detection_confidence",
                                    &confidence, &confidence_set) ||
      !parser.float_field(face, "min_face_presence_confidence",
                          &config.face.min_face_presence_confidence) ||
      !parser.float_field(face, "min_tracking_confidence",
                          &config.face.min_tracking_confidence)) {
    return result;
  }
  if (confidence_set) {
    config.face.has_min_detection_confidence = true;
    config.face.min_detection_confidence = static_cast<float>(confidence);
  }
  if (!parser.section("source", &section)) return result;
  const json source = section ? *section : json::object();
  bool video_set = false;
  int camera = -1;
  if (!parser.nullable_string_field(source, "video", &config.source.video,
                                    &video_set) ||
      !parser.nullable_int_field(source, "camera", &camera,
                                 &config.source.has_camera) ||
      !parser.number_field(source, "fallback_fps", &config.source.fallback_fps) ||
      !parser.number_field(source, "camera_fps", &config.source.camera_fps) ||
      !parser.bool_field(source, "pace", &config.source.pace)) {
    return result;
  }
  if (config.source.has_camera) config.source.camera = camera;
  if (!parser.section("runtime", &section)) return result;
  const json runtime = section ? *section : json::object();
  if (!parser.int_field(runtime, "gpu_id", &config.runtime.gpu_id) ||
      !parser.string_array_field(runtime, "providers", &config.runtime.providers) ||
      !parser.bool_field(runtime, "timing", &config.runtime.timing) ||
      !parser.bool_field(runtime, "debug_timing", &config.runtime.debug_timing) ||
      !parser.bool_field(runtime, "deliver_frames",
                         &config.runtime.deliver_frames)) {
    return result;
  }
  if (!parser.section("deepstream", &section)) return result;
  const json deepstream = section ? *section : json::object();
  if (!parser.int_field(deepstream, "output_width",
                        &config.deepstream.output_width) ||
      !parser.int_field(deepstream, "output_height",
                        &config.deepstream.output_height) ||
      !parser.bool_field(deepstream, "rotate_landmarks",
                         &config.deepstream.rotate_landmarks) ||
      !parser.string_field(deepstream, "preprocess_lib_path",
                           &config.deepstream.preprocess_lib_path) ||
      !parser.int_field(deepstream, "stall_timeout_ms",
                        &config.deepstream.stall_timeout_ms) ||
      !parser.int_field(deepstream, "inflight_max_age_frames",
                        &config.deepstream.inflight_max_age_frames) ||
      !parser.int_field(deepstream, "inflight_max_entries",
                        &config.deepstream.inflight_max_entries)) {
    return result;
  }
  if (!parser.section("display", &section)) return result;
  const json display = section ? *section : json::object();
  if (!parser.string_field(display, "window", &config.display.window)) {
    return result;
  }
  if (!parser.string_field(root, "pretrained_dir", &config.pretrained_dir)) {
    return result;
  }

  if (!result.error.empty()) return result;
  if (!ValidateConfig(config, &result.error)) return result;

  // Path resolution: relative paths resolve against the config file's
  // directory (CWD when built from defaults only); models.* resolve against
  // pretrained_dir.
  config.config_path = config_path;
  std::error_code ec;
  const std::filesystem::path base =
      config_path.empty() ? std::filesystem::current_path(ec)
                          : std::filesystem::path(config_path).parent_path();
  if (ec) {
    result.error = "cannot resolve the working directory: " + ec.message();
    return result;
  }
  std::filesystem::path pretrained(config.pretrained_dir);
  if (!pretrained.is_absolute()) pretrained = base / pretrained;
  config.pretrained_dir_resolved = std::filesystem::absolute(pretrained, ec);
  if (ec) {
    result.error = "cannot resolve pretrained_dir: " + ec.message();
    return result;
  }
  auto resolve_model = [&](const std::string& name) {
    const std::filesystem::path p(name);
    return p.is_absolute() ? p : config.pretrained_dir_resolved / p;
  };
  config.detector_near = resolve_model(config.models.detector_near);
  config.detector_far = resolve_model(config.models.detector_far);
  config.landmarker = resolve_model(config.models.landmarker);
  config.face_landmarker_task = resolve_model(config.models.face_landmarker_task);

  result.ok = true;
  return result;
}

}  // namespace face
