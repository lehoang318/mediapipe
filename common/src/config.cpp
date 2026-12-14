#include <face/config.hpp>
#include <face/ini.hpp>

#include <charconv>
#include <cstdlib>
#include <fstream>
#include <regex>
#include <system_error>

namespace face {
namespace {

// ---------------------------------------------------------------------------
// Value conversion. Booleans are exactly "true"/"false"; integers are an
// optional '-' and digits; numbers are decimal with an optional exponent.
// An empty value is unset for nullable fields only.
// ---------------------------------------------------------------------------
bool parse_integer(const std::string& text, int* out) {
  if (text.empty()) return false;
  int value = 0;
  const char* last = text.data() + text.size();
  const auto result = std::from_chars(text.data(), last, value);
  if (result.ec != std::errc() || result.ptr != last) return false;
  *out = value;
  return true;
}

bool parse_number(const std::string& text, double* out) {
  static const std::regex pattern(
      R"(-?([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][-+]?[0-9]+)?)");
  if (!std::regex_match(text, pattern)) return false;
  double value = 0.0;
  const char* last = text.data() + text.size();
  const auto result = std::from_chars(text.data(), last, value);
  if (result.ec != std::errc() || result.ptr != last) return false;
  *out = value;
  return true;
}

std::string trim_spaces(const std::string& text) {
  const auto begin = text.find_first_not_of(" \t\r");
  if (begin == std::string::npos) return "";
  const auto end = text.find_last_not_of(" \t\r");
  return text.substr(begin, end - begin + 1);
}

// ---------------------------------------------------------------------------
// Typed extraction. A missing key keeps the default; a present key with the
// wrong type is a load error.
// ---------------------------------------------------------------------------
class Reader {
 public:
  Reader(const IniSections& sections, std::string* error)
      : sections_(sections), error_(error) {}

  bool fail(const std::string& message) {
    if (error_ && error_->empty()) *error_ = message;
    return false;
  }

  bool string_field(const char* sec, const char* key, std::string* out) {
    const std::string* raw = find(sec, key);
    if (!raw) return true;
    *out = *raw;
    return true;
  }

  // An empty value is unset.
  bool nullable_string_field(const char* sec, const char* key, std::string* out) {
    const std::string* raw = find(sec, key);
    if (!raw || raw->empty()) return true;
    *out = *raw;
    return true;
  }

  bool bool_field(const char* sec, const char* key, bool* out) {
    const std::string* raw = find(sec, key);
    if (!raw) return true;
    if (*raw == "true") {
      *out = true;
    } else if (*raw == "false") {
      *out = false;
    } else {
      return fail(name(sec, key) + " must be true or false");
    }
    return true;
  }

  bool int_field(const char* sec, const char* key, int* out) {
    const std::string* raw = find(sec, key);
    if (!raw) return true;
    if (!parse_integer(*raw, out)) {
      return fail(name(sec, key) + " must be an integer");
    }
    return true;
  }

  bool number_field(const char* sec, const char* key, double* out) {
    const std::string* raw = find(sec, key);
    if (!raw) return true;
    if (!parse_number(*raw, out)) {
      return fail(name(sec, key) + " must be a number");
    }
    return true;
  }

  bool float_field(const char* sec, const char* key, float* out) {
    double value = 0.0;
    if (!find(sec, key)) return true;
    if (!number_field(sec, key, &value)) return false;
    *out = static_cast<float>(value);
    return true;
  }

  // Integer; *set reports whether a non-empty value was read.
  bool nullable_int_field(const char* sec, const char* key, int* out, bool* set) {
    *set = false;
    const std::string* raw = find(sec, key);
    if (!raw || raw->empty()) return true;
    if (!parse_integer(*raw, out)) {
      return fail(name(sec, key) + " must be an integer or empty");
    }
    *set = true;
    return true;
  }

  // Number; *set reports whether a non-empty value was read.
  bool nullable_number_field(const char* sec, const char* key, double* out,
                             bool* set) {
    *set = false;
    const std::string* raw = find(sec, key);
    if (!raw || raw->empty()) return true;
    if (!parse_number(*raw, out)) {
      return fail(name(sec, key) + " must be a number or empty");
    }
    *set = true;
    return true;
  }

  // Comma-separated names; an empty value is an empty list.
  bool list_field(const char* sec, const char* key,
                  std::vector<std::string>* out) {
    const std::string* raw = find(sec, key);
    if (!raw) return true;
    std::vector<std::string> values;
    if (!raw->empty()) {
      std::string::size_type start = 0;
      while (true) {
        const auto comma = raw->find(',', start);
        const std::string item = trim_spaces(raw->substr(
            start, comma == std::string::npos ? std::string::npos : comma - start));
        if (item.empty()) {
          return fail(name(sec, key) + " must be a comma-separated list of names");
        }
        values.push_back(item);
        if (comma == std::string::npos) break;
        start = comma + 1;
      }
    }
    *out = std::move(values);
    return true;
  }

 private:
  static std::string name(const char* sec, const char* key) {
    return std::string(sec) + "." + key;
  }

  const std::string* find(const char* sec, const char* key) const {
    const auto section = sections_.find(sec);
    if (section == sections_.end()) return nullptr;
    const auto value = section->second.find(key);
    return value == section->second.end() ? nullptr : &value->second;
  }

  const IniSections& sections_;
  std::string* error_;
};

std::string describe(const std::string& path) {
  return path.empty() ? std::string("config") : "config " + path;
}

bool parse_stream(std::istream& in, IniSections* sections, std::string* error,
                  const std::string& path) {
  std::string message;
  if (!ParseIni(in, sections, &message)) {
    *error = describe(path) + ": invalid INI: " + message;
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
    return fail("models.pretrained_dir must not be empty");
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
  IniSections sections;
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
    if (!parse_stream(in, &sections, &result.error, config_path)) return result;
  } else {
    // Default lookup: $FACE_REPO_ROOT/config/config.ini, then
    // ./config/config.ini, then built-in defaults. There is no compiled-in
    // repository root.
    std::error_code ec;
    if (const char* repo_root = std::getenv("FACE_REPO_ROOT");
        repo_root && *repo_root) {
      const auto candidate =
          std::filesystem::path(repo_root) / "config" / "config.ini";
      if (std::filesystem::is_regular_file(candidate, ec) && !ec) {
        config_path = candidate.string();
      }
    }
    if (config_path.empty() &&
        std::filesystem::is_regular_file("config/config.ini", ec) && !ec) {
      config_path = std::filesystem::absolute("config/config.ini", ec).string();
    }
    if (!config_path.empty()) {
      std::ifstream in(config_path);
      if (!in) {
        result.error = "cannot read " + config_path;
        return result;
      }
      if (!parse_stream(in, &sections, &result.error, config_path)) return result;
    }
  }

  Config& config = result.config;
  Reader reader(sections, &result.error);

  if (!reader.string_field("models", "pretrained_dir", &config.pretrained_dir) ||
      !reader.string_field("models", "detector_near", &config.models.detector_near) ||
      !reader.string_field("models", "detector_far", &config.models.detector_far) ||
      !reader.string_field("models", "landmarker", &config.models.landmarker) ||
      !reader.string_field("models", "face_landmarker_task",
                           &config.models.face_landmarker_task)) {
    return result;
  }
  if (!reader.string_field("detector", "variant", &config.detector.variant)) {
    return result;
  }
  double confidence = 0.0;
  bool confidence_set = false;
  if (!reader.float_field("face", "min_score", &config.face.min_score) ||
      !reader.float_field("face", "nms_iou", &config.face.nms_iou) ||
      !reader.nullable_number_field("face", "min_detection_confidence",
                                    &confidence, &confidence_set) ||
      !reader.float_field("face", "min_face_presence_confidence",
                          &config.face.min_face_presence_confidence) ||
      !reader.float_field("face", "min_tracking_confidence",
                          &config.face.min_tracking_confidence)) {
    return result;
  }
  if (confidence_set) {
    config.face.has_min_detection_confidence = true;
    config.face.min_detection_confidence = static_cast<float>(confidence);
  }
  int camera = -1;
  if (!reader.nullable_string_field("source", "video", &config.source.video) ||
      !reader.nullable_int_field("source", "camera", &camera,
                                 &config.source.has_camera) ||
      !reader.number_field("source", "fallback_fps", &config.source.fallback_fps) ||
      !reader.number_field("source", "camera_fps", &config.source.camera_fps) ||
      !reader.bool_field("source", "pace", &config.source.pace)) {
    return result;
  }
  if (config.source.has_camera) config.source.camera = camera;
  if (!reader.int_field("runtime", "gpu_id", &config.runtime.gpu_id) ||
      !reader.list_field("runtime", "providers", &config.runtime.providers) ||
      !reader.bool_field("runtime", "timing", &config.runtime.timing) ||
      !reader.bool_field("runtime", "debug_timing", &config.runtime.debug_timing) ||
      !reader.bool_field("runtime", "deliver_frames",
                         &config.runtime.deliver_frames)) {
    return result;
  }
  if (!reader.int_field("deepstream", "output_width",
                        &config.deepstream.output_width) ||
      !reader.int_field("deepstream", "output_height",
                        &config.deepstream.output_height) ||
      !reader.bool_field("deepstream", "rotate_landmarks",
                         &config.deepstream.rotate_landmarks) ||
      !reader.string_field("deepstream", "preprocess_lib_path",
                           &config.deepstream.preprocess_lib_path) ||
      !reader.int_field("deepstream", "stall_timeout_ms",
                        &config.deepstream.stall_timeout_ms) ||
      !reader.int_field("deepstream", "inflight_max_age_frames",
                        &config.deepstream.inflight_max_age_frames) ||
      !reader.int_field("deepstream", "inflight_max_entries",
                        &config.deepstream.inflight_max_entries)) {
    return result;
  }
  if (!reader.string_field("display", "window", &config.display.window)) {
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
