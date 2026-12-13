// Test helper: dumps the resolved face::Config as JSON so tools/check_config_parity.py
// can compare the C++ resolution with faceframework.config.py. Not installed.
#include <face/config.hpp>

#include <iostream>
#include <string>

namespace {
std::string escape(const std::string& s) {
  std::string out;
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    out += static_cast<char>(c);
  }
  return out;
}
}  // namespace

int main(int argc, char** argv) {
  const std::string path = argc > 1 ? argv[1] : "";
  face::LoadResult loaded = face::LoadConfig(path);
  if (!loaded.ok) {
    std::cerr << "{\"error\": \"" << escape(loaded.error) << "\"}" << std::endl;
    return 1;
  }
  const face::Config& c = loaded.config;
  auto q = [](const std::string& s) { return "\"" + escape(s) + "\""; };
  std::cout << "{"
            << "\"config_path\":" << q(c.config_path)
            << ",\"pretrained_dir_resolved\":" << q(c.pretrained_dir_resolved.string())
            << ",\"detector_near\":" << q(c.detector_near.string())
            << ",\"detector_far\":" << q(c.detector_far.string())
            << ",\"landmarker\":" << q(c.landmarker.string())
            << ",\"face_landmarker_task\":" << q(c.face_landmarker_task.string())
            << ",\"detector_variant\":" << q(c.detector.variant)
            << ",\"min_score\":" << c.face.min_score
            << ",\"nms_iou\":" << c.face.nms_iou
            << ",\"min_detection_confidence\":"
            << (c.face.has_min_detection_confidence
                    ? std::to_string(c.face.min_detection_confidence)
                    : "null")
            << ",\"min_face_presence_confidence\":"
            << c.face.min_face_presence_confidence
            << ",\"min_tracking_confidence\":"
            << c.face.min_tracking_confidence
            << ",\"video\":"
            << (c.source.video.empty() ? "null" : q(c.source.video))
            << ",\"camera\":"
            << (c.source.has_camera ? std::to_string(c.source.camera) : "null")
            << ",\"fallback_fps\":" << c.source.fallback_fps
            << ",\"camera_fps\":" << c.source.camera_fps
            << ",\"pace\":" << (c.source.pace ? "true" : "false")
            << ",\"gpu_id\":" << c.runtime.gpu_id
            << ",\"providers\":[";
  for (size_t i = 0; i < c.runtime.providers.size(); ++i) {
    if (i) std::cout << ",";
    std::cout << q(c.runtime.providers[i]);
  }
  std::cout << "]"
            << ",\"timing\":" << (c.runtime.timing ? "true" : "false")
            << ",\"debug_timing\":" << (c.runtime.debug_timing ? "true" : "false")
            << ",\"deliver_frames\":"
            << (c.runtime.deliver_frames ? "true" : "false")
            << ",\"output_width\":" << c.deepstream.output_width
            << ",\"output_height\":" << c.deepstream.output_height
            << ",\"rotate_landmarks\":"
            << (c.deepstream.rotate_landmarks ? "true" : "false")
            << ",\"preprocess_lib_path\":" << q(c.deepstream.preprocess_lib_path)
            << ",\"stall_timeout_ms\":" << c.deepstream.stall_timeout_ms
            << ",\"inflight_max_age_frames\":"
            << c.deepstream.inflight_max_age_frames
            << ",\"inflight_max_entries\":" << c.deepstream.inflight_max_entries
            << ",\"window\":" << q(c.display.window)
            << ",\"warnings\":[";
  for (size_t i = 0; i < c.warnings.size(); ++i) {
    if (i) std::cout << ",";
    std::cout << q(c.warnings[i]);
  }
  std::cout << "]}" << std::endl;
  return 0;
}
