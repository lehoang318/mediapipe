#pragma once

#include <face/face.hpp>

#include <ostream>

#include "baseline_meta.h"

namespace baseline_meta {

// Writes one unified baseline frame record from a face::Result (schema in
// baseline_meta.h). Landmarks are sampled by --sample-every against
// frame_index; box/score/keypoints/has_face are written for every frame.
// Callers skip results without a frame (terminal results carry no identity).
inline void write_result_record(std::ostream& out, const face::Result& result,
                                long sample_every) {
  out << "{\"frame\":" << result.frame_index;
  const face::Face* face = result.face ? &*result.face : nullptr;
  if (!face) {
    out << ",\"has_face\":false,\"score\":null,\"presence\":null,\"box\":null"
        << ",\"keypoints\":null,\"landmarks\":null}";
    return;
  }
  out << ",\"has_face\":true,\"score\":" << face->score
      << ",\"presence\":" << face->presence << ",\"box\":[" << face->box[0]
      << "," << face->box[1] << "," << face->box[2] << "," << face->box[3]
      << "],\"keypoints\":[";
  for (size_t i = 0; i < face->keypoints.size(); ++i) {
    if (i) out << ",";
    out << "[" << face->keypoints[i].x << "," << face->keypoints[i].y << "]";
  }
  out << "],\"landmarks\":";
  if (sample_every <= 0 ||
      static_cast<long>(result.frame_index) % sample_every == 0) {
    out << "[";
    for (size_t i = 0; i < face->landmarks.size(); ++i) {
      if (i) out << ",";
      out << "[" << face->landmarks[i].x << "," << face->landmarks[i].y << ","
          << face->landmarks[i].z << "]";
    }
    out << "]";
  } else {
    out << "null";
  }
  out << "}";
}

}  // namespace baseline_meta
