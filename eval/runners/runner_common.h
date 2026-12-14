#pragma once

// Shared skeleton for the C++ evaluation runners (eval_runner_ort /
// eval_runner_ds). Both runners parse the same options, drive one backend
// through the warm-up/steady protocol, and write the same three artifacts:
//
//   <out_dir>/<approach>.jsonl           accuracy JSONL (header + one line
//                                        per frame; NO timing fields)
//   <out_dir>/<approach>.frames.jsonl    frame manifest (alignment source)
//   <out_dir>/<approach>.timing.json     bounded FIFO timing summary
//
// With --verify-frames the runner re-runs the video with deliver_frames on
// and timing off, writing <approach>.frames.verify.jsonl with per-frame
// fingerprints (dHash, mean RGB, channel histogram) plus the delivered-buffer
// stability check: the frame of result N is re-hashed after result N+1
// returned, proving face::Frame's owned pixels stayed valid (the delivery
// contract). The last frame has no successor process() call, so its manifest
// line carries no buffer_stable. The orchestrator merges the verify manifest
// into the main one.
//
// Accuracy payloads are kept as compact records (identity + face), not JSON
// strings, and are serialized after the loop, so the steady wall span
// (throughput) contains process()/collector work only.

#include <face/config.hpp>
#include <face/face.hpp>
#include <face_eval/fifo.hpp>
#include <face_eval/frame_hash.hpp>

#include "baseline_meta.h"  // tools/: sha256_file + json_escape (tool-side)

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace face_eval {

struct RunOptions {
  std::string config_path;
  std::string video;
  std::string out_dir;
  long warmup = 0;
  long max_frames = 0;
  bool verify_frames = false;
  long slow_consumer_ms = 0;
  int gpu_id = -1;
  std::string detector;  // "" = keep config (near|far)
};

// Runner-specific flag handling. The handler sees the token, may consume the
// following argv entry (advancing `i`) and returns true when it handled the
// token.
struct ExtraOptionContext {
  int i = 0;
  int argc = 0;
  char** argv = nullptr;
  std::string value;  // consumed value, when the handler read one

  std::string next(const char* name) {
    if (i + 1 >= argc) {
      std::cerr << "error: " << name << " requires a value\n";
      std::exit(2);
    }
    value = argv[++i];
    return value;
  }
};
using ExtraOptionHandler = std::function<bool(ExtraOptionContext&)>;

inline bool ParseRunOptions(int argc, char** argv, RunOptions* opt,
                            const ExtraOptionHandler& extra,
                            const char* argv0) {
  int i = 1;
  auto value = [&](const char* name) -> std::string {
    if (i + 1 >= argc) {
      std::cerr << "error: " << argv0 << ": " << name << " requires a value\n";
      std::exit(2);
    }
    return argv[++i];
  };
  for (; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--config") {
      opt->config_path = value("--config");
    } else if (arg == "--video") {
      opt->video = value("--video");
    } else if (arg == "--out-dir") {
      opt->out_dir = value("--out-dir");
    } else if (arg == "--warmup") {
      opt->warmup = std::stol(value("--warmup"));
    } else if (arg == "--max-frames") {
      opt->max_frames = std::stol(value("--max-frames"));
    } else if (arg == "--slow-consumer-ms") {
      opt->slow_consumer_ms = std::stol(value("--slow-consumer-ms"));
    } else if (arg == "--verify-frames") {
      opt->verify_frames = true;
    } else if (arg == "--gpu-id") {
      opt->gpu_id = std::stoi(value("--gpu-id"));
    } else if (arg == "--detector") {
      opt->detector = value("--detector");
    } else if (arg == "-h" || arg == "--help") {
      std::cerr << "usage: " << argv0
                << " --config PATH --video PATH --out-dir DIR\n"
                << "  [--warmup N] [--max-frames N] [--verify-frames]\n"
                << "  [--slow-consumer-ms N] [--gpu-id N] [--detector near|far]\n"
                << "  plus runner-specific options\n";
      std::exit(0);
    } else if (extra) {
      ExtraOptionContext ctx;
      ctx.i = i;
      ctx.argc = argc;
      ctx.argv = argv;
      if (!extra(ctx)) {
        std::cerr << "error: unknown option " << arg << "\n";
        return false;
      }
      i = ctx.i;
    } else {
      std::cerr << "error: unknown option " << arg << "\n";
      return false;
    }
  }
  return true;
}

struct RunnerMeta {
  std::string approach;             // "cpp_ort" / "cpp_ds"
  std::string backend_name;         // "onnxruntime-cpp" / "deepstream-cpp"
  std::string source_index_domain;  // "frame_index" / "source_index"
  std::string pts_source;           // e.g. "source_pts_pos_msec"
  std::string precision = "fp32";
  std::string detector_variant;
  // role -> model path (sha256 computed from disk at write time).
  std::vector<std::pair<std::string, std::string>> models;
  std::map<std::string, std::string> versions;
  std::vector<std::string> notes;           // static caveats for the report
  std::map<std::string, std::string> spans;  // span definitions per field
  std::string config_snapshot;               // JSON object of the config
};

// --- record serializers (schema shared with the Python runners) ----------

inline std::string escape(const std::string& s) {
  return baseline_meta::json_escape(s);
}

// One frame's accuracy payload, kept compact between the measured loop and
// serialization so building the JSON does not land inside the steady span.
struct AccuracyRecord {
  std::uint64_t frame_index = 0;
  std::uint64_t source_index = 0;
  std::int64_t pts_ns = -1;
  int width = 0;
  int height = 0;
  std::optional<face::Face> face;
};

// The identity-only manifest line (fingerprinted lines are written from
// ResolvedVerifyFrame in verify mode).
struct ManifestRecord {
  std::uint64_t frame_index = 0;
  std::uint64_t source_index = 0;
  std::int64_t pts_ns = -1;
  int width = 0;
  int height = 0;
};

inline std::string accuracy_line(const std::string& approach,
                                 std::uint64_t frame_index,
                                 std::uint64_t source_index,
                                 std::int64_t pts_ns, int width, int height,
                                 const face::Face* face, bool first_call) {
  std::ostringstream os;
  os << std::setprecision(9);
  os << "{\"approach\":\"" << escape(approach) << "\",\"frame_index\":"
     << frame_index << ",\"source_index\":" << source_index
     << ",\"pts_ns\":" << pts_ns << ",\"status\":\"ok\",\"width\":"
     << width << ",\"height\":" << height;
  if (first_call) os << ",\"first_call\":true";
  if (face) {
    os << ",\"face\":{\"score\":" << face->score << ",\"presence\":"
       << face->presence << ",\"box\":[" << face->box[0] << ","
       << face->box[1] << "," << face->box[2] << "," << face->box[3] << "]"
       << ",\"box_source\":\"detector\",\"keypoints\":[";
    for (size_t i = 0; i < face->keypoints.size(); ++i) {
      if (i) os << ",";
      os << "[" << face->keypoints[i].x << "," << face->keypoints[i].y << "]";
    }
    os << "],\"landmarks\":[";
    for (size_t i = 0; i < face->landmarks.size(); ++i) {
      if (i) os << ",";
      os << "[" << face->landmarks[i].x << "," << face->landmarks[i].y << ","
         << face->landmarks[i].z << "]";
    }
    // Close the landmarks array, the face object and the record.
    os << "]}}";
  } else {
    os << ",\"face\":null}";
  }
  return os.str();
}

// Frame-local or terminal error record. Identity fields are included when the
// result carries them (has_frame); otherwise only the ordinal is known.
inline std::string error_line(const std::string& approach,
                              const face::Result& result,
                              const std::string& message) {
  std::ostringstream os;
  os << "{\"approach\":\"" << escape(approach) << "\",\"frame_index\":"
     << result.frame_index << ",\"source_index\":" << result.source_index
     << ",\"pts_ns\":" << result.pts_ns << ",\"status\":\"error\",\"error\":\""
     << escape(message.empty() ? result.error : message) << "\"";
  if (result.has_frame) {
    os << ",\"width\":" << result.width << ",\"height\":" << result.height;
  }
  os << "}";
  return os.str();
}

inline std::string manifest_line(std::uint64_t frame_index,
                                 std::uint64_t source_index,
                                 std::int64_t pts_ns, int width, int height,
                                 const Fingerprint* fingerprint,
                                 const bool* buffer_stable) {
  std::ostringstream os;
  os << std::setprecision(6);
  os << "{\"frame_index\":" << frame_index << ",\"source_index\":"
     << source_index << ",\"pts_ns\":" << pts_ns << ",\"width\":" << width
     << ",\"height\":" << height;
  if (fingerprint) {
    char hex[24];
    std::snprintf(hex, sizeof(hex), "%016llx",
                  static_cast<unsigned long long>(fingerprint->dhash));
    os << ",\"dhash\":\"" << hex << "\",\"mean_rgb\":["
       << fingerprint->mean_rgb[0] << "," << fingerprint->mean_rgb[1] << ","
       << fingerprint->mean_rgb[2] << "],\"hist\":[";
    for (int i = 0; i < 24; ++i) {
      if (i) os << ",";
      os << fingerprint->hist[i];
    }
    os << "]";
  }
  if (buffer_stable) {
    os << ",\"buffer_stable\":" << (*buffer_stable ? "true" : "false");
  }
  os << "}";
  return os.str();
}

inline face_eval::ChannelOrder channel_order(face::PixelFormat format) {
  switch (format) {
    case face::PixelFormat::kBgr8:
      return face_eval::ChannelOrder::kBgr;
    case face::PixelFormat::kRgba8:
      return face_eval::ChannelOrder::kRgba;
    case face::PixelFormat::kBgra8:
      return face_eval::ChannelOrder::kBgra;
  }
  return face_eval::ChannelOrder::kRgb;
}

// Global PTS quality of a run: "ok" when every frame carried a finite,
// non-negative, strictly increasing timestamp; "unreliable" otherwise.
// Per-range marking is done by the orchestrator from the manifest.
inline std::string pts_quality_of(const std::vector<std::int64_t>& pts_seq) {
  std::int64_t last = -1;
  for (std::int64_t pts : pts_seq) {
    if (pts < 0) return "unreliable";
    if (last >= 0 && pts <= last) return "unreliable";
    last = pts;
  }
  return pts_seq.empty() ? "unreliable" : "ok";
}

inline std::string config_snapshot_json(const face::Config& config) {
  std::ostringstream os;
  os << std::setprecision(9);
  os << "{\"pretrained_dir\":\"" << escape(config.pretrained_dir)
     << "\",\"detector\":{\"variant\":\"" << escape(config.detector.variant)
     << "\"},\"face\":{\"min_score\":" << config.face.min_score
     << ",\"nms_iou\":" << config.face.nms_iou
     << ",\"min_detection_confidence\":"
     << (config.face.has_min_detection_confidence
             ? std::to_string(config.face.min_detection_confidence)
             : "null")
     << ",\"min_face_presence_confidence\":"
     << config.face.min_face_presence_confidence
     << ",\"min_tracking_confidence\":" << config.face.min_tracking_confidence
     << "},\"source\":{\"video\":\"" << escape(config.source.video)
     << "\",\"fallback_fps\":" << config.source.fallback_fps << "},"
     << "\"runtime\":{\"gpu_id\":" << config.runtime.gpu_id << ",\"providers\":[";
  for (size_t i = 0; i < config.runtime.providers.size(); ++i) {
    if (i) os << ",";
    os << "\"" << escape(config.runtime.providers[i]) << "\"";
  }
  os << "],\"timing\":" << (config.runtime.timing ? "true" : "false")
     << ",\"debug_timing\":" << (config.runtime.debug_timing ? "true" : "false")
     << ",\"deliver_frames\":"
     << (config.runtime.deliver_frames ? "true" : "false") << "},"
     << "\"deepstream\":{\"output_width\":" << config.deepstream.output_width
     << ",\"output_height\":" << config.deepstream.output_height
     << ",\"rotate_landmarks\":"
     << (config.deepstream.rotate_landmarks ? "true" : "false")
     << ",\"stall_timeout_ms\":" << config.deepstream.stall_timeout_ms << "},"
     << "\"models\":{\"detector\":\""
     << escape((config.detector.variant == "far" ? config.detector_far
                                                 : config.detector_near)
                   .string())
     << "\",\"landmarker\":\"" << escape(config.landmarker.string()) << "\"}}";
  return os.str();
}

// --- the run skeleton ------------------------------------------------------

namespace detail {

// A delivered frame still waiting for its successor process() call: its
// pixels are re-hashed once the next result is in hand, which verifies the
// owned-pixels delivery contract.
struct PendingVerifyFrame {
  std::uint64_t frame_index = 0;
  std::uint64_t source_index = 0;
  std::int64_t pts_ns = -1;
  int width = 0;
  int height = 0;
  face::PixelFormat format = face::PixelFormat::kBgr8;
  face::Frame frame;
  Fingerprint hash;
};

// Exact fingerprint equality for the delivered-buffer contract. Comparing
// only the dHash (or one histogram bin) misses uniform-frame changes: a
// gradient-free image keeps the same bits while every pixel differs. The
// hash is deterministic over the same bytes, so exact comparison is correct.
inline bool same_fingerprint(const Fingerprint& a, const Fingerprint& b) {
  if (a.dhash != b.dhash) return false;
  for (int i = 0; i < 3; ++i) {
    if (a.mean_rgb[i] != b.mean_rgb[i]) return false;
  }
  for (int i = 0; i < 24; ++i) {
    if (a.hist[i] != b.hist[i]) return false;
  }
  return true;
}

// A resolved verify frame: identity + fingerprint + the stability verdict.
// The Frame itself is released as soon as it is resolved.
struct ResolvedVerifyFrame {
  std::uint64_t frame_index = 0;
  std::uint64_t source_index = 0;
  std::int64_t pts_ns = -1;
  int width = 0;
  int height = 0;
  Fingerprint hash;
  bool stable = false;
  bool stable_known = false;  // false for the final frame (no successor call)
};

}  // namespace detail

// Runs the full evaluation loop against `backend` with `config` (already
// validated and overridden by the caller). `provider_of` reports the live
// provider/delegate string after init(). Returns the process exit code.
template <typename Backend>
int RunEvalMain(const RunOptions& opt, Backend& backend,
                const face::Config& config_in, const RunnerMeta& meta,
                std::string (*provider_of)(Backend&)) {
  face::Config config = config_in;
  if (opt.verify_frames) {
    // Re-run mode: delivered pixels + fingerprints, timing off.
    config.runtime.timing = false;
    config.runtime.debug_timing = false;
    config.runtime.deliver_frames = true;
  } else {
    config.runtime.timing = true;
    // The main run is the no-delivery benchmark; the runners already set
    // this from --verify-frames, but keep the skeleton authoritative.
    config.runtime.deliver_frames = false;
  }

  std::error_code ec;
  std::filesystem::create_directories(opt.out_dir, ec);
  const std::filesystem::path dir(opt.out_dir);
  const std::filesystem::path accuracy_path = dir / (meta.approach + ".jsonl");
  const std::filesystem::path manifest_path =
      dir / (meta.approach + (opt.verify_frames ? ".frames.verify.jsonl"
                                                : ".frames.jsonl"));
  const std::filesystem::path timing_path = dir / (meta.approach + ".timing.json");

  if (!backend.init(config)) {
    std::cerr << "error: init failed: " << backend.last_error() << "\n";
    return 1;
  }
  const double init_ms = backend.init_ms();
  // Capture while the backend is live: provider_description() is empty
  // before init() and after deinit().
  const std::string provider = provider_of(backend);

  // Accuracy/manifest payloads are kept as compact records and serialized
  // after the loop, so JSON formatting stays out of the steady wall span.
  std::vector<AccuracyRecord> accuracy_records;
  std::vector<ManifestRecord> manifest_records;
  std::vector<std::string> error_lines;
  std::vector<std::int64_t> pts_seq;
  std::vector<detail::ResolvedVerifyFrame> resolved;
  detail::PendingVerifyFrame pending;
  bool pending_valid = false;

  face_eval::Collector collector;
  long frames = 0, faces = 0, no_faces = 0;
  int exit_code = 0;
  bool steady_started = false;
  auto steady_start = std::chrono::steady_clock::now();
  auto steady_end = steady_start;

  const auto run_start = std::chrono::steady_clock::now();
  const bool have_warmup = opt.warmup > 0;
  collector.begin_phase(face_eval::Phase::kWarmup);

  while (opt.max_frames == 0 || frames < opt.max_frames) {
    const auto iter_start = std::chrono::steady_clock::now();
    face::Result result = backend.process();
    if (result.status == face::Status::kEndOfStream) break;
    if (result.status == face::Status::kCancelled) {
      std::cerr << "error: cancelled\n";
      exit_code = 1;
      break;
    }
    if (result.status == face::Status::kError) {
      std::cerr << "error: frame " << result.frame_index << ": "
                << result.error << "\n";
      error_lines.push_back(error_line(meta.approach, result, ""));
      exit_code = 1;
      break;
    }
    if (!result.has_frame) continue;  // defensive; kOk always carries a frame

    const bool in_warmup = frames < opt.warmup;
    if (!in_warmup) {
      if (!steady_started) {
        collector.begin_phase(face_eval::Phase::kSteady);
        steady_started = true;
        steady_start = iter_start;
      }
    }
    collector.add(result.timing, result.frame_index);
    if (!in_warmup) {
      steady_end = std::chrono::steady_clock::now();
    }
    ++frames;
    pts_seq.push_back(result.pts_ns);
    if (result.face) {
      ++faces;
    } else {
      ++no_faces;
    }

    if (!opt.verify_frames) {
      // Warm-up == 0 flags the first steady frame; C++ backends do their own
      // warm-up internally, so first_call stays false here (the Python
      // MediaPipe runner sets it). Keep records compact; serialize after the
      // loop so JSON formatting is outside the throughput span.
      AccuracyRecord accuracy;
      accuracy.frame_index = result.frame_index;
      accuracy.source_index = result.source_index;
      accuracy.pts_ns = result.pts_ns;
      accuracy.width = result.width;
      accuracy.height = result.height;
      accuracy.face = std::move(result.face);
      accuracy_records.push_back(std::move(accuracy));
      manifest_records.push_back(ManifestRecord{
          result.frame_index, result.source_index, result.pts_ns, result.width,
          result.height});
    } else if (result.frame) {
      // Move the owned frame out and hash it now. When the NEXT process()
      // returns, re-hash it: identical bits prove the delivered pixels were
      // not clobbered (the frame of result N stays valid afterwards).
      face::Frame frame = std::move(*result.frame);
      const Fingerprint hash =
          fingerprint_pixels(frame.pixels.data(), frame.stride, result.width,
                             result.height, channel_order(frame.format));
      if (pending_valid) {
        const Fingerprint again = fingerprint_pixels(
            pending.frame.pixels.data(), pending.frame.stride, pending.width,
            pending.height, channel_order(pending.format));
        detail::ResolvedVerifyFrame done;
        done.frame_index = pending.frame_index;
        done.source_index = pending.source_index;
        done.pts_ns = pending.pts_ns;
        done.width = pending.width;
        done.height = pending.height;
        done.hash = pending.hash;
        done.stable = detail::same_fingerprint(again, pending.hash);
        done.stable_known = true;
        resolved.push_back(std::move(done));
      }
      pending.frame_index = result.frame_index;
      pending.source_index = result.source_index;
      pending.pts_ns = result.pts_ns;
      pending.width = result.width;
      pending.height = result.height;
      pending.format = frame.format;
      pending.frame = std::move(frame);
      pending.hash = hash;
      pending_valid = true;
    }

    if (opt.slow_consumer_ms > 0) {
      // Deliberately slow consumer: outside every measured span; for
      // DeepStream it fills the bounded queues and raises consumer_wait.
      std::this_thread::sleep_for(std::chrono::milliseconds(opt.slow_consumer_ms));
    }
  }

  // The last pending frame has no successor process() call: its stability
  // contract was never exercised (no buffer_stable field).
  if (pending_valid) {
    detail::ResolvedVerifyFrame done;
    done.frame_index = pending.frame_index;
    done.source_index = pending.source_index;
    done.pts_ns = pending.pts_ns;
    done.width = pending.width;
    done.height = pending.height;
    done.hash = pending.hash;
    done.stable_known = false;
    resolved.push_back(std::move(done));
    pending_valid = false;
  }

  const double run_ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - run_start)
          .count();
  if (steady_started) {
    collector.set_steady_wall_ms(
        std::chrono::duration<double, std::milli>(steady_end - steady_start)
            .count());
  }
  backend.deinit();

  // ---- frame manifest (verify lines carry fingerprints + stability)
  {
    std::ofstream manifest(manifest_path);
    if (!manifest) {
      std::cerr << "error: cannot write " << manifest_path << "\n";
      return 1;
    }
    if (opt.verify_frames) {
      for (const detail::ResolvedVerifyFrame& done : resolved) {
        const bool* stable = done.stable_known ? &done.stable : nullptr;
        manifest << manifest_line(done.frame_index, done.source_index,
                                  done.pts_ns, done.width, done.height,
                                  &done.hash, stable)
                 << "\n";
      }
    } else {
      for (const ManifestRecord& rec : manifest_records) {
        manifest << manifest_line(rec.frame_index, rec.source_index, rec.pts_ns,
                                  rec.width, rec.height, nullptr, nullptr)
                 << "\n";
      }
    }
    manifest.close();
  }

  // ---- accuracy JSONL (header first; buffered so serialization stays out
  // ---- of the steady wall span)
  if (!opt.verify_frames) {
    std::ofstream accuracy(accuracy_path);
    if (!accuracy) {
      std::cerr << "error: cannot write " << accuracy_path << "\n";
      return 1;
    }
    accuracy << std::setprecision(6);
    accuracy << "{\"header\":true,\"approach\":\"" << escape(meta.approach)
             << "\",\"backend\":\"" << escape(meta.backend_name)
             << "\",\"provider\":\"" << escape(provider)
             << "\",\"versions\":{";
    bool first = true;
    for (const auto& [key, value] : meta.versions) {
      if (!first) accuracy << ",";
      accuracy << "\"" << escape(key) << "\":\"" << escape(value) << "\"";
      first = false;
    }
    accuracy << "},\"models\":{";
    first = true;
    for (const auto& [role, path] : meta.models) {
      if (!first) accuracy << ",";
      accuracy << "\"" << escape(role) << "\":{\"path\":\"" << escape(path)
               << "\",\"sha256\":\"" << baseline_meta::sha256_file(path)
               << "\"}";
      first = false;
    }
    accuracy << "},\"detector_variant\":\"" << escape(meta.detector_variant)
             << "\",\"precision\":\"" << escape(meta.precision)
             << "\",\"source_index_domain\":\""
             << escape(meta.source_index_domain)
             << "\",\"pts_source\":\"" << escape(meta.pts_source)
             << "\",\"pts_quality\":\"" << pts_quality_of(pts_seq)
             << "\",\"warmup\":" << opt.warmup
             << ",\"verify_frames\":" << (opt.verify_frames ? "true" : "false")
             << ",\"slow_consumer_ms\":" << opt.slow_consumer_ms
             << ",\"video\":\"" << escape(config.source.video)
             << "\",\"run_wall_ms\":" << run_ms << ",\"frames_total\":" << frames
             << ",\"config\":" << meta.config_snapshot << "}\n";
    for (const AccuracyRecord& rec : accuracy_records) {
      accuracy << accuracy_line(meta.approach, rec.frame_index,
                                rec.source_index, rec.pts_ns, rec.width,
                                rec.height,
                                rec.face ? &*rec.face : nullptr, false)
               << "\n";
    }
    for (const std::string& line : error_lines) accuracy << line << "\n";
    accuracy.close();
  }

  // ---- timing summary (only for the main run: a --verify-frames re-run has
  // ---- timing off and must never clobber the main artifact)
  if (!opt.verify_frames) {
    std::ofstream timing(timing_path);
    if (!timing) {
      std::cerr << "error: cannot write " << timing_path << "\n";
      return 1;
    }
    timing << std::setprecision(6);
    timing << "{\"approach\":\"" << escape(meta.approach)
           << "\",\"backend\":\"" << escape(meta.backend_name)
           << "\",\"init_ms\":" << init_ms << ",\"warmup\":" << opt.warmup
           << ",\"verify_frames\":" << (opt.verify_frames ? "true" : "false")
           << ",\"slow_consumer_ms\":" << opt.slow_consumer_ms
           << ",\"frames\":{\"total\":" << frames << ",\"with_face\":" << faces
           << ",\"no_face\":" << no_faces << "}"
           << ",\"run_wall_ms\":" << run_ms << ",\"spans\":{";
    bool first = true;
    for (const auto& [field, definition] : meta.spans) {
      if (!first) timing << ",";
      timing << "\"" << escape(field) << "\":\"" << escape(definition) << "\"";
      first = false;
    }
    timing << "},\"notes\":[";
    for (size_t i = 0; i < meta.notes.size(); ++i) {
      if (i) timing << ",";
      timing << "\"" << escape(meta.notes[i]) << "\"";
    }
    timing << "],\"collector\":";
    face_eval::write_summary_json(timing, collector.summary());
    timing << "}\n";
    timing.close();
  }

  std::cout << std::fixed << std::setprecision(2);
  std::cout << meta.approach << ": frames " << frames << " (face " << faces
            << ", no-face " << no_faces << ")  init " << init_ms << " ms"
            << "  run " << run_ms << " ms";
  if (run_ms > 0.0) std::cout << "  (" << (frames * 1000.0 / run_ms) << " fps)";
  std::cout << "\n";
  return exit_code;
}

}  // namespace face_eval