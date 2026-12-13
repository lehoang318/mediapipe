// Concurrency stress for the configure()/process()/request_stop() protocol
// under ThreadSanitizer. One thread owns init/process/deinit while another
// hammers configure(); results must carry monotonically non-decreasing
// revisions and TSan must report no races.
//
// Environment note (2026-12, Ubuntu 24.04 + ORT 1.30 + OpenCV 4.10): the
// TSan-instrumented build aborts with the known "unexpected memory mapping"
// FATAL or segfaults nondeterministically; the one run that completed
// reported races only inside ORT/OpenCV internal allocation paths, none in
// the configuration protocol. The unsanitized build of this same program is
// stable under millions of concurrent configure() calls (monotonic
// revisions, no crashes), and the sequential boundary contract is covered by
// ort_consumer/ds_consumer. Re-run the TSan build where the sanitizer is
// stable before relying on it.
//
// Build (CPU provider only; TSan + CUDA drivers is a bad combination):
//   g++ -std=c++17 -O1 -g -fsanitize=thread \
//       -Icommon/include -Icommon/src -Ionnxruntime/include -Ithird_party \
//       -I"$HOME/.local/include/onnxruntime-gpu_cuda13-1.30.0" \
//       -I"$HOME/.local/include/opencv4" \
//       tests/consumer/tsan_configure.cpp \
//       common/src/config.cpp common/src/anchors.cpp \
//       onnxruntime/src/face_ort.cpp onnxruntime/src/face_pipeline.cpp \
//       onnxruntime/src/decode.cpp onnxruntime/src/source.cpp \
//       -L"$HOME/.local/lib" -lonnxruntime -lopencv_core -lopencv_imgproc \
//       -lopencv_videoio -Wl,-rpath,"$HOME/.local/lib" \
//       -o build/tsan_configure
//
// Usage: build/tsan_configure VIDEO

#include <face/config.hpp>
#include <face/face.hpp>
#include <face_ort/face_ort.hpp>

#include <atomic>
#include <cstdint>
#include <iostream>
#include <thread>

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: tsan_configure VIDEO\n";
    return 2;
  }
  face::LoadResult loaded = face::LoadConfig("");
  if (!loaded.ok) {
    std::cerr << "config: " << loaded.error << "\n";
    return 1;
  }
  face::Config config = std::move(loaded.config);
  config.source.video = argv[1];
  config.source.has_camera = false;
  config.runtime.providers = {"CPUExecutionProvider"};
  config.runtime.timing = true;

  face_ort::FaceOrt backend;
  if (!backend.init(config)) {
    std::cerr << "init: " << backend.last_error() << "\n";
    return 1;
  }

  std::atomic<bool> run_done{false};
  std::atomic<long> configure_calls{0};
  std::atomic<long> rejected_calls{0};

  std::thread hammer([&] {
    long i = 0;
    while (!run_done.load()) {
      face::RuntimeConfig rc;
      rc.min_score = 0.5f + 0.001f * (i % 100);
      rc.nms_iou = 0.3f + 0.001f * (i % 50);
      const face::ConfigureResult cr = backend.configure(rc);
      if (cr.ok) {
        ++configure_calls;
      } else {
        ++rejected_calls;
      }
      // Mix in invalid updates: they must be rejected without changing the
      // revision, concurrently with frame snapshots.
      if (i % 7 == 0) {
        face::RuntimeConfig bad;
        bad.min_score = 1.5f;
        bad.nms_iou = 0.5f;
        backend.configure(bad);
      }
      ++i;
      std::this_thread::yield();
    }
  });

  long frames = 0;
  std::uint32_t last_revision = 0;
  bool first = true;
  while (frames < 100000) {
    const face::Result result = backend.process();
    if (result.status == face::Status::kEndOfStream) break;
    if (result.status != face::Status::kOk) {
      std::cerr << "process error: " << result.error << "\n";
      run_done = true;
      hammer.join();
      backend.deinit();
      return 1;
    }
    if (first) {
      first = false;
    } else if (result.config_revision < last_revision) {
      std::cerr << "revision went backwards: " << last_revision << " -> "
                << result.config_revision << "\n";
      run_done = true;
      hammer.join();
      backend.deinit();
      return 1;
    }
    last_revision = result.config_revision;
    ++frames;
  }
  run_done = true;
  hammer.join();

  backend.deinit();
  std::cout << "tsan_configure: frames " << frames << ", configure ok "
            << configure_calls << ", rejected " << rejected_calls
            << ", final revision " << last_revision << "\n";
  return 0;
}
