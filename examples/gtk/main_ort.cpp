// face_gtk_ort — GTK4 display app for the ONNX Runtime backend.
//
// Runs face::ort over a video file or camera, shows the annotated frame and
// prints the FIFO-based runtime report on exit. The shared UI module is
// examples/gtk/ui.{h,cpp}; backend selection is a build-time choice and
// gtk.backend in the config must name this binary's backend.

#include "ui.h"

#include <face_ort/face_ort.hpp>

#include <iostream>
#include <string>

namespace {

class OrtBackend : public face_gtk::Backend {
 public:
  bool init(const face::Config& config) override {
    return ort_.init(config);
  }
  face::Result process() override { return ort_.process(); }
  face::ConfigureResult configure(
      const face::RuntimeConfig& runtime) override {
    return ort_.configure(runtime);
  }
  void request_stop() override { ort_.request_stop(); }
  void deinit() override { ort_.deinit(); }
  double init_ms() const override { return ort_.init_ms(); }
  const std::string& last_error() const override { return ort_.last_error(); }
  std::string describe() const override {
    const std::string& providers = ort_.provider_description();
    return providers.empty() ? std::string("onnxruntime")
                             : "onnxruntime (" + providers + ")";
  }

 private:
  face_ort::FaceOrt ort_;
};

}  // namespace

int main(int argc, char** argv) {
  const face_gtk::Options opt = face_gtk::parse_options(argc, argv, "ort");

  face::LoadResult loaded = face::LoadConfig(opt.config_path);
  if (!loaded.ok) {
    std::cerr << "error: " << loaded.error << "\n";
    return 1;
  }
  face::Config config = std::move(loaded.config);
  for (const std::string& warning : config.warnings) {
    std::cerr << "[config] " << warning << "\n";
  }

  std::string error;
  if (!face_gtk::prepare_config(opt, "ort", &config, &error)) {
    std::cerr << "error: " << error << "\n";
    return 1;
  }

  OrtBackend backend;
  return face_gtk::run(backend, opt, config);
}