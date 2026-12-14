// face_gtk_ds — GTK4 display app for the DeepStream backend.
//
// Runs face::ds over a video file or camera, shows the annotated frame and
// prints the FIFO-based runtime report on exit. The shared UI module is
// examples/gtk/ui.{h,cpp}; backend selection is a build-time choice and
// gtk.backend in the config must name this binary's backend.

#include "ui.h"

#include <face_ds/face_ds.hpp>

#include <iostream>
#include <string>

namespace {

class DsBackend : public face_gtk::Backend {
 public:
  bool init(const face::Config& config) override { return ds_.init(config); }
  face::Result process() override { return ds_.process(); }
  face::ConfigureResult configure(
      const face::RuntimeConfig& runtime) override {
    return ds_.configure(runtime);
  }
  void request_stop() override { ds_.request_stop(); }
  void deinit() override { ds_.deinit(); }
  double init_ms() const override { return ds_.init_ms(); }
  const std::string& last_error() const override { return ds_.last_error(); }
  std::string describe() const override { return "deepstream"; }

 private:
  face_ds::FaceDs ds_;
};

}  // namespace

int main(int argc, char** argv) {
  const face_gtk::Options opt = face_gtk::parse_options(argc, argv, "ds");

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
  if (!face_gtk::prepare_config(opt, "ds", &config, &error)) {
    std::cerr << "error: " << error << "\n";
    return 1;
  }

  DsBackend backend;
  return face_gtk::run(backend, opt, config);
}