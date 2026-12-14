#!/usr/bin/env python3
"""Container-only GPU readiness check, run by container/build.sh and container/test.sh.

Runs real detector inference on the host GPU in the app Python environment and
in the C++ ONNX Runtime library. Provider registration alone is not sufficient
evidence. This is a readiness check, not an accuracy or latency benchmark.
Models must already be prepared through container/build.sh --models.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import tempfile

DETECTOR = "blaze_face_short_range.onnx"
LANDMARKER = "face_landmarks_detector.onnx"


def python_check(python: str, repo: Path) -> None:
    script = r'''
import json, sys
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
repo = Path(sys.argv[1])
sys.path.insert(0, str(repo))
from faceframework.face_pipeline import FacePipeline

p = FacePipeline(str(repo / "pretrained/blaze_face_short_range.onnx"),
                 str(repo / "pretrained/face_landmarks_detector.onnx"),
                 providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
actual = p.det.get_providers()
if actual[0] != "CUDAExecutionProvider":
    raise RuntimeError(f"CUDA EP unavailable: {actual}")
image = cv2.imread(str(repo / "pretrained/portrait.jpg"))
if image is None:
    raise RuntimeError("portrait.jpg missing; download models with --test-image")
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
detections = p.detect(image)
result = p.landmark_single(image, detections[0]) if detections else None
if result is not None and result.landmarks.shape != (478, 3):
    raise RuntimeError(f"landmarker output shape: {result.landmarks.shape}")
print(json.dumps({"python": sys.executable, "ort": ort.__version__,
                  "providers": actual, "detector_outputs": len(detections)}))
'''
    result = subprocess.run([python, "-c", script, str(repo)],
                            capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"Python CUDA inference failed ({python}):\n{result.stderr}")
    print(result.stdout.strip())


CXX_SOURCE = r'''
#include <onnxruntime_cxx_api.h>
#include <cstdio>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "face-gpu-check"};
  Ort::SessionOptions options;
  OrtCUDAProviderOptions cuda{};
  cuda.device_id = 0;
  options.AppendExecutionProvider_CUDA(cuda);  // throws when CUDA is unavailable
  Ort::Session session{env, argv[1], options};
  Ort::AllocatorWithDefaultOptions allocator;
  auto input_name = session.GetInputNameAllocated(0, allocator);
  auto output_name = session.GetOutputNameAllocated(0, allocator);
  Ort::MemoryInfo cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::vector<int64_t> shape{1, 128, 128, 3};
  std::vector<float> input(128 * 128 * 3, 0.0f);
  Ort::Value x = Ort::Value::CreateTensor<float>(cpu, input.data(), input.size(),
                                                 shape.data(), shape.size());
  const char* in_names[] = {input_name.get()};
  const char* out_names[] = {output_name.get()};
  auto outputs = session.Run(Ort::RunOptions{nullptr}, in_names, &x, 1, out_names, 1);
  if (outputs.empty() || outputs[0].GetTensorTypeAndShapeInfo().GetElementCount() == 0) {
    std::fprintf(stderr, "empty CUDA output\n");
    return 1;
  }
  std::printf("C++ CUDA inference OK\n");
  return 0;
}
'''


def cxx_check(repo: Path) -> None:
    build = repo / "build"
    build.mkdir(parents=True, exist_ok=True)
    binary = build / "container-gpu-check"
    with tempfile.NamedTemporaryFile("w", suffix=".cpp", dir=build, delete=False) as handle:
        handle.write(CXX_SOURCE)
        source_path = handle.name
    compile_cmd = ["g++", "-std=c++17", "-O0", source_path,
                   "-I/opt/ort/include", "-L/opt/ort/lib", "-Wl,-rpath,/opt/ort/lib",
                   "-lonnxruntime", "-o", str(binary)]
    try:
        compiled = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
        if compiled.returncode:
            raise RuntimeError(f"C++ GPU check failed to compile:\n{compiled.stderr}")
        model = repo / "pretrained" / DETECTOR
        result = subprocess.run([str(binary), str(model)], capture_output=True,
                                text=True, check=False)
    finally:
        Path(source_path).unlink(missing_ok=True)
    if result.returncode:
        raise RuntimeError(f"C++ CUDA inference failed:\n{result.stderr}")
    print(result.stdout.strip())


def main() -> int:
    default_repo = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=default_repo)
    args = parser.parse_args()
    repo = args.repo.resolve()
    for name in (DETECTOR, LANDMARKER):
        if not (repo / "pretrained" / name).is_file():
            raise SystemExit(f"missing model {name}; run container/build.sh --models first")
    python_check("/opt/face-app/bin/python", repo)
    cxx_check(repo)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
