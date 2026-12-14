# face-framework

A DeepStream proof of concept for face detection and 478-point facial landmarks.
Adapt it to other NVIDIA hardware, models, or processing stages.

```mermaid
flowchart LR
    A[Video frame] --> B[Detect face] --> C[Estimate landmarks] --> D[Face result]
    B -->|No face| E[No-face result]
```

The project also includes Python and C++ ONNX Runtime implementations, plus
evaluation against MediaPipe. See the [pipeline guide](docs/pipeline.md).

## Example platform

- Linux x86-64, GeForce RTX 3060, NVIDIA driver `590.48.01`.
- DeepStream 9.0 in Docker.
- Other platforms require compatibility checks and may need changes.
- Camera support has not been verified with a physical camera.

See [hardware porting](docs/hardware-porting.md) for adaptation guidance.

## Quick start

Install Docker, the NVIDIA driver, NVIDIA Container Toolkit, and Python with
`venv` support. GTK also needs a display. See [setup](docs/setup.md) for details.

From the repository root:

```bash
container/build.sh --gtk
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
container/build.sh --models
container/build.sh --convert
container/run.sh --gtk --backend ds --video /path/to/clip.mp4
```

- C++ builds, applications, and evaluation run in Docker.
- Model download and conversion run on the host in `.venv`.
- The first DeepStream run may build TensorRT engines.
- Close the window, press Ctrl+W, or send Ctrl+C to stop.

## Documentation

| Guide | Contents |
|---|---|
| [Setup and usage](docs/setup.md) | Build, prepare models, and run |
| [Vision pipeline](docs/pipeline.md) | Processing stages and implementations |
| [Hardware porting](docs/hardware-porting.md) | Adapt to other NVIDIA platforms |
| [Jetson AGX Orin example](docs/jetson-orin.md) | Porting example for JetPack 6.2.2 |
| [Extending the project](docs/extending.md) | Interfaces, models, and stages |
| [Evaluation](docs/evaluation.md) | Compare results and performance |

## Project layout

| Path | Purpose |
|---|---|
| `backends/deepstream/` | C++ DeepStream backend |
| `backends/onnxruntime/` | C++ ONNX Runtime backend |
| `common/` | Shared C++ types, configuration, and anchors |
| `faceframework/`, `main.py` | Python pipeline and preview |
| `examples/gtk/` | GTK display for either C++ backend |
| `config/` | Runtime and GTK configuration |
| `eval/` | Evaluation runners and reports |
| `container/` | Docker image and wrappers |
| `tools/` | Host model preparation and parity tools |
| `pretrained/`, `runs/` | Models and generated evaluation results |

## Models and license

- Models and algorithm design: Google's [Face Detection](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector),
  [Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker),
  and [MediaPipe](https://github.com/google-ai-edge/mediapipe) (Apache-2.0).
- Paper: Bazarevsky et al., *BlazeFace: Sub-millisecond Neural Face Detection
  on Mobile GPUs*, arXiv:1907.05047.
- Model files retain their original license. This project is MIT licensed; see
  [LICENSE](LICENSE).
