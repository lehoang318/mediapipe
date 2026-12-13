# TODO
## Objectives
Demonstrate various approaches of deploying MediaPipe Face Framework on NVIDIA Hardware

## Variants
- Python with MediaPipe
- C++ with pretrained models
  - onnxruntime
  - deepstream

## C++ Library API
- init()
- process()
- deinit()
- configure(): update parameters (such as threshold) at runtime

## Profiling
- core
  - frame capture
  - face detection
  - landmark extraction
  - a separeted warm-up metrics
  - runtime metrics (max 1024 sample queue)
- debug mode - more details

## Evaluation
- inputs
  - json configuration file
  - path to a video file

- outputs: summary report which compares the three approaches
  - accuracy in which python mediapipe is the anchor of truth
  - core runtime metrics

## Example - GTK GUI
- inputs
  - json configuration file
  - video file/camera

- gui: video with annotation

- events
  - termination
    - `ctrl+w`
    - `alt+f4`
    - stream end

- termination hook: runtime statistic report

## Directory structure
```
container/
  build.sh
  run.sh
  ...
deepstream/
  CMakeLists.txt
onnxruntime/
  CMakeLists.txt
eval/
  CMakeLists.txt
examples/
  gtk/
CMakeLists.txt
```
