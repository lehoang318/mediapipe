# Extending the project

This DeepStream proof of concept is a starting point for new hardware, models,
and processing stages. See the [pipeline](pipeline.md) and
[hardware](hardware-porting.md) guides first.

## C++ backend interfaces

The separately installable `face::ds` and `face::ort` libraries share the
`face::common` result, timing, and configuration types.

| Interface | Header |
|---|---|
| DeepStream | `backends/deepstream/include/face_ds/face_ds.hpp` |
| ONNX Runtime | `backends/onnxruntime/include/face_ort/face_ort.hpp` |
| Shared types | `common/include/face/face.hpp`, `common/include/face/config.hpp` |

```mermaid
flowchart LR
    I[init] --> P[process loop] --> D[deinit]
    C[configure or request_stop] -.-> P
```

- The owner thread calls `init()`, `process()`, and `deinit()`.
- `configure()` and `request_stop()` may run on another thread. Cancellation is
  best effort; it cannot force a blocking SDK call to end.
- Results include identity, configuration revision, face or no-face status,
  optional owned pixels, and tri-state timing fields.
- Callers own statistics and warm-up collection. `examples/gtk/` demonstrates
  both backends with a shared UI.

## Change a model

Set model paths under `[models]` in the runtime config. A path-only replacement
must preserve the input, output, preprocessing, and decoding contracts.

| Model | Expected contract |
|---|---|
| Near detector | 128×128 input; 896 BlazeFace anchors. |
| Far detector | 192×192 input; 2304 BlazeFace anchors. |
| Landmarker | 256×256 face crop; 478 three-dimensional landmarks (1434 values), plus other outputs. |

- ONNX Runtime infers the detector decoder from input size.
- DeepStream uses `detector.variant` and expects the corresponding model.
- A different architecture may require new preprocessing, tensor names and
  shapes, decoding, result types, and generated DeepStream configs.
- Check both backends if they must continue to implement the same pipeline.

## Add a DeepStream stage

```mermaid
flowchart LR
    S[Source] --> D[Detector]
    D --> P[Rotated preprocessing]
    P --> L[Landmarker]
    L --> T[Decode tensors at source probe]
    T --> F[Optional frame delivery]
```

- Pipeline and generated configs: `backends/deepstream/src/face_ds.cpp`.
- Rotated crop plugin: `backends/deepstream/src/rotated_preprocess.cpp`.
- Follow the existing `nvinfer`, `nvdspreprocess`, and `write_*_config` code
  when adding a stage.
- Decode landmark tensors at the landmarker source-pad probe. Frame delivery
  converts the buffer to system memory and loses the tensor metadata.
- Account for metadata lifetime and frame ownership in downstream stages.

## Change processing or output

- Python math: `faceframework/face_pipeline.py`.
- Python largest-face wrapper: `faceframework/pipeline.py`.
- C++ detection decoding: `backends/onnxruntime/src/decode.cpp` and
  `backends/deepstream/src/decode.cpp`. Keep them aligned when needed.
- Shared result and configuration types: `common/`. Update consumers when
  changing their contract.
- GTK rendering: `examples/gtk/render.cpp`. UI and worker management:
  `examples/gtk/ui.cpp`.

## Validate changes

- Use [model parity](setup.md#prepare-the-models) after conversion.
- Use [four-way evaluation](evaluation.md) after pipeline changes.
- Compare accuracy, aligned frame coverage, and timing. These help distinguish
  model changes from preprocessing or integration errors.
