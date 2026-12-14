# Vision pipeline

Each frame produces landmarks for the largest confident face, or a no-face result.

```mermaid
flowchart LR
    F[Video frame] --> D[Detect faces]
    D --> S[Select largest face]
    S -->|Face found| C[Align and crop]
    C --> L[Estimate 478 landmarks]
    L --> P[Project to frame]
    P --> R[Face result]
    S -->|No confident face| N[No-face result]
```

## Stages

1. **Detect:** BlazeFace locates faces and eye keypoints. Near- and far-range
   models are available.
2. **Select:** combine overlapping detections and select the largest face
   above the confidence threshold.
3. **Crop:** use the eyes to orient an expanded face region. Rotate and resize
   it for the landmark model.
4. **Landmark:** estimate 478 points and project them back onto the frame.
5. **Return:** provide the result, with optional frame pixels and timings. The
   GTK example displays the annotated frame.

## Implementations

- **DeepStream:** `nvinfer` runs both models. Custom CUDA preprocessing
  produces the rotated crop.
- **Python and C++ ONNX Runtime:** implement the same general pipeline.
- **MediaPipe:** provides the evaluation reference.

The backends do not track multiple faces. Physical camera support has not been
verified.

See [extending](extending.md) for source locations and model contracts, and
[evaluation](evaluation.md) for comparisons.
