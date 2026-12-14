"""Locate the ONNX models the app needs in the pretrained directory.

The models are prepared on the host (download and tflite-to-ONNX conversion,
see tools/download_models.py and tools/convert_to_onnx.py). The app image has no
TensorFlow, so the app never downloads or converts; it reports what is missing.
"""

from __future__ import annotations

from pathlib import Path

DETECTOR_ONNX = "blaze_face_short_range.onnx"
FULL_RANGE_DETECTOR_ONNX = "blaze_face_full_range.onnx"
LANDMARKER_ONNX = "face_landmarks_detector.onnx"

DETECTORS = {"near": DETECTOR_ONNX, "far": FULL_RANGE_DETECTOR_ONNX}


def ensure_models(pretrained_dir: str | Path, log=print):
    """Return (detectors, landmarker) as paths; exit with instructions if missing.

    ``detectors`` maps "near" -> short-range detector ONNX and "far" ->
    full-range detector ONNX.
    """
    directory = Path(pretrained_dir)
    detectors = {name: directory / file for name, file in DETECTORS.items()}
    landmarker = directory / LANDMARKER_ONNX
    required = (*detectors.values(), landmarker)

    missing = [p.name for p in required if not p.exists()]
    if missing:
        raise SystemExit(
            f"error: missing ONNX models in {directory}: {', '.join(missing)}\n"
            "       prepare them on the host: container/build.sh --models,"
            " then container/build.sh --convert (see setup.md, step 4)")
    log("[models] using " + ", ".join(str(p) for p in required))
    return detectors, landmarker
