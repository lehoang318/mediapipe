"""Shared helpers for the Python evaluation runners.

This is a library, not a runner: neither eval.runners.ort nor
eval.runners.mediapipe may import the other, and the JSONL/JSON schemas are
the contract with the orchestrator (eval/run.py) and the C++ runners
(eval/runners/runner_common.h). Every helper here exists to keep those two
schemas identical across all four approaches.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

# Field sets accepted by eval.collector.Collector. The Python ONNX Runtime
# runner mirrors the C++ fields; the MediaPipe reference reports only the
# overall call plus the three structurally unavailable stages.
CORE_FIELDS = ("capture", "detect", "landmark", "consumer_wait", "active", "total")
MP_FIELDS = ("overall", "capture", "detect", "landmark")


def pos_msec_to_ns(msec: float) -> int:
    """CAP_PROP_POS_MSEC -> integer ns; -1 when missing/invalid.

    Same conversion as the C++ ONNX Runtime source (backends/onnxruntime/src/source.cpp).
    """
    if not math.isfinite(msec) or msec < 0.0:
        return -1
    return int(round(msec * 1e6))


def pts_quality(pts_seq: Sequence[int]) -> str:
    """"ok" when every frame carried a finite, non-negative, strictly
    increasing timestamp; "unreliable" otherwise."""
    last = -1
    for pts in pts_seq:
        if pts < 0:
            return "unreliable"
        if last >= 0 and pts <= last:
            return "unreliable"
        last = pts
    return "ok" if pts_seq else "unreliable"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_snapshot(cfg, detector_variant: Optional[str] = None) -> dict:
    """The resolved shared config, same shape as the C++ runners' snapshot.

    `detector_variant` records a runner `--detector` override so the header
    does not contradict `detector_variant`."""
    variant = detector_variant or cfg.detector.variant
    detector = cfg.model_path(
        "detector_far" if variant == "far" else "detector_near")
    return {
        "pretrained_dir": cfg.pretrained_dir,
        "detector": {"variant": variant},
        "face": {
            "min_score": cfg.face.min_score,
            "nms_iou": cfg.face.nms_iou,
            "min_detection_confidence": cfg.face.min_detection_confidence,
            "min_face_presence_confidence": cfg.face.min_face_presence_confidence,
            "min_tracking_confidence": cfg.face.min_tracking_confidence,
        },
        "source": {"video": cfg.source.video,
                   "fallback_fps": cfg.source.fallback_fps},
        "runtime": {
            "gpu_id": cfg.runtime.gpu_id,
            "providers": list(cfg.runtime.providers),
            "timing": cfg.runtime.timing,
            "debug_timing": cfg.runtime.debug_timing,
            "deliver_frames": cfg.runtime.deliver_frames,
        },
        "deepstream": {
            "output_width": cfg.deepstream.output_width,
            "output_height": cfg.deepstream.output_height,
            "rotate_landmarks": cfg.deepstream.rotate_landmarks,
            "stall_timeout_ms": cfg.deepstream.stall_timeout_ms,
        },
        "models": {"detector": str(detector),
                   "landmarker": str(cfg.model_path("landmarker"))},
    }


def dumps(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), allow_nan=False)


def accuracy_record(approach: str, frame_index: int, source_index: int,
                    pts_ns: int, width: int, height: int,
                    face: Optional[dict], first_call: bool = False) -> dict:
    """One accuracy JSONL record. `face` is None on no-face frames; its
    score/presence/keypoints/box members are nullable (the MediaPipe
    reference reports null, never 0)."""
    record = {
        "approach": approach,
        "frame_index": frame_index,
        "source_index": source_index,
        "pts_ns": pts_ns,
        "status": "ok",
        "width": width,
        "height": height,
    }
    if first_call:
        record["first_call"] = True
    record["face"] = face
    return record


def manifest_record(frame_index: int, source_index: int, pts_ns: int,
                    width: int, height: int,
                    fingerprint=None, buffer_stable: Optional[bool] = None) -> dict:
    """One frame-manifest record (the alignment source). Fingerprints are
    present only in --verify-frames runs."""
    record = {
        "frame_index": frame_index,
        "source_index": source_index,
        "pts_ns": pts_ns,
        "width": width,
        "height": height,
    }
    if fingerprint is not None:
        record["dhash"] = fingerprint.dhash_hex
        record["mean_rgb"] = list(fingerprint.mean_rgb)
        record["hist"] = list(fingerprint.hist)
    if buffer_stable is not None:
        record["buffer_stable"] = buffer_stable
    return record


def timing_document(approach: str, backend: str, init_ms: float, warmup: int,
                    verify_frames: bool, slow_consumer_ms: int,
                    frames_total: int, faces: int, no_faces: int,
                    run_wall_ms: float, spans: Dict[str, str],
                    notes: List[str], collector_summary: dict) -> dict:
    return {
        "approach": approach,
        "backend": backend,
        "init_ms": init_ms,
        "warmup": warmup,
        "verify_frames": verify_frames,
        "slow_consumer_ms": slow_consumer_ms,
        "frames": {"total": frames_total, "with_face": faces,
                   "no_face": no_faces},
        "run_wall_ms": run_wall_ms,
        "spans": spans,
        "notes": notes,
        "collector": collector_summary,
    }