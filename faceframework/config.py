"""Configuration loading for the face framework.

Reads ``config.json`` (repo root by default) and merges it over built-in
defaults, so a missing file or missing key never breaks a run.

Legacy keys are migrated explicitly:

=========== ================================= ==============================
Legacy key    New key
=========== ================================= ==============================
video.fallback_fps  source.fallback_fps
camera.fps          source.camera_fps
deepstream.timing_max_age_frames
                   deepstream.inflight_max_age_frames
=========== ================================= ==============================

New and legacy keys may coexist; the new key wins and a warning is printed.
Identical values are accepted silently. ``face.min_score``, ``face.nms_iou``,
``display.window`` and ``pretrained_dir`` are unchanged.

Relative paths inside a config file resolve against the config file's
directory (``pretrained_dir``); ``models.*`` resolve against ``pretrained_dir``.
The default ``config.json`` at the repo root keeps the historical behavior.
These are the same rules ``common/src/config.cpp`` implements for the C++
backends, so Python and C++ resolve one file identically.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

from . import REPO_ROOT

DEFAULTS = {
    "pretrained_dir": "pretrained",
    "models": {
        "detector_near": "blaze_face_short_range.onnx",
        "detector_far": "blaze_face_full_range.onnx",
        "landmarker": "face_landmarks_detector.onnx",
        "face_landmarker_task": "face_landmarker.task",
    },
    "detector": {"variant": "near"},
    "face": {
        "min_score": 0.7,
        "nms_iou": 0.5,
        # MediaPipe task settings (eval runner). A null
        # min_detection_confidence falls back to min_score.
        "min_detection_confidence": None,
        "min_face_presence_confidence": 0.5,
        "min_tracking_confidence": 0.5,
    },
    "source": {
        "video": None,
        "camera": None,
        "fallback_fps": 30.0,
        "camera_fps": 30.0,
        "pace": False,
    },
    "runtime": {
        "gpu_id": 0,
        "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "timing": False,
        "debug_timing": False,
        "deliver_frames": False,
    },
    "deepstream": {
        "output_width": 1280,
        "output_height": 720,
        "rotate_landmarks": True,
        "preprocess_lib_path": "",
        "stall_timeout_ms": 30000,
        "inflight_max_age_frames": 64,
        "inflight_max_entries": 256,
    },
    "display": {"window": "face_framework"},
    "eval": {},
    "gtk": {},
}

# (legacy section, legacy key) -> (new section, new key)
_LEGACY_MOVES = (
    (("video", "fallback_fps"), ("source", "fallback_fps")),
    (("camera", "fps"), ("source", "camera_fps")),
    (("deepstream", "timing_max_age_frames"),
     ("deepstream", "inflight_max_age_frames")),
)

_KNOWN_PROVIDERS = ("CUDAExecutionProvider", "CPUExecutionProvider")


@dataclass
class ModelsConfig:
    detector_near: str = "blaze_face_short_range.onnx"
    detector_far: str = "blaze_face_full_range.onnx"
    landmarker: str = "face_landmarks_detector.onnx"
    face_landmarker_task: str = "face_landmarker.task"


@dataclass
class DetectorConfig:
    variant: str = "near"  # "near" | "far"


@dataclass
class FaceConfig:
    min_score: float = 0.7
    nms_iou: float = 0.5
    min_detection_confidence: float | None = None
    min_face_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


@dataclass
class SourceConfig:
    video: str | None = None
    camera: int | None = None
    fallback_fps: float = 30.0
    camera_fps: float = 30.0
    pace: bool = False


@dataclass
class RuntimeSettings:
    gpu_id: int = 0
    providers: list[str] = field(
        default_factory=lambda: ["CUDAExecutionProvider",
                                 "CPUExecutionProvider"])
    timing: bool = False
    debug_timing: bool = False
    deliver_frames: bool = False


@dataclass
class DeepStreamConfig:
    output_width: int = 1280
    output_height: int = 720
    rotate_landmarks: bool = True
    preprocess_lib_path: str = ""
    stall_timeout_ms: int = 30000
    inflight_max_age_frames: int = 64
    inflight_max_entries: int = 256


@dataclass
class DisplayConfig:
    window: str = "face_framework"


@dataclass
class Config:
    pretrained_dir: str = "pretrained"
    models: ModelsConfig = field(default_factory=ModelsConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    face: FaceConfig = field(default_factory=FaceConfig)
    source: SourceConfig = field(default_factory=SourceConfig)
    runtime: RuntimeSettings = field(default_factory=RuntimeSettings)
    deepstream: DeepStreamConfig = field(default_factory=DeepStreamConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)
    eval: dict = field(default_factory=dict)
    gtk: dict = field(default_factory=dict)
    loaded_from: Path | None = None
    warnings: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        # An explicit --config path that does not exist is an error, matching
        # face::LoadConfig (only the default lookup may fall back to defaults).
        if path is not None:
            resolved = Path(path)
            if not resolved.is_file():
                raise FileNotFoundError(f"config {resolved}: file not found")
        else:
            resolved = REPO_ROOT / "config.json"
        try:
            raw = json.loads(resolved.read_text()) if resolved.exists() else {}
        except json.JSONDecodeError as exc:
            raise ValueError(f"config {resolved}: invalid JSON: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"config {resolved}: root must be a JSON object")
        raw, warnings = _migrate_legacy(raw)
        for warning in warnings:
            print(f"[config] {warning}", file=sys.stderr)
        merged = _merge(copy.deepcopy(DEFAULTS), raw)
        _validate(merged)
        return cls(
            pretrained_dir=str(merged["pretrained_dir"]),
            models=_build(ModelsConfig, merged["models"]),
            detector=_build(DetectorConfig, merged["detector"]),
            face=_build(FaceConfig, merged["face"]),
            source=_build(SourceConfig, merged["source"]),
            runtime=_build(RuntimeSettings, merged["runtime"]),
            deepstream=_build(DeepStreamConfig, merged["deepstream"]),
            display=_build(DisplayConfig, merged["display"]),
            eval=merged.get("eval", {}),
            gtk=merged.get("gtk", {}),
            loaded_from=resolved if resolved.exists() else None,
            warnings=warnings,
        )

    def pretrained_path(self) -> Path:
        """The pretrained directory, resolved like the C++ backends: relative
        paths resolve against the config file's directory (repo root when
        built from defaults only)."""
        p = Path(self.pretrained_dir)
        if p.is_absolute():
            return p
        base = self.loaded_from.parent if self.loaded_from else REPO_ROOT
        return base / p

    def model_path(self, name: str) -> Path:
        """models.<name> resolved against pretrained_path(). ``name`` is one
        of detector_near, detector_far, landmarker, face_landmarker_task."""
        p = Path(getattr(self.models, name))
        if p.is_absolute():
            return p
        return self.pretrained_path() / p


def _migrate_legacy(raw: dict) -> tuple[dict, list[str]]:
    warnings: list[str] = []
    for (old_sec, old_key), (new_sec, new_key) in _LEGACY_MOVES:
        section = raw.get(old_sec)
        if not isinstance(section, dict) or old_key not in section:
            continue
        value = section.pop(old_key)
        target = raw.get(new_sec)
        if not isinstance(target, dict):
            target = {}
            raw[new_sec] = target
        if new_key in target:
            if target[new_key] != value:
                warnings.append(
                    f"{new_sec}.{new_key} overrides legacy "
                    f"{old_sec}.{old_key}")
            continue  # new key wins; identical values are silent
        target[new_key] = value
    return raw, warnings


def _validate(m: dict) -> None:
    def check(condition: bool, message: str) -> None:
        if not condition:
            raise ValueError(f"config: {message}")

    check(m["pretrained_dir"], "pretrained_dir must not be empty")
    for name in ("detector_near", "detector_far", "landmarker",
                 "face_landmarker_task"):
        check(m["models"][name], f"models.{name} must not be empty")
    check(m["detector"]["variant"] in ("near", "far"),
          'detector.variant must be "near" or "far"')
    face = m["face"]
    check(0 < face["min_score"] < 1, "face.min_score must be in (0, 1)")
    check(0 <= face["nms_iou"] < 1, "face.nms_iou must be in [0, 1)")
    if face["min_detection_confidence"] is not None:
        check(0 <= face["min_detection_confidence"] <= 1,
              "face.min_detection_confidence must be in [0, 1]")
    check(0 <= face["min_face_presence_confidence"] <= 1,
          "face.min_face_presence_confidence must be in [0, 1]")
    check(0 <= face["min_tracking_confidence"] <= 1,
          "face.min_tracking_confidence must be in [0, 1]")
    source = m["source"]
    if source["camera"] is not None:
        check(source["camera"] >= 0, "source.camera must be >= 0")
    check(source["fallback_fps"] > 0, "source.fallback_fps must be > 0")
    check(source["camera_fps"] > 0, "source.camera_fps must be > 0")
    runtime = m["runtime"]
    check(runtime["gpu_id"] >= 0, "runtime.gpu_id must be >= 0")
    check(runtime["providers"], "runtime.providers must not be empty")
    for provider in runtime["providers"]:
        check(provider in _KNOWN_PROVIDERS,
              f"unknown execution provider {provider!r}; known: "
              + ", ".join(_KNOWN_PROVIDERS))
    deepstream = m["deepstream"]
    check(deepstream["output_width"] > 0 and deepstream["output_height"] > 0,
          "deepstream.output_width/output_height must be positive")
    check(deepstream["stall_timeout_ms"] > 0,
          "deepstream.stall_timeout_ms must be positive")
    check(deepstream["inflight_max_age_frames"] > 0,
          "deepstream.inflight_max_age_frames must be positive")
    check(deepstream["inflight_max_entries"] > 0,
          "deepstream.inflight_max_entries must be positive")


def _merge(base: dict, override: dict) -> dict:
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = _merge(base[key], value)
        else:
            base[key] = value
    return base


def _build(cls, values):
    names = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in (values or {}).items() if k in names})
