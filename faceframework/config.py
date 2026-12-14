"""Configuration loading for the face framework.

Reads ``config/config.ini`` (by default) and merges it over built-in
defaults, so a missing file or missing key never breaks a run.

The file format is the INI subset that ``common/src/ini.cpp`` parses, so
Python and the C++ backends read one file identically:

- ``[section]`` headers and ``key = value`` lines. Blank lines and lines
  starting with ``#`` or ``;`` are ignored. Values are trimmed; there are no
  inline comments, quoting, escapes or continuation lines.
- Keys before the first section, duplicate sections and duplicate keys are
  errors. Unknown sections and keys are ignored.
- An empty value means unset, for nullable keys only.
- Booleans are ``true``/``false``; lists are comma-separated.

Relative paths inside a config file resolve against the config file's
directory (``models.pretrained_dir``); ``models.*`` resolve against
``pretrained_dir``. The default ``config/config.ini`` keeps the historical
behavior. These are the same rules ``common/src/config.cpp``
implements for the C++ backends.
"""

from __future__ import annotations

import copy
import dataclasses
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import REPO_ROOT

DEFAULTS = {
    "models": {
        "pretrained_dir": "pretrained",
        "detector_near": "blaze_face_short_range.onnx",
        "detector_far": "blaze_face_full_range.onnx",
        "landmarker": "face_landmarks_detector.onnx",
        "face_landmarker_task": "face_landmarker.task",
    },
    "detector": {"variant": "near"},
    "face": {
        "min_score": 0.7,
        "nms_iou": 0.5,
        # MediaPipe task settings (eval runner). An empty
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
        "pace": True,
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
}

# section -> key -> kind. Kinds: str, bool, int, float, list. A trailing "?"
# marks a nullable key (empty = unset). Keys outside this table are ignored.
_SCHEMA = {
    "models": {
        "pretrained_dir": "str",
        "detector_near": "str",
        "detector_far": "str",
        "landmarker": "str",
        "face_landmarker_task": "str",
    },
    "detector": {"variant": "str"},
    "face": {
        "min_score": "float",
        "nms_iou": "float",
        "min_detection_confidence": "float?",
        "min_face_presence_confidence": "float",
        "min_tracking_confidence": "float",
    },
    "source": {
        "video": "str?",
        "camera": "int?",
        "fallback_fps": "float",
        "camera_fps": "float",
        "pace": "bool",
    },
    "runtime": {
        "gpu_id": "int",
        "providers": "list",
        "timing": "bool",
        "debug_timing": "bool",
        "deliver_frames": "bool",
    },
    "deepstream": {
        "output_width": "int",
        "output_height": "int",
        "rotate_landmarks": "bool",
        "preprocess_lib_path": "str",
        "stall_timeout_ms": "int",
        "inflight_max_age_frames": "int",
        "inflight_max_entries": "int",
    },
    "display": {"window": "str"},
}

_KNOWN_PROVIDERS = ("CUDAExecutionProvider", "CPUExecutionProvider")
_SPACE = " \t\r"
_INT_RE = re.compile(r"-?[0-9]+")
_NUMBER_RE = re.compile(r"-?([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][-+]?[0-9]+)?")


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
    pace: bool = True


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
    loaded_from: Path | None = None

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        # An explicit --config path that does not exist is an error, matching
        # face::LoadConfig (only the default lookup may fall back to defaults).
        if path is not None:
            resolved = Path(path)
            if not resolved.is_file():
                raise FileNotFoundError(f"config {resolved}: file not found")
        else:
            resolved = REPO_ROOT / "config" / "config.ini"
        sections = parse_ini(resolved) if resolved.exists() else {}
        merged = _merge(copy.deepcopy(DEFAULTS), _typed(sections))
        _validate(merged)
        return cls(
            pretrained_dir=str(merged["models"]["pretrained_dir"]),
            models=_build(ModelsConfig, merged["models"]),
            detector=_build(DetectorConfig, merged["detector"]),
            face=_build(FaceConfig, merged["face"]),
            source=_build(SourceConfig, merged["source"]),
            runtime=_build(RuntimeSettings, merged["runtime"]),
            deepstream=_build(DeepStreamConfig, merged["deepstream"]),
            display=_build(DisplayConfig, merged["display"]),
            loaded_from=resolved if resolved.exists() else None,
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


def parse_ini(path: Path) -> dict[str, dict[str, str]]:
    """Parse the shared INI subset into {section: {key: raw value}}."""
    with path.open(encoding="utf-8", newline="") as handle:
        text = handle.read()
    sections: dict[str, dict[str, str]] = {}
    current: dict[str, str] | None = None
    for number, raw in enumerate(text.split("\n"), start=1):
        line = raw.strip(_SPACE)
        if not line or line[0] in "#;":
            continue
        problem = None
        if line[0] == "[":
            name = line[1:-1].strip(_SPACE)
            if line[-1] != "]":
                problem = "section header must end with ']'"
            elif not name:
                problem = "empty section name"
            elif name in sections:
                problem = f"duplicate section [{name}]"
            else:
                current = sections[name] = {}
                continue
        elif current is None:
            problem = "key before the first [section]"
        else:
            key, sep, value = line.partition("=")
            key = key.strip(_SPACE)
            if not sep:
                problem = "expected key = value"
            elif not key:
                problem = "empty key"
            elif key in current:
                problem = f"duplicate key {key} in this section"
            else:
                current[key] = value.strip(_SPACE)
                continue
        raise ValueError(f"config {path}: invalid INI: line {number}: {problem}")
    return sections


def _convert(name: str, raw: str, kind: str):
    nullable = kind.endswith("?")
    base = kind.rstrip("?")
    if nullable and raw == "":
        return None
    if base == "str":
        return raw
    if base == "bool":
        if raw == "true":
            return True
        if raw == "false":
            return False
        raise ValueError(f"{name} must be true or false")
    if base == "int":
        if not _INT_RE.fullmatch(raw):
            raise ValueError(f"{name} must be an integer")
        value = int(raw)
        if not -(2 ** 31) <= value < 2 ** 31:
            raise ValueError(f"{name} is out of range")
        return value
    if base == "float":
        if not _NUMBER_RE.fullmatch(raw):
            raise ValueError(f"{name} must be a number")
        return float(raw)
    if base == "list":
        if raw == "":
            return []
        items = [item.strip(_SPACE) for item in raw.split(",")]
        if any(not item for item in items):
            raise ValueError(
                f"{name} must be a comma-separated list of names")
        return items
    raise AssertionError(f"unknown kind {kind!r}")


def _typed(sections: dict[str, dict[str, str]]) -> dict:
    typed = {}
    for section, keys in _SCHEMA.items():
        values = sections.get(section, {})
        typed[section] = {
            key: _convert(f"{section}.{key}", values[key], kind)
            for key, kind in keys.items() if key in values
        }
    return typed


def _validate(m: dict) -> None:
    def check(condition: bool, message: str) -> None:
        if not condition:
            raise ValueError(f"config: {message}")

    check(m["models"]["pretrained_dir"],
          "models.pretrained_dir must not be empty")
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
