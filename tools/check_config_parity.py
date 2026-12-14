#!/usr/bin/env python3
"""Cross-check that faceframework.config.py and the C++ face::LoadConfig
resolve one config file identically (acceptance check 10 of iteration 1).

For each test config the script dumps the resolved values with Python and
with a small C++ helper (tests/consumer/dump_config.cpp, compiled against
the build tree) and compares every field: paths, numbers (with float
tolerance), booleans and the legacy-migration warnings.

Usage:  python3 tools/check_config_parity.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DUMP_SRC = REPO / "tests" / "consumer" / "dump_config.cpp"
DUMP_BIN = REPO / "build" / "container-tests" / "dump_config"

PY_DUMP = r"""
import json, sys
sys.path.insert(0, {repo!r})
from faceframework.config import Config
cfg = Config.load(sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else None)
out = {{
    "config_path": str(cfg.loaded_from) if cfg.loaded_from else "",
    "pretrained_dir_resolved": str(cfg.pretrained_path()),
    "detector_near": str(cfg.model_path("detector_near")),
    "detector_far": str(cfg.model_path("detector_far")),
    "landmarker": str(cfg.model_path("landmarker")),
    "face_landmarker_task": str(cfg.model_path("face_landmarker_task")),
    "detector_variant": cfg.detector.variant,
    "min_score": cfg.face.min_score,
    "nms_iou": cfg.face.nms_iou,
    "min_detection_confidence": cfg.face.min_detection_confidence,
    "min_face_presence_confidence": cfg.face.min_face_presence_confidence,
    "min_tracking_confidence": cfg.face.min_tracking_confidence,
    "video": cfg.source.video,
    "camera": cfg.source.camera,
    "fallback_fps": cfg.source.fallback_fps,
    "camera_fps": cfg.source.camera_fps,
    "pace": cfg.source.pace,
    "gpu_id": cfg.runtime.gpu_id,
    "providers": list(cfg.runtime.providers),
    "timing": cfg.runtime.timing,
    "debug_timing": cfg.runtime.debug_timing,
    "deliver_frames": cfg.runtime.deliver_frames,
    "output_width": cfg.deepstream.output_width,
    "output_height": cfg.deepstream.output_height,
    "rotate_landmarks": cfg.deepstream.rotate_landmarks,
    "preprocess_lib_path": cfg.deepstream.preprocess_lib_path,
    "stall_timeout_ms": cfg.deepstream.stall_timeout_ms,
    "inflight_max_age_frames": cfg.deepstream.inflight_max_age_frames,
    "inflight_max_entries": cfg.deepstream.inflight_max_entries,
    "window": cfg.display.window,
    "warnings": list(cfg.warnings),
}}
json.dump(out, sys.stdout)
"""

FLOAT_FIELDS = {
    "min_score", "nms_iou", "min_detection_confidence",
    "min_face_presence_confidence", "min_tracking_confidence",
    "fallback_fps", "camera_fps",
}


def build_dump_binary() -> None:
    DUMP_BIN.parent.mkdir(parents=True, exist_ok=True)
    # The project build directory contains the common static library. Use the
    # container compiler in the Docker workflow; no host compiler is required.
    common = next((tree / "common" / "libface_common.a"
                   for tree in (REPO / "build-ort", REPO / "build-ds")
                   if (tree / "common" / "libface_common.a").exists()), None)
    if common is None:
        raise SystemExit("config parity helper needs a built face_common: "
                         "run container/build.sh first")
    cmd = [
        "g++", "-std=c++17", "-O1",
        f"-I{REPO / 'common' / 'include'}",
        f"-I{REPO / 'third_party'}",
        str(DUMP_SRC),
        str(common),
        "-o", str(DUMP_BIN),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def run_python_dump(config: str | None, cwd: Path) -> dict:
    script = PY_DUMP.format(repo=str(REPO))
    proc = subprocess.run(
        [sys.executable, "-c", script, config or ""],
        capture_output=True, text=True, cwd=str(cwd), check=True)
    return json.loads(proc.stdout)


def run_cpp_dump(config: str | None, cwd: Path, env: dict | None = None) -> dict:
    run_env = None
    if env:
        run_env = {**os.environ, **env}
    proc = subprocess.run(
        [str(DUMP_BIN), config or ""],
        capture_output=True, text=True, cwd=str(cwd), check=True, env=run_env)
    return json.loads(proc.stdout)


def compare(label: str, py: dict, cpp: dict) -> bool:
    problems = []
    for key in sorted(set(py) | set(cpp)):
        a, b = py.get(key), cpp.get(key)
        if key in FLOAT_FIELDS:
            if a is None or b is None:
                if a is not b:
                    problems.append(f"{key}: {a!r} vs {b!r}")
                continue
            if abs(float(a) - float(b)) > 1e-5:
                problems.append(f"{key}: {a!r} vs {b!r}")
        elif a != b:
            problems.append(f"{key}: python={a!r} cpp={b!r}")
    if problems:
        print(f"FAIL {label}")
        for problem in problems:
            print(f"  {problem}")
        return False
    print(f"PASS {label}")
    return True


def main() -> None:
    build_dump_binary()
    tmp = Path(tempfile.mkdtemp(prefix="cfgparity-"))
    ok = True
    try:
        # 1. The repository's new-format config.json, explicit path.
        repo_cfg = REPO / "config.json"
        ok &= compare("repo config.json (explicit path)",
                      run_python_dump(str(repo_cfg), REPO),
                      run_cpp_dump(str(repo_cfg), REPO))

        # 2. Default lookup: both find ./config.json from the repo root.
        ok &= compare("default lookup from repo root",
                      run_python_dump(None, REPO),
                      run_cpp_dump(None, REPO))

        # 3. Legacy-format config: migration must agree, warnings included.
        legacy = tmp / "legacy.json"
        legacy.write_text(json.dumps({
            "pretrained_dir": "pretrained",
            "video": {"fallback_fps": 25.0},
            "camera": {"fps": 15.0},
            "face": {"min_score": 0.6, "nms_iou": 0.4},
            "display": {"window": "legacy window"},
            "deepstream": {"timing_max_age_frames": 32},
        }))
        ok &= compare("legacy config (migration)",
                      run_python_dump(str(legacy), REPO),
                      run_cpp_dump(str(legacy), REPO))

        # 4. Mixed: identical legacy value (silent) + conflicting value
        # (new key wins, warning on both sides).
        mixed = tmp / "mixed.json"
        mixed.write_text(json.dumps({
            "video": {"fallback_fps": 30.0},
            "source": {"fallback_fps": 30.0},
            "camera": {"fps": 12.0},
            "source_dup": {},
        }))
        # The identical pair must be silent; add a conflicting one separately.
        ok &= compare("mixed identical legacy (silent)",
                      run_python_dump(str(mixed), REPO),
                      run_cpp_dump(str(mixed), REPO))
        conflict = tmp / "conflict.json"
        conflict.write_text(json.dumps({
            "video": {"fallback_fps": 25.0},
            "source": {"fallback_fps": 30.0},
            "camera": {"fps": 15.0},
        }))
        ok &= compare("mixed conflicting legacy (new wins + warning)",
                      run_python_dump(str(conflict), REPO),
                      run_cpp_dump(str(conflict), REPO))

        # 5. Config-relative paths from a different CWD: a config in a
        # subdirectory with a relative pretrained_dir and model names.
        sub = tmp / "sub"
        sub.mkdir()
        sub_cfg = sub / "config.json"
        sub_cfg.write_text(json.dumps({
            "pretrained_dir": "../models_dir",
            "models": {"detector_near": "det.onnx", "landmarker": "lmk.onnx"},
            "detector": {"variant": "far"},
        }))
        ok &= compare("config-relative paths (other CWD)",
                      run_python_dump(str(sub_cfg), REPO),
                      run_cpp_dump(str(sub_cfg), REPO))

        # 6. FACE_REPO_ROOT overrides only the C++ default lookup.
        root_env = tmp / "fake_root"
        root_env.mkdir()
        (root_env / "config.json").write_text(json.dumps({
            "face": {"min_score": 0.55},
        }))
        cpp_env = run_cpp_dump(None, REPO, env={"FACE_REPO_ROOT": str(root_env)})
        py_default = run_python_dump(None, REPO)
        if abs(cpp_env["min_score"] - 0.55) < 1e-6 and \
                cpp_env["min_score"] != py_default["min_score"]:
            print("PASS FACE_REPO_ROOT overrides the C++ default lookup")
        else:
            print(f"FAIL FACE_REPO_ROOT: cpp={cpp_env['min_score']} "
                  f"py={py_default['min_score']}")
            ok = False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if not ok:
        print("config parity: FAIL")
        sys.exit(1)
    print("config parity: PASS")


if __name__ == "__main__":
    main()
