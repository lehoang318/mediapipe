"""Parity gate: compare a baseline JSON (captured with the pre-restructure
tree) against a new run (captured with the restructured library/CLI).

Schema: see tools/baseline_meta.h. Both files must describe the same backend,
detector variant and coordinate space; the comparator enforces that and then
checks:

  * identical frame counts and per-frame has_face flags (exact);
  * score/presence within --score-tol (default 1e-3);
  * box, keypoints and landmarks within --box-tol (default 1e-2 px);
  * landmark sampling grids identical (nulls in the same frames).

The old tree is removed only after this gate passes for every recorded
baseline pair.

Usage:
  python3 tools/compare_baseline.py OLD.json NEW.json [--box-tol F] [--score-tol F]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"error: cannot read {path}: {exc}")


def compare(old: dict, new: dict, box_tol: float, score_tol: float) -> int:
    problems: list[str] = []
    old_meta, new_meta = old.get("meta", {}), new.get("meta", {})

    # Coordinate-space / identity preconditions.
    for key in ("backend", "detector", "units", "precision"):
        if old_meta.get(key) != new_meta.get(key):
            problems.append(
                f"meta.{key}: baseline={old_meta.get(key)!r} new={new_meta.get(key)!r}")
    for key in ("output_width", "output_height", "rotate_landmarks"):
        if key in old_meta and old_meta.get(key) != new_meta.get(key):
            problems.append(
                f"meta.{key}: baseline={old_meta.get(key)!r} new={new_meta.get(key)!r} "
                "(coordinate space differs)")
    old_models = {k: v.get("sha256") for k, v in old_meta.get("models", {}).items()}
    new_models = {k: v.get("sha256") for k, v in new_meta.get("models", {}).items()}
    if old_models and new_models and old_models != new_models:
        problems.append(f"model fingerprints differ: {old_models} vs {new_models}")

    old_frames, new_frames = old.get("frames", []), new.get("frames", [])
    if len(old_frames) != len(new_frames):
        problems.append(
            f"frame count: baseline={len(old_frames)} new={len(new_frames)}")

    worst = {"score": 0.0, "presence": 0.0, "box": 0.0, "keypoint": 0.0,
             "landmark": 0.0}
    checked = {"landmarks": 0}
    for i, (of, nf) in enumerate(zip(old_frames, new_frames)):
        if of.get("frame") != nf.get("frame"):
            problems.append(f"frame {i}: ordinal {of.get('frame')} vs {nf.get('frame')}")
            continue
        if bool(of.get("has_face")) != bool(nf.get("has_face")):
            problems.append(
                f"frame {of.get('frame')}: has_face {of.get('has_face')} vs {nf.get('has_face')}")
            continue
        if not of.get("has_face"):
            continue

        for field in ("score", "presence"):
            ov, nv = of.get(field), nf.get(field)
            if ov is None or nv is None:
                problems.append(f"frame {of.get('frame')}: {field} null on one side")
                continue
            delta = abs(ov - nv)
            worst[field] = max(worst[field], delta)
            if delta > score_tol:
                problems.append(
                    f"frame {of.get('frame')}: {field} {ov} vs {nv} (delta {delta})")

        for field in ("box",):
            ov, nv = of.get(field), nf.get(field)
            if ov is None or nv is None or len(ov) != len(nv):
                problems.append(f"frame {of.get('frame')}: {field} shape mismatch")
                continue
            for j, (a, b) in enumerate(zip(ov, nv)):
                delta = abs(a - b)
                worst[field] = max(worst[field], delta)
                if delta > box_tol:
                    problems.append(
                        f"frame {of.get('frame')}: {field}[{j}] {a} vs {b} (delta {delta})")

        for field, key in (("keypoints", "keypoint"), ("landmarks", "landmark")):
            ov, nv = of.get(field), nf.get(field)
            if (ov is None) != (nv is None):
                problems.append(
                    f"frame {of.get('frame')}: {field} sampling grid mismatch "
                    "(null on one side)")
                continue
            if ov is None:
                continue
            if len(ov) != len(nv) or any(len(a) != len(b) for a, b in zip(ov, nv)):
                problems.append(f"frame {of.get('frame')}: {field} shape mismatch")
                continue
            if field == "landmarks":
                checked["landmarks"] += 1
            max_delta = 0.0
            for pa, pb in zip(ov, nv):
                for a, b in zip(pa, pb):
                    max_delta = max(max_delta, abs(a - b))
            worst[key] = max(worst[key], max_delta)
            if max_delta > box_tol and len(problems) < 50:
                problems.append(
                    f"frame {of.get('frame')}: {field} max delta {max_delta:.6f} "
                    f"> {box_tol}")

    if problems:
        print(f"FAIL: {len(problems)} problem(s)")
        for line in problems[:50]:
            print(f"  {line}")
        if len(problems) > 50:
            print(f"  ... and {len(problems) - 50} more")
        return 1

    print("PASS: identical face counts, all values within tolerance")
    print(f"  worst deltas: score {worst['score']:.3e}  presence {worst['presence']:.3e}")
    print(f"                box {worst['box']:.3e}  keypoint {worst['keypoint']:.3e}")
    print(f"                landmark {worst['landmark']:.3e} "
          f"({checked['landmarks']} sampled landmark frames compared)")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--box-tol", type=float, default=1e-2,
                        help="px tolerance for box/keypoints/landmarks (default 1e-2)")
    parser.add_argument("--score-tol", type=float, default=1e-3,
                        help="tolerance for score/presence (default 1e-3)")
    args = parser.parse_args()
    sys.exit(compare(load(args.baseline), load(args.new), args.box_tol,
                     args.score_tol))


if __name__ == "__main__":
    main()
