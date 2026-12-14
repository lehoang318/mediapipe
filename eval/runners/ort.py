"""py_ort runner — the Python ONNX Runtime approach.

Runs faceframework.pipeline.BiggestFacePipeline (the same numerical core the
display app uses) over a video, timing capture/detect/landmark with the same
bounded collector protocol as the C++ runners, and writes the evaluation
artifacts into --out-dir:

    py_ort.jsonl            accuracy JSONL (header + one line per frame)
    py_ort.frames.jsonl     frame manifest
    py_ort.timing.json      bounded FIFO timing summary

With --verify-frames the run re-reads the video computing per-frame
fingerprints (no accuracy/timing artifacts are written; the Python runner
reads its own frames, so there is no delivered-buffer contract to check).

    python -m eval.runners.ort --config config/config.ini --video clip.mp4 \
        --out-dir runs/X --warmup 30
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy
import onnxruntime

from faceframework.config import Config
from faceframework.pipeline import BiggestFacePipeline

from eval.collector import Collector, Phase
from eval.framehash import frame_fingerprint
from eval.runners import runlib

APPROACH = "py_ort"
BACKEND = "onnxruntime-py"

SPANS = {
    "total": "read start -> result return (includes the BGR->RGB conversion)",
    "capture": "the cv2.VideoCapture read",
    "detect": "candidate threshold filter + letterbox + detector inference "
              "+ NMS + projection",
    "landmark": "ROI crop/rotation + landmarker inference + projection; not "
                "applicable on no-face frames",
    "consumer_wait": "not applicable: the source read is synchronous",
    "active": "total - capture (both measured)",
}

NOTES = [
    "timing fields are wall-clock stage spans, not GPU kernel times",
    "total starts at the source read; DeepStream starts at mux output and "
    "MediaPipe reports only the overall detect_for_video call, so total "
    "spans are not directly comparable across backends",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--verify-frames", action="store_true")
    parser.add_argument("--slow-consumer-ms", type=int, default=0)
    parser.add_argument("--detector", choices=("near", "far"), default=None)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = Config.load(args.config)
    video = Path(args.video)
    out_dir = Path(args.out_dir)

    detector = cfg.model_path(
        "detector_far" if (args.detector or cfg.detector.variant) == "far"
        else "detector_near")
    landmarker = cfg.model_path("landmarker")

    init_start = time.perf_counter()
    pipe = BiggestFacePipeline(
        detector, landmarker,
        min_score=cfg.face.min_score, nms_iou=cfg.face.nms_iou,
        providers=cfg.runtime.providers)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"error: cannot open video {video}", file=sys.stderr)
        return 1
    init_ms = (time.perf_counter() - init_start) * 1e3

    verify = args.verify_frames
    collector = Collector(fields=runlib.CORE_FIELDS)
    collector.begin_phase(Phase.WARMUP)

    accuracy_lines = []
    manifest_lines = []
    pts_seq = []
    frames = faces = no_faces = 0
    steady_started = False
    steady_start = steady_end = 0.0
    run_start = time.perf_counter()

    while args.max_frames == 0 or frames < args.max_frames:
        iter_start = time.perf_counter()
        ok, frame = cap.read()
        read_done = time.perf_counter()
        if not ok:
            break
        pts_ns = runlib.pos_msec_to_ns(cap.get(cv2.CAP_PROP_POS_MSEC))
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        detect_start = time.perf_counter()
        candidates = [d for d in pipe.fp.detect(rgb)
                      if d.score >= pipe.min_score]
        detect_done = time.perf_counter()
        result = None
        landmark_ms = 0.0
        if candidates:
            best = max(candidates, key=lambda d: d.box[2] * d.box[3])
            landmark_start = time.perf_counter()
            result = pipe.fp.landmark_single(rgb, best)
            landmark_done = time.perf_counter()
            landmark_ms = (landmark_done - landmark_start) * 1e3
        end = time.perf_counter()

        capture_ms = (read_done - iter_start) * 1e3
        total_ms = (end - iter_start) * 1e3
        detect_ms = (detect_done - detect_start) * 1e3
        if verify:
            # Timing off in verify runs (mirror of the C++ backends'
            # structural timing-off states).
            timings = {
                "capture": ("unavailable", 0.0),
                "detect": ("unavailable", 0.0),
                "landmark": ("unavailable", 0.0),
                "consumer_wait": ("not_applicable", 0.0),
                "active": ("unavailable", 0.0),
                "total": ("unavailable", 0.0),
            }
        else:
            timings = {
                "capture": ("measured", capture_ms),
                "detect": ("measured", detect_ms),
                "landmark": ("measured", landmark_ms) if result is not None
                            else ("not_applicable", 0.0),
                "consumer_wait": ("not_applicable", 0.0),
                "active": ("measured", total_ms - capture_ms),
                "total": ("measured", total_ms),
            }

        face = None
        if result is not None:
            face = {
                "score": float(result.score),
                "presence": float(result.presence),
                "box": [float(v) for v in result.box],
                "box_source": "detector",
                "keypoints": [[float(x), float(y)] for x, y in result.keypoints],
                "landmarks": [[float(x), float(y), float(z)]
                              for x, y, z in result.landmarks],
            }

        in_warmup = frames < args.warmup
        if not in_warmup:
            if not steady_started:
                collector.begin_phase(Phase.STEADY)
                steady_started = True
                steady_start = iter_start
            steady_end = time.perf_counter()
        collector.add(timings, frames)

        pts_seq.append(pts_ns)
        frames += 1
        if face is not None:
            faces += 1
        else:
            no_faces += 1

        if not verify:
            accuracy_lines.append(runlib.accuracy_record(
                APPROACH, frames - 1, frames - 1, pts_ns, width, height, face))
            manifest_lines.append(runlib.manifest_record(
                frames - 1, frames - 1, pts_ns, width, height))
        else:
            fingerprint = frame_fingerprint(frame, "bgr")
            manifest_lines.append(runlib.manifest_record(
                frames - 1, frames - 1, pts_ns, width, height,
                fingerprint=fingerprint))

        if args.slow_consumer_ms > 0:
            time.sleep(args.slow_consumer_ms / 1000.0)

    run_wall_ms = (time.perf_counter() - run_start) * 1e3
    if steady_started:
        # perf_counter deltas are seconds; the collector contract is ms.
        collector.set_steady_wall_ms((steady_end - steady_start) * 1e3)
    cap.release()

    header = {
        "header": True,
        "approach": APPROACH,
        "backend": BACKEND,
        "provider": ", ".join(pipe.providers),
        "versions": {
            "python": sys.version.split()[0],
            "onnxruntime": onnxruntime.__version__,
            "numpy": numpy.__version__,
            "opencv": cv2.__version__,
        },
        "models": {
            "detector": {"path": str(detector),
                         "sha256": runlib.sha256_file(detector)},
            "landmarker": {"path": str(landmarker),
                           "sha256": runlib.sha256_file(landmarker)},
        },
        "detector_variant": args.detector or cfg.detector.variant,
        "precision": "fp32",
        "source_index_domain": "frame_index",
        "pts_source": "source_pts_pos_msec",
        "pts_quality": runlib.pts_quality(pts_seq),
        "warmup": args.warmup,
        "verify_frames": verify,
        "slow_consumer_ms": args.slow_consumer_ms,
        "video": str(video),
        "run_wall_ms": run_wall_ms,
        "frames_total": frames,
        "config": runlib.config_snapshot(cfg, args.detector),
    }

    suffix = ".verify" if verify else ""
    manifest_path = out_dir / f"{APPROACH}.frames{suffix}.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w") as handle:
        for line in manifest_lines:
            handle.write(runlib.dumps(line) + "\n")

    if not verify:
        # The manifest has no header line; the accuracy file does.
        accuracy_path = out_dir / f"{APPROACH}.jsonl"
        accuracy_path.parent.mkdir(parents=True, exist_ok=True)
        with open(accuracy_path, "w") as handle:
            handle.write(runlib.dumps(header) + "\n")
            for line in accuracy_lines:
                handle.write(runlib.dumps(line) + "\n")

        timing = runlib.timing_document(
            APPROACH, BACKEND, init_ms, args.warmup, verify,
            args.slow_consumer_ms, frames, faces, no_faces, run_wall_ms,
            SPANS, NOTES, collector.summary().to_dict())
        timing_path = out_dir / f"{APPROACH}.timing.json"
        with open(timing_path, "w") as handle:
            handle.write(runlib.dumps(timing) + "\n")

    print(f"{APPROACH}: frames {frames} (face {faces}, no-face {no_faces})"
          f"  init {init_ms:.2f} ms  run {run_wall_ms:.2f} ms"
          + (f"  ({frames * 1000.0 / run_wall_ms:.2f} fps)"
             if run_wall_ms > 0 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())