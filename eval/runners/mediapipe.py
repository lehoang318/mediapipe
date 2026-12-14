"""py_mp runner — the native MediaPipe reference.

Runs mediapipe.tasks.vision.FaceLandmarker in VIDEO mode (running_mode=VIDEO,
num_faces=1, never reset between frames: tracking and smoothing are the
reference behavior) over a video and writes the evaluation artifacts:

    py_mp.jsonl             accuracy JSONL (header + one line per frame)
    py_mp.frames.jsonl      frame manifest
    py_mp.timing.json       bounded timing summary

Timing policy (per the evaluation plan): report ONLY the overall
detect_for_video call time; capture/detect/landmark are marked unavailable.
MediaPipe exposes no detector score, no detector keypoints and no detector
box, and the Face Landmarker result has no landmark-presence score, so those
accuracy fields are serialized as null, never 0. Landmarks arrive normalized
to the input image; x and y are multiplied by the processed width/height
before serialization (pixels), z is kept in MediaPipe's normalized form and
is not used in metrics.

Timestamps: monotonic milliseconds from the source PTS (CAP_PROP_POS_MSEC)
or, when unavailable, round(index * 1000 / fps); forced strictly increasing
(the task API requires it). The manifest records the source-faithful value
pts_ns; the header records which basis was used.

    container/run.sh --python -m eval.runners.mediapipe --config config/config.ini \
        --video clip.mp4 --out-dir runs/X --warmup 30
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from faceframework.config import Config

from eval.collector import Collector, Phase
from eval.framehash import frame_fingerprint
from eval.runners import runlib

APPROACH = "py_mp"
BACKEND = "mediapipe-tasks-py"

SPANS = {
    "overall": "the detect_for_video call (wall clock), nothing else",
    "capture": "unavailable by design: only the overall call is reported",
    "detect": "unavailable by design: no detector/landmark split",
    "landmark": "unavailable by design: no detector/landmark split",
}

NOTES = [
    "reports overall detect-for-video time only; capture/detect/landmark "
    "are unavailable by design",
    "the landmarker is never reset between frames: tracking and smoothing "
    "are part of the reference behavior",
    "landmark z stays in MediaPipe's normalized form (image-width "
    "relative); metrics use x/y only",
    "face.nms_iou does not apply to the task API",
    "the first detect_for_video call is the first processed frame; with "
    "warmup == 0 it is flagged first_call, never initialization",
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
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = Config.load(args.config)
    video = Path(args.video)
    out_dir = Path(args.out_dir)

    task_model = cfg.model_path("face_landmarker_task")
    min_detection = (cfg.face.min_detection_confidence
                     if cfg.face.min_detection_confidence is not None
                     else cfg.face.min_score)
    if abs(cfg.face.nms_iou - 0.5) > 1e-9:
        print("[py_mp] warning: face.nms_iou does not apply to the task "
              f"API (config has {cfg.face.nms_iou}); ignoring it",
              file=sys.stderr)

    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import (FaceLandmarker,
                                               FaceLandmarkerOptions,
                                               RunningMode)
    import numpy

    init_start = time.perf_counter()
    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(task_model)),
        running_mode=RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=min_detection,
        min_face_presence_confidence=cfg.face.min_face_presence_confidence,
        min_tracking_confidence=cfg.face.min_tracking_confidence)
    landmarker = FaceLandmarker.create_from_options(options)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"error: cannot open video {video}", file=sys.stderr)
        return 1
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or not (1.0 <= fps <= 1000.0):
        fps = cfg.source.fallback_fps
    init_ms = (time.perf_counter() - init_start) * 1e3

    verify = args.verify_frames
    collector = Collector(fields=runlib.MP_FIELDS)
    collector.begin_phase(Phase.WARMUP)

    accuracy_lines = []
    manifest_lines = []
    pts_seq = []
    frames = faces = no_faces = 0
    pos_msec_frames = 0
    nominal_frames = 0
    basis = None            # decided by the first frame's PTS
    last_ts_ms = -1         # strictly increasing MediaPipe timestamps
    steady_started = False
    steady_start = steady_end = 0.0
    run_start = time.perf_counter()

    while args.max_frames == 0 or frames < args.max_frames:
        iter_start = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        height, width = frame.shape[:2]

        # Source timestamp (ns, -1 when unavailable) and the value actually
        # used for the task API / manifest (nominal fallback when missing).
        msec = cap.get(cv2.CAP_PROP_POS_MSEC)
        raw_pts_ns = runlib.pos_msec_to_ns(msec)
        if basis is None:
            basis = ("source_pts_pos_msec" if raw_pts_ns >= 0
                     else "nominal_fps")
        if raw_pts_ns < 0:
            pts_src_ns = int(round(frames * 1000.0 / fps)) * 1_000_000
            nominal_frames += 1
        else:
            pts_src_ns = raw_pts_ns
            pos_msec_frames += 1
        # The task API requires strictly increasing integer milliseconds.
        ts_ms = max(last_ts_ms + 1, int(round(pts_src_ns / 1e6)))
        last_ts_ms = ts_ms

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                            data=numpy.ascontiguousarray(rgb))
        call_start = time.perf_counter()
        result = landmarker.detect_for_video(mp_image, ts_ms)
        call_done = time.perf_counter()
        overall_ms = (call_done - call_start) * 1e3

        face = None
        if result.face_landmarks:
            landmarks = result.face_landmarks[0]
            face = {
                "score": None,
                "presence": None,
                "box": None,
                "box_source": None,
                "keypoints": None,
                "landmarks": [[float(lm.x) * width, float(lm.y) * height,
                               float(lm.z)] for lm in landmarks],
            }

        in_warmup = frames < args.warmup
        timings = {
            "overall": ("measured", overall_ms),
            "capture": ("unavailable", 0.0),
            "detect": ("unavailable", 0.0),
            "landmark": ("unavailable", 0.0),
        }
        if verify:
            timings = {name: ("unavailable", 0.0) for name in timings}
        if not in_warmup:
            if not steady_started:
                collector.begin_phase(Phase.STEADY)
                steady_started = True
                steady_start = iter_start
            steady_end = time.perf_counter()
        collector.add(timings, frames)

        # Quality refers to the source timestamps, before any nominal
        # substitution: a substituted value must not look source-reliable.
        pts_seq.append(raw_pts_ns)
        frames += 1
        if face is not None:
            faces += 1
        else:
            no_faces += 1

        first_call = args.warmup == 0 and frames == 1
        if not verify:
            accuracy_lines.append(runlib.accuracy_record(
                APPROACH, frames - 1, frames - 1, pts_src_ns, width, height,
                face, first_call=first_call))
        manifest_lines.append(runlib.manifest_record(
            frames - 1, frames - 1, pts_src_ns, width, height,
            fingerprint=frame_fingerprint(frame, "bgr") if verify else None))

        if args.slow_consumer_ms > 0:
            time.sleep(args.slow_consumer_ms / 1000.0)

    run_wall_ms = (time.perf_counter() - run_start) * 1e3
    if steady_started:
        # perf_counter deltas are seconds; the collector contract is ms.
        collector.set_steady_wall_ms((steady_end - steady_start) * 1e3)
    cap.release()
    landmarker.close()

    header = {
        "header": True,
        "approach": APPROACH,
        "backend": BACKEND,
        "provider": "mediapipe tasks (CPU/XNNPACK delegate)",
        "versions": {
            "python": sys.version.split()[0],
            "mediapipe": mp.__version__,
            "numpy": numpy.__version__,
            "opencv": cv2.__version__,
        },
        "models": {
            "face_landmarker_task": {
                "path": str(task_model),
                "sha256": runlib.sha256_file(task_model),
            },
        },
        "detector_variant": "task-bundled",
        "precision": "fp32",
        "source_index_domain": "frame_index",
        # Any nominal substitution makes the whole run nominal: the manifest
        # then contains values that did not come from the source.
        "pts_source": ("nominal_fps" if nominal_frames
                       else basis or "nominal_fps"),
        "pts_fallback_frames": nominal_frames,
        "pts_pos_msec_frames": pos_msec_frames,
        "pts_quality": runlib.pts_quality(pts_seq),
        "warmup": args.warmup,
        "verify_frames": verify,
        "slow_consumer_ms": args.slow_consumer_ms,
        "video": str(video),
        "run_wall_ms": run_wall_ms,
        "frames_total": frames,
        "config": {
            "task": {
                "min_face_detection_confidence": min_detection,
                "min_detection_confidence_source":
                    "face.min_detection_confidence"
                    if cfg.face.min_detection_confidence is not None
                    else "face.min_score (fallback)",
                "min_face_presence_confidence":
                    cfg.face.min_face_presence_confidence,
                "min_tracking_confidence": cfg.face.min_tracking_confidence,
                "num_faces": 1,
                "running_mode": "VIDEO",
                "nms_iou_applies": False,
            },
            "shared": runlib.config_snapshot(cfg),
        },
    }

    suffix = ".verify" if verify else ""
    manifest_path = out_dir / f"{APPROACH}.frames{suffix}.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w") as handle:
        for line in manifest_lines:
            handle.write(runlib.dumps(line) + "\n")

    if not verify:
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