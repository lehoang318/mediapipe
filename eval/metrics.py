"""Face matching and agreement metrics against the MediaPipe reference.

Both C++ backends return at most the largest face and MediaPipe returns one
tracked face. Matching uses a box derived from the 478 landmarks (min/max x
and y) for EVERY approach, so the geometry is like-for-like even when a
backend also exposes a detector box: a pair matches when that landmark-box
IoU >= `landmark_box_iou` OR its centroid distance is <= `centroid_factor` x
the reference inter-ocular distance (landmarks 33/263). The detector box is
used only for the same-source box-IoU metric, never for cross-backend
matching.

These are agreement metrics with a reference, not accuracy against ground
truth. MediaPipe may track a different person than the largest face; that is
reported as `different_face`, never silently resolved.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from eval.alignment import ALIGNED, Frame

# Landmark indices for the reference inter-ocular distance (outer eye corners
# of the 478-point mesh: MediaPipe right eye 33, left eye 263).
DEFAULT_INTEROCULAR = (33, 263)
# A reference inter-ocular distance below this (pixels) makes the normalized
# error degenerate; those frames are excluded from normalized statistics.
DEGENERATE_INTEROCULAR_PX = 1.0


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    rank = math.ceil(fraction * len(sorted_values))
    index = 0 if rank == 0 else min(rank - 1, len(sorted_values) - 1)
    return sorted_values[index]


def _stats(values: List[float]) -> Dict[str, Optional[float]]:
    if not values:
        # Unavailable, never a fabricated 0.0: a consumer must not read an
        # empty statistic as perfect agreement.
        return {"mean": None, "median": None, "p95": None, "n": 0}
    ordered = sorted(values)
    return {
        "mean": math.fsum(values) / len(values),
        "median": _percentile(ordered, 0.50),
        "p95": _percentile(ordered, 0.95),
        "n": len(values),
    }


def landmark_box(landmarks: Sequence[Sequence[float]]) -> Optional[Tuple[float, float, float, float]]:
    """(x0, y0, x1, y1) from the min/max x/y of all landmarks."""
    if not landmarks:
        return None
    xs = [lm[0] for lm in landmarks]
    ys = [lm[1] for lm in landmarks]
    return (min(xs), min(ys), max(xs), max(ys))


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU of two (x0, y0, x1, y1) boxes."""
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def interocular_distance(landmarks: Sequence[Sequence[float]],
                         pair: Sequence[int] = DEFAULT_INTEROCULAR) -> float:
    a, b = landmarks[pair[0]], landmarks[pair[1]]
    return math.hypot(a[0] - b[0], a[1] - b[1])


def centroid(box: Sequence[float]) -> Tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def match_pair(ref_face: dict, cand_face: dict, cfg: dict) -> dict:
    """Match rule from the plan; the rule and thresholds are printed with the
    report. Returns the verdict plus the geometry behind it."""
    matching = cfg.get("matching", {})
    iou_threshold = float(matching.get("landmark_box_iou", 0.3))
    centroid_factor = float(matching.get("centroid_factor", 0.25))
    interocular_idx = tuple(matching.get("interocular_landmarks",
                                         DEFAULT_INTEROCULAR))

    ref_lm = ref_face.get("landmarks") or []
    cand_lm = cand_face.get("landmarks") or []
    ref_box = landmark_box(ref_lm)
    cand_box = landmark_box(cand_lm)
    if ref_box is None or cand_box is None:
        return {"matched": False, "reason": "no landmark box", "iou": None,
                "centroid_dist": None, "interocular": None}

    iou = box_iou(ref_box, cand_box)
    rc, cc = centroid(ref_box), centroid(cand_box)
    centroid_dist = math.hypot(rc[0] - cc[0], rc[1] - cc[1])
    interocular = interocular_distance(ref_lm, interocular_idx)
    limit = centroid_factor * interocular
    matched = iou >= iou_threshold or (interocular > 0.0 and centroid_dist <= limit)
    reason = ("landmark-box IoU" if iou >= iou_threshold else
              "centroid distance" if matched else "below both thresholds")
    return {"matched": matched, "reason": reason, "iou": iou,
            "centroid_dist": centroid_dist, "interocular": interocular}


def compute_metrics(ref_frames: Sequence[Frame], cand_frames: Sequence[Frame],
                    alignment, cfg: dict, warmup: int,
                    allowed_ref_frames: Optional[set] = None) -> dict:
    """Agreement metrics over the aligned pairs. Warm-up frames are excluded
    (they belong to the warm-up phase on both sides); unaligned pairs and
    error frames are excluded with counts. Scaled runs are handled by the
    caller (metrics are not computed at all).

    `allowed_ref_frames` restricts the computation to the four-way coverage
    intersection, so every approach is scored over the same reference frames
    rather than over its own possibly different aligned subset."""
    ref_by_index = {f.frame_index: f for f in ref_frames}
    cand_by_index = {f.frame_index: f for f in cand_frames}
    # Scaled runs never reach this function: run.py reports their timing but
    # sets metrics to null (geometry is not comparable).
    matching = cfg.get("matching", {})
    interocular_idx = tuple(matching.get("interocular_landmarks",
                                         DEFAULT_INTEROCULAR))

    confusion = {"both": 0, "ref_only": 0, "candidate_only": 0, "neither": 0}
    different_face = 0
    different_face_examples: List[dict] = []
    error_distances: List[float] = []          # px, all matched points
    normalized_distances: List[float] = []
    per_landmark_sum: List[float] = [0.0] * 478
    per_landmark_count = 0
    degenerate_frames = 0
    box_ious: List[float] = []
    presence_deltas: List[float] = []
    match_reasons: Dict[str, int] = {}
    excluded = {"warmup": 0, "error_frames": 0, "unaligned": 0,
                "outside_intersection": 0}

    for pair in alignment.pairs:
        ref = ref_by_index.get(pair.ref_frame)
        if ref is None:
            continue
        if allowed_ref_frames is not None \
                and pair.ref_frame not in allowed_ref_frames:
            excluded["outside_intersection"] += 1
            continue
        if pair.method not in ALIGNED:
            excluded["unaligned"] += 1
            continue
        if pair.cand_frame is None or pair.cand_frame not in cand_by_index:
            excluded["unaligned"] += 1
            continue
        cand = cand_by_index[pair.cand_frame]
        if ref.frame_index < warmup or cand.frame_index < warmup:
            excluded["warmup"] += 1
            continue
        if ref.status != "ok" or cand.status != "ok":
            excluded["error_frames"] += 1
            continue

        ref_face, cand_face = ref.face, cand.face
        if ref_face is None and cand_face is None:
            confusion["neither"] += 1
            continue
        if ref_face is None:
            confusion["candidate_only"] += 1
            continue
        if cand_face is None:
            confusion["ref_only"] += 1
            continue
        confusion["both"] += 1

        verdict = match_pair(ref_face, cand_face, cfg)
        match_reasons[verdict["reason"]] = match_reasons.get(verdict["reason"], 0) + 1
        if not verdict["matched"]:
            different_face += 1
            if len(different_face_examples) < 5:
                different_face_examples.append({
                    "ref_frame": ref.frame_index,
                    "cand_frame": cand.frame_index,
                    "iou": round(verdict["iou"], 3) if verdict["iou"] is not None else None,
                    "centroid_dist": (round(verdict["centroid_dist"], 1)
                                      if verdict["centroid_dist"] is not None else None),
                })
            continue

        # Matched: landmark error (2D; z is excluded — MediaPipe normalizes z
        # by image width, the C++ paths scale it by ROI width).
        ref_lm = ref_face.get("landmarks") or []
        cand_lm = cand_face.get("landmarks") or []
        n = min(len(ref_lm), len(cand_lm))
        if n == 0:
            continue
        frame_distances = []
        for i in range(n):
            d = math.hypot(ref_lm[i][0] - cand_lm[i][0],
                           ref_lm[i][1] - cand_lm[i][1])
            error_distances.append(d)
            frame_distances.append(d)
            if i < 478:
                per_landmark_sum[i] += d
        per_landmark_count += 1

        interocular = interocular_distance(ref_lm, interocular_idx)
        if interocular >= DEGENERATE_INTEROCULAR_PX:
            normalized_distances.extend(d / interocular for d in frame_distances)
        else:
            degenerate_frames += 1

        # Same-source box IoU: only when BOTH sides expose a detector box.
        ref_box_src = ref_face.get("box_source")
        cand_box_src = cand_face.get("box_source")
        if (ref_box_src == "detector" and cand_box_src == "detector"
                and ref_face.get("box") and cand_face.get("box")):
            rb, cb = ref_face["box"], cand_face["box"]
            box_ious.append(box_iou((rb[0], rb[1], rb[0] + rb[2], rb[1] + rb[3]),
                                    (cb[0], cb[1], cb[0] + cb[2], cb[1] + cb[3])))

        # Presence where both sides provide one.
        if ref_face.get("presence") is not None and cand_face.get("presence") is not None:
            presence_deltas.append(abs(ref_face["presence"] - cand_face["presence"]))

    worst = []
    if per_landmark_count:
        means = [(i, s / per_landmark_count) for i, s in enumerate(per_landmark_sum)]
        worst = [[i, round(m, 3)] for i, m in sorted(means, key=lambda t: -t[1])[:5]]

    return {
        "confusion": confusion,
        "different_face": different_face,
        "different_face_examples": different_face_examples,
        "match_reasons": match_reasons,
        "match_rule": (
            f"landmark-box (min/max of the 478 points) IoU >= "
            f"{matching.get('landmark_box_iou', 0.3)} OR centroid distance <= "
            f"{matching.get('centroid_factor', 0.25)} x reference inter-ocular "
            f"distance (landmarks {interocular_idx[0]}/{interocular_idx[1]})"),
        "landmark_error_px": _stats(error_distances),
        "landmark_error_normalized": _stats(normalized_distances),
        "degenerate_interocular_frames": degenerate_frames,
        "worst_landmarks": worst,
        "box_iou_same_source": (_stats(box_ious) if box_ious else None),
        "presence_mean_abs_diff": (_stats(presence_deltas)
                                   if presence_deltas else None),
        "coverage_intersection": (len(allowed_ref_frames)
                                  if allowed_ref_frames is not None else None),
        "excluded": excluded,
    }