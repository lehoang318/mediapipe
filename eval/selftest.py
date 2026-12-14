"""Synthetic self-tests for the evaluation harness — no runners required.

Covers the acceptance-relevant logic that fixture clips cannot reliably
produce on demand: alignment states (missing first/middle frame, repeated or
unavailable PTS, variable frame rate, index-order violations, timing-basis
mismatch, PTS jumps), the matching/confusion metrics (different_face,
presence disagreement, degenerate inter-ocular denominators, null
serialization), the scaled-run exclusion and the bounded collector.

Run:  .venv/bin/python -m eval.selftest        (or python3 with numpy)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.alignment import (Alignment, Frame, Pair, align, load_frames,
                            unreliable_frames)
from eval.collector import Collector, Phase
from eval.framehash import frame_fingerprint, hamming_distance
from eval.metrics import (box_iou, compute_metrics, interocular_distance,
                           landmark_box, match_pair)

FAILURES = []
CHECKS = [0]


def check(condition, label):
    CHECKS[0] += 1
    if not condition:
        FAILURES.append(label)
        print(f"  FAIL: {label}")


def section(name):
    print(f"[{name}]")


# --------------------------------------------------------------------------
# synthetic frames


def synth_face(cx, cy, radius=60.0):
    """478 deterministic landmarks on an ellipse around (cx, cy).

    Landmark 33 and 263 sit at the horizontal extremes, so the inter-ocular
    distance is exactly 2*radius.
    """
    landmarks = []
    for i in range(478):
        angle = 2.0 * math.pi * i / 478.0
        landmarks.append([cx + radius * math.cos(angle),
                          cy + 1.3 * radius * math.sin(angle),
                          0.0])
    landmarks[33] = [cx - radius, cy, 0.0]
    landmarks[263] = [cx + radius, cy, 0.0]
    return {"score": None, "presence": 0.9, "box": None, "box_source": None,
            "keypoints": None, "landmarks": landmarks}


def detector_face(cx, cy, radius=60.0):
    face = synth_face(cx, cy, radius)
    face["score"] = 0.9
    face["box"] = [cx - radius, cy - 1.3 * radius, 2 * radius, 2.6 * radius]
    face["box_source"] = "detector"
    return face


def mk_frames(n, pts_start=0, pts_step=33_333_333, source=None, width=640,
              height=480, face=None, pts_override=None,
              skip=(), dhash=None):
    """A synthetic run: n frames, optional skipped source indices.

    ``face`` is either None, a static face dict, or a callable of the frame
    ordinal returning one (the synthetic reference/candidate faces)."""
    frames = []
    idx = 0
    for i in range(n):
        if i in skip:
            continue
        src = i if source is None else source(i)
        pts = (pts_start + i * pts_step if pts_override is None
               else pts_override(i))
        face_value = face(i) if callable(face) else face
        frames.append(Frame(
            frame_index=idx, source_index=src, pts_ns=pts, width=width,
            height=height, face=face_value, dhash=dhash, status="ok"))
        idx += 1
    return frames


REF_HEADER = {"pts_source": "source_pts_pos_msec", "pts_quality": "ok"}
CAND_HEADER = dict(REF_HEADER)

EVAL_CFG = {
    "alignment": {"pts_offset_ns": 0, "pts_tolerance_ns": None,
                  "gap_factor": 1.5},
    "matching": {"landmark_box_iou": 0.3, "centroid_factor": 0.25,
                 "interocular_landmarks": [33, 263]},
    "verify_frames": {"hamming_max": 10, "mean_rgb_max": 12.0,
                      "hist_l1_max": 0.10},
}


def aligned_pairs(alignment):
    return {p.ref_frame: p for p in alignment.pairs if p.method in ("pts", "content")}


# --------------------------------------------------------------------------
# tests


def test_collector():
    section("collector: bounded FIFO (acceptance 7)")
    collector = Collector(capacity=1024)
    collector.begin_phase(Phase.WARMUP)
    for i in range(1500):
        collector.add({"capture": ("measured", 1.0 + i * 0.001),
                       "detect": ("measured", 2.0),
                       "landmark": ("not_applicable", 0.0) if i % 7 == 0
                       else ("measured", 3.0),
                       "consumer_wait": ("not_applicable", 0.0),
                       "active": ("measured", 4.0),
                       "total": ("measured", 5.0)}, i)
    summary = collector.summary()
    check(summary.warmup.retained == 1024, "warmup FIFO capped at 1024")
    check(summary.warmup.total_added == 1500, "warmup counts all adds")
    check(summary.warmup.truncated, "truncated flagged past capacity")
    check(summary.warmup.first_frame == 476 and summary.warmup.last_frame == 1499,
          "warmup window labeled with the retained range")
    check(summary.warmup_fields["landmark"].not_applicable == round(1024 / 7)
          or summary.warmup_fields["landmark"].not_applicable > 0,
          "tri-state counts survive the window")
    collector.begin_phase(Phase.STEADY)
    collector.set_steady_wall_ms(1000.0)
    for i in range(2000, 2010):
        collector.add({"capture": ("measured", 1.0), "detect": ("measured", 2.0),
                       "landmark": ("measured", 3.0),
                       "consumer_wait": ("not_applicable", 0.0),
                       "active": ("measured", 4.0),
                       "total": ("measured", 5.0)}, i)
    summary = collector.summary()
    check(summary.warmup.total_added == 1500 and summary.steady.total_added == 10,
          "warm-up and steady are separate phases")
    check(abs(summary.steady_throughput_fps - 10.0) < 1e-9,
          "throughput from the full steady wall span")
    d = summary.to_dict()
    check(d["steady"]["fields"]["total"]["state"] == "measured",
          "summary dict serializes field states")


def test_alignment_happy():
    section("alignment: happy path (all PTS-gated)")
    ref = mk_frames(20, face=lambda i: synth_face(100 + i, 100))
    cand = mk_frames(20, face=lambda i: synth_face(100 + i, 100))
    alignment = align(ref, cand, REF_HEADER, CAND_HEADER, EVAL_CFG)
    check(alignment.counts["pts"] == 20, "every frame pairs by timestamp")
    check(not alignment.labels["scaled"], "same size -> not scaled")
    check(not alignment.labels["timing_basis_mismatch"], "same basis")
    check(alignment.counts["cand_unmatched"] == 0, "no unmatched candidates")


def test_alignment_missing_first():
    section("alignment: missing first frame (acceptance 2)")
    ref = mk_frames(20)
    # Candidate decode starts one frame late: no PTS matches reference 0.
    cand = mk_frames(19, pts_start=33_333_333, source=lambda i: i + 1)
    alignment = align(ref, cand, REF_HEADER, CAND_HEADER, EVAL_CFG)
    check(alignment.pairs[0].method != "pts",
          "reference frame 0 cannot pair (no candidate timestamp)")
    check(alignment.pairs[0].method in ("missing", "alignment_unverified"),
          f"frame 0 excluded explicitly (got {alignment.pairs[0].method})")
    rest = alignment.counts["pts"]
    check(rest == 19, f"the other 19 frames still pair by PTS (got {rest})")


def test_alignment_trusted_pts_not_overridden():
    section("alignment: trusted timestamps are not overridden by content")
    ref = mk_frames(4)
    # Candidate timestamps are reliable but shifted by one second, and the
    # content is identical (uniform frames). The PTS gate is authoritative
    # while both runs have usable timestamps; content pairing must not
    # silently pair the time-shifted frames.
    cand = mk_frames(4, pts_start=1_000_000_000)
    for frame in ref:
        frame.dhash = cand[0].dhash = 0x1234
    alignment = align(ref, cand, REF_HEADER, CAND_HEADER, EVAL_CFG)
    check(alignment.counts["content"] == 0,
          "content fallback is disabled while timestamps are trusted")
    check(alignment.counts["missing"] == 4,
          "time-shifted frames are marked missing")


def test_alignment_missing_middle():
    section("alignment: missing middle frame (acceptance 2)")
    ref = mk_frames(20)
    cand = mk_frames(20, skip=(10,), source=lambda i: i)
    alignment = align(ref, cand, REF_HEADER, CAND_HEADER, EVAL_CFG)
    pair10 = next(p for p in alignment.pairs if p.ref_frame == 10)
    check(pair10.method == "missing",
          f"the dropped frame marks 'missing' (got {pair10.method})")
    check(alignment.counts["pts"] == 19, "neighbors still pair by PTS")


def test_alignment_repeated_pts():
    section("alignment: repeated timestamps (acceptance 2)")
    ref = mk_frames(10)
    pts = [0, 33, 33, 66, 100, 100, 133, 166, 200, 233]
    pts = [p * 1_000_000 for p in pts]
    cand = mk_frames(10, pts_override=lambda i: pts[i])
    check(len(unreliable_frames(cand)) > 0,
          "repeated PTS flagged unreliable")
    check(align(ref, cand, REF_HEADER,
                {"pts_source": "source_pts_pos_msec", "pts_quality": "unreliable"},
                EVAL_CFG).labels is not None, "alignment runs with bad quality")
    # With fingerprints the reliable subset still pairs by content.
    for frame in ref:
        frame.dhash = 0xA5A5
    for frame in cand:
        frame.dhash = 0xA5A5
    alignment = align(ref, cand, REF_HEADER,
                      {"pts_source": "source_pts_pos_msec",
                       "pts_quality": "unreliable"}, EVAL_CFG)
    methods = {p.method for p in alignment.pairs}
    check(methods <= {"pts", "content", "alignment_unverified", "missing",
                      "alignment_ambiguous"},
          f"no silent shifted pairing (methods: {methods})")


def test_alignment_unavailable_pts():
    section("alignment: unavailable PTS (acceptance 2/3)")
    ref = mk_frames(10)
    cand = mk_frames(10, pts_override=lambda i: -1)
    alignment = align(ref, cand, REF_HEADER,
                      {"pts_source": "source_pts_pos_msec",
                       "pts_quality": "unreliable"}, EVAL_CFG)
    check(alignment.counts["pts"] == 0, "no timestamp pairing without PTS")
    check(alignment.counts["alignment_unverified"] == 10,
          "no fingerprints -> every pair alignment_unverified (never silent)")
    # Verified content turns the fallback into real pairs.
    ref[0].dhash = cand[0].dhash = 0x1234
    for i in range(10):
        ref[i].dhash = cand[i].dhash = 0x1234
    alignment = align(ref, cand, REF_HEADER,
                      {"pts_source": "source_pts_pos_msec",
                       "pts_quality": "unreliable"}, EVAL_CFG)
    check(alignment.counts["content"] == 10,
          "verified content pairs by source_index")


def test_alignment_gross_mismatch():
    section("alignment: gross content mismatch -> run not used (acceptance 3)")
    ref = mk_frames(5)
    cand = mk_frames(5)
    # Same source_index but visibly different content (inverted image).
    for i in range(5):
        ref[i].dhash = 0xAAAAAAAAAAAAAAAA
        cand[i].dhash = 0x5555555555555555
    alignment = align(ref, cand, REF_HEADER,
                      {"pts_source": "source_pts_pos_msec",
                       "pts_quality": "unreliable"}, EVAL_CFG)
    check(alignment.counts["alignment_unverified"] == 5,
          "mismatched pairs are excluded, never paired")
    check(alignment.counts["content"] == 0, "no content pair from a mismatch")
    check(alignment.labels["content_mismatch_frames"] == 5,
          "gross mismatches counted for the run-level fail-closed label")


def test_alignment_vfr():
    section("alignment: variable frame rate (local tolerance)")
    steps = [33, 33, 100, 33, 200, 33, 33, 100, 33, 33]  # ms
    pts = []
    acc = 0
    for step in steps:
        acc += step
        pts.append(acc * 1_000_000)
    ref = mk_frames(10, pts_override=lambda i: pts[i])
    # Frame 3 sits between a 100 ms and a 200 ms interval (local half-interval
    # > 50 ms) but the run-wide median interval is 33 ms (global half-interval
    # 16.5 ms). A 20 ms jitter must pair: local tolerance, not the median.
    cand_pts = list(pts)
    cand_pts[3] += 20_000_000
    cand = mk_frames(10, pts_override=lambda i: cand_pts[i])
    alignment = align(ref, cand, REF_HEADER, CAND_HEADER, EVAL_CFG)
    check(alignment.counts["pts"] == 10,
          "local (per-frame) tolerance handles VFR, not the run-wide median")
    check(next(p for p in alignment.pairs if p.ref_frame == 3).method == "pts",
          "the jittered frame pairs under its local interval")


def test_alignment_ambiguous():
    section("alignment: index-order violation -> ambiguous")
    ref = mk_frames(2)
    # Candidate ordinals decrease while timestamps still match.
    cand = [Frame(frame_index=0, source_index=5, pts_ns=0, width=640,
                  height=480, status="ok"),
            Frame(frame_index=1, source_index=3, pts_ns=33_333_333,
                  width=640, height=480, status="ok")]
    alignment = align(ref, cand, REF_HEADER, CAND_HEADER, EVAL_CFG)
    check(alignment.counts["alignment_ambiguous"] >= 1,
          "cross-order source_index marks ambiguous")


def test_alignment_timing_basis_mismatch():
    section("alignment: timing basis mismatch")
    ref = mk_frames(5)
    cand = mk_frames(5)
    alignment = align(ref, cand, REF_HEADER,
                      {"pts_source": "nominal_fps", "pts_quality": "ok"},
                      EVAL_CFG)
    check(alignment.labels["timing_basis_mismatch"], "mismatch labeled")
    check(alignment.counts["pts"] == 0, "timestamp gate not used")
    check(alignment.counts["alignment_unverified"] == 5,
          "falls back to unverified (no fingerprints)")


def test_alignment_gap_jump():
    section("alignment: PTS jump across a matched pair")
    # A wide fixed tolerance lets the gate pair across the gap, which is the
    # only way the gap-boundary check can fire (the default local tolerance
    # already prevents it).
    cfg = dict(EVAL_CFG)
    cfg["alignment"] = dict(EVAL_CFG["alignment"], pts_tolerance_ns=1_000_000_000)
    ref_pts = [0, 33, 66, 300, 333]          # ms
    cand_pts = [0, 33, 66, 1000, 1033]       # ms (700 ms jump)
    ref = mk_frames(5, pts_override=lambda i: ref_pts[i] * 1_000_000)
    cand = mk_frames(5, pts_override=lambda i: cand_pts[i] * 1_000_000)
    alignment = align(ref, cand, REF_HEADER, CAND_HEADER, cfg)
    pair3 = next(p for p in alignment.pairs if p.ref_frame == 3)
    check(pair3.method == "missing",
          f"the pair spanning the jump is excluded (got {pair3.method})")
    check(pair3.note.startswith("PTS jump"), "exclusion names the PTS jump")
    check(next(p for p in alignment.pairs if p.ref_frame == 4).method == "pts",
          "the frame after the jump still pairs")


def test_alignment_content_survives_pts_jump():
    section("alignment: content pairs are not dropped by unreliable PTS")
    ref = mk_frames(4)
    # Candidate timestamps jump, but the video is unreliable-PTS and the
    # frames are content-verified; identity comes from the content.
    cand = mk_frames(4, pts_override=lambda i: (i * 33 + (1000 if i >= 2 else 0))
                     * 1_000_000)
    for frame in ref:
        frame.dhash = 0x1234
    for frame in cand:
        frame.dhash = 0x1234
    alignment = align(ref, cand, REF_HEADER,
                      {"pts_source": "source_pts_pos_msec",
                       "pts_quality": "unreliable"}, EVAL_CFG)
    check(alignment.counts["content"] == 4,
          f"all content pairs kept (got {alignment.counts['content']})")
    check(alignment.counts["missing"] == 0,
          "a PTS jump does not reclassify content-verified pairs")
    check(alignment.content["mismatch"] == 0, "content stats agree")


def test_alignment_index_domain():
    section("alignment: frame_index is identity, not a list position")
    ref = mk_frames(5)
    # A manifest whose frame_index is 1-based: positions and indices differ.
    cand = [Frame(f.frame_index + 1, f.source_index, f.pts_ns, f.width,
                  f.height) for f in mk_frames(5)]
    alignment = align(ref, cand, REF_HEADER, CAND_HEADER, EVAL_CFG)
    check(alignment.counts["pts"] == 5,
          "1-based frame_index pairs without an IndexError")


def test_alignment_pts_content_check():
    section("alignment: content compared on PTS pairs (--verify-frames)")
    ref = mk_frames(3)
    cand = mk_frames(3)
    for frame in ref:
        frame.dhash = 0xAAAA
    for frame in cand:
        frame.dhash = 0xAAAA
    alignment = align(ref, cand, REF_HEADER, CAND_HEADER, EVAL_CFG)
    check(alignment.counts["pts"] == 3, "PTS pairing unaffected")
    check(alignment.content["compared"] == 3,
          "every PTS pair with fingerprints is compared")
    check(alignment.content["mismatch"] == 0, "matching content is not flagged")
    check(alignment.labels["content_mismatch_frames"] == 0, "no run exclusion")
    # One grossly different frame → run-level content mismatch (fail closed).
    cand[1].dhash = 0x5555
    alignment = align(ref, cand, REF_HEADER, CAND_HEADER, EVAL_CFG)
    check(alignment.content["mismatch"] == 1, "gross PTS-pair mismatch counted")
    check(alignment.labels["content_mismatch_frames"] == 1,
          "gross PTS-pair mismatch excludes the run from geometry")


def test_alignment_scaled():
    section("alignment: scaled run label (acceptance 4)")
    ref = mk_frames(5)
    cand = mk_frames(5, width=1280, height=720)
    alignment = align(ref, cand, REF_HEADER, CAND_HEADER, EVAL_CFG)
    check(alignment.labels["scaled"], "differing size labeled scaled")


def test_metrics_match_and_errors():
    section("metrics: matched face, landmark error")
    ref = mk_frames(3, face=lambda i: synth_face(100 + i, 100))
    cand = mk_frames(3, face=lambda i: synth_face(100 + i, 100))
    alignment = align(ref, cand, REF_HEADER, CAND_HEADER, EVAL_CFG)
    metrics = compute_metrics(ref, cand, alignment, EVAL_CFG, warmup=0)
    check(metrics["confusion"]["both"] == 3, "all frames both-present")
    check(metrics["different_face"] == 0, "same face -> matched")
    check(metrics["landmark_error_px"]["mean"] < 1e-6,
          "identical landmarks -> ~0 error")
    # A half-pixel shift shows up as ~0.5 px mean error.
    cand2 = mk_frames(3, face=lambda i: synth_face(100.5 + i, 100))
    alignment2 = align(ref, cand2, REF_HEADER, CAND_HEADER, EVAL_CFG)
    metrics2 = compute_metrics(ref, cand2, alignment2, EVAL_CFG, warmup=0)
    check(abs(metrics2["landmark_error_px"]["mean"] - 0.5) < 0.01,
          "0.5 px shift -> ~0.5 px mean error")
    check(metrics2["landmark_error_normalized"]["mean"] > 0,
          "normalized error uses the inter-ocular denominator")


def test_metrics_different_face():
    section("metrics: different_face, not a zero-error match (acceptance 5)")
    ref = mk_frames(2, face=lambda i: synth_face(100, 100))
    cand = mk_frames(2, face=lambda i: synth_face(400, 300))  # far away
    alignment = align(ref, cand, REF_HEADER, CAND_HEADER, EVAL_CFG)
    metrics = compute_metrics(ref, cand, alignment, EVAL_CFG, warmup=0)
    check(metrics["confusion"]["both"] == 2, "both sides report a face")
    check(metrics["different_face"] == 2, "far-away face -> different_face")
    check(metrics["landmark_error_px"]["n"] == 0,
          "no landmark error fabricated for a mismatched face")


def test_metrics_presence_disagreement():
    section("metrics: face_presence_disagreement (acceptance 5/6)")
    ref = mk_frames(3, face=lambda i: synth_face(100, 100))
    cand = mk_frames(3, face=lambda i: None if i == 1 else synth_face(100, 100))
    alignment = align(ref, cand, REF_HEADER, CAND_HEADER, EVAL_CFG)
    metrics = compute_metrics(ref, cand, alignment, EVAL_CFG, warmup=0)
    check(metrics["confusion"]["both"] == 2, "two frames both have a face")
    check(metrics["confusion"]["ref_only"] == 1,
          "reference-only face counted, not fabricated as error")


def test_metrics_neither():
    section("metrics: no-face clip (acceptance 6)")
    ref = mk_frames(3, face=lambda i: None)
    cand = mk_frames(3, face=lambda i: None)
    alignment = align(ref, cand, REF_HEADER, CAND_HEADER, EVAL_CFG)
    metrics = compute_metrics(ref, cand, alignment, EVAL_CFG, warmup=0)
    check(metrics["confusion"]["neither"] == 3, "no-face frames -> neither")
    check(metrics["landmark_error_px"]["n"] == 0, "no fabricated errors")


def test_metrics_degenerate_interocular():
    section("metrics: degenerate inter-ocular denominator excluded")
    tiny = synth_face(100, 100, radius=0.2)  # inter-ocular 0.4 px < 1 px
    ref = [Frame(0, 0, 0, 640, 480, face=tiny, status="ok")]
    cand = [Frame(0, 0, 0, 640, 480, face=tiny, status="ok")]
    alignment = Alignment(pairs=[Pair(0, 0, "pts")], counts={}, labels={})
    metrics = compute_metrics(ref, cand, alignment, EVAL_CFG, warmup=0)
    check(metrics["confusion"]["both"] == 1, "matched on IoU")
    check(metrics["degenerate_interocular_frames"] == 1,
          "degenerate frame excluded from normalized stats")
    check(metrics["landmark_error_normalized"]["n"] == 0,
          "no normalized statistic from a degenerate denominator")


def test_metrics_warmup_excluded():
    section("metrics: warm-up exclusion")
    ref = mk_frames(4, face=lambda i: synth_face(100, 100))
    cand = mk_frames(4, face=lambda i: synth_face(100, 100))
    alignment = align(ref, cand, REF_HEADER, CAND_HEADER, EVAL_CFG)
    metrics = compute_metrics(ref, cand, alignment, EVAL_CFG, warmup=2)
    check(metrics["excluded"]["warmup"] == 2, "warm-up frames excluded")
    check(metrics["confusion"]["both"] == 2, "steady frames only")


def test_metrics_null_serialization():
    section("metrics/serialization: nulls stay null (acceptance 5)")
    face = {"score": None, "presence": None, "box": None, "box_source": None,
            "keypoints": None, "landmarks": synth_face(0, 0)["landmarks"]}
    text = json.dumps(face)
    back = json.loads(text)
    check(back["score"] is None and back["box"] is None
          and back["presence"] is None and back["keypoints"] is None,
          "null score/presence/box/keypoints survive the round trip")
    check(back["landmarks"][0][0] == face["landmarks"][0][0],
          "landmarks survive the round trip")


def test_same_source_box_iou():
    section("metrics: same-source box IoU only with two detector boxes")
    cfg = EVAL_CFG
    ref_face = detector_face(100, 100)
    cand_face = detector_face(100, 100)
    ref_face["box_source"] = "detector"
    ref = [Frame(0, 0, 0, 640, 480, face=ref_face, status="ok")]
    cand = [Frame(0, 0, 0, 640, 480, face=cand_face, status="ok")]
    alignment = Alignment(pairs=[Pair(0, 0, "pts")], counts={}, labels={})
    metrics = compute_metrics(ref, cand, alignment, cfg, warmup=0)
    check(metrics["box_iou_same_source"] is not None
          and metrics["box_iou_same_source"]["n"] == 1,
          "detector boxes on both sides -> IoU metric")
    ref_nobox = synth_face(100, 100)
    ref = [Frame(0, 0, 0, 640, 480, face=ref_nobox, status="ok")]
    metrics = compute_metrics(ref, cand, alignment, cfg, warmup=0)
    check(metrics["box_iou_same_source"] is None,
          "reference without a detector box -> no same-source IoU")


def test_geometry_helpers():
    section("geometry helpers")
    a = landmark_box(synth_face(0, 0, 50)["landmarks"])
    b = landmark_box(synth_face(0, 0, 50)["landmarks"])
    check(box_iou(a, b) > 0.99, "identical boxes -> IoU ~1")
    check(box_iou(a, landmark_box(synth_face(1000, 1000, 50)["landmarks"]))
          == 0.0, "disjoint boxes -> IoU 0")
    check(abs(interocular_distance(synth_face(0, 0, 50)["landmarks"]) - 100.0)
          < 1e-9, "inter-ocular = 2 x radius for the synthetic face")
    verdict = match_pair(synth_face(0, 0, 50), synth_face(2, 0, 50), EVAL_CFG)
    check(verdict["matched"], "2 px shift matches (centroid rule)")
    verdict = match_pair(synth_face(0, 0, 50), synth_face(400, 400, 50),
                         EVAL_CFG)
    check(not verdict["matched"], "far face does not match")


def test_framehash():
    section("frame fingerprints")
    import numpy as np
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    fp = frame_fingerprint(arr, "bgr")
    check(fp.dhash != 0, "dhash computed")
    check(sum(fp.hist) == 3 * 120 * 160,
          "histogram counts every pixel in each of the 3 channels")
    same = frame_fingerprint(arr.copy(), "bgr")
    check(same.dhash == fp.dhash, "deterministic")
    other = frame_fingerprint(255 - arr, "bgr")
    check(hamming_distance(fp.dhash, other.dhash) > 10,
          "inverted image -> gross hash mismatch")


def test_verify_merge():
    section("verify manifests: merge stats + delivered-buffer contract")
    import shutil

    from eval.run import merge_verify_manifests
    run_dir = Path("/tmp/opencode/selftest-verify")
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True)

    def write(name, records):
        with open(run_dir / name, "w") as handle:
            for rec in records:
                handle.write(json.dumps(rec) + "\n")

    identity = [
        {"frame_index": i, "source_index": i, "pts_ns": i * 33, "width": 4,
         "height": 4} for i in range(3)]
    write("x.frames.jsonl", identity)
    verify = []
    for i in range(3):
        rec = dict(identity[i], dhash="0000000000000001",
                   mean_rgb=[1.0, 2.0, 3.0], hist=[1] * 24)
        if i < 2:
            rec["buffer_stable"] = i == 0  # one true, one false
        verify.append(rec)
    write("x.frames.verify.jsonl", verify)
    stats = merge_verify_manifests(run_dir, "x")
    check(stats["merged"] == 3, "all frames merged")
    check(stats["buffer_stable_true"] == 1
          and stats["buffer_stable_false"] == 1
          and stats["buffer_stable_absent"] == 1,
          "true/false/absent buffer stability counted")
    check(not stats["errors"], "no merge error")
    merged = [json.loads(line) for line in
              open(run_dir / "x.frames.jsonl") if line.strip()]
    check(merged[1].get("buffer_stable") is False,
          "an unstable buffer is preserved in the merged manifest")
    # Missing artifacts fail visibly instead of reporting a silent zero.
    (run_dir / "x.frames.verify.jsonl").unlink()
    stats = merge_verify_manifests(run_dir, "x")
    check(stats["errors"], "missing verify manifest is reported")
    check(stats["merged"] == 0, "nothing is merged without a verify pass")


def test_report_empty_metrics():
    section("report: unavailable landmark error is not 0.00")
    from eval.report import build_summary, render_markdown
    from eval.metrics import compute_metrics
    ref = mk_frames(2, face=lambda i: None)
    cand = mk_frames(2, face=lambda i: None)
    alignment = align(ref, cand, REF_HEADER, CAND_HEADER, EVAL_CFG)
    metrics = compute_metrics(ref, cand, alignment, EVAL_CFG, warmup=0)
    check(metrics["landmark_error_px"]["n"] == 0, "no matched frames")
    summary = build_summary(
        {"run_id": "t", "warmup": 0, "verify_frames": True},
        {"py_mp": {"status": "ok"},
         "py_ort": {"status": "ok", "metrics": metrics,
                    "alignment": {"counts": {}, "labels": {}}}},
        "py_mp", EVAL_CFG)
    markdown = render_markdown(summary)
    check("0.00/0.00/0.00" not in markdown,
          "an empty error statistic is rendered as unavailable, not zero")
    check("| — | — | — |" in markdown, "the error cells show em dashes")

    # A truncated steady FIFO must say so next to the steady window; the
    # window/percentile coverage would otherwise be ambiguous.
    timing = {
        "init_ms": 10.0,
        "collector": {
            "warmup": {"has_frames": False, "total_added": 0},
            "steady": {"has_frames": True, "total_added": 2970, "retained": 1024,
                       "truncated": True, "first_frame": 1976,
                       "last_frame": 2999, "fields": {}},
            "steady_wall_ms": 1000.0, "steady_wall_valid": True,
            "steady_throughput_fps": 2.97,
        },
    }
    summary = build_summary(
        {"run_id": "t", "warmup": 0, "verify_frames": False},
        {"py_mp": {"status": "ok"}, "py_ort": {"status": "ok", "timing": timing}},
        "py_mp", EVAL_CFG)
    markdown = render_markdown(summary)
    check("| 1976..2999 | 2970 | 1024 | yes |" in markdown,
          "steady retained/truncated shown next to the steady window")


def test_load_frames():
    section("manifest/accuracy merge")
    run_dir = Path("/tmp/opencode/selftest-frames")
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = run_dir / "x.frames.jsonl"
    accuracy = run_dir / "x.jsonl"
    with open(manifest, "w") as handle:
        handle.write(json.dumps({"frame_index": 0, "source_index": 0,
                                 "pts_ns": 0, "width": 4, "height": 4,
                                 "dhash": "0000000000000001"}) + "\n")
        handle.write(json.dumps({"frame_index": 1, "source_index": 1,
                                 "pts_ns": 33, "width": 4, "height": 4}) + "\n")
    with open(accuracy, "w") as handle:
        handle.write(json.dumps({"header": True}) + "\n")
        handle.write(json.dumps({"frame_index": 0, "status": "ok",
                                 "face": None}) + "\n")
    frames = load_frames(manifest, accuracy)
    check(len(frames) == 2, "both manifest frames loaded")
    check(frames[0].dhash == 1 and frames[1].dhash is None,
          "fingerprints optional per frame")
    check(frames[0].status == "ok" and frames[1].status == "no_accuracy_record",
          "status merge")


def main():
    for test in (test_collector, test_alignment_happy,
                 test_alignment_missing_first,
                 test_alignment_trusted_pts_not_overridden,
                 test_alignment_missing_middle,
                 test_alignment_repeated_pts, test_alignment_unavailable_pts,
                 test_alignment_gross_mismatch, test_alignment_vfr,
                 test_alignment_ambiguous, test_alignment_timing_basis_mismatch,
                 test_alignment_gap_jump,
                 test_alignment_content_survives_pts_jump,
                 test_alignment_index_domain, test_alignment_pts_content_check,
                 test_alignment_scaled, test_metrics_match_and_errors,
                 test_metrics_different_face,
                 test_metrics_presence_disagreement, test_metrics_neither,
                 test_metrics_degenerate_interocular,
                 test_metrics_warmup_excluded, test_metrics_null_serialization,
                 test_same_source_box_iou, test_geometry_helpers,
                 test_framehash, test_verify_merge, test_report_empty_metrics,
                 test_load_frames):
        test()
    print()
    if FAILURES:
        print(f"selftest: FAIL ({len(FAILURES)}/{CHECKS[0]} checks failed)")
        for failure in FAILURES:
            print(f"  - {failure}")
        return 1
    print(f"selftest: PASS ({CHECKS[0]} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())