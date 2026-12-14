"""Frame alignment: absolute timestamps plus frame content, never per-run
normalization (iteration 2 plan, "Alignment").

Pairing rules, in order:

1. Timestamp gate. A candidate frame matches a reference frame when
   ``abs((candidate_pts + pts_offset_ns) - reference_pts) <= tol`` with
   absolute source PTS values. ``pts_offset_ns`` is an explicit constant for a
   known container/decoder origin difference; it is never auto-estimated.
   ``tol`` is half the local reference interval around that frame (the median
   of the adjacent intervals, so variable frame rate works); it falls back to
   half the run-wide median interval when no local interval is available. An
   explicit ``eval.pts_tolerance_ns`` overrides both. Runs whose
   ``pts_source`` classes differ (source PTS vs nominal frame timing) are
   labeled ``timing_basis_mismatch`` and skip the timestamp gate.
2. Timestamp quality. The gate only runs while every involved run reports
   ``pts_quality: "ok"``. Repeated, decreasing or missing timestamps mark the
   affected frames ``pts_unreliable`` (counted per run; the gate stays off
   there and the fallback rules apply).
3. Index gate. A timestamp match must preserve ``source_index`` order; a
   violation marks the pair ``alignment_ambiguous``.
4. Fallback. Without a usable timestamp, pair by ``source_index`` only when
   ``--verify-frames`` confirmed the same frame content (dHash Hamming +
   mean-RGB + histogram thresholds). Otherwise ``alignment_unverified`` —
   excluded from accuracy. Silence is never treated as a match.
5. Gaps. A PTS jump larger than ``gap_factor`` local frame intervals, a
   missing source index or a missing manifest record marks the affected range
   ``missing`` for that approach; boundary frames are excluded rather than
   paired across the gap.
6. Coverage. The result reports the intersection and the excluded ranges.

A hash match does not prove identity for near-identical adjacent frames: it
corroborates, the PTS gate leads.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from eval.framehash import Fingerprint, color_distance, hamming_distance

# Pair statuses. ALIGNED methods participate in accuracy metrics; the others
# are exclusions with explicit reasons.
ALIGNED = ("pts", "content")
STATS = ("pts", "content", "pts_unreliable", "alignment_ambiguous",
         "alignment_unverified", "missing")


def pts_class(pts_source: str) -> str:
    """The timing-basis class of a run: source PTS or nominal frame timing."""
    return "source_pts" if pts_source.startswith("source_pts") else "nominal_fps"


@dataclass
class Frame:
    """One frame merged from the manifest (identity) and the accuracy file
    (face payload)."""
    frame_index: int
    source_index: int
    pts_ns: int
    width: int
    height: int
    dhash: Optional[int] = None
    mean_rgb: Optional[List[float]] = None
    hist: Optional[List[int]] = None
    buffer_stable: Optional[bool] = None
    status: str = "ok"          # accuracy status of the frame
    face: Optional[dict] = None


@dataclass
class Pair:
    ref_frame: int              # reference frame_index (every ref frame gets one pair entry)
    cand_frame: Optional[int]   # candidate frame_index, None when unpaired
    method: str = "missing"     # one of STATS
    note: str = ""


@dataclass
class Alignment:
    pairs: List[Pair] = field(default_factory=list)
    counts: Dict[str, int] = field(default_factory=dict)
    labels: Dict[str, object] = field(default_factory=dict)
    pts_unreliable_ranges: List[Tuple[int, int]] = field(default_factory=list)
    pts_unreliable_count: int = 0
    tolerance_ns: Optional[float] = None
    offset_ns: int = 0
    timing_basis: str = "pts"
    # Fingerprint comparison over the paired frames (---verify-frames only).
    content: Dict[str, object] = field(default_factory=dict)


def load_frames(manifest_path, accuracy_path) -> List[Frame]:
    """Merge a run's manifest (identity, required) with its accuracy file
    (face payload). The manifest drives identity; a frame missing from the
    accuracy file keeps status "missing_record"."""
    import json

    frames: Dict[int, Frame] = {}
    with open(manifest_path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            frames[int(rec["frame_index"])] = Frame(
                frame_index=int(rec["frame_index"]),
                source_index=int(rec["source_index"]),
                pts_ns=int(rec["pts_ns"]),
                width=int(rec["width"]),
                height=int(rec["height"]),
                dhash=(int(rec["dhash"], 16) if rec.get("dhash") is not None
                       else None),
                mean_rgb=rec.get("mean_rgb"),
                hist=rec.get("hist"),
                buffer_stable=rec.get("buffer_stable"),
                status="no_accuracy_record",
            )
    if accuracy_path is not None:
        with open(accuracy_path) as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("header"):
                    continue
                idx = int(rec["frame_index"])
                frame = frames.get(idx)
                if frame is None:
                    # Accuracy record without a manifest record: keep it with
                    # the manifest identity fields from the accuracy record.
                    frame = Frame(
                        frame_index=idx,
                        source_index=int(rec.get("source_index", idx)),
                        pts_ns=int(rec.get("pts_ns", -1)),
                        width=int(rec.get("width", 0)),
                        height=int(rec.get("height", 0)),
                    )
                    frames[idx] = frame
                frame.status = rec.get("status", "ok")
                frame.face = rec.get("face")
    return [frames[k] for k in sorted(frames)]


def unreliable_frames(frames: Sequence[Frame]) -> Set[int]:
    """Frame indices whose PTS is missing or not strictly increasing relative
    to the previous valid PTS (the run-level quality rule, per frame)."""
    bad: Set[int] = set()
    last = -1
    for frame in frames:
        if frame.pts_ns < 0 or (last >= 0 and frame.pts_ns <= last):
            bad.add(frame.frame_index)
        else:
            last = frame.pts_ns
    return bad


def _ranges(indices: Sequence[int]) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for idx in sorted(indices):
        if out and idx == out[-1][1] + 1:
            out[-1] = (out[-1][0], idx)
        else:
            out.append((idx, idx))
    return out


def _local_intervals(frames: Sequence[Frame], pos: int) -> float:
    """Median adjacent PTS interval around position `pos` (valid PTS only);
    0.0 when no interval is available."""
    deltas: List[float] = []
    for i in (pos - 1, pos):
        if 0 <= i and i + 1 < len(frames):
            a, b = frames[i].pts_ns, frames[i + 1].pts_ns
            if a >= 0 and b >= 0 and b > a:
                deltas.append(float(b - a))
    if not deltas:
        return 0.0
    deltas.sort()
    mid = len(deltas) // 2
    return deltas[mid] if len(deltas) % 2 else 0.5 * (deltas[mid - 1] + deltas[mid])


def _median_interval(frames: Sequence[Frame]) -> float:
    deltas = [float(b.pts_ns - a.pts_ns)
              for a, b in zip(frames, frames[1:])
              if a.pts_ns >= 0 and b.pts_ns > a.pts_ns]
    if not deltas:
        return 0.0
    deltas.sort()
    return deltas[len(deltas) // 2]


def _sample_summary(values: Sequence[float]) -> Optional[dict]:
    """n/mean/p95/max for a fingerprint measurement (None when empty)."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(0.95 * len(ordered)))
    return {
        "n": len(ordered),
        "mean": math.fsum(ordered) / len(ordered),
        "p95": ordered[min(rank - 1, len(ordered) - 1)],
        "max": ordered[-1],
    }


def _content_ok(ref: Frame, cand: Frame, thresholds: dict) -> Tuple[bool, str, dict]:
    """dHash Hamming + mean-RGB + histogram comparison of two frames.

    Returns (ok, note, measured) where `measured` carries the raw values
    (hamming always; mean_rgb/hist_l1 only when both sides have color
    summaries) so the report can show the decode/color difference, not just a
    pass/fail verdict."""
    if ref.dhash is None or cand.dhash is None:
        return False, "no fingerprints", {}
    measured = {"hamming": hamming_distance(ref.dhash, cand.dhash),
                "mean_rgb": None, "hist_l1": None}
    hamming = measured["hamming"]
    if hamming > thresholds["hamming_max"]:
        return (False,
                f"dhash hamming {hamming} > {thresholds['hamming_max']}",
                measured)
    if ref.mean_rgb and cand.mean_rgb:
        mean_l, hist_l1 = color_distance(
            Fingerprint(dhash=0, mean_rgb=ref.mean_rgb, hist=ref.hist or [0] * 24),
            Fingerprint(dhash=0, mean_rgb=cand.mean_rgb, hist=cand.hist or [0] * 24))
        measured["mean_rgb"] = mean_l
        measured["hist_l1"] = hist_l1
        if mean_l > thresholds["mean_rgb_max"]:
            return (False,
                    f"mean_rgb L-inf {mean_l:.1f} > {thresholds['mean_rgb_max']}",
                    measured)
        if hist_l1 > thresholds["hist_l1_max"]:
            return (False, f"hist L1 {hist_l1:.3f} > {thresholds['hist_l1_max']}",
                    measured)
    if (ref.width, ref.height) != (cand.width, cand.height):
        return False, "dimensions differ", measured
    return True, f"hamming {hamming}", measured


def align(ref_frames: Sequence[Frame], cand_frames: Sequence[Frame],
          ref_header: dict, cand_header: dict, cfg: dict) -> Alignment:
    """Pair every reference frame with at most one candidate frame.

    `cfg` keys: alignment.pts_offset_ns, alignment.pts_tolerance_ns (None =
    half the local reference interval per frame), alignment.gap_factor,
    verify_frames.* thresholds. Returns one Pair per reference frame, in
    reference order.

    With fingerprints present (--verify-frames), every paired frame with the
    same processed size is compared (dHash Hamming + mean RGB + histogram) —
    not only the fallback pairs — and the measured differences are summarized
    in `Alignment.content`. A gross mismatch marks the run for geometry
    exclusion, exactly like a gross fallback mismatch.
    """
    alignment_cfg = cfg.get("alignment", {})
    verify_cfg = cfg.get("verify_frames", {})
    thresholds = {
        "hamming_max": verify_cfg.get("hamming_max", 10),
        "mean_rgb_max": verify_cfg.get("mean_rgb_max", 12.0),
        "hist_l1_max": verify_cfg.get("hist_l1_max", 0.10),
    }
    offset_ns = int(alignment_cfg.get("pts_offset_ns", 0))
    fixed_tol = alignment_cfg.get("pts_tolerance_ns", None)
    gap_factor = float(alignment_cfg.get("gap_factor", 1.5))

    ref_class = pts_class(ref_header.get("pts_source", ""))
    cand_class = pts_class(cand_header.get("pts_source", ""))
    timing_basis_mismatch = ref_class != cand_class
    ref_bad = unreliable_frames(ref_frames)
    cand_bad = unreliable_frames(cand_frames)
    trust_pts = (not timing_basis_mismatch
                 and ref_header.get("pts_quality") == "ok"
                 and cand_header.get("pts_quality") == "ok")

    median_interval = _median_interval(ref_frames)
    global_tol = None
    if fixed_tol is not None:
        global_tol = float(fixed_tol)
    elif median_interval > 0:
        global_tol = 0.5 * median_interval

    # Candidate lookup helpers. frame_index identifies a frame; candidate
    # positions identify the entry in `cand_frames` (the two are not the same
    # thing: keep them apart).
    by_source: Dict[int, List[int]] = {}
    by_index: Dict[int, Frame] = {}
    pos_by_index: Dict[int, int] = {}
    for pos, frame in enumerate(cand_frames):
        by_source.setdefault(frame.source_index, []).append(pos)
        by_index.setdefault(frame.frame_index, frame)
        pos_by_index.setdefault(frame.frame_index, pos)
    used: Set[int] = set()
    last_source = -1  # index gate: matched source_index must increase

    pairs: List[Pair] = []
    pointer = 0        # monotonic scan position for the timestamp gate
    content_mismatches = 0
    content = {"compared": 0, "mismatch": 0, "hamming": [], "mean_rgb": [],
               "hist_l1": [], "examples": []}

    def note_content(ref_frame: int, cand_frame: int, ok: bool, note: str,
                     measured: dict) -> None:
        if not measured:
            return
        content["compared"] += 1
        content["hamming"].append(measured["hamming"])
        if measured["mean_rgb"] is not None:
            content["mean_rgb"].append(measured["mean_rgb"])
        if measured["hist_l1"] is not None:
            content["hist_l1"].append(measured["hist_l1"])
        if not ok:
            content["mismatch"] += 1
            if len(content["examples"]) < 5:
                content["examples"].append({
                    "ref_frame": ref_frame, "cand_frame": cand_frame,
                    "note": note})

    for ref_pos, ref in enumerate(ref_frames):
        pair = Pair(ref_frame=ref.frame_index, cand_frame=None)
        matched = False
        gate_ran = False  # trusted timestamps were available for this frame

        # --- 1. timestamp gate ---
        if (trust_pts and ref.pts_ns >= 0 and ref.frame_index not in ref_bad):
            if fixed_tol is not None:
                tol = float(fixed_tol)
            else:
                # Half the local reference interval around this frame, so a
                # variable frame rate uses the interval actually spanning it.
                local = _local_intervals(ref_frames, ref_pos)
                tol = 0.5 * local if local > 0 else global_tol
            if tol is not None:
                gate_ran = True
                best_pos = None
                best_diff = None
                scan = pointer
                while scan < len(cand_frames):
                    cand = cand_frames[scan]
                    if scan in used:
                        scan += 1
                        continue
                    if cand.pts_ns < 0 or cand.frame_index in cand_bad:
                        break  # unreliable region: the gate stops here
                    diff = abs((cand.pts_ns + offset_ns) - ref.pts_ns)
                    if diff <= tol:
                        if best_diff is None or diff < best_diff:
                            best_pos, best_diff = scan, diff
                        # Keep scanning for the closest within tolerance.
                    elif diff > tol and cand.pts_ns + offset_ns > ref.pts_ns:
                        break  # past the reference timestamp (ordered)
                    scan += 1
                if best_pos is not None:
                    cand = cand_frames[best_pos]
                    used.add(best_pos)
                    pointer = best_pos + 1
                    if cand.source_index <= last_source:
                        # Timestamps match but the ordinals imply cross-order:
                        # the pair is alignment_ambiguous and the fallback
                        # must not silently re-pair it.
                        pair.method = "alignment_ambiguous"
                        pair.cand_frame = cand.frame_index
                        pair.note = (f"source_index {cand.source_index} <= "
                                     f"previous {last_source}")
                        matched = True
                    else:
                        pair.method = "pts"
                        pair.cand_frame = cand.frame_index
                        pair.note = f"|dpts| {best_diff:.0f}ns <= {tol:.0f}ns"
                        matched = True
                        last_source = cand.source_index

        # --- 2/4. fallback: source_index + content verification ---
        if not matched and gate_ran:
            # Both runs carried fully trusted, strictly increasing timestamps
            # (trust_pts required pts_quality == "ok" on both sides). The
            # timestamp gate is therefore authoritative: a missing match means
            # the candidate frame is absent, not that content may override the
            # timestamps. Content pairing would silently pair time-shifted
            # frames, which the plan forbids while PTS is usable.
            pair.method = "missing"
            pair.note = "trusted timestamps present but no candidate within " \
                        "tolerance"
        elif not matched:
            cand_pos = None
            for pos in by_source.get(ref.source_index, ()):
                if pos not in used:
                    cand_pos = pos
                    break
            if cand_pos is not None:
                cand = cand_frames[cand_pos]
                ok, note, measured = _content_ok(ref, cand, thresholds)
                note_content(ref.frame_index, cand.frame_index, ok, note,
                             measured)
                if ok:
                    pair.method = "content"
                    pair.cand_frame = cand.frame_index
                    pair.note = note
                    matched = True
                    used.add(cand_pos)
                else:
                    # Timestamps unreliable in this range or content not
                    # confirmed: the pair is excluded, never silently kept.
                    pair.method = "alignment_unverified"
                    pair.note = note
                    if not note.startswith("no fingerprints"):
                        content_mismatches += 1
            else:
                # --- 5. gaps: no candidate record for this source index ---
                pair.method = "missing"
                pair.note = f"no candidate with source_index {ref.source_index}"

        # --- 5. gap boundaries: exclude pairing across a PTS jump ---
        # Only timestamp pairs: a content-verified pair does not depend on the
        # (possibly unreliable) timestamps and must not be dropped here.
        if matched and pairs and pair.method == "pts" and pairs[-1].method == "pts":
            prev = pairs[-1]
            if prev.cand_frame is not None and pair.cand_frame is not None:
                prev_ref = ref_frames[ref_pos - 1]
                prev_cand = by_index[prev.cand_frame]
                cur_cand = by_index[pair.cand_frame]
                ref_jump = prev_ref.pts_ns >= 0 and ref.pts_ns >= 0
                cand_jump = (prev_cand.pts_ns >= 0 and cur_cand.pts_ns >= 0
                             and prev_cand.pts_ns != cur_cand.pts_ns)
                if ref_jump and cand_jump:
                    ref_dt = float(ref.pts_ns - prev_ref.pts_ns)
                    cand_dt = float(cur_cand.pts_ns - prev_cand.pts_ns)
                    local = _median_interval(ref_frames) or 1.0
                    if abs(ref_dt - cand_dt) > gap_factor * local:
                        pair.method = "missing"
                        pair.note = (f"PTS jump across the pair "
                                     f"(ref {ref_dt:.0f}ns vs candidate "
                                     f"{cand_dt:.0f}ns)")
                        # Release the candidate: it pairs across a gap.
                        used.discard(pos_by_index[pair.cand_frame])
                        pair.cand_frame = None
                        matched = False

        # Corroborate a surviving timestamp pair with frame content when
        # fingerprints are available (--verify-frames). Equal processed sizes
        # only: a scaled run is excluded by the separate geometry label.
        if pair.method == "pts":
            cand = by_index[pair.cand_frame]
            if ((ref.width, ref.height) == (cand.width, cand.height)
                    and ref.dhash is not None and cand.dhash is not None):
                ok, note, measured = _content_ok(ref, cand, thresholds)
                pair.note += f"; {note}"
                note_content(ref.frame_index, cand.frame_index, ok, note,
                             measured)
                if not ok:
                    content_mismatches += 1

        pairs.append(pair)

    # --- coverage / run-level labels ---
    counts = {name: 0 for name in STATS}
    for pair in pairs:
        counts[pair.method] += 1
    counts["ref_frames"] = len(ref_frames)
    counts["aligned"] = sum(1 for p in pairs if p.method in ALIGNED)
    counts["cand_unmatched"] = sum(
        1 for pos in range(len(cand_frames)) if pos not in used)

    # Scaled: candidate processed size differs from the reference.
    scaled = bool(cand_frames) and any(
        (f.width, f.height) != (ref_frames[0].width, ref_frames[0].height)
        for f in cand_frames) if ref_frames else False

    content_stats = {
        "compared": content["compared"],
        "mismatch": content["mismatch"],
        "hamming": _sample_summary(content["hamming"]),
        "mean_rgb": _sample_summary(content["mean_rgb"]),
        "hist_l1": _sample_summary(content["hist_l1"]),
        "examples": content["examples"],
    }

    alignment = Alignment(
        pairs=pairs,
        counts=counts,
        labels={
            "scaled": scaled,
            "timing_basis_mismatch": timing_basis_mismatch,
            "content_mismatch_frames": content_mismatches,
            "pts_quality": {
                "reference": ref_header.get("pts_quality", "unknown"),
                "candidate": cand_header.get("pts_quality", "unknown"),
            },
            "timing_basis": ("pts" if not timing_basis_mismatch
                             else "nominal_fps"),
            "pts_tolerance": ("fixed" if fixed_tol is not None else "local"),
        },
        pts_unreliable_ranges=_ranges(cand_bad | ref_bad),
        pts_unreliable_count=len(cand_bad | ref_bad),
        tolerance_ns=global_tol,
        offset_ns=offset_ns,
        content=content_stats,
    )
    return alignment