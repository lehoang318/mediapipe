"""summary.json / summary.md rendering for the evaluation orchestrator.

The report states what it measured and what it did not: agreement with the
MediaPipe reference (never ground truth), alignment quality per approach,
init/warm-up/steady timing with explicit availability, span definitions
printed next to the tables, and the caveats the plan requires.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

# Caveats that always apply (the plan's report section).
STATIC_CAVEATS = [
    "accuracy is agreement with the MediaPipe reference, not ground truth",
    "total spans are not directly comparable across backends: ONNX Runtime "
    "starts at the source read, DeepStream at mux output, and MediaPipe "
    "reports only the overall detect_for_video call; stage metrics are "
    "compared only where their spans are equivalent (definitions printed "
    "with the tables)",
    "MediaPipe tracks one face with tracking/smoothing across frames; the "
    "other approaches return the largest face per frame. A tracked-face "
    "difference is reported as different_face, never silently resolved",
    "the near-range (short-range) detector is the default variant; faces "
    "beyond ~2 m may diverge from the reference",
    "face.nms_iou does not apply to the MediaPipe task API",
    "landmark z is kept for records but excluded from metrics: MediaPipe "
    "normalizes z by image width, the C++/Python ONNX paths scale it by ROI "
    "width",
    "DeepStream consumer frames are scaled to deepstream.output_width/"
    "height; the orchestrator sets the source size, and a run whose "
    "processed size differs is labeled scaled and excluded from geometry "
    "metrics (timing still reported)",
    "DeepStream active is *observed* latency: it excludes appsink wait but "
    "includes upstream backpressure when bounded queues fill; paced and "
    "saturated runs are never claimed to have equal active latency",
    "MediaPipe timestamps are forced strictly increasing for the task API; "
    "the manifest keeps the source-faithful value and pts_quality flags "
    "unreliable ranges",
    "the same-source box-IoU and presence-difference metrics need both sides "
    "to expose that field; the MediaPipe reference exposes neither a detector "
    "box nor a presence score, so they are reported only when present (the "
    "landmark-derived box is used for matching, not for this metric)",
]


def _fmt(value, nd=2, suffix=""):
    if value is None:
        return "—"
    if isinstance(value, float):
        if math.isnan(value):
            return "—"
        return f"{value:.{nd}f}{suffix}"
    return f"{value}{suffix}"


def build_summary(run_info: dict, approaches: Dict[str, dict],
                  reference: Optional[str], eval_cfg: dict) -> dict:
    """Assemble the machine-readable summary (summary.json)."""
    caveats = list(STATIC_CAVEATS)
    if run_info.get("slow_consumer_ms"):
        caveats.append(
            f"deliberately slow consumer (--slow-consumer-ms "
            f"{run_info['slow_consumer_ms']}): observed active may include "
            "upstream backpressure; consumer_wait is reported separately")
    if not run_info.get("verify_frames"):
        caveats.append(
            "--verify-frames was not run: fallback pairing without confirmed "
            "frame content is excluded as alignment_unverified")
    for name, entry in approaches.items():
        labels = (entry.get("alignment") or {}).get("labels", {})
        counts = (entry.get("alignment") or {}).get("counts", {})
        if labels.get("scaled"):
            caveats.append(
                f"{name}: processed size differs from the reference — labeled "
                "scaled, geometry metrics excluded")
        if labels.get("content_mismatch"):
            caveats.append(
                f"{name}: {labels.get('content_mismatch_frames', 0)} pairs show "
                "a gross frame-content mismatch — the runs decode different "
                "content, so this run is not used for accuracy (timing still "
                "reported)")
        if labels.get("verify_failed"):
            caveats.append(
                f"{name}: frame verification failed — accuracy metrics were "
                "excluded rather than falling back to PTS-only pairing "
                "(timing still reported)")
        verify = entry.get("verify") or {}
        if verify.get("buffer_stable_false"):
            caveats.append(
                f"{name}: delivered-frame buffer stability failed for "
                f"{verify['buffer_stable_false']} frame(s) — the pixels "
                "returned by process() were overwritten by the next call")
        for error in verify.get("errors", []):
            caveats.append(f"{name}: frame verification: {error}")
        if labels.get("timing_basis_mismatch"):
            caveats.append(
                f"{name}: timing basis differs from the reference "
                "(timing_basis_mismatch) — the timestamp gate was not used")
        if counts.get("content"):
            caveats.append(
                f"{name}: {counts['content']} pairs aligned by source_index + "
                "verified frame content only — a hash match corroborates "
                "identity, it does not prove it")
    return {
        "run_info": run_info,
        "reference": reference,
        "thresholds": {
            "alignment": eval_cfg.get("alignment", {}),
            "matching": eval_cfg.get("matching", {}),
            "verify_frames": eval_cfg.get("verify_frames", {}),
        },
        "approaches": approaches,
        "caveats": caveats,
    }


def _availability_matrix(approaches: Dict[str, dict]) -> str:
    names = [n for n, e in approaches.items() if e.get("timing")]
    if not names:
        return "_no timing summaries_"
    fields = ["overall", "capture", "detect", "landmark", "consumer_wait",
              "active", "total"]
    lines = ["| field | " + " | ".join(names) + " |",
             "|" + "---|" * (len(names) + 1)]
    for field in fields:
        row = [field]
        for name in names:
            timing = approaches[name]["timing"]
            steady = timing.get("collector", {}).get("steady", {})
            entry = steady.get("fields", {}).get(field)
            if entry is None:
                row.append("—")
            elif entry.get("state") == "measured":
                row.append(f"measured (n={entry.get('count', 0)})")
            else:
                row.append(entry.get("state", "?"))
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def render_markdown(summary: dict) -> str:
    info = summary["run_info"]
    approaches = summary["approaches"]
    reference = summary.get("reference")
    out: List[str] = []

    out.append(f"# Four-way face pipeline evaluation — {info.get('run_id', '?')}")
    out.append("")
    out.append(f"- video: `{info.get('video')}` "
               f"({info.get('width')}x{info.get('height')} @ "
               f"{_fmt(info.get('fps'), 2)} fps)")
    out.append(f"- warm-up: {info.get('warmup', 0)} frames | "
               f"verify-frames: {info.get('verify_frames', False)} | "
               f"slow consumer: {info.get('slow_consumer_ms', 0)} ms | "
               f"max frames: {info.get('max_frames') or 'all'}")
    out.append(f"- reference: {reference or '_none — accuracy skipped_'}")
    out.append(f"- generated: {info.get('generated_utc', '?')}")
    out.append("")

    # ---- environments ----
    out.append("## Approaches, environments and versions")
    out.append("")
    out.append("| approach | backend | provider | status | versions |")
    out.append("|---|---|---|---|---|")
    for name, entry in approaches.items():
        header = entry.get("header") or {}
        versions = header.get("versions", {})
        version_str = ", ".join(f"{k} {v}" for k, v in versions.items()) or "—"
        out.append(f"| {name} | {header.get('backend', '—')} | "
                   f"{header.get('provider', '—')} | {entry.get('status')} | "
                   f"{version_str} |")
    out.append("")
    for name, entry in approaches.items():
        if entry.get("status") != "ok":
            tail = entry.get("log_tail") or []
            out.append(f"**{name} failed** (see `{name}.log`):")
            out.append("```")
            out.extend(tail[-8:])
            out.append("```")
            out.append("")

    # ---- alignment ----
    if reference:
        out.append(f"## Alignment quality (vs {reference})")
        out.append("")
        out.append("| approach | ref frames | pts | content | aligned | "
                   "pts_unreliable frames | ambiguous | unverified | missing | "
                   "cand unmatched | labels |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for name, entry in approaches.items():
            alignment = entry.get("alignment")
            if not alignment or name == reference:
                continue
            counts = alignment.get("counts", {})
            labels = alignment.get("labels", {})
            label_str = ", ".join(
                k for k in ("scaled", "timing_basis_mismatch")
                if labels.get(k)) or "—"
            ranges = alignment.get("pts_unreliable_ranges") or []
            out.append(
                f"| {name} | {counts.get('ref_frames', 0)} | "
                f"{counts.get('pts', 0)} | {counts.get('content', 0)} | "
                f"{counts.get('aligned', 0)} | "
                f"{alignment.get('pts_unreliable_count', 0)} "
                f"({len(ranges)} ranges) | {counts.get('alignment_ambiguous', 0)} | "
                f"{counts.get('alignment_unverified', 0)} | "
                f"{counts.get('missing', 0)} | {counts.get('cand_unmatched', 0)} | "
                f"{label_str} |")
        out.append("")
        tol = {n: e.get("alignment", {}).get("tolerance_ns")
               for n, e in approaches.items() if e.get("alignment")}
        if any(v is not None for v in tol.values()):
            offset = next((a.get("alignment", {}).get("offset_ns", 0)
                           for a in approaches.values()
                           if a.get("alignment")), 0)
            modes = {n: (e.get("alignment", {}).get("labels", {})
                         .get("pts_tolerance", "local"))
                     for n, e in approaches.items() if e.get("alignment")}
            out.append("Timestamp tolerance per run (half the local reference "
                       "interval per frame unless fixed): " +
                       ", ".join(f"{n}: {_fmt(v, 0, ' ns')} "
                                 f"({modes.get(n, 'local')})"
                                 for n, v in tol.items() if v is not None) +
                       f" (pts_offset_ns {offset})")
            out.append("")
        verify_stats = {n: e.get("verify") for n, e in approaches.items()
                        if e.get("verify")}
        if verify_stats:
            out.append("Frame-content verification (manifest merge): " +
                       "; ".join(
                           f"{n}: {v.get('merged', 0)} merged"
                           + (f", {v.get('unmerged', 0)} unmerged"
                              if v.get("unmerged") else "")
                           + (f", {v.get('identity_mismatch', 0)} identity "
                              "mismatch" if v.get("identity_mismatch") else "")
                           + (f", buffer_stable {v.get('buffer_stable_true', 0)}"
                              f"/{v.get('buffer_stable_true', 0) + v.get('buffer_stable_false', 0)}"
                              " true"
                              if v.get("buffer_stable_true")
                              or v.get("buffer_stable_false") else "")
                           + (f", {v.get('buffer_stable_false', 0)} UNSTABLE"
                              if v.get("buffer_stable_false") else "")
                           + (f", error: {'; '.join(v.get('errors') or [])}"
                              if v.get("errors") else "")
                           for n, v in verify_stats.items()))
            out.append("")
        # Measured decode/color differences over the compared pairs.
        for name, entry in approaches.items():
            content = (entry.get("alignment") or {}).get("content") or {}
            if not content.get("compared"):
                continue
            hamming = content.get("hamming") or {}
            mean_rgb = content.get("mean_rgb") or {}
            hist = content.get("hist_l1") or {}
            out.append(
                f"- **{name}** content (n={content['compared']}): dHash "
                f"hamming mean {_fmt(hamming.get('mean'), 2)} / p95 "
                f"{_fmt(hamming.get('p95'), 2)} / max {_fmt(hamming.get('max'), 2)}; "
                f"mean-RGB max {_fmt((mean_rgb or {}).get('max'), 2)}; "
                f"hist L1 max {_fmt((hist or {}).get('max'), 4)}; "
                f"gross mismatches {content.get('mismatch', 0)}")
            for example in content.get("examples") or []:
                out.append(f"  - ref {example['ref_frame']}↔cand "
                           f"{example['cand_frame']}: {example['note']}")
        out.append("")

    # ---- accuracy ----
    if reference:
        out.append(f"## Accuracy vs {reference}")
        out.append("")
        rule = next((e.get("metrics", {}).get("match_rule")
                     for e in approaches.values() if e.get("metrics")), None)
        if rule:
            out.append(f"Match rule: {rule}")
            out.append("")
        out.append("| approach | both | ref_only | cand_only | neither | "
                   "different_face | lm err px mean/med/p95 | "
                   "lm err /IOD mean/med/p95 | box IoU (same source) |")
        out.append("|---|---|---|---|---|---|---|---|---|")
        for name, entry in approaches.items():
            metrics = entry.get("metrics")
            if not metrics or name == reference:
                continue
            conf = metrics.get("confusion", {})
            px = metrics.get("landmark_error_px") or {}
            nm = metrics.get("landmark_error_normalized") or {}
            box = metrics.get("box_iou_same_source")
            box_str = (f"{box['mean']:.3f} (n={box['n']})" if box else "—")
            px_str = ("—" if not px.get("n") else
                      f"{_fmt(px.get('mean'))}/{_fmt(px.get('median'))}/"
                      f"{_fmt(px.get('p95'))}")
            nm_str = ("—" if not nm.get("n") else
                      f"{_fmt(nm.get('mean'), 4)}/{_fmt(nm.get('median'), 4)}/"
                      f"{_fmt(nm.get('p95'), 4)}")
            out.append(
                f"| {name} | {conf.get('both', 0)} | {conf.get('ref_only', 0)} | "
                f"{conf.get('candidate_only', 0)} | {conf.get('neither', 0)} | "
                f"{metrics.get('different_face', 0)} | {px_str} | {nm_str} | "
                f"{box_str} |")
        common = next((e.get("metrics", {}).get("coverage_intersection")
                       for e in approaches.values()
                       if e.get("metrics")
                       and e["metrics"].get("coverage_intersection") is not None),
                      None)
        if common is not None:
            out.append(f"Geometry metrics use the common coverage "
                       f"intersection: {common} reference frame(s).")
            out.append("")
        for name, entry in approaches.items():
            metrics = entry.get("metrics")
            if metrics is None and name != reference and entry.get("alignment"):
                labels = entry["alignment"].get("labels", {})
                reasons = [k for k in ("scaled", "content_mismatch",
                                       "verify_failed")
                           if labels.get(k)]
                out.append(f"- **{name}**: geometry metrics excluded "
                           f"({', '.join(reasons) or 'no metrics'}); timing "
                           "still reported")
            if not metrics or name == reference:
                continue
            excluded = metrics.get("excluded", {})
            worst = metrics.get("worst_landmarks") or []
            presence = metrics.get("presence_mean_abs_diff")
            notes = []
            if worst:
                notes.append("worst landmarks (mean px): " +
                             ", ".join(f"#{i}={m}" for i, m in worst))
            if presence:
                notes.append(f"presence |Δ| mean {presence['mean']:.3f} "
                             f"(n={presence['n']})")
            excl = ", ".join(f"{k}={v}" for k, v in excluded.items() if v)
            if excl:
                notes.append(f"excluded: {excl}")
            if notes:
                out.append(f"- **{name}**: " + "; ".join(notes))
            if metrics.get("different_face_examples"):
                out.append(f"- **{name}** different_face examples: " +
                           "; ".join(
                               f"ref {e['ref_frame']}↔cand {e['cand_frame']} "
                               f"(IoU {e['iou']}, centroid {e['centroid_dist']})"
                               for e in metrics["different_face_examples"]))
        out.append("")

    # ---- timing ----
    out.append("## Timing")
    out.append("")
    out.append("| approach | init ms | warm-up window | warm-up n | warm-up "
               "truncated | steady window | steady n | steady retained | steady "
               "truncated | steady wall ms | throughput fps |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for name, entry in approaches.items():
        timing = entry.get("timing")
        if not timing:
            out.append(f"| {name} | — | — | — | — | — | — | — | — | — | — |")
            continue
        collector = timing.get("collector", {})
        warmup = collector.get("warmup", {})
        steady = collector.get("steady", {})
        window = (f"{warmup.get('first_frame')}..{warmup.get('last_frame')}"
                  if warmup.get("has_frames") else "—")
        steady_window = (f"{steady.get('first_frame')}.."
                         f"{steady.get('last_frame')}"
                         if steady.get("has_frames") else "—")
        wall_valid = collector.get("steady_wall_valid", False)
        out.append(
            f"| {name} | {_fmt(timing.get('init_ms'), 1)} | {window} | "
            f"{warmup.get('total_added', 0)} | "
            f"{'yes' if warmup.get('truncated') else 'no'} | {steady_window} | "
            f"{steady.get('total_added', 0)} | {steady.get('retained', 0)} | "
            f"{'yes' if steady.get('truncated') else 'no'} | "
            f"{_fmt(collector.get('steady_wall_ms'), 1) if wall_valid else '—'} | "
            f"{_fmt(collector.get('steady_throughput_fps'), 1) if wall_valid else '—'} |")
    out.append("")
    out.append("Latency (steady, ms; `active` is the latency metric, "
               "`consumer_wait` reported separately; `overall` is the "
               "MediaPipe-only single-call latency):")
    out.append("")
    out.append("| approach | overall p50 | overall p95 | active p50 | active p95 | "
               "active max | consumer_wait p50 | consumer_wait p95 | total p50 |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for name, entry in approaches.items():
        timing = entry.get("timing")
        steady = (timing or {}).get("collector", {}).get("steady", {}).get("fields", {})
        overall = steady.get("overall", {})
        active = steady.get("active", {})
        wait = steady.get("consumer_wait", {})
        total = steady.get("total", {})
        out.append(
            f"| {name} | {_fmt(overall.get('p50'))} | {_fmt(overall.get('p95'))} | "
            f"{_fmt(active.get('p50'))} | {_fmt(active.get('p95'))} | "
            f"{_fmt(active.get('max'))} | {_fmt(wait.get('p50'))} | "
            f"{_fmt(wait.get('p95'))} | {_fmt(total.get('p50'))} |")
    out.append("")
    out.append("Timing availability (steady phase):")
    out.append("")
    out.append(_availability_matrix(approaches))
    out.append("")
    out.append("Span definitions (printed with the tables, per the plan):")
    out.append("")
    for name, entry in approaches.items():
        spans = (entry.get("timing") or {}).get("spans")
        if not spans:
            continue
        out.append(f"- **{name}**: " + "; ".join(f"`{k}` = {v}"
                                                 for k, v in spans.items()))
    out.append("")
    notes = [(name, (entry.get("timing") or {}).get("notes", []))
             for name, entry in approaches.items()]
    any_notes = any(n for _, n in notes)
    if any_notes:
        out.append("Runner notes:")
        out.append("")
        for name, note_list in notes:
            for note in note_list:
                out.append(f"- ({name}) {note}")
        out.append("")

    # ---- caveats ----
    out.append("## Caveats")
    out.append("")
    for caveat in summary.get("caveats", []):
        out.append(f"- {caveat}")
    out.append("")
    return "\n".join(out)