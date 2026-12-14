"""Evaluation orchestrator: runs MediaPipe (py_mp, always) and the selected
candidates, aligns them against the MediaPipe reference and writes the summary
report.

    python -m eval.run --config eval/eval.json --video clip.mp4 \
        --approaches py_ort,cpp_ort,cpp_ds --warmup 30 [--verify-frames]

Each approach runs in its own process and environment (interpreter paths and
the DeepStream command template come from eval.json). Outputs land in
runs/<run_id>/: <approach>.jsonl, <approach>.frames.jsonl,
<approach>.timing.json, per-run logs, summary.json and summary.md. A backend
that fails does not stop the others; the failure and its log tail are
reported. With --verify-frames every successful approach is re-run with
delivered/own frames and fingerprints, and the verify manifests are merged
into the main ones (the alignment content gate).

Run it through the image: container/run.sh --eval [options]. On a host the
module only relays its arguments to that wrapper. Inside the image the approach
runners use the interpreters and binaries configured in eval.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve(path_str: str) -> Path:
    """Relative paths in eval.json resolve against the repo root."""
    path = Path(path_str)
    return path if path.is_absolute() else REPO_ROOT / path


def inside_container() -> bool:
    """Distinguish the shipped image from a host invocation."""
    return Path("/opt/face-app").is_dir()


def load_eval_config(path: Path) -> dict:
    with open(path) as handle:
        cfg = json.load(handle)
    for key in ("shared_config", "runs_dir"):
        if key in cfg:
            cfg[key] = str(_resolve(cfg[key]))
    envs = cfg.setdefault("environments", {})
    for name, env in envs.items():
        if "python" in env:
            env["python"] = str(_resolve(env["python"]))
        if "binary" in env:
            env["binary"] = str(_resolve(env["binary"]))
        if "command" in env:
            # Resolve the executable (first token) and --cli values against
            # the repo root; flags and plain values (like "ds") stay.
            resolved = []
            for i, part in enumerate(env["command"]):
                prev = env["command"][i - 1] if i > 0 else ""
                if i == 0 or prev == "--cli":
                    resolved.append(str(_resolve(part)))
                else:
                    resolved.append(part)
            env["command"] = resolved
    return cfg


def probe_video(video: Path) -> dict:
    """Source geometry/fps for the report and the DeepStream output size."""
    try:
        import cv2
    except ImportError:
        print("warning: cv2 unavailable; cannot probe the video "
              "(cpp_ds output size will not be pinned to the source)",
              file=sys.stderr)
        return {}
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return {}
    info = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    return info


def runner_args(args, eval_cfg: dict, video: Path, out_dir: Path,
                shared_config: Path, probe: dict, approach: str) -> List[str]:
    argv = [
        "--config", str(shared_config),
        "--video", str(video),
        "--out-dir", str(out_dir),
        "--warmup", str(args.warmup),
    ]
    if args.max_frames:
        argv += ["--max-frames", str(args.max_frames)]
    if args.slow_consumer_ms:
        argv += ["--slow-consumer-ms", str(args.slow_consumer_ms)]
    # NOTE: --verify-frames is NOT part of the main run: the runners write
    # only the verify manifest in that mode. The orchestrator appends it for
    # the separate verification pass below.
    if approach == "cpp_ds" and eval_cfg.get("pin_ds_output_size", True) \
            and probe.get("width") and probe.get("height"):
        # Geometry precondition: process at the source size so landmark/box
        # metrics are like-for-like with the reference. Set
        # pin_ds_output_size=false in eval.json to evaluate a fixed
        # deepstream.output_width/height instead (a differing size is then
        # labeled "scaled" and excluded from geometry metrics).
        argv += ["--output-width", str(probe["width"]),
                 "--output-height", str(probe["height"])]
    return argv


def build_command(env: dict, argv: List[str], video: Path) -> List[str]:
    """Host launcher commands; inside the image runners use their own processes."""
    if inside_container():
        if "module" in env:
            return [env["python"], "-m", env["module"], *argv]
        if "binary" in env:
            return [str(REPO_ROOT / env["binary"]), *argv]
        raise ValueError("container environments must use python+module or binary")
    if "command" in env:
        # The host wrapper already resolves --video; do not pass it twice.
        without_video = []
        skip_next = False
        for token in argv:
            if skip_next:
                skip_next = False
                continue
            if token == "--video":
                skip_next = True
                continue
            without_video.append(token)
        return [*env["command"], "--video", str(video), *without_video]
    if "module" in env:
        return [env["python"], "-m", env["module"], *argv]
    if "binary" in env:
        return [env["binary"], *argv]
    raise ValueError(f"environment has no python/binary/command: {env}")


def run_logged(cmd: List[str], log_path: Path,
               timeout: Optional[float]) -> Tuple[int, List[str]]:
    """Run one approach, teeing stdout+stderr into its log file."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as log:
        log.write("$ " + " ".join(cmd) + "\n\n")
        log.flush()
        try:
            proc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=log,
                                  stderr=subprocess.STDOUT, timeout=timeout)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            log.write(f"\n(error: timed out after {timeout}s)\n")
            rc = 124
        except OSError as exc:
            log.write(f"\n(error: could not start: {exc})\n")
            rc = 127
    lines = log_path.read_text(errors="replace").splitlines()
    return rc, lines


def read_header(accuracy_path: Path) -> Optional[dict]:
    if not accuracy_path.exists():
        return None
    with open(accuracy_path) as handle:
        first = handle.readline()
    if not first.strip():
        return None
    header = json.loads(first)
    return header if header.get("header") else None


def count_records(path: Path) -> int:
    if not path.exists():
        return 0
    n = 0
    with open(path) as handle:
        for line in handle:
            if line.strip():
                n += 1
    return max(0, n - 1)  # minus the header line


def merge_verify_manifests(run_dir: Path, approach: str) -> dict:
    """Merge <approach>.frames.verify.jsonl fingerprints into
    <approach>.frames.jsonl (matched by frame_index; source_index must
    agree). Returns merge stats, including the delivered-buffer contract
    result (`buffer_stable`: true/false/not_exercised counts)."""
    main_path = run_dir / f"{approach}.frames.jsonl"
    verify_path = run_dir / f"{approach}.frames.verify.jsonl"
    stats = {"merged": 0, "unmerged": 0, "identity_mismatch": 0,
             "buffer_stable_true": 0, "buffer_stable_false": 0,
             "buffer_stable_absent": 0, "errors": []}
    if not main_path.exists() or not verify_path.exists():
        stats["errors"].append("main or verify manifest missing")
        return stats

    def read(path):
        with open(path) as handle:
            return [json.loads(line) for line in handle if line.strip()]

    try:
        verify_by_index = {int(rec["frame_index"]): rec
                           for rec in read(verify_path)}
        main_records = read(main_path)
    except (json.JSONDecodeError, OSError, KeyError, ValueError) as exc:
        stats["errors"].append(f"verify manifest parse error: {exc}")
        return stats

    merged_lines = []
    for rec in main_records:
        vrec = verify_by_index.get(int(rec["frame_index"]))
        if vrec is None:
            stats["unmerged"] += 1
        elif int(vrec["source_index"]) != int(rec["source_index"]):
            stats["identity_mismatch"] += 1
        else:
            rec["dhash"] = vrec["dhash"]
            rec["mean_rgb"] = vrec["mean_rgb"]
            rec["hist"] = vrec["hist"]
            if "buffer_stable" in vrec:
                rec["buffer_stable"] = vrec["buffer_stable"]
                if vrec["buffer_stable"]:
                    stats["buffer_stable_true"] += 1
                else:
                    stats["buffer_stable_false"] += 1
            else:
                # The last frame has no successor process() call by design.
                stats["buffer_stable_absent"] += 1
            stats["merged"] += 1
        merged_lines.append(rec)
    # Atomic replace: the container-written main manifest can be root-owned
    # and not writable by the host user, but renaming over it only needs
    # write permission on the (host-owned) directory.
    tmp_path = main_path.with_name(main_path.name + ".merging")
    with open(tmp_path, "w") as handle:
        for rec in merged_lines:
            handle.write(json.dumps(rec, separators=(",", ":")) + "\n")
    tmp_path.replace(main_path)
    return stats


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "eval" / "eval.json"),
                        help="evaluation config (eval.json)")
    parser.add_argument("--video", required=True)
    parser.add_argument("--approaches", default="py_ort,cpp_ort,cpp_ds",
                        help="candidates to compare against the MediaPipe "
                             "reference, which always runs (py_ort, cpp_ort, cpp_ds)")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--verify-frames", action="store_true")
    parser.add_argument("--slow-consumer-ms", type=int, default=0)
    parser.add_argument("--runs-dir", default=None)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)
    if not inside_container():
        # Host relay only: container/run.sh maps the video/config paths and
        # runs this module inside the image (the runners never leave it).
        forwarded = argv if argv is not None else sys.argv[1:]
        wrapper = str(REPO_ROOT / "container" / "run.sh")
        return subprocess.run([wrapper, "--eval", *forwarded]).returncode

    eval_cfg = load_eval_config(Path(args.config))
    video = _resolve(args.video)
    if not video.is_file():
        print(f"error: video not found: {video}", file=sys.stderr)
        return 2
    shared_config = Path(eval_cfg.get("shared_config",
                                      str(REPO_ROOT / "config" / "config/config.ini")))
    runs_dir = Path(args.runs_dir or eval_cfg.get("runs_dir", "runs"))
    if not runs_dir.is_absolute():
        runs_dir = REPO_ROOT / runs_dir
    requested = [a.strip() for a in args.approaches.split(",") if a.strip()]
    if any(a in ("py_mp", "mp") for a in requested):
        print("error: py_mp (MediaPipe) is always the reference and is not "
              "selectable; remove it from --approaches", file=sys.stderr)
        return 2
    known = {"py_ort", "cpp_ort", "cpp_ds"}
    unknown = [a for a in requested if a not in known]
    if unknown:
        print(f"error: unknown approaches {unknown}; known: "
              f"{sorted(known)}", file=sys.stderr)
        return 2
    approaches = ["py_mp"] + requested

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    probe = probe_video(video)
    timeout = eval_cfg.get("run_timeout_s")
    results: Dict[str, dict] = {}

    for approach in approaches:
        env = eval_cfg.get("environments", {}).get(approach)
        if env is None:
            print(f"[{approach}] no environment configured — skipped")
            results[approach] = {"status": "no_environment"}
            continue
        print(f"[{approach}] running ...", flush=True)
        argv = runner_args(args, eval_cfg, video, run_dir, shared_config,
                           probe, approach)
        cmd = build_command(env, argv, video)
        rc, tail = run_logged(cmd, run_dir / f"{approach}.log", timeout)
        entry: dict = {"status": "ok" if rc == 0 else "failed"}
        if rc != 0:
            entry["log_tail"] = tail[-8:]
            print(f"[{approach}] FAILED (rc={rc}); see {run_dir / (approach + '.log')}")
        results[approach] = entry

        if rc != 0:
            continue
        # Parse the artifacts; a malformed file fails the approach with a
        # clear message instead of a traceback.
        accuracy_path = run_dir / f"{approach}.jsonl"
        timing_path = run_dir / f"{approach}.timing.json"
        try:
            entry["header"] = read_header(accuracy_path)
            entry["accuracy_records"] = count_records(accuracy_path)
            entry["timing"] = (json.loads(timing_path.read_text())
                               if timing_path.exists() else None)
        except (json.JSONDecodeError, OSError) as exc:
            entry["status"] = "failed"
            entry["log_tail"] = [f"artifact parse error: {exc}"]
            print(f"[{approach}] FAILED: artifact parse error: {exc}",
                  file=sys.stderr)
            continue
        if entry["header"] is None:
            entry["status"] = "failed"
            entry["log_tail"] = ["accuracy JSONL header missing"]

        if args.verify_frames:
            entry["verify_required"] = True
            vcmd = build_command(env, argv + ["--verify-frames"], video)
            vrc, vtail = run_logged(vcmd, run_dir / f"{approach}.verify.log",
                                    timeout)
            if vrc == 0:
                verify = merge_verify_manifests(run_dir, approach)
            else:
                verify = {
                    "errors": [f"verify run failed (rc={vrc})"],
                    "merged": 0, "unmerged": 0, "identity_mismatch": 0,
                    "buffer_stable_true": 0, "buffer_stable_false": 0,
                    "buffer_stable_absent": 0}
                print(f"[{approach}] verify run FAILED; main artifacts kept")
            # Verification is a gate: a failed or identity-mismatched pass
            # cannot corroborate frame identity, so this approach's accuracy
            # is excluded (timing is still reported). Never fall back to
            # unverified PTS-only metrics.
            verify_ok = (not verify.get("errors")
                         and not verify.get("identity_mismatch")
                         and not verify.get("unmerged")
                         and (verify.get("merged", 0) > 0
                              or entry.get("accuracy_records", 0) == 0))
            entry["verify_ok"] = bool(verify_ok)
            entry["verify"] = verify
            if not verify_ok:
                print(f"[{approach}] frame verification failed; accuracy "
                      "metrics excluded", file=sys.stderr)

    reference = "py_mp" if results.get("py_mp", {}).get("status") == "ok" else None
    if reference and results[reference].get("verify_required") \
            and not results[reference].get("verify_ok"):
        print("error: the MediaPipe reference failed frame verification — "
              "accuracy metrics are skipped", file=sys.stderr)
        reference = None
    if reference is None and "py_mp" in approaches:
        print("warning: the MediaPipe reference failed or was skipped — "
              "accuracy metrics are skipped", file=sys.stderr)

    # ---- alignment + metrics ----
    from eval.alignment import load_frames, align
    from eval.metrics import compute_metrics

    ref_header = results.get(reference, {}).get("header") if reference else None
    ref_frames = []
    if reference:
        ref_manifest = run_dir / f"{reference}.frames.jsonl"
        ref_accuracy = run_dir / f"{reference}.jsonl"
        if not ref_manifest.exists():
            # The reference is the alignment anchor; without its manifest no
            # candidate can be aligned. Fail loudly instead of reporting 0/0.
            print(f"error: {reference} manifest missing: {ref_manifest}",
                  file=sys.stderr)
            results[reference]["status"] = "failed"
            results[reference]["log_tail"] = [
                f"reference manifest missing: {ref_manifest.name}"]
            reference = None
            ref_header = None
        else:
            ref_frames = load_frames(ref_manifest, ref_accuracy)

    # Metrics are computed in a second pass over the four-way coverage
    # intersection: every approach must be scored over the same reference
    # frames, not over its own aligned subset (which would compare different
    # parts of the video between approaches).
    metric_pending: Dict[str, Tuple[list, object]] = {}
    for approach in approaches:
        entry = results[approach]
        if entry.get("status") != "ok" or approach == reference:
            continue
        if reference is None:
            continue
        manifest = run_dir / f"{approach}.frames.jsonl"
        accuracy = run_dir / f"{approach}.jsonl"
        try:
            cand_frames = load_frames(manifest, accuracy)
            alignment = align(ref_frames, cand_frames, ref_header,
                              entry.get("header") or {}, eval_cfg)
        except (json.JSONDecodeError, OSError, KeyError, ValueError,
                IndexError) as exc:
            entry["status"] = "failed"
            entry["log_tail"] = [f"alignment error: {exc}"]
            print(f"[{approach}] FAILED: alignment error: {exc}",
                  file=sys.stderr)
            continue
        entry["alignment"] = {
            "counts": alignment.counts,
            "labels": alignment.labels,
            "pts_unreliable_ranges": [list(r) for r in alignment.pts_unreliable_ranges],
            "pts_unreliable_count": alignment.pts_unreliable_count,
            "tolerance_ns": alignment.tolerance_ns,
            "offset_ns": alignment.offset_ns,
            "timing_basis": alignment.timing_basis,
            "content": alignment.content,
        }
        labels = entry["alignment"]["labels"]
        if labels.get("content_mismatch_frames", 0) > 0:
            # A gross fingerprint mismatch means the runs decode different
            # content: such a run is not used for accuracy (the plan), only
            # its timing is reported.
            labels["content_mismatch"] = True
        if entry.get("verify_required") and not entry.get("verify_ok"):
            labels["verify_failed"] = True
        if labels.get("scaled") or labels.get("content_mismatch") \
                or labels.get("verify_failed"):
            entry["metrics"] = None  # geometry excluded; timing reported
        else:
            metric_pending[approach] = (cand_frames, alignment)

    if metric_pending:
        from eval.alignment import ALIGNED
        common = None
        for _, alignment in metric_pending.values():
            frames = {pair.ref_frame for pair in alignment.pairs
                      if pair.method in ALIGNED}
            common = frames if common is None else common & frames
        for approach, (cand_frames, alignment) in metric_pending.items():
            results[approach]["metrics"] = compute_metrics(
                ref_frames, cand_frames, alignment, eval_cfg, args.warmup,
                allowed_ref_frames=common)

    # ---- summary artifacts ----
    from eval import report as report_mod

    run_info = {
        "run_id": run_id,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "video": str(video),
        "width": probe.get("width"),
        "height": probe.get("height"),
        "fps": probe.get("fps"),
        "warmup": args.warmup,
        "verify_frames": args.verify_frames,
        "slow_consumer_ms": args.slow_consumer_ms,
        "max_frames": args.max_frames or None,
        "approaches": approaches,
        "eval_config": str(_resolve(args.config)),
        "shared_config": str(shared_config),
    }
    summary = report_mod.build_summary(run_info, results, reference, eval_cfg)
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n")
    (run_dir / "summary.md").write_text(report_mod.render_markdown(summary))

    # ---- console recap ----
    print()
    print(f"run_id: {run_id}")
    for approach in approaches:
        entry = results[approach]
        status = entry.get("status")
        extra = ""
        if entry.get("alignment"):
            counts = entry["alignment"]["counts"]
            extra = (f"  aligned {counts.get('aligned', 0)}/"
                     f"{counts.get('ref_frames', 0)}")
        timing = entry.get("timing")
        if timing:
            collector = timing.get("collector", {})
            extra += (f"  steady {collector.get('steady', {}).get('total_added', 0)}"
                      f" frames @ {collector.get('steady_throughput_fps', 0):.1f} fps")
        print(f"  {approach}: {status}{extra}")
    print(f"report: {run_dir / 'summary.md'}")
    print(f"summary: {run_dir / 'summary.json'}")

    failed = [a for a in approaches
              if results[a].get("status") not in ("ok", "no_environment")]
    unverified = [a for a in approaches
                  if results[a].get("verify_required")
                  and not results[a].get("verify_ok")]
    if failed or unverified or (reference is None and "py_mp" in approaches):
        if unverified:
            print(f"error: frame verification failed for {unverified}; "
                  "their accuracy metrics were excluded", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())