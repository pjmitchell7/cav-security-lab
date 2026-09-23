"""Passive model inference on recorded frames, with labels revealed after scoring."""

from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from .can_bundle import BundleScorer, _dataset_identity, _json
from .can_data import FRAME
from .can_monitor import CANMonitor, Frame, MonitorConfig


def _write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _latencies(values):
    if not values:
        return {"n": 0, "median_ms": None, "p95_ms": None, "p99_ms": None, "max_ms": None}
    samples = np.asarray(values) * 1000
    return {"n": len(values), "median_ms": float(np.median(samples)),
            "p95_ms": float(np.quantile(samples, .95)), "p99_ms": float(np.quantile(samples, .99)),
            "max_ms": float(samples.max())}


def _markdown(summary):
    lines = ["# Passive CAN inference replay", "", "This replays recorded frames as fast as the local process can consume them. "
             "It does not measure a live bus or establish deployment performance.", "",
             "The saved model threshold is unchanged. Labels are attached after inference. Unknown IDs describe "
             "training coverage and are not automatically counted as attacks.", "",
             "| Capture | Replayed frames | Source span (s) | Scored windows | Model TP / attack windows | Model FP / benign windows | Windows with unknown IDs | Late scores |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in summary["captures"]:
        counts = row["model_only_confusion"]
        lines.append(f"| {row['capture']} | {row['replayed_frames']:,} | {row['source_span_s']:.3f} | "
                     f"{row['counters'].get('scored', 0):,} | {counts['tp']} / {counts['tp'] + counts['fn']} | "
                     f"{counts['fp']} / {counts['fp'] + counts['tn']} | {row['scored_windows_with_unknown_ids']} | "
                     f"{row['counters'].get('deadline_misses', 0)} |")
    lines += ["", "The model counts include finite scores even when late or accompanied by unknown-ID warnings. "
              "Those events are not a healthy monitor result. Unscored events have no model alarm value. "
              "Prefixes are a demonstration sample, not the complete held-out evaluation.", "",
              "## Recorded context", "", f"- Variant: `{summary['variant']}`.",
              f"- Frozen threshold: `{summary['threshold']}`; strict greater-than decision.",
              f"- Maximum frames per capture: {summary['max_frames_per_capture']:,}; every prefix begins at row zero.",
              f"- Wall time: {summary['wall_elapsed_s']:.3f} seconds, including input checks, scoring, and event writes.",
              "- Monitor configuration: `" + json.dumps(summary["monitor_config"], sort_keys=True) + "`.",
              "- Full counters, processing/scoring latency distributions, and partial-window exposure are in `summary.json`.",
              "- Per-window events with post-score labels are in `events.jsonl`. Ordinary warmup/hop arrivals are omitted from that log and counted in the summary.",
              "- Source time and processing time use different clocks. The replay does not emulate reception loss, network transit, or real-time scheduling.",
              "- Latencies were measured during this replay workload, including any concurrent laptop activity; they are descriptive observations.",
              "- No actuator or CAN transmit API is called.", ""]
    return "\n".join(lines)


def replay(bundle, data, output, settings, captures, max_frames=200000, threads=2):
    data, output = Path(data).resolve(), Path(output).resolve()
    bundle = Path(bundle).resolve()
    if type(max_frames) is not int or not 64 <= max_frames <= 2_000_000:
        raise ValueError("Replay frame budget must be between 64 and 2,000,000 per capture")
    if not captures or len(captures) != len(set(captures)):
        raise ValueError("Choose distinct capture names")
    if output.exists() or data == output or data in output.parents or bundle in output.parents:
        raise ValueError("Replay output must be a fresh directory outside data and bundle")
    required = {"max_gap_s", "stale_after_s", "max_score_latency_s", "max_id_history"}
    if not isinstance(settings, dict) or set(settings) != required:
        raise ValueError("Monitor settings must explicitly declare " + ", ".join(sorted(required)))
    start = time.perf_counter()
    scorer = BundleScorer(bundle, threads=threads)
    config = MonitorConfig(threshold=scorer.threshold, known_ids=frozenset(map(int, scorer.vocabulary)), **settings)
    metadata_bytes = (data / "metadata.json").read_bytes()
    metadata = _json(metadata_bytes)
    identity, _ = _dataset_identity(scorer.config, data, metadata, metadata_bytes)
    segments = {row["capture"]: row for row in metadata["segments"] if row["split"] == "test"}
    if any(name not in segments for name in captures):
        raise ValueError("Unknown test capture; available: " + ", ".join(sorted(segments)))
    output.mkdir(parents=True, exist_ok=False)
    _write(output / "status.json", {"state": "running", "phase": "replay"})
    summaries = []
    try:
        with (output / "events.jsonl").open("x", encoding="utf-8") as log:
            for capture in captures:
                row = segments[capture]
                frames = np.load(data / row["file"], mmap_mode="r", allow_pickle=False)
                if frames.ndim != 1 or frames.dtype != FRAME or len(frames) != row["rows"]:
                    raise ValueError("Unexpected prepared frame format")
                monitor = CANMonitor(scorer, config)
                truth = deque(maxlen=64)
                indices = deque(maxlen=64)
                states = Counter()
                counts = dict(tp=0, fp=0, tn=0, fn=0)
                process_times, scoring_times = [], []
                unknown_scored = 0
                previous_reset, previous_accepted = 0, 0
                last_scored_index = -1
                distinct_scored_frames = 0
                limit = min(len(frames), max_frames)
                for index in range(limit):
                    raw = frames[index]
                    dlc = int(raw["dlc"])
                    event = monitor.ingest(Frame(float(raw["timestamp"]), int(raw["can_id"]), dlc,
                                                 tuple(map(int, raw["payload"][:dlc]))))
                    # Ground truth enters only the post-inference evidence writer.
                    if event.counters["resets"] != previous_reset:
                        truth.clear()
                        indices.clear()
                    if event.counters["accepted"] > previous_accepted:
                        truth.append(bool(raw["label"]))
                        indices.append(index)
                    previous_reset, previous_accepted = event.counters["resets"], event.counters["accepted"]
                    states[event.status] += 1
                    process_times.append(event.processing_latency_s)
                    if event.scoring_latency_s is not None:
                        scoring_times.append(event.scoring_latency_s)
                    labeled_attack = None
                    if event.model_alarm is not None:
                        labeled_attack = any(truth)
                        counts[("t" if labeled_attack == event.model_alarm else "f") + ("p" if event.model_alarm else "n")] += 1
                        unknown_scored += int(bool(event.unknown_id_frames))
                        distinct_scored_frames += sum(i > last_scored_index for i in indices)
                        last_scored_index = index
                    if event.scoring_latency_s is not None or event.status != "warmup" or index == 0:
                        entry = asdict(event)
                        entry.update(capture=capture, source_row=index, post_score_attack_label=labeled_attack)
                        log.write(json.dumps(entry, allow_nan=False, separators=(",", ":")) + "\n")
                summaries.append({
                    "capture": capture, "family": row["family"], "role": row["role"],
                    "available_frames": len(frames), "replayed_frames": limit,
                    "selection": "first frames of the test segment; no label-based selection",
                    "source_span_s": float(frames["timestamp"][limit - 1] - frames["timestamp"][0]),
                    "prefix_is_full_segment": limit == len(frames),
                    "model_only_confusion": counts, "status_events": dict(states), "counters": event.counters,
                    "scored_windows_with_unknown_ids": unknown_scored,
                    "distinct_frames_in_finite_scored_windows": distinct_scored_frames,
                    "frames_without_a_finite_window_score": limit - distinct_scored_frames,
                    "processing_latency": _latencies(process_times), "scorer_callback_latency": _latencies(scoring_times),
                    "latency_note": "synchronous observer call; excludes acquisition, row conversion, event serialization and transport",
                })
                _write(output / "status.json", {"state": "running", "phase": "replay", "completed_captures": len(summaries)})
        final_identity, _ = _dataset_identity(scorer.config, data, metadata, metadata_bytes)
        if final_identity["current_sha256"] != identity["current_sha256"]:
            raise ValueError("Prepared dataset changed during replay")
        summary = {
            "schema_version": 1, "kind": "passive_recorded_frame_inference",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "variant": scorer.variant, "threshold": scorer.threshold, "decision": "score > threshold",
            "bundle_manifest_sha256": scorer.manifest_sha256, "monitor_config": settings,
            "max_frames_per_capture": max_frames, "cpu_threads": threads,
            "wall_elapsed_s": time.perf_counter() - start,
            "observer_clock": {"name": "perf_counter", "implementation": time.get_clock_info("perf_counter").implementation,
                               "resolution_s": time.get_clock_info("perf_counter").resolution,
                               "monotonic": time.get_clock_info("perf_counter").monotonic},
            "prepared_inputs_verified_against_training": identity["verified_against_training"],
            "prepared_files_sha256": identity["current_sha256"], "captures": summaries,
            "limitations": ["Recorded prefixes, not full held-out metrics or live bus performance.",
                            "Labels attached after scoring; they never enter the scorer or monitor.",
                            "No real-time pacing, acquisition queue or frame-loss measurement.",
                            "Deadline misses are observed after a callback returns; a stalled scorer cannot be preempted.",
                            "Live fault handling and regression behavior have not been test-verified."],
        }
        _write(output / "summary.json", summary)
        (output / "summary.md").write_text(_markdown(summary), encoding="utf-8")
        _write(output / "status.json", {"state": "completed", "phase": "completed"})
        return summary
    except BaseException as error:
        _write(output / "status.json", {"state": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                                       "phase": "replay", "error_type": type(error).__name__, "error": str(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description="Observe recorded CAN frames with a frozen local model")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--monitor-config", type=Path, required=True)
    parser.add_argument("--captures", nargs="+", required=True)
    parser.add_argument("--max-frames", type=int, default=200000)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    summary = replay(args.bundle, args.data, args.out, _json(args.monitor_config.read_bytes()),
                     args.captures, args.max_frames, args.threads)
    print(json.dumps({"report": str(args.out.resolve() / "summary.md"),
                      "captures": len(summary["captures"]), "wall_elapsed_s": summary["wall_elapsed_s"]}, indent=2))


if __name__ == "__main__":
    main()
