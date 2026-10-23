"""Correct reporting from a preserved CAN-MIRGU run without detector rescoring.

Only saved outputs and hash-pinned annotation/provenance files are consumed.
Prepared frame caches are checksum-verified as opaque files, never loaded.
Raw CAN captures, model fitting, and threshold selection are outside this audit.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = Path("runs/can/can-mirgu-timing-v1-20260930-fixed1")
DEFAULT_CONFIG = Path("examples/can_mirgu_timing_v1.json")
DEFAULT_OUT = Path("runs/reports/can-mirgu-reporting-correction-20260930")
CONDITIONS = {"per_id_timing": "per_id_scores", "whole_bus_density": "whole_bus_scores"}
QUANTILES = (0.99, 0.995, 0.999)
TICKS = 1_000_000
ARCHIVE_DTYPES = {
    "per_id_scores": np.dtype("float64"), "whole_bus_scores": np.dtype("float64"),
    "labels": np.dtype("uint8"), "fully_covered": np.dtype("bool"),
    "crosses_gap": np.dtype("bool"), "start_tick": np.dtype("int64"),
    "end_tick": np.dtype("int64"), "in_attack_interval": np.dtype("bool"),
}
HEADLINE_COUNTS = ("windows", "positive_windows", "negative_windows", "finite_score_windows",
                   "unavailable_windows", "tp", "fp", "tn", "fn_scored",
                   "unavailable_positive_windows")
HEADLINE_RATES = ("precision", "recall_available", "recall_unconditional", "fpr")
FULL_COUNTS = ("full_coverage_windows", "full_coverage_positive_windows",
               "full_coverage_negative_windows", "full_coverage_tp", "full_coverage_fp",
               "full_coverage_tn", "full_coverage_fn")


class AuditError(ValueError):
    """An original output or required reporting invariant is inconsistent."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AuditError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path, required: set[str]) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        require(len(fields) == len(set(fields)) and required <= set(fields),
                "CSV header differs from required schema: " + path.name)
        rows = list(reader)
    require(all(None not in row and all(v is not None for v in row.values()) for row in rows),
            "CSV row width differs from header: " + path.name)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def verify_checksums(run: Path) -> dict[str, str]:
    """Verify the complete original inventory, including opaque prepared caches."""
    inventory = {}
    for line in (run / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        require(match is not None, "Malformed original checksum row")
        digest, relative = match.groups()
        target = (run / relative).resolve()
        require(target.is_relative_to(run.resolve()) and target != run / "checksums.sha256",
                "Original checksum path escapes its run or includes the inventory itself")
        require(relative not in inventory, "Duplicate original checksum path")
        require(target.is_file() and sha256(target) == digest,
                "Original checksum mismatch: " + relative)
        inventory[relative] = digest
    actual = {p.relative_to(run).as_posix() for p in run.rglob("*")
              if p.is_file() and p != run / "checksums.sha256"}
    require(set(inventory) == actual, "Original checksum inventory does not cover the exact run file set")
    return inventory


def ratio(numerator: int | float, denominator: int | float) -> float | None:
    return numerator / denominator if denominator else None


def headline_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    available = np.isfinite(scores)
    flags = available & (scores > threshold)
    positive = labels.astype(bool)
    tp = int(np.count_nonzero(flags & positive))
    fp = int(np.count_nonzero(flags & ~positive))
    tn = int(np.count_nonzero(available & ~flags & ~positive))
    fn = int(np.count_nonzero(available & ~flags & positive))
    total_pos = int(positive.sum())
    return {"windows": len(labels), "positive_windows": total_pos,
            "negative_windows": int((~positive).sum()), "finite_score_windows": int(available.sum()),
            "unavailable_windows": int((~available).sum()), "tp": tp, "fp": fp,
            "tn": tn, "fn_scored": fn,
            "unavailable_positive_windows": int(np.count_nonzero(~available & positive)),
            "precision": ratio(tp, tp + fp), "recall_available": ratio(tp, tp + fn),
            "recall_unconditional": ratio(tp, total_pos), "fpr": ratio(fp, fp + tn)}


def assert_saved_metrics(saved: dict, measured: dict, fields: tuple[str, ...], context: str) -> None:
    """Explicitly assert preserved headline arithmetic rather than trusting CSV text."""
    for field in fields:
        require(field in saved, context + ": missing saved field " + field)
        original = saved[field]
        expected = measured[field]
        if original == "" or original is None:
            require(expected is None, context + ": saved null mismatch for " + field)
        elif isinstance(expected, int):
            require(int(original) == expected and float(original) == expected,
                    context + ": saved count mismatch for " + field)
        else:
            require(expected is not None and math.isclose(float(original), expected, rel_tol=1e-12, abs_tol=1e-15),
                    context + ": saved rate mismatch for " + field)


def full_coverage_mask(condition: str, archive: dict) -> np.ndarray:
    finite = np.isfinite(archive[CONDITIONS[condition]])
    if condition == "per_id_timing":
        return archive["fully_covered"] & finite
    return ~archive["crosses_gap"] & finite


def coverage_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float, full: np.ndarray) -> dict:
    positive = labels.astype(bool)
    flags = np.isfinite(scores) & (scores > threshold)
    tp = int(np.count_nonzero(full & positive & flags))
    fp = int(np.count_nonzero(full & ~positive & flags))
    tn = int(np.count_nonzero(full & ~positive & ~flags))
    fn = int(np.count_nonzero(full & positive & ~flags))
    return {"full_coverage_windows": int(full.sum()),
            "full_coverage_positive_windows": tp + fn, "full_coverage_negative_windows": fp + tn,
            "full_coverage_tp": tp, "full_coverage_fp": fp, "full_coverage_tn": tn,
            "full_coverage_fn": fn, "full_coverage_precision": ratio(tp, tp + fp),
            "full_coverage_recall": ratio(tp, tp + fn), "full_coverage_fpr": ratio(fp, fp + tn)}


def union_support(starts: np.ndarray, ends: np.ndarray, selected: np.ndarray) -> tuple[int, int]:
    """Inclusive intersection policy, elapsed duration, and touching-support merging."""
    lo, hi = starts[selected], ends[selected]
    if not len(lo):
        return 0, 0
    order = np.lexsort((hi, lo))
    lo, hi = lo[order], hi[order]
    maximum_end = np.maximum.accumulate(hi)
    new_component = np.r_[True, lo[1:] > maximum_end[:-1]]
    group_starts = np.flatnonzero(new_component)
    group_ends = np.r_[group_starts[1:] - 1, len(lo) - 1]
    duration = sum(int(end) - int(start) for start, end in zip(lo[group_starts], maximum_end[group_ends]))
    return duration, len(group_starts)


def support_metrics(archive: dict, flags: np.ndarray, observed_exposure_s: float) -> dict:
    non_gap = ~archive["crosses_gap"]
    support, _ = union_support(archive["start_tick"], archive["end_tick"], non_gap)
    flagged_support, episodes = union_support(archive["start_tick"], archive["end_tick"], non_gap & flags)
    return {"observed_exposure_s": observed_exposure_s,
            "complete_non_gap_window_support_s": support / TICKS,
            "flagged_non_gap_window_support_s": flagged_support / TICKS,
            "false_alert_episodes": episodes,
            "false_alert_episodes_per_recorded_hour": ratio(episodes, observed_exposure_s / 3600),
            "retrospective_occupancy": ratio(flagged_support, support),
            "gap_crossing_flagged_windows": int(np.count_nonzero(flags & ~non_gap))}


def validate_archive(archive: dict, expected_windows: int) -> None:
    require(set(archive) == set(ARCHIVE_DTYPES), "Saved NPZ member schema differs")
    for key, dtype in ARCHIVE_DTYPES.items():
        require(archive[key].dtype == dtype and archive[key].shape == (expected_windows,),
                "Saved NPZ shape or dtype differs: " + key)
    require(np.isin(archive["labels"], (0, 1)).all(), "Saved NPZ label is not binary")
    for key in ("per_id_scores", "whole_bus_scores"):
        scores = archive[key]
        require(not np.isinf(scores).any() and (scores[np.isfinite(scores)] >= 0).all(),
                "Saved NPZ score is infinite or negative")
    require((archive["start_tick"] <= archive["end_tick"]).all()
            and (np.diff(archive["start_tick"]) >= 0).all()
            and (np.diff(archive["end_tick"]) >= 0).all(), "Saved NPZ supports are reversed or unordered")


def frame_crossing_counts(total_json: str, positive_json: str) -> dict:
    total, positive = json.loads(total_json), json.loads(positive_json)
    require(isinstance(total, dict) and isinstance(positive, dict), "Saved crossing attribution is not an object")
    for mapping in (total, positive):
        require(all(isinstance(key, str) and key.isdecimal() and type(value) is int and value >= 0
                    for key, value in mapping.items()), "Saved crossing attribution has invalid ID/count entries")
    require(all(key in total and count <= total[key] for key, count in positive.items()),
            "Positive frame crossings exceed total crossings for an identifier")
    all_crossings, positive_crossings = sum(total.values()), sum(positive.values())
    return {"flagged_frame_crossings": all_crossings,
            "positive_labeled_frame_crossings": positive_crossings,
            "background_labeled_frame_crossings": all_crossings - positive_crossings,
            "positive_labeled_crossing_fraction": ratio(positive_crossings, all_crossings),
            "window_trigger_attribution_status": "unavailable_original_frame_scores_not_saved"}


def relative_interval_union(pairs: list[tuple], origin_tick: int) -> list[tuple[int, int]]:
    intervals = []
    for _, start, end in pairs:
        ticks = []
        for value in (start, end):
            scaled = Decimal(str(value)) * TICKS
            rounded = scaled.to_integral_value()
            require(scaled.is_finite() and abs(scaled - rounded) <= Decimal("0.000001"),
                    "Annotation timestamp is not representable at the pinned tick resolution")
            ticks.append(int(rounded))
        intervals.append((ticks[0] - origin_tick - 1, ticks[1] - origin_tick + 1))
    intervals.sort()
    merged = []
    for lo, hi in intervals:
        require(lo <= hi, "Annotation interval is reversed")
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    return merged


def time_support_overlap(starts: np.ndarray, ends: np.ndarray, intervals: list[tuple[int, int]]) -> np.ndarray:
    overlap = np.zeros(len(starts), dtype=bool)
    for lo, hi in intervals:
        overlap |= (starts <= hi) & (ends >= lo)
    return overlap


def background_context(scores: np.ndarray, labels: np.ndarray, threshold: float,
                       sampled: np.ndarray, overlap: np.ndarray) -> dict:
    require(not np.count_nonzero(sampled & ~overlap),
            "Saved sampled-row membership contradicts pinned time-support overlap")
    negative = ~labels.astype(bool)
    finite = np.isfinite(scores)
    flags = finite & (scores > threshold)
    mismatch = sampled != overlap
    result = {"sampled_row_vs_support_disagreement_windows": int(mismatch.sum()),
              "background_disagreement_windows": int(np.count_nonzero(mismatch & negative)),
              "background_disagreement_flagged_windows": int(np.count_nonzero(mismatch & negative & flags)),
              "positive_disagreement_windows": int(np.count_nonzero(mismatch & ~negative))}
    for name, mask in (("overlapping", overlap), ("outside", ~overlap)):
        available = mask & negative & finite
        fp = int(np.count_nonzero(available & flags))
        result.update({"background_" + name + "_windows": int(np.count_nonzero(mask & negative)),
                       "background_" + name + "_available_windows": int(available.sum()),
                       "background_" + name + "_fp": fp,
                       "background_" + name + "_fpr": ratio(fp, int(available.sum()))})
    return result


def constant_control(labels: np.ndarray, always_positive: bool) -> dict:
    positives = int(labels.astype(bool).sum())
    negatives = len(labels) - positives
    tp, fp = (positives, negatives) if always_positive else (0, 0)
    return {"windows": len(labels), "available_windows": len(labels), "unavailable_windows": 0,
            "availability_fraction": 1.0 if len(labels) else None,
            "tp": tp, "fp": fp, "fn": positives - tp, "tn": negatives - fp,
            "precision": ratio(tp, tp + fp), "recall_unconditional": ratio(tp, positives),
            "fpr": ratio(fp, negatives)}


def load_interval_map(root: Path, config: dict, manifest: dict) -> tuple[dict, dict]:
    """Consume only the exact pinned annotation file and its saved provenance."""
    relative_paths = ["cavlab/capture_inventory.py", "scripts/audit_can_mirgu_label_alignment.py",
                      "runs/reports/can-mirgu-drive-intake-20260930/label-alignment-v2.json",
                      "data/raw/can-mirgu-author-drive-20260930/Attack/Attacks_metadata.json"]
    verified = {}
    for relative in relative_paths:
        expected = manifest.get("input_sha256", {}).get(relative)
        require(expected and config.get("input_sha256", {}).get(relative) == expected,
                "Pinned annotation dependency absent or inconsistent in original manifest/config: " + relative)
        path = (root / relative).resolve()
        require(path.is_relative_to(root.resolve()) and path.is_file() and sha256(path) == expected,
                "Pinned annotation dependency hash mismatch: " + relative)
        verified[relative] = expected
    labels = read_json(root / relative_paths[2])
    require(labels.get("status") == "label_interval_review_complete", "Pinned label alignment audit is incomplete")
    require(labels["source_identity"]["metadata_sha256"] == verified[relative_paths[3]],
            "Pinned label audit references different annotation bytes")
    sys.path.insert(0, str(root))
    from cavlab.capture_inventory import parse_can_mirgu_metadata
    from scripts.audit_can_mirgu_label_alignment import all_interval_pairs
    parsed = parse_can_mirgu_metadata((root / relative_paths[3]).read_bytes(), allow_repair=True)
    records = dict(parsed["document"])
    require(len(records) == len(parsed["document"]), "Annotation top-level record names are not unique")
    by_capture = {row["capture_id"]: row for row in labels["captures"]}
    require(len(by_capture) == len(labels["captures"]), "Pinned label audit repeats a capture ID")
    attack_captures = [r for r in config["captures"] if r["partition"] == "evaluation" and r["population"] != "benign"]
    require(set(by_capture) == {r["capture_id"] for r in attack_captures}, "Pinned annotation join does not cover exact attack capture set")
    joined = {}
    used = set()
    for row in attack_captures:
        audit = by_capture[row["capture_id"]]
        record = row.get("metadata_record")
        require(record and record == audit.get("metadata_record") and record in records and record not in used,
                "Annotation record join is absent, inconsistent, or non-unique: " + row["capture_id"])
        require(audit["frame_rows"] == row["frame_rows"] and audit["source_group"] == row["source_group"],
                "Annotation join capture identity differs: " + row["capture_id"])
        pairs, _, malformed = all_interval_pairs(records[record])
        require(not malformed and pairs, "Annotation interval structure is unavailable: " + row["capture_id"])
        prepared = manifest["prepared"].get(row["capture_id"], {})
        require(prepared.get("source_sha256") == row["sha256"] and prepared.get("frames") == row["frame_rows"]
                and type(prepared.get("timestamp_origin_tick")) is int,
                "Saved timestamp-origin provenance differs: " + row["capture_id"])
        joined[row["capture_id"]] = relative_interval_union(pairs, prepared["timestamp_origin_tick"])
        used.add(record)
    return joined, {"status": "hash_verified_unique_join", "captures": len(joined),
                    "input_sha256": verified, "boundary_tolerance_ticks": 1,
                    "clock": "recorded_relative_microsecond_ticks_not_physical_accuracy",
                    "raw_annotation_values_exported": False}


def aggregate_metrics(rows: list[dict], grouping: tuple[str, ...]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in grouping)].append(row)
    output = []
    for key, members in sorted(groups.items()):
        result = dict(zip(grouping, key))
        for field in HEADLINE_COUNTS + FULL_COUNTS:
            result[field] = sum(int(row[field]) for row in members)
        tp, fp, tn, fn = (result[k] for k in ("tp", "fp", "tn", "fn_scored"))
        result.update({"precision": ratio(tp, tp + fp), "recall_available": ratio(tp, tp + fn),
                       "recall_unconditional": ratio(tp, result["positive_windows"]), "fpr": ratio(fp, fp + tn),
                       "full_coverage_precision": ratio(result["full_coverage_tp"], result["full_coverage_tp"] + result["full_coverage_fp"]),
                       "full_coverage_recall": ratio(result["full_coverage_tp"], result["full_coverage_positive_windows"]),
                       "full_coverage_fpr": ratio(result["full_coverage_fp"], result["full_coverage_negative_windows"])})
        output.append(result)
    return output


def audit(root: Path, run: Path, config_path: Path, out: Path) -> dict:
    require(run.is_dir() and out != run and not out.is_relative_to(run), "Correction output must be separate from original run")
    require(not out.exists(), "Correction output must be a new nonexistent directory")
    require(out.is_relative_to(root), "Correction output must remain inside repository")
    inventory_hash = sha256(run / "checksums.sha256")
    inventory = verify_checksums(run)
    manifest, original_summary, thresholds = (read_json(run / name) for name in ("run_manifest.json", "summary.json", "frozen_thresholds.json"))
    require(manifest.get("state") == "completed" and original_summary.get("status") == "completed", "Original run is not recorded complete")
    require(sha256(config_path) == manifest["config_sha256"], "Original frozen config hash mismatch")
    config = read_json(config_path)
    require(original_summary["counts"] == config["expected_counts"], "Original summary/config population counts differ")
    for field, name in (("summary_sha256", "summary.json"), ("thresholds_sha256", "frozen_thresholds.json"),
                        ("fitted_profiles_sha256", "fitted_profiles.json"), ("calibration_report_sha256", "calibration_by_capture.csv")):
        require(manifest[field] == inventory[name], "Original manifest hash mismatch: " + field)
    require(thresholds["profile_sha256"] == manifest["fitted_profiles_sha256"]
            and thresholds["calibration_report_sha256"] == manifest["calibration_report_sha256"], "Original threshold provenance differs")
    capture_rows = read_csv(run / "metrics_by_capture.csv", set(HEADLINE_COUNTS + HEADLINE_RATES) | {"capture_id", "condition", "quantile", "threshold", "full_coverage_windows", "full_coverage_fpr", "flagged_frame_ids_json", "positive_flagged_frame_ids_json"})
    population_rows = read_csv(run / "metrics_by_population.csv", set(HEADLINE_COUNTS) | {"population", "condition", "quantile", "precision", "recall_unconditional", "fpr"})
    day_rows = read_csv(run / "metrics_by_day.csv", {"source_group", "condition", "quantile", "tp", "fp", "tn", "fn_scored", "precision", "recall_unconditional", "fpr"})
    calibration_rows = read_csv(run / "calibration_by_capture.csv", {"capture_id", "condition", "quantile", "finite_windows", "false_alerts", "calibration_fpr", "full_coverage_windows", "gap_crossing_windows"})
    original_controls = read_csv(run / "constant_controls.csv", {"partition", "population", "control", "windows", "tp", "fp", "fn", "tn", "precision", "recall_unconditional", "fpr"})
    events = read_csv(run / "events.csv", {"capture_id", "family", "condition", "quantile", "event_index", "overlap_hit"})
    event_summaries = read_csv(run / "metrics_by_event.csv", {"family", "condition", "quantile", "events", "overlap_hits"})
    require(len(events) == original_summary["event_rows"], "Original event-row count differs from summary")
    assignments = {row["capture_id"]: row for row in config["captures"]}
    require(len(assignments) == 48 and len(manifest["prepared"]) == 48 and set(assignments) == set(manifest["prepared"]), "Original assignment/prepared inventory differs")
    for assignment in assignments.values():
        prepared = manifest["prepared"][assignment["capture_id"]]
        require(prepared["frames"] == assignment["frame_rows"] and prepared["source_sha256"] == assignment["sha256"],
                "Original prepared identity differs: " + assignment["capture_id"])
        require(inventory.get(prepared["cache_path"]) == prepared["prepared_sha256"],
                "Original prepared checksum differs: " + assignment["capture_id"])
    evaluation = [r for r in assignments.values() if r["partition"] == "evaluation"]
    require(len(evaluation) == 45 and original_summary["captures"] == 45, "Original evaluation count differs")
    expected_npz = {re.sub(r"[^A-Za-z0-9_.-]+", "_", r["capture_id"]) + ".npz" for r in evaluation}
    require({p.name for p in (run / "window_scores").glob("*.npz")} == expected_npz, "Original NPZ capture set differs")
    expected_keys = {(r["capture_id"], c, q) for r in evaluation for c in CONDITIONS for q in QUANTILES}
    by_key = {(r["capture_id"], r["condition"], float(r["quantile"])): r for r in capture_rows}
    require(len(by_key) == len(capture_rows) == 270 and set(by_key) == expected_keys, "Original per-capture metric rows differ")
    blockers = ["Original evaluation NPZ files do not contain frame scores or within-window frame indices; capture-level frame crossing counts cannot establish which labeled frame triggered a window.",
                "Original calibration has aggregate CSV counts but no saved score, label, or time-support NPZ. Calibration full-coverage FPR and control exposure/episodes/occupancy cannot be reconstructed without forbidden rescoring or frame-cache reads."]
    try:
        interval_map, interval_provenance = load_interval_map(root, config, manifest)
    except (AuditError, KeyError, OSError, ValueError) as exc:
        interval_map = {}
        interval_provenance = {"status": "blocked", "blocker": str(exc)}
        blockers.append("Interval-context correction blocked: " + str(exc))
    corrected, controls, attribution, contexts, impact = [], [], [], [], []
    exposure_by_capture = {}
    for assignment in evaluation:
        capture_id = assignment["capture_id"]
        prepared = manifest["prepared"][capture_id]
        require(prepared["frames"] == assignment["frame_rows"] and prepared["source_sha256"] == assignment["sha256"], "Original prepared identity differs: " + capture_id)
        require(inventory[prepared["cache_path"]] == prepared["prepared_sha256"], "Original prepared checksum differs: " + capture_id)
        npz_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", capture_id) + ".npz"
        with np.load(run / "window_scores" / npz_name, allow_pickle=False) as loaded:
            archive = {key: loaded[key] for key in loaded.files}
        count = assignment["expected_complete_windows"]
        require(count == max(0, (assignment["frame_rows"] - 64) // 32 + 1), "Frozen expected window count differs: " + capture_id)
        validate_archive(archive, count)
        clean = assignment["population"] == "benign"
        require(not clean or not archive["labels"].any(), "Clean evaluation archive contains positive labels")
        require(not clean or not archive["in_attack_interval"].any(), "Clean evaluation archive has sampled attack-interval membership")
        if clean:
            exposures = {float(by_key[(capture_id, c, q)]["observed_exposure_s"]) for c in CONDITIONS for q in QUANTILES}
            require(len(exposures) == 1 and min(exposures) > 0, "Original clean exposure differs across conditions/cutoffs")
            exposure_by_capture[capture_id] = exposures.pop()
        overlap = np.zeros(count, dtype=bool) if clean else (time_support_overlap(archive["start_tick"], archive["end_tick"], interval_map[capture_id]) if capture_id in interval_map else None)
        for condition, score_key in CONDITIONS.items():
            scores = archive[score_key]
            full = full_coverage_mask(condition, archive)
            for q in QUANTILES:
                original = by_key[(capture_id, condition, q)]
                cutoff = float(thresholds["conditions"][condition][str(q)]["threshold"])
                require(float(original["threshold"]) == cutoff and original["population"] == assignment["population"]
                        and original["source_group"] == assignment["source_group"], "Original row identity/threshold differs")
                measured = headline_metrics(scores, archive["labels"], cutoff)
                assert_saved_metrics(original, measured, HEADLINE_COUNTS + HEADLINE_RATES, capture_id)
                old_mask = archive["fully_covered"] & np.isfinite(scores)
                old_coverage = coverage_metrics(scores, archive["labels"], cutoff, old_mask)
                assert_saved_metrics(original, {"full_coverage_windows": int(archive["fully_covered"].sum()),
                                                "full_coverage_fpr": old_coverage["full_coverage_fpr"]},
                                     ("full_coverage_windows", "full_coverage_fpr"), capture_id + ": original coverage")
                sampled_context = background_context(scores, archive["labels"], cutoff,
                                                     archive["in_attack_interval"], archive["in_attack_interval"])
                original_context = {}
                for original_name, measured_name in (("inside_interval", "overlapping"), ("outside_interval", "outside")):
                    for suffix in ("windows", "fp", "fpr"):
                        original_context["negative_" + original_name + "_" + suffix] = sampled_context["background_" + measured_name + "_" + suffix]
                assert_saved_metrics(original, original_context, tuple(original_context), capture_id + ": original interval context")
                row = {"capture_id": capture_id, "source_group": assignment["source_group"], "population": assignment["population"],
                       "negative_population": "clean_capture" if clean else "attack_capture_background",
                       "condition": condition, "quantile": q, "threshold": cutoff, **measured,
                       "original_full_coverage_windows": int(original["full_coverage_windows"]),
                       "original_full_coverage_fpr": float(original["full_coverage_fpr"]) if original["full_coverage_fpr"] else None,
                       **coverage_metrics(scores, archive["labels"], cutoff, full),
                       "headline_confusion_verified_unchanged": True,
                       "gap_crossing_windows": int(archive["crosses_gap"].sum()),
                       "coverage_definition": "saved_per_id_fully_covered_and_finite" if condition == "per_id_timing" else "whole_bus_non_gap_and_finite"}
                flags = np.isfinite(scores) & (scores > cutoff)
                if clean:
                    burden = support_metrics(archive, flags, exposure_by_capture[capture_id])
                    assert_saved_metrics(original, burden, tuple(burden), capture_id + ": clean supports")
                    row.update(burden)
                corrected.append(row)
                impact.append({k: row[k] for k in ("capture_id", "population", "condition", "quantile", "original_full_coverage_windows", "full_coverage_windows", "original_full_coverage_fpr", "full_coverage_fpr")})
                impact[-1]["full_coverage_windows_delta"] = row["full_coverage_windows"] - row["original_full_coverage_windows"]
                impact[-1]["full_coverage_fpr_delta"] = (row["full_coverage_fpr"] - row["original_full_coverage_fpr"] if row["full_coverage_fpr"] is not None and row["original_full_coverage_fpr"] is not None else None)
                if condition == "per_id_timing":
                    attribution.append({"capture_id": capture_id, "population": assignment["population"], "quantile": q,
                                        **frame_crossing_counts(original["flagged_frame_ids_json"], original["positive_flagged_frame_ids_json"])})
                if not clean:
                    context_row = {"capture_id": capture_id, "population": assignment["population"], "negative_population": "attack_capture_background", "condition": condition, "quantile": q,
                                   "original_sampled_row_inside_background_windows": int(original["negative_inside_interval_windows"]),
                                   "original_sampled_row_inside_background_fp": int(original["negative_inside_interval_fp"]),
                                   "original_sampled_row_inside_background_fpr": float(original["negative_inside_interval_fpr"]) if original["negative_inside_interval_fpr"] else None,
                                   "original_sampled_row_outside_background_windows": int(original["negative_outside_interval_windows"]),
                                   "original_sampled_row_outside_background_fp": int(original["negative_outside_interval_fp"]),
                                   "original_sampled_row_outside_background_fpr": float(original["negative_outside_interval_fpr"]) if original["negative_outside_interval_fpr"] else None,
                                   "context_status": "measured_time_support_overlap" if overlap is not None else "blocked_annotation_provenance"}
                    if overlap is not None:
                        context_row.update(background_context(scores, archive["labels"], cutoff, archive["in_attack_interval"], overlap))
                    contexts.append(context_row)
        for control, always_positive in (("always_negative", False), ("always_positive", True)):
            row = {"partition": "evaluation", "capture_id": capture_id, "source_group": assignment["source_group"],
                   "population": assignment["population"], "negative_population": "clean_capture" if clean else "attack_capture_background",
                   "control": control, **constant_control(archive["labels"], always_positive),
                   "gap_crossing_windows": int(archive["crosses_gap"].sum()),
                   "availability_basis": "constant_decision_defined_for_every_saved_complete_window"}
            if clean:
                row.update(support_metrics(archive, np.full(count, always_positive, dtype=bool), exposure_by_capture[capture_id]))
                row["burden_status"] = "measured_from_saved_supports_and_original_exposure"
            else:
                row["burden_status"] = "not_a_clean_exposure_population"
            controls.append(row)
    populations = aggregate_metrics(corrected, ("population", "condition", "quantile"))
    days = aggregate_metrics([r for r in corrected if r["population"] == "benign"], ("source_group", "condition", "quantile"))
    saved_pop = {(r["population"], r["condition"], float(r["quantile"])): r for r in population_rows}
    require(len(saved_pop) == len(population_rows) == len(populations), "Original population metric key count differs")
    summary_pop = {(r["population"], r["condition"], float(r["quantile"])): r for r in original_summary["population_metrics"]}
    require(set(summary_pop) == set(saved_pop), "Original summary population keys differ")
    for row in populations:
        key = (row["population"], row["condition"], row["quantile"])
        require(key in saved_pop, "Missing original population row")
        fields = HEADLINE_COUNTS + ("precision", "recall_available", "recall_unconditional", "fpr")
        assert_saved_metrics(saved_pop[key], row, fields, "population")
        assert_saved_metrics(summary_pop[key], row, fields, "summary population")
    saved_days = {(r["source_group"], r["condition"], float(r["quantile"])): r for r in day_rows}
    require(len(saved_days) == len(day_rows) == len(days), "Original day metric key count differs")
    for row in days:
        key = (row["source_group"], row["condition"], row["quantile"])
        require(key in saved_days, "Missing original day row")
        assert_saved_metrics(saved_days[key], row, ("tp", "fp", "tn", "fn_scored", "precision", "recall_unconditional", "fpr"), "clean day")
    corrected_calibration = []
    calibration_assignments = [r for r in assignments.values() if r["partition"] == "calibration"]
    expected_cal_keys = {(r["capture_id"], c, q) for r in calibration_assignments for c in CONDITIONS for q in QUANTILES}
    actual_cal_keys = {(r["capture_id"], r["condition"], float(r["quantile"])) for r in calibration_rows}
    require(len(actual_cal_keys) == len(calibration_rows) == len(expected_cal_keys) and actual_cal_keys == expected_cal_keys, "Original calibration rows differ")
    for original in calibration_rows:
        assignment = assignments[original["capture_id"]]
        finite, gaps, old_full = (int(original[k]) for k in ("finite_windows", "gap_crossing_windows", "full_coverage_windows"))
        require(finite == assignment["expected_complete_windows"] and 0 <= gaps <= finite and 0 <= old_full <= finite, "Calibration aggregate availability/count differs")
        require(math.isclose(float(original["calibration_fpr"]), int(original["false_alerts"]) / finite, rel_tol=1e-12), "Calibration FPR arithmetic differs")
        row = dict(original)
        row.update({"original_full_coverage_windows": old_full,
                    "full_coverage_windows": old_full if original["condition"] == "per_id_timing" else finite - gaps,
                    "full_coverage_fpr": None, "full_coverage_fpr_status": "unavailable_original_calibration_scores_not_saved",
                    "finite_count_status": "saved_aggregate_count_no_window_archive"})
        corrected_calibration.append(row)
    for assignment in calibration_assignments:
        count = assignment["expected_complete_windows"]
        for control, always_positive in (("always_negative", False), ("always_positive", True)):
            row = {"partition": "calibration", "capture_id": assignment["capture_id"], "population": "benign_calibration", "control": control,
                   **constant_control(np.zeros(count, dtype=np.uint8), always_positive),
                   "availability_basis": "constant_decision_defined_for_every_contract_complete_window",
                   "burden_status": "unavailable_original_calibration_supports_and_exposure_not_saved"}
            controls.append(row)
    control_groups = defaultdict(list)
    for row in controls:
        control_groups[(row["partition"], row["population"], row["control"])].append(row)
    corrected_controls = []
    require(len(original_controls) == len(control_groups), "Original constant-control population count differs")
    for original in original_controls:
        key = (original["partition"], original["population"], original["control"])
        require(key in control_groups, "Missing original constant-control population")
        members = control_groups.pop(key)
        row = {"partition": key[0], "population": key[1], "control": key[2]}
        for field in ("windows", "available_windows", "unavailable_windows", "tp", "fp", "fn", "tn"):
            row[field] = sum(r[field] for r in members)
        row.update({"precision": ratio(row["tp"], row["tp"] + row["fp"]), "recall_unconditional": ratio(row["tp"], row["tp"] + row["fn"]),
                    "fpr": ratio(row["fp"], row["fp"] + row["tn"]), "availability_fraction": ratio(row["available_windows"], row["windows"]),
                    "original_precision": original["precision"] or None})
        assert_saved_metrics(original, row, ("windows", "tp", "fp", "fn", "tn", "recall_unconditional", "fpr"), "constant controls")
        if key == ("calibration", "benign_calibration", "always_positive"):
            require(original["precision"] == "" and row["precision"] == 0.0, "Expected calibration precision correction is absent")
        else:
            assert_saved_metrics(original, row, ("precision",), "constant controls precision")
        if key[:2] == ("evaluation", "benign"):
            for field in ("observed_exposure_s", "complete_non_gap_window_support_s", "flagged_non_gap_window_support_s", "false_alert_episodes"):
                row[field] = sum(r[field] for r in members)
            row["false_alert_episodes_per_recorded_hour"] = ratio(row["false_alert_episodes"], row["observed_exposure_s"] / 3600)
            row["retrospective_occupancy"] = ratio(row["flagged_non_gap_window_support_s"], row["complete_non_gap_window_support_s"])
        corrected_controls.append(row)
    require(not control_groups, "Original controls omit a population")
    final_inventory = verify_checksums(run)
    require(final_inventory == inventory and sha256(run / "checksums.sha256") == inventory_hash, "Original run changed during audit")
    changed_full = [r for r in impact if r["full_coverage_windows_delta"]]
    changed_fpr = [r for r in impact if r["full_coverage_fpr_delta"] is not None and r["full_coverage_fpr_delta"] != 0]
    context_counts = {"background_disagreement_windows": 0, "positive_disagreement_windows": 0,
                      "sampled_row_vs_support_disagreement_windows": 0, "captures_with_disagreement": 0}
    unique_context = {r["capture_id"]: r for r in contexts if r["context_status"] == "measured_time_support_overlap"}
    for row in unique_context.values():
        for field in ("background_disagreement_windows", "positive_disagreement_windows", "sampled_row_vs_support_disagreement_windows"):
            context_counts[field] += row[field]
        context_counts["captures_with_disagreement"] += bool(row["sampled_row_vs_support_disagreement_windows"])
    code_paths = [root / "scripts/audit_can_mirgu_reporting.py", root / "tests/test_can_mirgu_reporting_audit.py"]
    summary = {"schema_version": 1, "status": "completed_reporting_correction" if interval_map else "completed_with_blocked_interval_context",
               "created_at_utc": datetime.now(timezone.utc).isoformat(),
               "scope": "saved-output reporting audit; no detector rescoring, training, threshold changes, or raw CAN capture access",
               "original_run": run.relative_to(root).as_posix(), "original_source_head": manifest["source_head"],
               "original_run_sha256": {"checksums.sha256": inventory_hash, **inventory},
               "original_evaluator_sha256": manifest["evaluator_sha256"], "original_baseline_sha256": manifest["baseline_sha256"],
               "original_config_sha256": manifest["config_sha256"],
               "audit_code_sha256": {p.relative_to(root).as_posix(): sha256(p) for p in code_paths},
               "verification": {"original_inventory_files_verified_twice": len(inventory), "original_run_unchanged": True,
                                "opaque_prepared_files_hashed_not_loaded": sum(name.startswith("prepared/") for name in inventory),
                                "evaluation_npz_archives_verified": len(evaluation), "capture_headline_rows_verified_unchanged": len(corrected),
                                "population_headline_rows_verified_unchanged": len(populations), "day_headline_rows_verified_unchanged": len(days),
                                "original_event_rows_schema_checked_not_recomputed": len(events), "original_event_summary_rows_schema_checked_not_recomputed": len(event_summaries),
                                "raw_can_captures_opened": 0, "thresholds_unchanged": True},
               "correction_impact": {"full_coverage_count_rows_changed": len(changed_full), "full_coverage_fpr_rows_changed": len(changed_fpr),
                                     "max_abs_full_coverage_fpr_change": max((abs(r["full_coverage_fpr_delta"]) for r in changed_fpr), default=0.0),
                                     "calibration_always_positive_precision": {"original": None, "corrected": 0.0, "tp": 0, "fp": calibration_assignments[0]["expected_complete_windows"]},
                                     "interval_context_unique_windows": context_counts},
               "interval_provenance": interval_provenance, "population_metrics": populations,
               "constant_controls": corrected_controls, "known_omissions": blockers,
               "interpretation": ["Full-coverage metrics are conditional on condition-specific supported finite windows; original headline confusion values remain unchanged.",
                                  "Time-support overlap is distinct from an observed sampled row inside an interval; crossing a source gap does not establish continuous observation.",
                                  "Frame crossings count labeled source rows at capture level, not causal attribution of an alert window.",
                                  "False-alert episodes merge touching/overlapping non-gap window supports within a capture; they are retrospective burden, not notifications.",
                                  "Clean capture and attack-capture background populations remain separate. Suspension labels are absence-interval diagnostics, not malicious-frame proof.",
                                  "This correction adds no independent sessions, untouched holdout, physical clock validation, live CAN, simulator evidence, or deployment assurance.",
                                  "The original unperformed pre-run fixture acceptance gate remains unfulfilled by this reporting audit."]}
    out.mkdir(parents=True)
    outputs = {"metrics_by_capture.csv": corrected, "metrics_by_population.csv": populations,
               "metrics_by_day.csv": days, "calibration_by_capture.csv": corrected_calibration,
               "constant_controls_by_capture.csv": controls, "constant_controls_by_population.csv": corrected_controls,
               "frame_crossing_attribution_by_capture.csv": attribution, "background_context_by_capture.csv": contexts,
               "correction_impact_by_capture.csv": impact}
    for name, rows in outputs.items():
        write_csv(out / name, rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = ["# CAN-MIRGU saved-output reporting correction", "", "This audit leaves the preserved run, detector scores, labels, and thresholds unchanged. It corrects reporting from saved outputs and hash-pinned annotation metadata.", "",
              f"Verified twice: {len(inventory)} original inventory entries. Recomputed and matched all {len(corrected)} capture headline rows, {len(populations)} population rows, and {len(days)} clean-day rows. Prepared caches were hashed as opaque outputs and never loaded; no raw CAN captures were opened.", "",
              "## Measured correction impact", "",
              f"Condition-specific coverage changes {len(changed_full)} capture/cutoff count rows and {len(changed_fpr)} full-coverage FPR rows. Largest absolute FPR change: {summary['correction_impact']['max_abs_full_coverage_fpr_change']:.9g} (fraction). Per-ID coverage uses its saved fully-covered mask and a finite score; whole-bus coverage uses non-gap windows and a finite score.", "",
              "Calibration always-positive precision changes from unavailable to 0: TP=0 and FP>0. Its confusion counts and FPR are unchanged.", "",
              f"Across distinct attack captures, sampled-row membership and time-support overlap disagree on {context_counts['sampled_row_vs_support_disagreement_windows']} windows: {context_counts['background_disagreement_windows']} background and {context_counts['positive_disagreement_windows']} positive windows, in {context_counts['captures_with_disagreement']} captures. Counts are not multiplied across conditions or cutoffs.", "",
              "## Constant-control clean burden", "", "| Control | Windows | Exposure, s | Episodes | Episodes/hour | Occupancy |", "|---|---:|---:|---:|---:|---:|"]
    for row in corrected_controls:
        if row["partition"] == "evaluation" and row["population"] == "benign":
            report.append(f"| {row['control']} | {row['windows']} | {row['observed_exposure_s']:.6f} | {row['false_alert_episodes']} | {row['false_alert_episodes_per_recorded_hour']:.6f} | {row['retrospective_occupancy']:.6f} |")
    report += ["", "Both constant controls define a decision for every saved complete window. Gap-crossing windows remain visible; clean burden uses non-gap time supports and the preserved observed-exposure denominator. Attack-capture background is reported separately.", "", "## Provenance and limits", "", "Annotation join status: " + interval_provenance["status"] + ". No raw annotation timestamp values or payloads are exported.", ""]
    report.extend("- " + item for item in blockers + summary["interpretation"])
    report += ["", "Full hashes are in summary.json. Per-capture changes, conditional coverage metrics, constant controls, crossing counts, and corrected interval-context metrics are in the accompanying CSVs.", ""]
    (out / "summary.md").write_text("\n".join(report), encoding="utf-8")
    checks = [f"{sha256(path)}  {path.relative_to(out).as_posix()}" for path in sorted(out.iterdir()) if path.is_file()]
    (out / "checksums.sha256").write_text("\n".join(checks) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    paths = [(ROOT / p).resolve() if not p.is_absolute() else p.resolve() for p in (args.run, args.config, args.out)]
    summary = audit(ROOT, *paths)
    print(json.dumps({"status": summary["status"], "output": paths[2].relative_to(ROOT).as_posix(),
                      "verification": summary["verification"], "correction_impact": summary["correction_impact"],
                      "known_omission_count": len(summary["known_omissions"])}))


if __name__ == "__main__":
    main()
