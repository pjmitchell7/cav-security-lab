"""Evaluate the fixed per-ID ROAD timing pilot against frozen controls."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np

from cavlab.can_timing_baseline import (
    FLAG_ELIGIBLE, FLAG_FIRST_OBSERVATION, FLAG_GAP_RESET_FIRST,
    FLAG_TIMESTAMP_TIE, FLAG_UNSUPPORTED_ID, calibrate_threshold, fit_profile, score_capture,
)


ROOT_DEFAULT = Path(".")
DATA_DEFAULT = Path("data/processed/road-capture-v1")
MANIFEST_DEFAULT = Path("examples/road_manifest.json")
STUDY_DEFAULT = Path("runs/can/road-comparison-20260923/results")
OUT_DEFAULT = Path("runs/reports/road-per-id-timing-v1-20260929")
WINDOW, HOP, GAP_S = 64, 32, 1.0
SEEDS = (42, 43, 44)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def quantile99(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.all(np.isfinite(values)):
        raise ValueError("q99 requires nonempty finite one-dimensional values")
    return float(np.quantile(values, 0.99, method="higher"))


def counts(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.shape != scores.shape:
        raise ValueError("label/score shape mismatch")
    available = np.isfinite(scores)
    flags = available & (scores > threshold)
    y, p = labels[available], flags[available]
    tp = int(np.count_nonzero(y & p))
    fp = int(np.count_nonzero(~y & p))
    tn = int(np.count_nonzero(~y & ~p))
    fn = int(np.count_nonzero(y & ~p))
    all_positive = int(labels.sum())
    return {
        "windows": int(len(labels)), "scored_windows": int(available.sum()),
        "unavailable_windows": int((~available).sum()),
        "positive_windows": all_positive, "negative_windows": int((~labels).sum()),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision_scored": tp / (tp + fp) if tp + fp else None,
        "recall_scored": tp / (tp + fn) if tp + fn else None,
        "fpr_scored": fp / (fp + tn) if fp + tn else None,
        "recall_unconditional": tp / all_positive if all_positive else None,
        "flagged_windows": int(flags.sum()),
        "flagged_positive_windows": tp,
        "flagged_negative_windows": fp,
    }


def average_precision(pos: np.ndarray, neg: np.ndarray) -> float | None:
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    if not len(pos) or not len(neg):
        return None
    y = np.r_[np.ones(len(pos), dtype=np.int8), np.zeros(len(neg), dtype=np.int8)]
    score = np.r_[pos, neg]
    order = np.argsort(-score, kind="mergesort")
    y, score = y[order], score[order]
    ends = np.r_[np.flatnonzero(np.diff(score) != 0), len(score) - 1]
    tp = np.cumsum(y, dtype=np.int64)[ends]
    precision = tp / (ends + 1)
    recall = tp / len(pos)
    return float(np.sum(precision * np.diff(np.r_[0.0, recall])))


def roc_auc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    if not len(pos) or not len(neg):
        return None
    values, inverse = np.unique(np.r_[pos, neg], return_inverse=True)
    pos_counts = np.bincount(inverse[:len(pos)], minlength=len(values))
    neg_counts = np.bincount(inverse[len(pos):], minlength=len(values))
    below, rank_sum = 0, 0.0
    for npos, nneg in zip(pos_counts, neg_counts):
        group = int(npos + nneg)
        rank_sum += int(npos) * (below + (group + 1) / 2)
        below += group
    return float((rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def window_arrays(frames: np.ndarray, windows: list[dict]) -> dict:
    ts = np.asarray(frames["timestamp"], dtype=np.float64)
    ids = np.asarray(frames["can_id"], dtype=np.uint32)
    labels = np.asarray(frames["label"], dtype=bool)
    count = max(0, (len(frames) - WINDOW) // HOP + 1)
    if len(windows) != count:
        raise ValueError("timing baseline window count does not match frozen 64/32 rows")
    starts = np.arange(count, dtype=np.int64) * HOP
    ends = starts + WINDOW
    sums = np.r_[0, np.cumsum(labels, dtype=np.int64)]
    y = sums[ends] > sums[starts]
    gaps = np.diff(ts) > GAP_S
    gap_prefix = np.r_[0, np.cumsum(gaps, dtype=np.int64)]
    crosses = gap_prefix[ends - 1] - gap_prefix[starts] > 0
    span = ts[ends - 1] - ts[starts]
    bus_rate = np.full(count, np.nan, dtype=np.float64)
    good_span = np.isfinite(span) & (span > 0)
    bus_rate[good_span] = (WINDOW - 1) / span[good_span]
    result = {
        "start_index": starts, "end_index": ends,
        "start_s": ts[starts], "end_s": ts[ends - 1],
        "label": y, "crosses_gap": crosses, "bus_rate": bus_rate,
        "unknown_fraction": np.zeros(count, dtype=np.float64),
        "per_id_score": np.full(count, np.nan, dtype=np.float64),
        "per_id_full": np.zeros(count, dtype=bool),
        "per_id_gap": crosses.copy(), "max_ids": [],
        "eligible_arrivals": np.zeros(count, dtype=np.int64),
        "unavailable_reason": [],
    }
    for i, window in enumerate(windows):
        if int(window["start_frame"]) != int(starts[i]) or int(window["end_frame"]) != int(ends[i]):
            raise ValueError("timing baseline window identity mismatch")
        result["per_id_score"][i] = np.nan if window["score"] is None else float(window["score"])
        result["per_id_full"][i] = bool(window["fully_covered"])
        result["per_id_gap"][i] = bool(window["crosses_source_gap"])
        result["eligible_arrivals"][i] = int(window["eligible_arrival_count"])
        result["max_ids"].append([int(x) for x in window["max_ids"]])
        result["unavailable_reason"].append(str(window.get("unavailable_reason", "")))
    return result


def interval_union_duration(intervals: list[tuple[float, float]]) -> tuple[float, int]:
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return sum(max(0.0, end - start) for start, end in merged), len(merged)


def capture_exposure_metrics(start_s: np.ndarray, end_s: np.ndarray, flags: np.ndarray,
                             available: np.ndarray, crosses_gap: np.ndarray,
                             fully_covered: np.ndarray, observed_exposure_s: float) -> dict:
    """Summarize window support without treating an unavailable window as normal."""
    start_s = np.asarray(start_s, dtype=np.float64)
    end_s = np.asarray(end_s, dtype=np.float64)
    flags = np.asarray(flags, dtype=bool)
    available = np.asarray(available, dtype=bool)
    crosses_gap = np.asarray(crosses_gap, dtype=bool)
    fully_covered = np.asarray(fully_covered, dtype=bool)
    if not (start_s.shape == end_s.shape == flags.shape == available.shape == crosses_gap.shape == fully_covered.shape):
        raise ValueError("window exposure arrays must have matching shapes")
    valid_time = np.isfinite(start_s) & np.isfinite(end_s) & (end_s >= start_s)
    non_gap = valid_time & ~crosses_gap
    complete = [(float(a), float(b)) for a, b, keep in zip(start_s, end_s, non_gap) if keep]
    scorable_mask = non_gap & available
    scorable = [(float(a), float(b)) for a, b, keep in zip(start_s, end_s, scorable_mask) if keep]
    fully_mask = scorable_mask & fully_covered
    fully = [(float(a), float(b)) for a, b, keep in zip(start_s, end_s, fully_mask) if keep]
    flagged_mask = non_gap & flags & available
    flagged = [(float(a), float(b)) for a, b, keep in zip(start_s, end_s, flagged_mask) if keep]
    window_s, _ = interval_union_duration(complete)
    scorable_s, _ = interval_union_duration(scorable)
    fully_s, _ = interval_union_duration(fully)
    flagged_s, episodes = interval_union_duration(flagged)
    observed_exposure_s = float(observed_exposure_s)
    return {
        "window_union_exposure_s_excluding_gaps": window_s,
        "scorable_union_exposure_s_excluding_gaps": scorable_s,
        "fully_covered_union_exposure_s_excluding_gaps": fully_s,
        "flagged_union_duration_s_excluding_gaps": flagged_s,
        "false_alert_episodes": episodes,
        "false_alert_episodes_per_hour": (episodes / (observed_exposure_s / 3600.0)
                                          if observed_exposure_s > 0 and scorable_s > 0 else None),
        "retrospective_window_support_occupancy": flagged_s / window_s if scorable_s > 0 and window_s > 0 else None,
        "flagged_union_fraction_of_observed_exposure": (flagged_s / observed_exposure_s
                                                          if scorable_s > 0 and observed_exposure_s > 0 else None),
        "unwindowed_prefix_tail_exposure_s": max(0.0, observed_exposure_s - window_s),
    }


def event_rows_for_capture(detector: str, seed: int | None, capture: str, family: str,
                           frames: np.ndarray, windows: list[dict], flags: np.ndarray,
                           spec: dict, known_training_ids: set[int]) -> list[dict]:
    ts = np.asarray(frames["timestamp"], dtype=np.float64)
    frame_y = np.asarray(frames["label"], dtype=bool)
    ids = np.asarray(frames["can_id"], dtype=np.uint32)
    capture_start = float(ts[0]) if len(ts) else 0.0
    target_ids = sorted(int(p["id"], 16) for p in spec.get("attack_patterns", []) if p.get("id") != "*")
    output = []
    window_starts = np.asarray([int(w["start_frame"]) for w in windows], dtype=np.int64)
    window_ends = np.asarray([int(w["end_frame"]) for w in windows], dtype=np.int64)
    for event_i, (elapsed_start, elapsed_end) in enumerate(spec.get("attack_intervals", []), 1):
        start_s, end_s = capture_start + float(elapsed_start), capture_start + float(elapsed_end)
        positive = np.flatnonzero(frame_y & (ts >= start_s) & (ts <= end_s))
        first_positive_window = np.searchsorted(positive, window_starts, side="left")
        has_positive = first_positive_window < len(positive)
        if len(positive):
            has_positive &= positive[np.minimum(first_positive_window, len(positive) - 1)] < window_ends
        hit_ix = np.flatnonzero(has_positive & flags)
        delay = min(float(windows[wi]["end_s"] - ts[positive[first_positive_window[wi]]]) for wi in hit_ix) if len(hit_ix) else None
        alert_ids: set[int] = set()
        for wi in hit_ix:
            if detector == "per_id_timing_v1":
                alert_ids.update(int(i) for i in windows[wi].get("max_ids", []))
            elif detector == "unseen_id_any_window":
                a, b = int(window_starts[wi]), int(window_ends[wi])
                alert_ids.update(int(i) for i in np.unique(ids[a:b]) if int(i) not in known_training_ids)
        positive_windows = int(has_positive.sum())
        output.append({
            "detector": detector, "seed": "" if seed is None else seed,
            "capture": capture, "family": family, "event_index": event_i,
            "annotated_interval_start_s": elapsed_start, "annotated_interval_end_s": elapsed_end,
            "positive_labeled_frames_in_interval": int(len(positive)),
            "positive_windows_in_interval": int(positive_windows), "event_hit": bool(len(hit_ix)),
            "first_hit_delay_from_first_positive_frame_s": delay,
            "alerting_ids": ";".join(map(str, sorted(alert_ids))) if alert_ids else "",
            "annotated_target_ids": ";".join(map(str, target_ids)),
            "alert_id_matches_target": any(i in target_ids for i in alert_ids) if target_ids and alert_ids else None,
            "id_attribution_available": detector in {"per_id_timing_v1", "unseen_id_any_window"},
            "event_hit_definition": "flagged 64-frame window contains at least one metadata-positive frame",
        })
    return output


def metric_rows(detector: str, seed: int | None, values: dict, capture_meta: list[dict]) -> list[dict]:
    labels = np.asarray(values["label"], dtype=bool)
    scores = np.asarray(values["score"], dtype=np.float64)
    gaps = np.asarray(values["crosses_gap"], dtype=bool)
    roles = np.concatenate([
        np.full(int(meta["windows"]), meta["role"], dtype="U8") for meta in capture_meta
    ])
    clean = roles == "benign"
    attack = roles == "attack"
    finite = np.isfinite(scores)
    non_gap_scored = finite & ~gaps
    fully_covered = np.asarray(values["per_id_full"], dtype=bool) & non_gap_scored
    rows = []
    for role_name, mask in (
        ("all_test", np.ones(len(labels), dtype=bool)),
        ("clean_test", clean),
        ("clean_test_finite_non_gap", clean & non_gap_scored),
        ("clean_test_shared_per_id_full_coverage", clean & fully_covered),
        ("attack_capture_all", attack),
        ("negative_context_in_attack_captures", attack & ~labels),
        ("negative_context_in_attack_captures_finite_non_gap", attack & ~labels & non_gap_scored),
    ):
        block = counts(labels[mask], scores[mask], values["threshold"])
        rows.append({"detector": detector, "seed": "" if seed is None else seed, "population": role_name,
                     "threshold": values["threshold"], **block})
    # This unconditional recall row retains unscorable labeled positives as misses.
    attack_positive = attack & labels
    tp = int(np.count_nonzero(attack_positive & finite & (scores > values["threshold"])))
    npositive = int(np.count_nonzero(attack_positive))
    rows.append({"detector": detector, "seed": "" if seed is None else seed,
                 "population": "positive_attack_windows_unconditional", "threshold": values["threshold"],
                 "positive_windows": npositive, "tp": tp,
                 "recall_unconditional": tp / npositive if npositive else None,
                 "unavailable_positive_windows": int(np.count_nonzero(attack_positive & ~finite))})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DEFAULT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_DEFAULT)
    parser.add_argument("--study", type=Path, default=STUDY_DEFAULT)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()
    data_dir, manifest_path, study_dir, out = (p.resolve() for p in (args.data, args.manifest, args.study, args.out))
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("output must be new or empty; refusing overwrite: " + str(out))
    out.mkdir(parents=True, exist_ok=True)

    manifest, metadata, study = read_json(manifest_path), read_json(data_dir / "metadata.json"), read_json(study_dir / "study.json")
    if study.get("state") != "completed" or len(study.get("runs", [])) != 15 or len(study.get("summaries", [])) != 5:
        raise ValueError("completed ROAD study with all 15 runs and five summaries is required")
    if (int(metadata["window"]), int(metadata["hop"])) != (WINDOW, HOP):
        raise ValueError("prepared ROAD windows differ from frozen 64/32 alignment")
    manifest_sha, metadata_sha = digest(manifest_path), digest(data_dir / "metadata.json")
    input_records = []
    timing_runs = {}
    for run in study["runs"]:
        if run.get("state") != "completed" or run.get("variant") != "timing":
            continue
        seed = int(run["seed"])
        if seed not in SEEDS or seed in timing_runs:
            raise ValueError("unexpected or duplicate saved timing-GRU seed")
        run_dir = Path(run["run_dir"])
        config = read_json(run_dir / "config.json")
        if config.get("dataset_metadata_sha256") != metadata_sha:
            raise ValueError("timing-GRU metadata hash differs from prepared ROAD metadata")
        if config.get("data_manifest_sha256") != manifest_sha:
            raise ValueError("timing-GRU manifest hash differs from ROAD manifest")
        timing_runs[seed] = run_dir
    if set(timing_runs) != set(SEEDS):
        raise ValueError("saved timing-GRU seeds 42/43/44 were not all found")

    specs = {c["id"]: c for c in manifest["captures"]}
    segments = [s for s in metadata["segments"] if s["split"] in {"train", "cal", "test"}]
    if len([s for s in segments if s["split"] == "train"]) != 7 or len([s for s in segments if s["split"] == "cal"]) != 2:
        raise ValueError("ROAD train/calibration capture counts differ from frozen plan")
    if len([s for s in segments if s["split"] == "test"]) != 32:
        raise ValueError("ROAD test capture count differs from frozen plan")
    artifact_inventory = None
    for seed, run_dir in timing_runs.items():
        config = read_json(run_dir / "config.json")
        inventory = config.get("dataset_artifacts_sha256")
        if not isinstance(inventory, dict):
            raise ValueError("timing-GRU config has no frozen dataset artifact inventory")
        if artifact_inventory is None:
            artifact_inventory = inventory
        elif inventory != artifact_inventory:
            raise ValueError("timing-GRU seeds disagree on prepared-data inventory")
    if artifact_inventory is None:
        raise ValueError("timing-GRU artifact inventory missing")
    for seg in segments:
        path = data_dir / seg["file"]
        if not path.is_file() or len(np.load(path, mmap_mode="r", allow_pickle=False)) != int(seg["rows"]):
            raise ValueError("missing or incomplete prepared segment: " + seg["file"])
        expected = specs[seg["capture"]]
        if (expected["role"], expected["family"], expected["split"]) != (seg["role"], seg["family"], seg["split"]):
            raise ValueError("manifest/metadata capture mapping mismatch: " + seg["capture"])
        actual_sha = digest(path)
        expected_sha = artifact_inventory.get(path.name)
        if not expected_sha or actual_sha != expected_sha:
            raise ValueError("prepared segment differs from saved timing-GRU inventory: " + path.name)
        input_records.append({"role": "prepared_segment", "path": str(path), "sha256": actual_sha,
                              "bytes": path.stat().st_size, "frozen_expected_sha256": expected_sha})
    vocab_path = data_dir / "vocabulary.npy"
    vocab_sha = digest(vocab_path)
    if artifact_inventory.get(vocab_path.name) != vocab_sha:
        raise ValueError("prepared vocabulary differs from saved timing-GRU inventory")
    input_records.append({"role": "training vocabulary", "path": str(vocab_path),
                          "sha256": vocab_sha, "frozen_expected_sha256": artifact_inventory[vocab_path.name]})
    input_records.extend([
        {"role": "manifest", "path": str(manifest_path), "sha256": manifest_sha},
        {"role": "metadata", "path": str(data_dir / "metadata.json"), "sha256": metadata_sha},
        {"role": "ROAD study ledger", "path": str(study_dir / "study.json"), "sha256": digest(study_dir / "study.json")},
    ])

    def training_arrays():
        for seg in segments:
            if seg["split"] == "train":
                yield np.load(data_dir / seg["file"], mmap_mode="r", allow_pickle=False)

    profile = fit_profile(training_arrays(), minimum_intervals=100, max_source_gap_s=GAP_S)
    known_training_ids = {int(k) for k in profile["ids"]}

    # Calibration uses only the two benign calibration captures. The frozen profile is saved
    # before test frame labels or test attack metadata are accessed below.
    cal_scores, cal_rows, bus_cal = [], [], []
    expected_cal_capture, expected_cal_family, expected_cal_start, expected_cal_end = [], [], [], []
    for seg in segments:
        if seg["split"] != "cal":
            continue
        frames = np.load(data_dir / seg["file"], mmap_mode="r", allow_pickle=False)
        result = score_capture(frames, profile, window_size=WINDOW, hop_size=HOP)
        windows = result["windows"]
        if np.any(np.asarray(frames["label"], dtype=bool)):
            raise ValueError("a benign calibration capture contains positive prepared labels")
        frame_flags = result["frame_scores"]["flags"]
        available = np.array([w["score"] is not None for w in windows], dtype=bool)
        vals = np.array([np.nan if w["score"] is None else float(w["score"]) for w in windows], dtype=np.float64)
        cal_scores.extend(vals[available].tolist())
        starts = np.arange(len(windows), dtype=np.int64) * HOP
        ends = starts + WINDOW
        timestamps = frames["timestamp"]
        spans = np.asarray(timestamps[ends - 1] - timestamps[starts], dtype=np.float64)
        good_spans = np.isfinite(spans) & (spans > 0)
        bus_values = (WINDOW - 1) / spans[good_spans]
        bus_cal.extend(bus_values.tolist())
        expected_cal_capture.extend([seg["capture"]] * len(windows))
        expected_cal_family.extend([seg["family"]] * len(windows))
        expected_cal_start.extend(float(w["start_s"]) for w in windows)
        expected_cal_end.extend(float(w["end_s"]) for w in windows)
        cal_ids = np.asarray(frames["can_id"], dtype=np.uint32)
        cal_unknown = ~np.isin(cal_ids, np.fromiter(known_training_ids, dtype=np.uint32))
        cal_unknown_prefix = np.r_[0, np.cumsum(cal_unknown, dtype=np.int64)]
        cal_novelty = cal_unknown_prefix[ends] - cal_unknown_prefix[starts] > 0
        cal_rows.append({"capture": seg["capture"], "total_windows": len(windows), "finite_scores": int(available.sum()),
                         "partial_or_gap_windows": int(sum(not w["fully_covered"] for w in windows if w["score"] is not None)),
                         "fully_covered_windows": int(sum(bool(w["fully_covered"]) for w in windows)),
                         "unscorable_windows": int((~available).sum()),
                         "eligible_frames": int(np.count_nonzero(frame_flags & FLAG_ELIGIBLE)),
                         "first_observations": int(np.count_nonzero(frame_flags & FLAG_FIRST_OBSERVATION)),
                         "timestamp_ties": int(np.count_nonzero(frame_flags & FLAG_TIMESTAMP_TIE)),
                         "unsupported_id_frames": int(np.count_nonzero(frame_flags & FLAG_UNSUPPORTED_ID)),
                         "gap_reset_first_frames": int(np.count_nonzero(frame_flags & FLAG_GAP_RESET_FIRST)),
                         "source_gaps_over_1s": int(np.count_nonzero(np.diff(np.asarray(frames["timestamp"], dtype=np.float64)) > GAP_S)),
                         "gap_crossing_windows": int(sum(bool(w["crosses_source_gap"]) for w in windows)),
                         "bus_rate_scored_windows": int(good_spans.sum()),
                         "bus_rate_unscorable_windows": int((~good_spans).sum()),
                         "unseen_id_rule_positive_windows": int(cal_novelty.sum())})
        del result, frames
    per_id_calibration = calibrate_threshold(cal_scores, quantile=0.99, minimum_windows=1)
    if per_id_calibration["status"] != "ok":
        raise ValueError("per-ID timing calibration has inadequate finite score support")
    per_id_threshold = float(per_id_calibration["threshold"])
    profile_record = {
        "schema_version": 1, "status": "fitted_and_calibrated_before_test_evaluation",
        "dataset": "ROAD public capture-level v1", "training_captures": 7, "calibration_captures": 2,
        "window_frames": WINDOW, "hop_frames": HOP, "max_source_gap_s": GAP_S,
        "profile": profile, "threshold": {"quantile": 0.99, "method": "higher", "decision": "score > threshold",
                                          "value": per_id_threshold, "finite_calibration_windows": len(cal_scores),
                                          "minimum_calibration_windows": per_id_calibration["minimum_windows"],
                                          "saturated_at_maximum_score": per_id_calibration["saturated"],
                                          "all_off_under_strict_greater_rule": per_id_calibration["all_off"],
                                          "captures": cal_rows},
    }
    (out / "per_id_timing_profile.json").write_text(json.dumps(profile_record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    bus_threshold = quantile99(np.asarray(bus_cal))
    bus_cal_count = len(bus_cal)
    bus_cal_sorted = np.sort(np.asarray(bus_cal, dtype=np.float64))
    bus_cal_false = int(np.count_nonzero(bus_cal_sorted > bus_threshold))

    neural_thresholds, neural_records = {}, []
    for seed, run_dir in sorted(timing_runs.items()):
        calibration = read_json(run_dir / "calibration.json")
        with np.load(run_dir / "calibration_scores.npz", allow_pickle=False) as archive:
            required = {"score", "label", "capture", "family", "start_s", "end_s"}
            if set(archive.files) != required:
                raise ValueError("unexpected saved timing-GRU calibration score schema")
            calibration_scores = {name: archive[name] for name in archive.files}
        scores = calibration_scores["score"].astype(np.float64)
        labels = calibration_scores["label"].astype(bool)
        if labels.any() or not np.all(np.isfinite(scores)):
            raise ValueError("saved timing-GRU calibration must be benign-only and finite")
        expected_capture = np.asarray(expected_cal_capture, dtype=str)
        expected_family = np.asarray(expected_cal_family, dtype=str)
        if (len(scores) != len(expected_cal_capture)
                or not np.array_equal(calibration_scores["capture"].astype(str), expected_capture)
                or not np.array_equal(calibration_scores["family"].astype(str), expected_family)
                or not np.allclose(calibration_scores["start_s"], expected_cal_start, rtol=0, atol=1e-7)
                or not np.allclose(calibration_scores["end_s"], expected_cal_end, rtol=0, atol=1e-7)):
            raise ValueError("saved timing-GRU calibration windows do not align to prepared benign captures")
        threshold = float(calibration["threshold"])
        if not math.isclose(threshold, quantile99(scores), rel_tol=0, abs_tol=1e-7):
            raise ValueError("saved timing-GRU calibration cutoff failed q99 reproduction")
        neural_thresholds[seed] = threshold
        neural_records.append({"seed": seed, "threshold": threshold, "calibration_windows": len(scores),
                               "calibration_false_alerts": int(np.count_nonzero(scores > threshold)),
                               "calibration_fpr": float(np.mean(scores > threshold)),
                               "calibration_method": calibration.get("method"),
                               "calibration_quantile": calibration.get("quantile"),
                               "calibration_scores_sha256": digest(run_dir / "calibration_scores.npz"),
                               "calibration_json_sha256": digest(run_dir / "calibration.json")})
        input_records.extend([
            {"role": f"timing-GRU seed {seed} config", "path": str(run_dir / "config.json"),
             "sha256": digest(run_dir / "config.json")},
            {"role": f"timing-GRU seed {seed} calibration scores", "path": str(run_dir / "calibration_scores.npz"),
             "sha256": digest(run_dir / "calibration_scores.npz")},
            {"role": f"timing-GRU seed {seed} calibration metadata", "path": str(run_dir / "calibration.json"),
             "sha256": digest(run_dir / "calibration.json")},
        ])
    thresholds = {"schema_version": 1, "calibration_files": [r["capture"] for r in cal_rows],
                  "per_id_timing_q99_higher": per_id_threshold,
                  "whole_bus_rate_q99_higher": bus_threshold,
                  "whole_bus_rate_calibration_windows": bus_cal_count,
                  "whole_bus_rate_calibration_false_alerts": bus_cal_false,
                  "whole_bus_rate_calibration_fpr": bus_cal_false / bus_cal_count if bus_cal_count else None,
                  "per_id_calibration_false_alerts": int(np.count_nonzero(np.asarray(cal_scores) > per_id_threshold)),
                  "per_id_calibration_fpr": float(np.mean(np.asarray(cal_scores) > per_id_threshold)),
                  "per_id_calibration_saturated_at_maximum_score": per_id_calibration["saturated"],
                  "per_id_calibration_all_off_under_strict_greater_rule": per_id_calibration["all_off"],
                  "unseen_id_rule": "flag if any ID in window absent from benign training ID set",
                  "unseen_id_calibration_positive_windows": int(sum(r["unseen_id_rule_positive_windows"] for r in cal_rows)),
                  "unseen_id_calibration_window_count": int(sum(r["total_windows"] for r in cal_rows)),
                  "unseen_id_calibration_fpr": (sum(r["unseen_id_rule_positive_windows"] for r in cal_rows) /
                                                  sum(r["total_windows"] for r in cal_rows)) if cal_rows else None,
                  "timing_gru_saved_seed_thresholds": neural_records,
                  "frozen_before_test_scoring": True}
    (out / "frozen_thresholds.json").write_text(json.dumps(thresholds, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Only now inspect test labels. Work capture by capture; keep compact arrays, not frame dictionaries.
    test_segments = [s for s in segments if s["split"] == "test"]
    for seed, run_dir in sorted(timing_runs.items()):
        score_path = run_dir / "test_scores.npz"
        input_records.append({"role": f"timing-GRU seed {seed} scores", "path": str(score_path),
                              "sha256": digest(score_path)})
    capture_rows, event_rows = [], []
    detector_blocks: dict[str, list[dict]] = {}
    neural_cursors = {seed: 0 for seed in timing_runs}
    for seg in test_segments:
        started = time.perf_counter()
        frames = np.load(data_dir / seg["file"], mmap_mode="r", allow_pickle=False)
        result = score_capture(frames, profile, window_size=WINDOW, hop_size=HOP)
        base = window_arrays(frames, result["windows"])
        base["unknown_fraction"] = np.empty(len(base["label"]), dtype=np.float64)
        ids = np.asarray(frames["can_id"], dtype=np.uint32)
        unknown_frame = ~np.isin(ids, np.fromiter(known_training_ids, dtype=np.uint32))
        starts, ends = base["start_index"], base["end_index"]
        pref = np.r_[0, np.cumsum(unknown_frame, dtype=np.int64)]
        base["unknown_fraction"] = (pref[ends] - pref[starts]) / float(WINDOW)
        # This is the first point where test annotations are read by the evaluator.
        attack_frames = np.asarray(frames["label"], dtype=bool)
        assert np.array_equal(base["label"], np.r_[0, np.cumsum(attack_frames, dtype=np.int64)][ends] > np.r_[0, np.cumsum(attack_frames, dtype=np.int64)][starts])
        base["frame_timestamps"] = np.asarray(frames["timestamp"], dtype=np.float64)
        base["frame_labels"] = attack_frames
        source_dt = np.diff(base["frame_timestamps"])
        observed_exposure = float(source_dt[(source_dt >= 0) & (source_dt <= GAP_S)].sum())
        excluded_gap_time = float(source_dt[source_dt > GAP_S].sum())
        spec = specs[seg["capture"]]
        base.update({"capture": seg["capture"], "family": seg["family"], "role": seg["role"]})
        capture_rows.append({"capture": seg["capture"], "family": seg["family"], "role": seg["role"],
                             "frames": len(frames), "windows": len(base["label"]),
                             "attack_windows": int(base["label"].sum()), "benign_windows": int((~base["label"]).sum()),
                             "unscorable_per_id_windows": int((~np.isfinite(base["per_id_score"])).sum()),
                             "partial_or_gap_per_id_windows": int(sum(not w["fully_covered"] for w in result["windows"] if w["score"] is not None)),
                             "eligible_arrivals": int(np.count_nonzero(result["frame_scores"]["flags"] & FLAG_ELIGIBLE)),
                             "first_observations": int(np.count_nonzero(result["frame_scores"]["flags"] & FLAG_FIRST_OBSERVATION)),
                             "timestamp_ties": int(np.count_nonzero(result["frame_scores"]["flags"] & FLAG_TIMESTAMP_TIE)),
                             "unsupported_id_frames": int(np.count_nonzero(result["frame_scores"]["flags"] & FLAG_UNSUPPORTED_ID)),
                             "gap_reset_first_frames": int(np.count_nonzero(result["frame_scores"]["flags"] & FLAG_GAP_RESET_FIRST)),
                             "gap_crossing_windows": int(base["per_id_gap"].sum()),
                             "source_gaps_over_1s": int((np.diff(base["frame_timestamps"]) > GAP_S).sum()),
                             "observed_source_exposure_s_excluding_gt_1s_gaps": observed_exposure,
                             "excluded_source_gap_time_s": excluded_gap_time,
                             "per_id_elapsed_score_seconds": time.perf_counter() - started})
        fam = seg["family"]
        windows = result["windows"]
        arrays = {
            "per_id_timing_v1": base["per_id_score"],
            "whole_bus_rate_q99": base["bus_rate"],
            "unseen_id_any_window": np.where(base["unknown_fraction"] > 0, 1.0, 0.0),
        }
        neural_by_seed = {}
        for seed, run_dir in sorted(timing_runs.items()):
            with np.load(run_dir / "test_scores.npz", allow_pickle=False) as archive:
                required = {"score", "label", "capture", "family", "start_s", "end_s", "flagged"}
                if set(archive.files) != required:
                    raise ValueError("unexpected saved timing-GRU test score schema")
                s = archive["score"].astype(np.float64)
                capnames = archive["capture"].astype(str)
                left = neural_cursors[seed]
                right = left + len(base["label"])
                matching = np.arange(left, right, dtype=np.int64)
                if right > len(capnames) or not np.all(capnames[matching] == seg["capture"]):
                    raise ValueError("saved GRU capture window count differs from prepared windows: " + seg["capture"])
                row = archive
                saved_labels = row["label"][matching]
                if not np.all(np.isin(saved_labels, (0, 1))):
                    raise ValueError("saved GRU test labels are not binary")
                if not np.array_equal(saved_labels.astype(bool), base["label"]):
                    raise ValueError("saved GRU window labels differ from test capture")
                if not np.allclose(row["start_s"][matching], base["start_s"], rtol=0, atol=1e-7):
                    raise ValueError("saved GRU window starts differ from prepared capture")
                if not np.allclose(row["end_s"][matching], base["end_s"], rtol=0, atol=1e-7):
                    raise ValueError("saved GRU window ends differ from prepared capture")
                if not np.array_equal(row["flagged"][matching].astype(bool), s[matching] > neural_thresholds[seed]):
                    raise ValueError("saved GRU predictions differ from the frozen threshold")
                neural_by_seed[seed] = s[matching]
                neural_cursors[seed] = right
        arrays.update({f"timing_gru_seed_{seed}": value for seed, value in neural_by_seed.items()})
        for detector, detector_scores in arrays.items():
            threshold = (per_id_threshold if detector == "per_id_timing_v1" else
                         bus_threshold if detector == "whole_bus_rate_q99" else
                         0.5 if detector == "unseen_id_any_window" else
                         neural_thresholds[int(detector.rsplit("_", 1)[1])])
            usable = np.isfinite(detector_scores)
            flags = usable & (detector_scores > threshold)
            capture_rows[-1][detector + "_threshold"] = threshold
            capture_rows[-1][detector + "_scored_windows"] = int(usable.sum())
            capture_rows[-1][detector + "_flagged_windows"] = int(flags.sum())
            if detector == "per_id_timing_v1":
                cover = base["per_id_full"] & ~base["per_id_gap"] & usable
                capture_rows[-1]["per_id_fully_covered_scored_windows"] = int(cover.sum())
                capture_rows[-1]["per_id_fully_covered_clean_windows"] = int((cover & ~base["label"]).sum())
                capture_rows[-1]["per_id_fully_covered_false_alerts"] = int((flags & cover & ~base["label"]).sum())
            detector_seed = int(detector.rsplit("_", 1)[1]) if detector.startswith("timing_gru_seed_") else None
            event_rows.extend(event_rows_for_capture(detector, detector_seed, seg["capture"], fam, frames,
                                                     windows, flags, spec, known_training_ids))
            detector_blocks.setdefault(detector, []).append({
                "capture": seg["capture"], "family": fam, "role": seg["role"], "score": detector_scores.copy(),
                "label": base["label"].copy(), "flags": flags.copy(), "start_index": starts.copy(),
                "end_index": ends.copy(), "start_s": base["start_s"].copy(), "end_s": base["end_s"].copy(),
                "crosses_gap": base["crosses_gap"].copy(), "threshold": threshold,
                "per_id_full": base["per_id_full"].copy(),
                "observed_source_exposure_s": observed_exposure,
                "excluded_source_gap_time_s": excluded_gap_time,
            })
        del result, frames
    for seed, run_dir in timing_runs.items():
        with np.load(run_dir / "test_scores.npz", allow_pickle=False) as archive:
            if neural_cursors[seed] != len(archive["score"]):
                raise ValueError("prepared test windows do not consume the complete saved timing-GRU score file")

    # Reduce each detector to transparent capture, operating-point, family-ranking, and event tables.
    metric_out, family_out, capture_metric_out, pair_out = [], [], [], []
    for detector, blocks in sorted(detector_blocks.items()):
        seed = int(detector.rsplit("_", 1)[1]) if detector.startswith("timing_gru_seed_") else None
        all_scores = np.concatenate([b["score"] for b in blocks])
        all_labels = np.concatenate([b["label"] for b in blocks])
        caps = [{"role": b["role"], "windows": len(b["label"])} for b in blocks]
        all_gaps = np.concatenate([b["crosses_gap"] for b in blocks])
        all_per_id_full = np.concatenate([b["per_id_full"] for b in blocks])
        dmeta = {"score": all_scores, "label": all_labels, "threshold": blocks[0]["threshold"],
                 "crosses_gap": all_gaps, "per_id_full": all_per_id_full}
        metric_out.extend(metric_rows(detector, seed, dmeta, caps))
        clean_score = np.concatenate([b["score"] for b in blocks if b["role"] == "benign"])
        clean_score = clean_score[np.isfinite(clean_score)]
        for b in blocks:
            row = counts(b["label"], b["score"], b["threshold"])
            gaps = b["crosses_gap"]
            finite = np.isfinite(b["score"])
            full = b["per_id_full"] & finite & ~gaps
            finite_non_gap = finite & ~gaps
            exposure = capture_exposure_metrics(b["start_s"], b["end_s"], b["flags"], finite, gaps,
                                                b["per_id_full"], b["observed_source_exposure_s"])
            row.update({"detector": detector, "seed": "" if seed is None else seed,
                        "capture": b["capture"], "family": b["family"], "role": b["role"],
                        "threshold": b["threshold"], "gap_crossing_windows": int(gaps.sum()),
                        "gap_crossing_alerts": int((b["flags"] & gaps).sum()),
                        "unavailable_positive_windows": int(np.count_nonzero(b["label"] & ~finite)),
                        "fully_covered_windows": int(full.sum()),
                        "finite_non_gap_windows": int(finite_non_gap.sum()),
                        "finite_non_gap_clean_windows": int(np.count_nonzero(finite_non_gap & ~b["label"])) if b["role"] == "benign" else None,
                        "finite_non_gap_false_alerts": int(np.count_nonzero(b["flags"] & finite_non_gap & ~b["label"])) if b["role"] == "benign" else None,
                        "finite_non_gap_clean_fpr": (int(np.count_nonzero(b["flags"] & finite_non_gap & ~b["label"])) /
                                                     int(np.count_nonzero(finite_non_gap & ~b["label"]))) if b["role"] == "benign" and np.any(finite_non_gap & ~b["label"]) else None,
                        "fully_covered_clean_fpr": (int(np.count_nonzero(b["flags"] & full & ~b["label"])) /
                                                     int(np.count_nonzero(full & ~b["label"]))) if b["role"] == "benign" and np.any(full & ~b["label"]) else None,
                        **exposure})
            if b["role"] == "benign":
                observed = b["observed_source_exposure_s"]
                row["observed_source_exposure_s_excluding_gt_1s_gaps"] = observed
                row["excluded_source_gap_time_s"] = b["excluded_source_gap_time_s"]
                row["false_alert_episodes_per_hour"] = exposure["false_alert_episodes_per_hour"]
            else:
                row["observed_source_exposure_s_excluding_gt_1s_gaps"] = None
                row["excluded_source_gap_time_s"] = None
                row["false_alert_episodes"] = None
                row["false_alert_episodes_per_hour"] = None
                row["flagged_union_fraction_of_observed_exposure"] = None
                row["unwindowed_prefix_tail_exposure_s"] = None
            if b["role"] == "attack":
                pos = b["score"][b["label"] & finite]
                row["average_precision_vs_clean_test"] = average_precision(pos, clean_score)
                row["roc_auc_vs_clean_test"] = roc_auc(pos, clean_score)
            else:
                row["average_precision_vs_clean_test"] = None
                row["roc_auc_vs_clean_test"] = None
            capture_metric_out.append({k: row.get(k) for k in (
                "detector", "seed", "capture", "family", "role", "windows", "scored_windows",
                "positive_windows", "negative_windows", "tp", "fp", "tn", "fn", "precision_scored",
                "recall_scored", "recall_unconditional", "fpr_scored", "unavailable_windows",
                "unavailable_positive_windows", "gap_crossing_windows", "gap_crossing_alerts",
                "finite_non_gap_windows", "finite_non_gap_clean_windows", "finite_non_gap_false_alerts",
                "finite_non_gap_clean_fpr", "fully_covered_windows", "fully_covered_clean_fpr",
                "average_precision_vs_clean_test", "roc_auc_vs_clean_test", "false_alert_episodes",
                "false_alert_episodes_per_hour", "observed_source_exposure_s_excluding_gt_1s_gaps",
                "excluded_source_gap_time_s", "retrospective_window_support_occupancy",
                "window_union_exposure_s_excluding_gaps", "scorable_union_exposure_s_excluding_gaps",
                "fully_covered_union_exposure_s_excluding_gaps",
                "flagged_union_duration_s_excluding_gaps", "flagged_union_fraction_of_observed_exposure",
                "unwindowed_prefix_tail_exposure_s", "threshold" )})
        for family in sorted({b["family"] for b in blocks if b["role"] == "attack"}):
            pos = np.concatenate([b["score"][b["label"]] for b in blocks if b["role"] == "attack" and b["family"] == family])
            pos = pos[np.isfinite(pos)]
            family_out.append({"detector": detector, "seed": "" if seed is None else seed,
                               "attack_family": family, "positive_scored_windows": len(pos),
                               "clean_negative_scored_windows": len(clean_score),
                               "positive_share_in_family_vs_clean_mix": len(pos) / (len(pos) + len(clean_score)) if len(pos) + len(clean_score) else None,
                               "average_precision_vs_all_clean_test": average_precision(pos, clean_score),
                               "roc_auc_vs_all_clean_test": roc_auc(pos, clean_score),
                               "attack_recall_at_calibrated_cutoff": (sum(int(np.count_nonzero(b["label"] & (b["score"] > b["threshold"]))) for b in blocks if b["role"] == "attack" and b["family"] == family) /
                                                                          sum(int(b["label"].sum()) for b in blocks if b["role"] == "attack" and b["family"] == family)) if sum(int(b["label"].sum()) for b in blocks if b["role"] == "attack" and b["family"] == family) else None})
        by_capture = {b["capture"]: b for b in blocks}
        masquerades = sorted(name for name in by_capture if name.endswith("_masquerade"))
        if len(masquerades) != 13:
            raise ValueError("expected exactly 13 original/masquerade capture pairs")
        events_for_detector = [r for r in event_rows if r["detector"] == detector]
        for derived in masquerades:
            original = derived[:-len("_masquerade")]
            if original not in by_capture:
                raise ValueError("paired masquerade has no original capture: " + derived)
            orig_block, derived_block = by_capture[original], by_capture[derived]
            if orig_block["family"] != derived_block["family"]:
                raise ValueError("paired original and masquerade families differ: " + original)
            def event_summary(capture_name: str) -> tuple[int, int, int]:
                rows = [r for r in events_for_detector if r["capture"] == capture_name]
                return (sum(bool(r["event_hit"]) for r in rows), len(rows),
                        sum(bool(r["alert_id_matches_target"]) for r in rows if r["alert_id_matches_target"] is not None))
            def pair_values(block: dict) -> dict:
                score = block["score"]
                available = np.isfinite(score)
                flags = available & (score > block["threshold"])
                npos = int(block["label"].sum())
                hits, event_n, target_matches = event_summary(block["capture"])
                return {"positive_windows": npos, "scored_positive_windows": int(np.count_nonzero(block["label"] & available)),
                        "unavailable_positive_windows": int(np.count_nonzero(block["label"] & ~available)),
                        "raw_flagged_windows_in_capture": int(flags.sum()),
                        "flagged_positive_windows": int(np.count_nonzero(flags & block["label"])),
                        "attack_recall_unconditional": int(np.count_nonzero(flags & block["label"])) / npos if npos else None,
                        "event_hits": hits, "annotated_events": event_n,
                        "event_recall": hits / event_n if event_n else None,
                        "events_with_target_id_alert": target_matches}
            original_values, derived_values = pair_values(orig_block), pair_values(derived_block)
            pair_out.append({"detector": detector, "seed": "" if seed is None else seed,
                             "attack_family": orig_block["family"], "original_capture": original,
                             "derived_masquerade_capture": derived,
                             **{"original_" + key: value for key, value in original_values.items()},
                             **{"masquerade_" + key: value for key, value in derived_values.items()},
                             "recall_difference_original_minus_masquerade": (
                                 original_values["attack_recall_unconditional"] - derived_values["attack_recall_unconditional"]
                                 if original_values["attack_recall_unconditional"] is not None and derived_values["attack_recall_unconditional"] is not None else None),
                             "event_recall_difference_original_minus_masquerade": (
                                 original_values["event_recall"] - derived_values["event_recall"]
                                 if original_values["event_recall"] is not None and derived_values["event_recall"] is not None else None)})
    write_csv(out / "metrics_by_detector.csv", metric_out)
    write_csv(out / "metrics_by_capture.csv", capture_metric_out)
    write_csv(out / "pair_comparison.csv", pair_out)
    write_csv(out / "family_ranking_vs_clean.csv", family_out)
    write_csv(out / "events.csv", event_rows)
    write_csv(out / "capture_coverage.csv", capture_rows)
    write_csv(out / "calibration_coverage.csv", cal_rows)

    script_path = Path(__file__).resolve()
    profile_sha = digest(out / "per_id_timing_profile.json")
    input_records.extend([
        {"role": "analysis script", "path": str(script_path), "sha256": digest(script_path)},
        {"role": "baseline module", "path": str(Path("cavlab/can_timing_baseline.py").resolve()),
         "sha256": digest(Path("cavlab/can_timing_baseline.py"))},
        {"role": "calibrated profile", "path": str(out / "per_id_timing_profile.json"), "sha256": profile_sha},
        {"role": "frozen thresholds", "path": str(out / "frozen_thresholds.json"), "sha256": digest(out / "frozen_thresholds.json")},
    ])
    write_csv(out / "input_hashes.csv", input_records)

    def metric(detector_name: str, population: str) -> dict:
        matches = [row for row in metric_out if row["detector"] == detector_name and row["population"] == population]
        if len(matches) != 1:
            raise ValueError("missing or duplicate detector metric: {} / {}".format(detector_name, population))
        return matches[0]

    detector_names = sorted({row["detector"] for row in metric_out})
    detector_summary, seed_variation = {}, {}
    for detector in detector_names:
        clean = metric(detector, "clean_test")
        clean_no_gap = metric(detector, "clean_test_finite_non_gap")
        shared_full = metric(detector, "clean_test_shared_per_id_full_coverage")
        attack_unconditional = metric(detector, "positive_attack_windows_unconditional")
        attack_context = metric(detector, "negative_context_in_attack_captures")
        clean_caps = [row for row in capture_metric_out if row["detector"] == detector and row["role"] == "benign"]
        macro_values = [row["fpr_scored"] for row in clean_caps if row["fpr_scored"] is not None]
        observed_s = sum(float(row["observed_source_exposure_s_excluding_gt_1s_gaps"] or 0) for row in clean_caps)
        episodes = sum(int(row["false_alert_episodes"] or 0) for row in clean_caps)
        window_seconds = sum(float(row["window_union_exposure_s_excluding_gaps"] or 0) for row in clean_caps)
        flagged_seconds = sum(float(row["flagged_union_duration_s_excluding_gaps"] or 0) for row in clean_caps)
        scorable_seconds = sum(float(row["scorable_union_exposure_s_excluding_gaps"] or 0) for row in clean_caps)
        detector_events = [row for row in event_rows if row["detector"] == detector]
        id_attributable_hits = [row for row in detector_events
                                if row["event_hit"] and row["alert_id_matches_target"] is not None]
        paired = [row for row in pair_out if row["detector"] == detector]
        diffs = [row["recall_difference_original_minus_masquerade"] for row in paired
                 if row["recall_difference_original_minus_masquerade"] is not None]
        detector_summary[detector] = {
            "threshold": clean["threshold"],
            "clean_test_pooled_fpr": clean["fpr_scored"],
            "clean_test_false_alerts": clean["fp"], "clean_test_scored_negatives": clean["tn"] + clean["fp"],
            "clean_test_finite_non_gap_fpr": clean_no_gap["fpr_scored"],
            "clean_test_shared_per_id_full_coverage_fpr": shared_full["fpr_scored"],
            "clean_test_capture_macro_fpr": float(np.mean(macro_values)) if macro_values else None,
            "positive_attack_window_recall_unconditional": attack_unconditional["recall_unconditional"],
            "positive_attack_windows": attack_unconditional["positive_windows"],
            "unavailable_positive_attack_windows": attack_unconditional["unavailable_positive_windows"],
            "negative_context_fpr_in_attack_captures": attack_context["fpr_scored"],
            "negative_context_false_alerts": attack_context["fp"],
            "negative_context_scored_windows": attack_context["tn"] + attack_context["fp"],
            "annotated_event_hits": sum(bool(row["event_hit"]) for row in detector_events),
            "annotated_event_count": len(detector_events),
            "annotated_event_recall": (sum(bool(row["event_hit"]) for row in detector_events) / len(detector_events)
                                        if detector_events else None),
            "events_with_specific_target_id": sum(bool(row["annotated_target_ids"]) for row in detector_events),
            "hit_events_with_specific_target_id": sum(bool(row["event_hit"]) and bool(row["annotated_target_ids"])
                                                       for row in detector_events),
            "id_attributable_event_hits": len(id_attributable_hits),
            "id_attributable_hits_matching_target": sum(row["alert_id_matches_target"] is True for row in id_attributable_hits),
            "id_attributable_hits_not_matching_target": sum(row["alert_id_matches_target"] is False for row in id_attributable_hits),
            "has_per_window_id_attribution": detector in {"per_id_timing_v1", "unseen_id_any_window"},
            "paired_capture_count": len(paired),
            "pairs_original_recall_higher": sum(value > 0 for value in diffs),
            "pairs_masquerade_recall_higher": sum(value < 0 for value in diffs),
            "pairs_recall_tied": sum(value == 0 for value in diffs),
            "mean_pair_recall_difference_original_minus_masquerade": float(np.mean(diffs)) if diffs else None,
            "false_alert_episodes_clean": episodes,
            "clean_observed_source_exposure_s_excluding_gt_1s_gaps": observed_s,
            "false_alert_episodes_per_clean_observed_hour": (episodes / (observed_s / 3600.0)
                                                               if observed_s > 0 and scorable_seconds > 0 else None),
            "clean_retrospective_window_support_occupancy": (flagged_seconds / window_seconds
                                                              if window_seconds > 0 and scorable_seconds > 0 else None),
        }
        if detector.startswith("timing_gru_seed_"):
            seed_variation[detector] = {
                "clean_test_pooled_fpr": clean["fpr_scored"],
                "clean_test_finite_non_gap_fpr": clean_no_gap["fpr_scored"],
                "positive_attack_window_recall_unconditional": attack_unconditional["recall_unconditional"],
                "negative_context_fpr_in_attack_captures": attack_context["fpr_scored"],
                "annotated_event_hits": detector_summary[detector]["annotated_event_hits"],
                "annotated_event_count": detector_summary[detector]["annotated_event_count"],
            }
    pair_direction = {}
    for detector in detector_names:
        rows = [row for row in pair_out if row["detector"] == detector]
        diffs = [row["recall_difference_original_minus_masquerade"] for row in rows
                 if row["recall_difference_original_minus_masquerade"] is not None]
        pair_direction[detector] = {
            "pairs": len(rows), "original_higher": sum(v > 0 for v in diffs),
            "masquerade_higher": sum(v < 0 for v in diffs), "tied": sum(v == 0 for v in diffs),
            "mean_recall_difference_original_minus_masquerade": float(np.mean(diffs)) if diffs else None,
        }
    summary = {
        "schema_version": 1, "state": "completed", "study_id": "road-per-id-timing-development-v1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "evidence_class": "previously_inspected_development_data",
        "source_head": "6431985eb43f03727ae0ca7bfe8df2c85b8c4693",
        "thresholds": thresholds, "calibration_coverage": cal_rows,
        "profile_id_count": len(profile["ids"]),
        "profile_supported_id_count": sum(bool(row["supported"]) for row in profile["ids"].values()),
        "test_capture_count": len(capture_rows), "test_frame_count": int(sum(r["frames"] for r in capture_rows)),
        "test_window_count": int(sum(r["windows"] for r in capture_rows)),
        "positive_window_count": int(sum(r["attack_windows"] for r in capture_rows)),
        "event_count": len(event_rows), "event_hits_by_detector": {},
        "metrics_by_detector": detector_summary, "paired_original_vs_masquerade": pair_direction,
        "timing_gru_seed_variation": seed_variation,
        "output_checksums": "checksums.sha256", "input_hashes": "input_hashes.csv",
        "limits": ["Single-vehicle public ROAD recordings already inspected during prior work.",
                   "Capture pairs are related, windows overlap, and neither implies independent validation.",
                   "This is offline frame/window analysis; it does not test alert delivery, live hardware, CARLA, or vehicle safety.",
                   "A timing alert is a lead for investigation, not confirmation of compromise."]
    }
    for detector in sorted({r["detector"] for r in event_rows}):
        rows = [r for r in event_rows if r["detector"] == detector]
        summary["event_hits_by_detector"][detector] = {"hits": sum(bool(r["event_hit"]) for r in rows), "events": len(rows)}
        attributed = [r for r in rows if r["event_hit"] and r["alert_id_matches_target"] is not None]
        summary["event_hits_by_detector"][detector].update({
            "hit_events_with_specific_target_id": sum(bool(r["event_hit"]) and bool(r["annotated_target_ids"]) for r in rows),
            "id_attributable_event_hits": len(attributed),
            "id_attributable_hits_matching_target": sum(r["alert_id_matches_target"] is True for r in attributed),
            "id_attributable_hits_not_matching_target": sum(r["alert_id_matches_target"] is False for r in attributed),
        })
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    names = detector_names
    md = [
        "# ROAD per-ID timing pilot results", "",
        "Evidence class: exploratory analysis of a previously inspected public ROAD split. This is not a fresh validation set.", "",
        "## Question and method", "",
        "This pilot asks whether each CAN ID's own recurrence interval exposes short-interval fabricated frames, compared with whole-bus rate, unseen-ID novelty, and the already saved timing-GRU scores.",
        "A profile is the per-ID median interval from seven benign training captures; IDs need at least 100 intervals and a positive median. Two benign captures set the q99 `higher` cutoff. The strict decision is score > cutoff. Saved neural cutoffs and test windows are checked against prepared window identities.",
        "The timing score is `max(0, 1 - observed_interval / benign_median_interval)` for each eligible arrival. Window score is the maximum eligible arrival in a complete 64-frame window at 32-frame hops. History resets after capture boundaries and source gaps greater than one second; windows crossing a gap remain visible but are excluded from non-gap coverage metrics.", "",
        "## Operating-point summary", "",
        "Clean FPR is shown both pooled across clean windows and as a macro-average across the three clean captures. Attack recall is unconditional, so unavailable positive windows remain misses. Negative-context FPR counts benign-labeled windows inside attack captures separately.", "",
        "| Detector | Frozen cutoff | Clean pooled FPR | Clean capture-macro FPR | Attack recall (unconditional) | Attack negative-context FPR | Event hits | Target-ID matches / attributable event hits | False alert episodes / clean observed hour |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def fmt(value: object) -> str:
        if value is None:
            return "n/a"
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value)
    for detector in names:
        row = detector_summary[detector]
        md.append("| {} | {} | {} | {} | {} | {} | {}/{} | {} | {} |".format(
            detector, fmt(row["threshold"]), fmt(row["clean_test_pooled_fpr"]), fmt(row["clean_test_capture_macro_fpr"]),
            fmt(row["positive_attack_window_recall_unconditional"]),
            fmt(row["negative_context_fpr_in_attack_captures"]), row["annotated_event_hits"],
            row["annotated_event_count"],
            ("{}/{}".format(row["id_attributable_hits_matching_target"], row["id_attributable_event_hits"])
             if row["has_per_window_id_attribution"] else "not attributed"),
            fmt(row["false_alert_episodes_per_clean_observed_hour"])))
    md.extend(["", "## Calibration record", "",
               "Calibrated scoring rules use only the two benign calibration captures and a q99 `higher` cutoff with a strict-greater alarm. Novelty is a fixed rule (any ID absent from benign training), not a q99-calibrated score. Calibration FPR is the observed fraction of calibration windows above each cutoff; it is not clean-test FPR.",
               "", "| Detector | Calibration cutoff | Calibration false alerts / windows | Calibration FPR |",
               "|---|---:|---:|---:|"])
    calibration_rows = [
        ("per_id_timing_v1", thresholds["per_id_timing_q99_higher"],
         thresholds["per_id_calibration_false_alerts"], len(cal_scores), thresholds["per_id_calibration_fpr"]),
        ("whole_bus_rate_q99", thresholds["whole_bus_rate_q99_higher"],
         thresholds["whole_bus_rate_calibration_false_alerts"], thresholds["whole_bus_rate_calibration_windows"],
         thresholds["whole_bus_rate_calibration_fpr"]),
    ]
    for row in thresholds["timing_gru_saved_seed_thresholds"]:
        calibration_rows.append(("timing_gru_seed_{}".format(row["seed"]), row["threshold"],
                                 row["calibration_false_alerts"], row["calibration_windows"], row["calibration_fpr"]))
    calibration_rows.append(("unseen_id_any_window", 0.5,
                             thresholds["unseen_id_calibration_positive_windows"],
                             thresholds["unseen_id_calibration_window_count"],
                             thresholds["unseen_id_calibration_fpr"]))
    for detector, cutoff, false_alerts, n_windows, fpr in calibration_rows:
        md.append("| {} | {} | {}/{} | {} |".format(detector, fmt(cutoff), false_alerts, n_windows, fmt(fpr)))
    md.extend(["", "## Original fabrication and derived masquerade pairs", "",
               "Each original/masquerade pair is related data, not two independent trials. The table reports the number of pairs where original unconditional window recall was higher, masquerade recall was higher, or the two tied.", "",
               "| Detector | Original higher | Masquerade higher | Tied | Mean recall difference, original minus masquerade |",
               "|---|---:|---:|---:|---:|"])
    for detector in names:
        row = pair_direction[detector]
        md.append("| {} | {} | {} | {} | {} |".format(detector, row["original_higher"], row["masquerade_higher"],
                                                           row["tied"], fmt(row["mean_recall_difference_original_minus_masquerade"])))
    md.extend(["", "## Coverage and interpretation", "",
               f"The test split has {summary['test_capture_count']} captures, {summary['test_frame_count']:,} prepared frames, {summary['test_window_count']:,} complete overlapping windows, and {summary['positive_window_count']:,} metadata-positive windows. The benign-training profile contains {summary['profile_supported_id_count']} supported IDs out of {summary['profile_id_count']} observed IDs.",
               "Capture-level and family-level details are in `metrics_by_capture.csv`, `family_ranking_vs_clean.csv`, and `capture_coverage.csv`. `pair_comparison.csv` and `events.csv` retain pair and annotated-event outcomes. `calibration_coverage.csv` reports finite, full, partial/gap, first-observation, timestamp-tie, and unsupported-ID coverage.",
               "These are overlapping windows from one vehicle's public recordings; the derived masquerade traces are paired modifications of fabrication cases. Calibration on two captures is not independent validation, and these ROAD files/results were already inspected during earlier work.",
               "At the selected q99 cutoff, the per-ID rule had 0.28% unconditional attack-window recall, 0.33% pooled clean FPR, and about 430 flagged episodes per clean observed hour. Its 24/29 permissive event-window hits do not show target-message detection: 22 hit events had a specific annotated target ID, and the strongest alerting ID matched 0 of those 22. In the 13 related original/masquerade pairs, original recall was higher in 0, lower in 11, and tied in 2; the mean difference was only -0.00011. This pilot does not support the claim that this max-per-window timing rule isolates the original targeted-injection mechanism.",
               "Event hit is deliberately permissive: any flagged window containing any metadata-positive frame counts. It does not prove the flagged message caused the hit. In this run the per-ID detector's maximum-scoring ID failed to match the annotated target ID in every attributable hit (see the target-ID columns in `events.csv`); the event hit count must not be presented as evidence that it isolated the injected message.",
               "The detector only measures unusually short recurrence for IDs that have enough benign support. It cannot authenticate a sender, judge whether payload values are physically correct, detect a message that never arrives, or establish compromise. It does not evaluate live alert delivery, hardware CAN, CARLA, vehicle safety, or deployment end-to-end latency.",
               "An alert is a review lead. A q99 calibration threshold and measured false-alert rate are properties of these data and this operating point, not a guarantee for new drives or vehicles.", "",
               "## Reproduction and integrity", "",
               "`input_hashes.csv` identifies source data and saved comparison artifacts. `checksums.sha256` covers all report outputs except itself.",
               ""])
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    # Hash all report files after the final human-readable and machine-readable summaries exist.
    checks = [f"{digest(path)}  {path.name}" for path in sorted(p for p in out.iterdir() if p.is_file() and p.name != "checksums.sha256")]
    (out / "checksums.sha256").write_text("\n".join(checks) + "\n", encoding="utf-8")
    print("Completed saved-data evaluation: captures={} frames={} windows={} events={} output={}".format(
        len(capture_rows), summary["test_frame_count"], summary["test_window_count"], len(event_rows), out))


if __name__ == "__main__":
    main()
