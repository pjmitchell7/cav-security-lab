"""Run the fixed ROAD timing v2 comparison; no model training is performed."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import statistics
import subprocess
import time
from pathlib import Path
import numpy as np
from cavlab.can_timing_baseline import (
    FLAG_ELIGIBLE, FLAG_FIRST_OBSERVATION, FLAG_GAP_RESET_FIRST,
    FLAG_SEMANTICALLY_EXCLUDED_ID, FLAG_TIMESTAMP_TIE, FLAG_UNSUPPORTED_ID,
    calibrate_threshold, fit_profile, score_capture,
)
from cavlab.road_timing_sources import read_road_timestamp_ticks

DATA = Path("data/processed/road-capture-v1")
MANIFEST = Path("examples/road_manifest.json")
STUDY = Path("runs/can/road-comparison-20260923/results")
V1 = Path("runs/reports/road-per-id-timing-v1-20260929-final-v2")
OUT = Path("runs/reports/road-per-id-timing-v2-20260929")
WINDOW, HOP, GAP_S = 64, 32, 1.0
TICKS_PER_SECOND = 1_000_000
FILLER_ID = 0xFFF
CONDITIONS = ("frozen_v1", "filler_excluded_float", "filler_excluded_integer_ticks")
EXCLUDED = {FILLER_ID: "ROAD anonymization merges multiple original IDs into this filler ID"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def quantiles(values) -> tuple[float | None, float | None, float | None, float | None]:
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return None, None, None, None
    return tuple(float(value) for value in np.quantile(values, [0.0, 0.5, 0.99, 1.0]))


def interval_union(intervals: list[tuple[float, float]]) -> tuple[float, int]:
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return sum(max(0.0, end - start) for start, end in merged), len(merged)


def window_labels(frames: np.ndarray, windows: list[dict]) -> np.ndarray:
    count = max(0, (len(frames) - WINDOW) // HOP + 1)
    if len(windows) != count:
        raise ValueError("window count differs from frozen 64/32 layout")
    starts = np.arange(count, dtype=np.int64) * HOP
    ends = starts + WINDOW
    for index, row in enumerate(windows):
        if int(row["start_frame"]) != starts[index] or int(row["end_frame"]) != ends[index]:
            raise ValueError("window row alignment changed")
    labels = np.asarray(frames["label"], dtype=bool)
    prefix = np.r_[0, np.cumsum(labels, dtype=np.int64)]
    return (prefix[ends] - prefix[starts]) > 0


def decision(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    available = np.isfinite(scores)
    flags = available & (scores > threshold)
    tp = int(np.count_nonzero(flags & labels))
    fp = int(np.count_nonzero(flags & ~labels))
    tn = int(np.count_nonzero(available & ~labels & ~flags))
    fn = int(np.count_nonzero(available & labels & ~flags))
    positive = int(labels.sum())
    return {
        "windows": int(len(labels)), "positive_windows": positive,
        "negative_windows": int(len(labels) - positive),
        "scored_windows": int(available.sum()), "unscorable_windows": int((~available).sum()),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall_scored": tp / (tp + fn) if tp + fn else None,
        "recall_unconditional": tp / positive if positive else None,
        "fpr": fp / (fp + tn) if fp + tn else None,
        "flags": flags, "available": available,
    }


def calibration_owners(windows: list[dict], threshold: float) -> dict:
    at, above = {}, {}
    for row in windows:
        if row["score"] is None or not np.isfinite(float(row["score"])):
            continue
        value = float(row["score"])
        for can_id in {str(int(item)) for item in row["max_ids"]}:
            if value >= threshold:
                at[can_id] = at.get(can_id, 0) + 1
            if value > threshold:
                above[can_id] = above.get(can_id, 0) + 1
    return {"at_or_above": at, "strictly_above": above}


def source_path(segment: dict) -> Path:
    path = Path(segment["source"])
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def ticks_for(segment: dict, frames: np.ndarray, *, verify_labels: bool) -> np.ndarray:
    if int(segment["source_start_row"]) != 0 or int(segment["source_end_row"]) != len(frames):
        raise ValueError("exact timestamp comparison requires a full-capture segment")
    return read_road_timestamp_ticks(
        {"format": "candump", "role": "benign", "split": "train"},
        source_path(segment), frames, ticks_per_second=TICKS_PER_SECOND,
        verify_labels=verify_labels,
    )


def flag_count(scored: dict, flag: int) -> int:
    return int(np.count_nonzero((scored["frame_scores"]["flags"] & flag) != 0))


def event_rows_for(condition: str, segment: dict, frames: np.ndarray, windows: list[dict],
                   flags: np.ndarray, spec: dict, frame_elapsed: np.ndarray,
                   window_end_elapsed: np.ndarray) -> list[dict]:
    labels = np.asarray(frames["label"], dtype=bool)
    ts = np.asarray(frames["timestamp"], dtype=np.float64)
    origin = float(ts[0]) if len(ts) else 0.0
    target_ids = sorted(int(item["id"], 16) for item in spec.get("attack_patterns", [])
                        if item.get("id") != "*")
    starts = np.asarray([int(row["start_frame"]) for row in windows], dtype=np.int64)
    ends = np.asarray([int(row["end_frame"]) for row in windows], dtype=np.int64)
    output = []
    for event_index, (begin, finish) in enumerate(spec.get("attack_intervals", []), 1):
        positive = np.flatnonzero(labels & (ts >= origin + float(begin)) & (ts <= origin + float(finish)))
        support = np.zeros(len(windows), dtype=bool)
        if len(positive):
            cursor = np.searchsorted(positive, starts, side="left")
            valid = cursor < len(positive)
            nearest = positive[np.minimum(cursor, len(positive) - 1)]
            support = valid & (nearest < ends)
        hits = np.flatnonzero(support & flags)
        onset = float(frame_elapsed[positive[0]]) if len(positive) else None
        alert_end = float(np.min(window_end_elapsed[hits])) if len(hits) else None
        delay = alert_end - onset if alert_end is not None and onset is not None else None
        attributed = sorted({int(can_id) for index in hits for can_id in windows[index].get("max_ids", [])})
        output.append({
            "condition": condition, "capture": segment["capture"], "family": segment["family"],
            "event_index": event_index, "positive_frames": int(len(positive)),
            "positive_windows": int(support.sum()), "event_hit": bool(len(hits)),
            "first_positive_frame_elapsed_s": onset,
            "earliest_hit_window_end_elapsed_s": alert_end,
            "event_onset_to_first_alert_window_end_s": delay,
            "annotated_target_ids": ";".join(map(str, target_ids)),
            "alerting_max_ids": ";".join(map(str, attributed)),
            "alerting_max_id_matches_target": (
                any(can_id in target_ids for can_id in attributed) if target_ids and attributed else None
            ),
            "delay_scope": "earliest hit window end minus first positive frame in the whole event; excludes scoring, delivery, and response",
        })
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--v1-report", type=Path, default=V1)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--resume-frozen", type=Path, default=None)
    args = parser.parse_args()
    data, manifest_path, study_dir, v1, out = (path.resolve() for path in
                                                (args.data, args.manifest, args.study, args.v1_report, args.out))
    resume_dir = args.resume_frozen.resolve() if args.resume_frozen else None
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("output must be a new or empty directory")
    out.mkdir(parents=True, exist_ok=True)

    metadata = read_json(data / "metadata.json")
    ledger = read_json(study_dir / "study.json")
    if ledger.get("state") != "completed" or len(ledger.get("runs", [])) != 15 or len(ledger.get("summaries", [])) != 5:
        raise ValueError("completed 15-run study with five summaries is required")
    if (int(metadata["window"]), int(metadata["hop"])) != (WINDOW, HOP):
        raise ValueError("expected saved 64-frame windows and 32-frame hop")
    segments = [row for row in metadata["segments"] if row["split"] in {"train", "cal", "test"}]
    train = [row for row in segments if row["split"] == "train"]
    calibration = [row for row in segments if row["split"] == "cal"]
    test = [row for row in segments if row["split"] == "test"]
    if (len(train), len(calibration), len(test)) != (7, 2, 32):
        raise ValueError("capture-level split differs from frozen ROAD protocol")

    manifest_hash = sha256(manifest_path)
    metadata_hash = sha256(data / "metadata.json")
    timing_runs = [row for row in ledger["runs"]
                   if row.get("variant") == "timing" and row.get("state") == "completed"]
    if len(timing_runs) != 3 or {int(row["seed"]) for row in timing_runs} != {42, 43, 44}:
        raise ValueError("completed timing-GRU seed runs 42, 43, and 44 are required")
    artifact_inventory = None
    for run in timing_runs:
        config = json.loads((Path(run["run_dir"]) / "config.json").read_text(encoding="utf-8-sig"))
        if config.get("data_manifest_sha256") != manifest_hash or config.get("dataset_metadata_sha256") != metadata_hash:
            raise ValueError("saved run configuration data hash mismatch")
        current = config.get("dataset_artifacts_sha256")
        if artifact_inventory is None:
            artifact_inventory = current
        elif current != artifact_inventory:
            raise ValueError("seed runs disagree on prepared-data hashes")
    if not artifact_inventory:
        raise ValueError("completed study lacks prepared-data hash inventory")

    inputs = [
        {"role": "manifest", "path": str(manifest_path), "sha256": manifest_hash},
        {"role": "dataset_metadata", "path": str(data / "metadata.json"), "sha256": metadata_hash},
        {"role": "completed_study_ledger", "path": str(study_dir / "study.json"),
         "sha256": sha256(study_dir / "study.json")},
    ]
    for segment in segments:
        prepared = data / segment["file"]
        source = source_path(segment)
        prepared_hash, source_hash = sha256(prepared), sha256(source)
        if prepared_hash != artifact_inventory.get(prepared.name) or source_hash != segment["source_sha256"]:
            raise ValueError("source or prepared-segment checksum mismatch: " + segment["capture"])
        frames = np.load(prepared, mmap_mode="r", allow_pickle=False)
        if len(frames) != int(segment["rows"]):
            raise ValueError("prepared frame count mismatch: " + segment["capture"])
        inputs += [
            {"role": "prepared_segment", "capture": segment["capture"], "path": str(prepared),
             "sha256": prepared_hash, "expected_sha256": artifact_inventory[prepared.name],
             "rows": int(len(frames))},
            {"role": "raw_source", "capture": segment["capture"], "path": str(source),
             "sha256": source_hash, "expected_sha256": segment["source_sha256"]},
        ]
        del frames

    old_profile_wrapper = read_json(v1 / "per_id_timing_profile.json")
    old_profile = old_profile_wrapper["profile"]
    old_cutoff_data = read_json(v1 / "frozen_thresholds.json")
    old_cutoff = float(old_cutoff_data["per_id_timing_q99_higher"])
    old_metrics = {}
    with (v1 / "metrics_by_capture.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("detector") == "per_id_timing_v1":
                old_metrics[row["capture"]] = row
    if len(old_metrics) != 32:
        raise ValueError("historical v1 report is missing test-capture rows")
    old_checksums = 0
    for line in (v1 / "checksums.sha256").read_text(encoding="utf-8-sig").splitlines():
        expected, name = line.split("  ", 1)
        if sha256(v1 / name) != expected:
            raise ValueError("historical v1 checksum mismatch: " + name)
        old_checksums += 1
    for name in ("per_id_timing_profile.json", "frozen_thresholds.json", "metrics_by_capture.csv", "checksums.sha256"):
        inputs.append({"role": "frozen_v1_report", "path": str(v1 / name), "sha256": sha256(v1 / name)})

    resumed_frozen = resume_dir is not None
    if resumed_frozen:
        required = ("profiles.json", "frozen_thresholds.json", "calibration_coverage.csv")
        for name in required:
            if not (resume_dir / name).is_file():
                raise ValueError("resume directory lacks " + name)
        saved_profiles = read_json(resume_dir / "profiles.json")
        saved_cutoffs = read_json(resume_dir / "frozen_thresholds.json")
        profiles = saved_profiles["profiles"]
        profile_float = profiles["filler_excluded_float"]
        profile_ticks = profiles["filler_excluded_integer_ticks"]
        thresholds = saved_cutoffs["conditions"]
        if set(profiles) != set(CONDITIONS) or set(thresholds) != set(CONDITIONS):
            raise ValueError("resume artifacts do not contain exactly the three fixed conditions")
        if saved_cutoffs.get("all_saved_before_test_labels_and_attack_metadata") is not True:
            raise ValueError("resume artifact does not prove pre-test cutoff freeze")
        if profiles["frozen_v1"] != old_profile or thresholds["frozen_v1"]["threshold"] != old_cutoff:
            raise ValueError("resume v1 profile or cutoff does not match frozen historical artifact")
        if int(thresholds["frozen_v1"]["calibration_window_count"]) != int(old_profile_wrapper["threshold"]["finite_calibration_windows"]):
            raise ValueError("resume v1 calibration window count mismatch")
        if int(thresholds["frozen_v1"]["calibration_false_alerts"]) != int(old_cutoff_data["per_id_calibration_false_alerts"]):
            raise ValueError("resume v1 calibration alert count mismatch")
        if profiles["filler_excluded_float"].get("excluded_ids") != {str(FILLER_ID): EXCLUDED[FILLER_ID]}:
            raise ValueError("resume filler-excluded float profile mismatch")
        if profiles["filler_excluded_integer_ticks"].get("timestamp_representation") != "relative_integer_ticks":
            raise ValueError("resume exact-tick profile mismatch")
        if profiles["filler_excluded_integer_ticks"].get("excluded_ids") != {str(FILLER_ID): EXCLUDED[FILLER_ID]}:
            raise ValueError("resume exact-tick exclusion mismatch")
        for condition in CONDITIONS[1:]:
            if thresholds[condition].get("method") != "higher" or thresholds[condition].get("quantile") != 0.99:
                raise ValueError("resume threshold protocol mismatch")
            if thresholds[condition].get("reused_v1_cutoff") is not False:
                raise ValueError("new conditions must calibrate their own cutoffs")
        with (resume_dir / "calibration_coverage.csv").open(encoding="utf-8-sig", newline="") as stream:
            calibration_coverage = list(csv.DictReader(stream))
        if len(calibration_coverage) != 6:
            raise ValueError("resume calibration coverage is incomplete")
        for name in required:
            inputs.append({"role": "frozen_calibration_artifact",
                           "path": str(resume_dir / name), "sha256": sha256(resume_dir / name)})
        write_json(out / "profiles.json", saved_profiles)
        write_json(out / "frozen_thresholds.json", saved_cutoffs)
        write_csv(out / "calibration_coverage.csv", calibration_coverage)
        print("Verified and reused the saved benign-only profiles and cutoffs.", flush=True)
    else:
        print("Input hashes verified; fitting benign training profiles.", flush=True)
        profile_float = fit_profile(
            (np.load(data / row["file"], mmap_mode="r", allow_pickle=False) for row in train),
            excluded_ids=EXCLUDED, max_source_gap_s=GAP_S,
        )

        def exact_train():
            for segment in train:
                frames = np.load(data / segment["file"], mmap_mode="r", allow_pickle=False)
                yield frames, ticks_for(segment, frames, verify_labels=True)

        profile_ticks = fit_profile(exact_train(), excluded_ids=EXCLUDED,
                                    ticks_per_second=TICKS_PER_SECOND, max_source_gap_s=GAP_S)
        profiles = {
            "frozen_v1": old_profile,
            "filler_excluded_float": profile_float,
            "filler_excluded_integer_ticks": profile_ticks,
        }

        calibration_scores = {name: [] for name in CONDITIONS}
        calibration_detail = {name: [] for name in CONDITIONS}
        calibration_coverage = []
        for segment in calibration:
            frames = np.load(data / segment["file"], mmap_mode="r", allow_pickle=False)
            raw_ticks = ticks_for(segment, frames, verify_labels=True)
            by_condition = {
                "frozen_v1": score_capture(frames, old_profile, window_size=WINDOW, hop_size=HOP),
                "filler_excluded_float": score_capture(frames, profile_float, window_size=WINDOW, hop_size=HOP),
                "filler_excluded_integer_ticks": score_capture(
                    frames, profile_ticks, window_size=WINDOW, hop_size=HOP,
                    timing_ticks=raw_ticks, ticks_per_second=TICKS_PER_SECOND,
                ),
            }
            for condition, scored in by_condition.items():
                windows = scored["windows"]
                finite = [float(row["score"]) for row in windows if row["score"] is not None]
                calibration_scores[condition].extend(finite)
                calibration_detail[condition].extend(windows)
                calibration_coverage.append({
                    "condition": condition, "capture": segment["capture"], "frames": len(frames),
                    "windows": len(windows), "scorable_windows": len(finite),
                    "unscorable_windows": len(windows) - len(finite),
                    "excluded_filler_frames": flag_count(scored, FLAG_SEMANTICALLY_EXCLUDED_ID),
                    "eligible_arrival_frames": flag_count(scored, FLAG_ELIGIBLE),
                    "unsupported_id_frames": flag_count(scored, FLAG_UNSUPPORTED_ID),
                    "first_observations": flag_count(scored, FLAG_FIRST_OBSERVATION),
                    "timestamp_ties": flag_count(scored, FLAG_TIMESTAMP_TIE),
                    "gap_reset_first_frames": flag_count(scored, FLAG_GAP_RESET_FIRST),
                    "fully_covered_windows": sum(bool(row["fully_covered"]) for row in windows),
                    "gap_crossing_windows": sum(bool(row["crosses_source_gap"]) for row in windows),
                })
            del by_condition, frames, raw_ticks

        prior_calibration = calibrate_threshold(calibration_scores["frozen_v1"], quantile=0.99)
        if prior_calibration["threshold"] != old_cutoff:
            raise ValueError("recomputed v1 calibration cutoff does not match saved cutoff")
        if prior_calibration["calibration_window_count"] != int(old_profile_wrapper["threshold"]["finite_calibration_windows"]):
            raise ValueError("recomputed v1 calibration window count differs")
        thresholds = {
            "frozen_v1": {
                **prior_calibration, "threshold": old_cutoff, "reused_v1_cutoff": True,
                "calibration_false_alerts": int(np.count_nonzero(np.asarray(calibration_scores["frozen_v1"]) > old_cutoff)),
                "max_id_ownership": calibration_owners(calibration_detail["frozen_v1"], old_cutoff),
            }
        }
        for condition in CONDITIONS[1:]:
            fitted = calibrate_threshold(calibration_scores[condition], quantile=0.99)
            if fitted["threshold"] is None:
                raise ValueError("benign calibration produced no threshold for " + condition)
            thresholds[condition] = {
                **fitted, "reused_v1_cutoff": False,
                "calibration_false_alerts": int(np.count_nonzero(
                    np.asarray(calibration_scores[condition]) > fitted["threshold"])),
                "max_id_ownership": calibration_owners(calibration_detail[condition], fitted["threshold"]),
            }
        if thresholds["frozen_v1"]["calibration_false_alerts"] != int(old_cutoff_data["per_id_calibration_false_alerts"]):
            raise ValueError("recomputed v1 calibration false-alert count differs")

        write_json(out / "profiles.json", {
            "schema_version": 1, "profiles": profiles,
            "benign_training_captures": [row["capture"] for row in train],
            "excluded_ids": {str(key): value for key, value in EXCLUDED.items()},
            "exact_tick_scale": TICKS_PER_SECOND,
        })
        write_json(out / "frozen_thresholds.json", {
            "schema_version": 1, "conditions": thresholds,
            "benign_calibration_captures": [row["capture"] for row in calibration],
            "quantile": 0.99, "method": "higher", "decision": "strict score > threshold",
            "all_saved_before_test_labels_and_attack_metadata": True,
        })
        write_csv(out / "calibration_coverage.csv", calibration_coverage)
    print("All three benign-only cutoffs saved. Beginning held-out test analysis.", flush=True)

    # Test attack labels and metadata are first read only after cutoffs are written.
    manifest = read_json(manifest_path)
    test_specs = {row["id"]: row for row in manifest["captures"]}
    capture_rows, event_rows, target_rows = [], [], []
    attack_capture_rows = {condition: {} for condition in CONDITIONS}
    for segment in test:
        frames = np.load(data / segment["file"], mmap_mode="r", allow_pickle=False)
        labels = np.asarray(frames["label"], dtype=bool)
        float_ts = np.asarray(frames["timestamp"], dtype=np.float64)
        raw_ticks = ticks_for(segment, frames, verify_labels=False)
        spec = test_specs[segment["capture"]]
        exact_elapsed = (raw_ticks - raw_ticks[0]).astype(np.float64)
        exact_elapsed /= TICKS_PER_SECOND
        float_elapsed = float_ts - float_ts[0]
        frame_elapsed = {
            "frozen_v1": float_elapsed,
            "filler_excluded_float": float_elapsed,
            "filler_excluded_integer_ticks": exact_elapsed,
        }
        label_vector = None
        delta = np.diff(float_ts)
        observed = float(delta[(delta >= 0) & (delta <= GAP_S)].sum())
        del delta
        for condition in CONDITIONS:
            if condition == "frozen_v1":
                scored = score_capture(frames, old_profile, window_size=WINDOW, hop_size=HOP)
            elif condition == "filler_excluded_float":
                scored = score_capture(frames, profile_float, window_size=WINDOW, hop_size=HOP)
            else:
                scored = score_capture(
                    frames, profile_ticks, window_size=WINDOW, hop_size=HOP,
                    timing_ticks=raw_ticks, ticks_per_second=TICKS_PER_SECOND,
                )
            windows = scored["windows"]
            labels_window = window_labels(frames, windows)
            if label_vector is None:
                label_vector = labels_window.copy()
            elif not np.array_equal(label_vector, labels_window):
                raise ValueError("window labels changed between conditions")
            scores = np.asarray([np.nan if row["score"] is None else float(row["score"]) for row in windows])
            cutoff = float(thresholds[condition]["threshold"])
            measured = decision(scores, labels_window, cutoff)
            flags, available = measured["flags"], measured["available"]
            gaps = np.asarray([bool(row["crosses_source_gap"]) for row in windows])
            full = np.asarray([bool(row["fully_covered"]) for row in windows])
            negative_context = available & ~labels_window if segment["role"] == "attack" else np.zeros(len(windows), dtype=bool)
            strict_clean = (segment["role"] == "benign") & available & ~labels_window & full & ~gaps
            strict_fp, strict_n = int(np.count_nonzero(flags & strict_clean)), int(strict_clean.sum())
            flagged_intervals = [(float(windows[i]["start_s"]), float(windows[i]["end_s"]))
                                 for i in np.flatnonzero(flags & ~gaps)]
            normal_intervals = [(float(row["start_s"]), float(row["end_s"]))
                                for row in windows if not row["crosses_source_gap"]]
            flagged_duration, episodes = interval_union(flagged_intervals)
            normal_duration, _ = interval_union(normal_intervals)
            excluded_frames = flag_count(scored, FLAG_SEMANTICALLY_EXCLUDED_ID)
            excluded_windows = sum(int(row.get("semantically_excluded_id_count", 0)) > 0 for row in windows)
            context_fp = int(np.count_nonzero(flags & negative_context))
            capture_row = {
                "condition": condition, "capture": segment["capture"], "family": segment["family"],
                "role": segment["role"], "frames": int(len(frames)),
                **{key: value for key, value in measured.items() if key not in {"flags", "available"}},
                "threshold": cutoff,
                "clean_test_fpr": measured["fpr"] if segment["role"] == "benign" else None,
                "attack_capture_negative_context_false_positives": context_fp,
                "attack_capture_negative_context_windows": int(negative_context.sum()),
                "attack_capture_negative_context_fpr": context_fp / int(negative_context.sum()) if negative_context.any() else None,
                "strict_full_coverage_clean_windows": strict_n,
                "strict_full_coverage_clean_false_alerts": strict_fp,
                "strict_full_coverage_clean_fpr": strict_fp / strict_n if strict_n else None,
                "fully_covered_windows": int(full.sum()), "gap_crossing_windows": int(gaps.sum()),
                "excluded_filler_frames": excluded_frames,
                "windows_containing_excluded_filler": int(excluded_windows),
                "eligible_arrival_frames": flag_count(scored, FLAG_ELIGIBLE),
                "unsupported_id_frames": flag_count(scored, FLAG_UNSUPPORTED_ID),
                "first_observations": flag_count(scored, FLAG_FIRST_OBSERVATION),
                "timestamp_ties": flag_count(scored, FLAG_TIMESTAMP_TIE),
                "gap_reset_first_frames": flag_count(scored, FLAG_GAP_RESET_FIRST),
                "false_alert_episodes": episodes if segment["role"] == "benign" else None,
                "false_alert_episodes_per_observed_hour": episodes / (observed / 3600.0)
                    if segment["role"] == "benign" and observed > 0 else None,
                "observed_source_exposure_s_excluding_gt_1s_gaps": observed,
                "retrospective_window_support_occupancy": flagged_duration / normal_duration
                    if segment["role"] == "benign" and normal_duration > 0 else None,
            }
            capture_rows.append(capture_row)
            if segment["role"] == "attack":
                attack_capture_rows[condition][segment["capture"]] = capture_row
            ends_elapsed = np.asarray([
                float(row["end_s"]) - float_ts[0] if condition != "filler_excluded_integer_ticks"
                else float(row["end_s"]) for row in windows
            ])
            event_rows.extend(event_rows_for(
                condition, segment, frames, windows, flags, spec, frame_elapsed[condition], ends_elapsed
            ))
            target_ids = sorted({int(item["id"], 16) for item in spec.get("attack_patterns", [])
                                 if item.get("id") != "*"})
            if target_ids:
                frame_scores = scored["frame_scores"]
                ids = np.asarray(frames["can_id"], dtype=np.uint32)
                eligible = (frame_scores["flags"] & FLAG_ELIGIBLE) != 0
                for target in target_ids:
                    target_mask = (ids == target) & labels
                    selected = target_mask & eligible
                    target_scores = frame_scores["score"][selected]
                    intervals_us = frame_scores["interval_s"][selected] * 1_000_000
                    smin, smedian, sp99, smax = quantiles(target_scores)
                    imin, imedian, ip99, imax = quantiles(intervals_us)
                    ref = profiles[condition]["ids"].get(str(target), {}).get("median_interval_s")
                    target_rows.append({
                        "condition": condition, "capture": segment["capture"], "family": segment["family"],
                        "target_id": target, "positive_target_frames": int(target_mask.sum()),
                        "eligible_positive_target_frames": int(selected.sum()),
                        "positive_target_frames_above_cutoff": int(np.count_nonzero(target_scores > cutoff)),
                        "target_score_min": smin, "target_score_median": smedian,
                        "target_score_p99": sp99, "target_score_max": smax,
                        "target_interval_min_us": imin, "target_interval_median_us": imedian,
                        "target_interval_p99_us": ip99, "target_interval_max_us": imax,
                        "threshold_implied_gap_upper_bound_us": (
                            float(ref) * (1.0 - cutoff) * 1_000_000 if ref is not None else None
                        ),
                        "documented_source_timestamp_accuracy_us": 100.0,
                    })
            if target_ids:
                del frame_scores, ids, eligible, target_mask, selected, target_scores, intervals_us
            del scored, windows, labels_window, scores, measured, flags, available
            del gaps, full, negative_context, strict_clean, flagged_intervals, normal_intervals
        print("Finished", segment["capture"], flush=True)
        del frames, raw_ticks

    for row in capture_rows:
        if row["condition"] != "frozen_v1":
            continue
        saved = old_metrics[row["capture"]]
        for key in ("tp", "fp", "tn", "fn", "windows", "positive_windows"):
            if int(row[key]) != int(saved[key]):
                raise ValueError("frozen v1 " + key + " differs for " + row["capture"])

    pair_rows, summaries = [], {}
    for condition in CONDITIONS:
        rows = [row for row in capture_rows if row["condition"] == condition]
        benign = [row for row in rows if row["role"] == "benign"]
        attacks = [row for row in rows if row["role"] == "attack"]
        clean_fp = sum(int(row["fp"]) for row in benign)
        clean_neg = sum(int(row["negative_windows"]) for row in benign)
        attack_tp = sum(int(row["tp"]) for row in attacks)
        attack_pos = sum(int(row["positive_windows"]) for row in attacks)
        context_fp = sum(int(row["attack_capture_negative_context_false_positives"]) for row in attacks)
        context_neg = sum(int(row["attack_capture_negative_context_windows"]) for row in attacks)
        macro = [row["clean_test_fpr"] for row in benign if row["clean_test_fpr"] is not None]
        events = [row for row in event_rows if row["condition"] == condition]
        event_delays = [float(row["event_onset_to_first_alert_window_end_s"]) for row in events
                        if row["event_hit"] and row["event_onset_to_first_alert_window_end_s"] is not None]
        targets = [row for row in target_rows if row["condition"] == condition]
        by_capture = attack_capture_rows[condition]
        pair_diffs = []
        for original in sorted(name for name in by_capture if name + "_masquerade" in by_capture):
            masquerade = original + "_masquerade"
            a, b = by_capture[original], by_capture[masquerade]
            ar = a["tp"] / a["positive_windows"] if a["positive_windows"] else None
            br = b["tp"] / b["positive_windows"] if b["positive_windows"] else None
            diff = ar - br if ar is not None and br is not None else None
            if diff is not None:
                pair_diffs.append(diff)
            pair_rows.append({
                "condition": condition, "original": original, "masquerade": masquerade,
                "original_tp": a["tp"], "original_positive_windows": a["positive_windows"],
                "original_recall": ar, "masquerade_tp": b["tp"],
                "masquerade_positive_windows": b["positive_windows"],
                "masquerade_recall": br, "original_minus_masquerade_recall": diff,
            })
        if len(pair_diffs) != 13:
            raise ValueError("expected thirteen original/masquerade capture pairs")
        profile = profiles[condition]
        cutoff = float(thresholds[condition]["threshold"])
        below_100us = sum(
            1 for item in profile["ids"].values()
            if item["supported"] and item["median_interval_s"] is not None
            and item["median_interval_s"] * (1.0 - cutoff) * 1_000_000 < 100
        )
        summaries[condition] = {
            "threshold": cutoff,
            "calibration_windows": int(thresholds[condition]["calibration_window_count"]),
            "calibration_false_alerts": int(thresholds[condition]["calibration_false_alerts"]),
            "calibration_fpr": thresholds[condition]["calibration_false_alerts"]
                               / thresholds[condition]["calibration_window_count"],
            "calibration_max_id_ownership": thresholds[condition]["max_id_ownership"],
            "clean_test_false_alerts": clean_fp, "clean_test_negative_windows": clean_neg,
            "clean_test_pooled_fpr": clean_fp / clean_neg if clean_neg else None,
            "clean_test_capture_macro_fpr": float(statistics.mean(macro)) if macro else None,
            "attack_true_positives": attack_tp, "attack_positive_windows": attack_pos,
            "attack_recall_unconditional": attack_tp / attack_pos if attack_pos else None,
            "attack_capture_negative_context_false_positives": context_fp,
            "attack_capture_negative_context_windows": context_neg,
            "attack_capture_negative_context_fpr": context_fp / context_neg if context_neg else None,
            "annotated_event_hits": sum(bool(item["event_hit"]) for item in events),
            "annotated_event_count": len(events),
            "corrected_event_delay_hit_count": len(event_delays),
            "corrected_event_delay_median_s": float(np.median(event_delays)) if event_delays else None,
            "corrected_event_delay_p90_s": float(np.quantile(event_delays, 0.90)) if event_delays else None,
            "corrected_event_delay_max_s": max(event_delays) if event_delays else None,
            "target_positive_frames": sum(int(item["positive_target_frames"]) for item in targets),
            "target_positive_frame_cutoff_crossings": sum(
                int(item["positive_target_frames_above_cutoff"]) for item in targets
            ),
            "related_capture_pairs": len(pair_diffs),
            "pairs_original_recall_higher": sum(value > 0 for value in pair_diffs),
            "pairs_masquerade_recall_higher": sum(value < 0 for value in pair_diffs),
            "pairs_recall_tied": sum(value == 0 for value in pair_diffs),
            "mean_paired_recall_difference_original_minus_masquerade": (
                float(statistics.mean(pair_diffs)) if pair_diffs else None
            ),
            "supported_ids_with_implied_gap_below_100us": below_100us,
            "timestamp_representation": profile.get("timestamp_representation", "float_seconds"),
            "excluded_ids": profile.get("excluded_ids", {}),
            "limits": [
                "Previously inspected single-vehicle ROAD captures, not cross-vehicle validation.",
                "Offline recorded data only; no live CAN, CARLA, vehicle-safety, or fleet validation.",
                "The paper reports timestamp accuracy of 100 microseconds; exact decimal parsing does not recover physical precision.",
                "No operational false-alert budget or missed-event requirement was specified.",
                "Overlapping windows and related capture pairs are not independent observations.",
                "End-to-end latency and alert delivery were not measured.",
            ],
        }

    family_rows = []
    for condition in CONDITIONS:
        families = sorted({row["family"] for row in capture_rows
                           if row["condition"] == condition and row["role"] == "attack"})
        for family in families:
            selected = [row for row in capture_rows
                        if row["condition"] == condition and row["role"] == "attack"
                        and row["family"] == family]
            positive = sum(int(row["positive_windows"]) for row in selected)
            tp = sum(int(row["tp"]) for row in selected)
            context_negative = sum(int(row["attack_capture_negative_context_windows"]) for row in selected)
            context_fp = sum(int(row["attack_capture_negative_context_false_positives"]) for row in selected)
            family_rows.append({
                "condition": condition, "family": family, "captures": len(selected),
                "true_positive_windows": tp, "positive_windows": positive,
                "unconditional_positive_window_recall": tp / positive if positive else None,
                "negative_context_false_positives": context_fp,
                "negative_context_windows": context_negative,
                "negative_context_fpr": context_fp / context_negative if context_negative else None,
            })
    code_paths = (
        "scripts/evaluate_road_per_id_timing_v2.py",
        "cavlab/can_timing_baseline.py",
        "cavlab/road_timing_sources.py",
        "tests/test_can_timing_baseline.py",
        "tests/test_road_timing_sources.py",
        "tests/test_road_per_id_timing_eval.py",
    )
    code_hashes = {name: sha256(Path(name)) for name in code_paths}
    inputs.extend({
        "role": "evaluation_code",
        "path": str(Path(name).resolve()),
        "sha256": digest,
        "expected_sha256": digest,
        "capture": "",
        "rows": "",
    } for name, digest in code_hashes.items())
    write_csv(out / "metrics_by_capture.csv", capture_rows)
    write_csv(out / "metrics_by_family.csv", family_rows)
    write_csv(out / "events.csv", event_rows)
    write_csv(out / "target_frame_stats.csv", target_rows)
    write_csv(out / "pair_comparison.csv", pair_rows)
    write_csv(out / "input_hashes.csv", inputs)
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], text=True)
    summary = {
        "schema_version": 1, "state": "completed",
        "study_id": "road-per-id-timing-source-aware-v2",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_git_head": git_head, "source_worktree_dirty": bool(status.strip()),
        "source_worktree_status_entries": len(status.splitlines()),
        "source_worktree_status_sha256": hashlib.sha256(status.encode()).hexdigest(),
        "protocol": {
            "conditions": list(CONDITIONS), "window_frames": WINDOW, "hop_frames": HOP,
            "minimum_intervals_per_id": 100, "source_gap_reset_seconds": GAP_S,
            "excluded_filler_id": FILLER_ID, "threshold_quantile": 0.99,
            "quantile_method": "higher", "decision_rule": "strict score > threshold",
            "exact_timestamp_ticks_per_second": TICKS_PER_SECOND,
            "benign_train_captures": len(train), "benign_calibration_captures": len(calibration),
            "test_captures": len(test), "test_labels_opened_after_cutoffs_saved": True,
            "attack_metadata_opened_after_cutoffs_saved": True,
        },
        "resumed_from_frozen_benign_artifacts": resumed_frozen,
        "resume_artifact_directory": str(resume_dir) if resume_dir else None,
        "historical_v1_files_verified": old_checksums,
        "historical_v1_test_captures_reproduced": len(old_metrics),
        "evaluation_code_sha256": code_hashes,
        "raw_per_window_score_arrays_retained": False,
        "summaries": summaries, "performance_latency": "not measured",
    }
    write_json(out / "summary.json", summary)
    lines = [
        "# ROAD per-ID timing v2 source-aware comparison", "",
        "This fixed offline sensitivity comparison uses ROAD recordings already inspected in earlier work. It checks source interpretation and timestamp arithmetic, not deployment or vehicle safety.",
        "", "## Conditions", "",
        "| Condition | ID 0xFFF handling | Timestamp representation | Cutoff |",
        "|---|---|---|---|",
        "| Frozen v1 | Included as before | Prepared floating-point seconds | Reused v1 cutoff |",
        "| Filler-excluded float | Excluded from per-ID fit and score; rows remain in chronology and windows | Prepared floating-point seconds | New benign-only q99 higher |",
        "| Filler-excluded exact ticks | Same exclusion and row/window alignment | Raw decimal timestamps converted to integer microsecond ticks | New benign-only q99 higher |",
        "", "For new conditions the cutoff is the 99th percentile with the higher method over finite windows from two benign calibration captures. Alerts require score strictly above the cutoff. All cutoffs were saved before held-out labels or attack metadata were opened.",
        "", "## Results", "",
        "| Condition | Cutoff | Calibration FPR | Clean test FPR | Attack positive-window recall | Negative-context FPR in attack captures | Event hits | Target-frame crossings |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        item = summaries[condition]
        lines.append("| {} | {:.9f} | {:.3%} | {:.3%} | {:.3%} | {:.3%} | {}/{} | {}/{} |".format(
            condition, item["threshold"], item["calibration_fpr"],
            item["clean_test_pooled_fpr"] or 0.0, item["attack_recall_unconditional"] or 0.0,
            item["attack_capture_negative_context_fpr"] or 0.0,
            item["annotated_event_hits"], item["annotated_event_count"],
            item["target_positive_frame_cutoff_crossings"], item["target_positive_frames"],
        ))
    lines += [
        "", "Corrected event delay (earliest hit-window end minus the event's first positive frame):",
        "", "| Condition | Hit events with delay | Median seconds | 90th percentile seconds | Maximum seconds |",
        "|---|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        item = summaries[condition]
        lines.append("| {} | {} | {:.3f} | {:.3f} | {:.3f} |".format(
            condition, item["corrected_event_delay_hit_count"],
            item["corrected_event_delay_median_s"] or 0.0,
            item["corrected_event_delay_p90_s"] or 0.0,
            item["corrected_event_delay_max_s"] or 0.0,
        ))
    lines += [
        "", "Clean FPR uses negative windows from benign test captures. Negative-context FPR is separate and uses negative-labeled windows inside attack captures. Recall uses all positive-labeled windows. Corrected event delay excludes scoring and alert delivery.",
        "", "The ROAD paper reports 100 microsecond timestamp accuracy. Exact decimal parsing avoids representation error but cannot improve physical precision.",
        "", "## Limits", "",
        "- ROAD contains one vehicle; this is not independent-vehicle or fleet validation.",
        "- Offline recorded CAN analysis only, not live monitoring, CARLA evaluation, or safety validation.",
        "- q99 calibration does not establish an acceptable alert burden; no operational false-alert budget or missed-event requirement was specified.",
        "- The 13 original/masquerade pairs are related recordings, and the windows overlap.",
        "- End-to-end latency and alert delivery were not measured.",
        "- See summary.json, metrics_by_capture.csv, metrics_by_family.csv, events.csv, target_frame_stats.csv, pair_comparison.csv, and input_hashes.csv for details.",
        "", "Reproduce from the repository root in PowerShell using a fresh output directory:",
        "", "~~~~powershell",
        r".\.venv-road-gpu\Scripts\python.exe -B -m scripts.evaluate_road_per_id_timing_v2 --out runs\reports\road-per-id-timing-v2-reproduced",
        "~~~~",
        "", "Source: [ROAD dataset paper, sections 4.2-4.3](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0296879).",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    names = sorted(path.name for path in out.iterdir() if path.is_file())
    (out / "checksums.sha256").write_text(
        "\n".join("{}  {}".format(sha256(out / name), name) for name in names) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(out), "state": "completed", "checksummed_files": len(names)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
