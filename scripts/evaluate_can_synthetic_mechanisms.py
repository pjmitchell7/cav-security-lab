"""Bounded counterfactual study of a frozen, label-blind CAN timing rule."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import platform
import shutil
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from cavlab.can_timing_baseline import (
    FLAG_ELIGIBLE, FLAG_FIRST_OBSERVATION, FLAG_GAP_RESET_FIRST,
    FLAG_SEMANTICALLY_EXCLUDED_ID, FLAG_TIMESTAMP_TIE, FLAG_UNSUPPORTED_ID,
    calibrate_threshold, positive_decision, score_capture,
)
from cavlab.can_synthetic_mechanisms import (
    insert_messages, mutate_payload, paired_bounds, plan_event, select_targets,
)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def code_hashes():
    root = Path(__file__).resolve().parents[1]
    names = ["cavlab/can_timing_baseline.py", "cavlab/can_synthetic_mechanisms.py",
             "scripts/evaluate_can_synthetic_mechanisms.py", "tests/test_can_synthetic_mechanisms.py"]
    return {name: sha256(root / name) for name in names}


def max_score(scores, left, right):
    v = scores[left:right]
    v = v[np.isfinite(v)]
    return float(v.max()) if len(v) else np.nan


def bus_rate(timestamps, left, right):
    span = float(timestamps[right - 1] - timestamps[left])
    return (right - left - 1) / span if span > 0 and math.isfinite(span) else np.nan


def summarize_decisions(values, threshold, opportunity=None, attributed=None):
    finite = np.isfinite(values)
    flags = finite & (values > threshold)
    summary = {"all_windows": len(values), "finite_windows": int(finite.sum()),
               "unavailable_windows": int((~finite).sum()), "flagged_windows": int(flags.sum()),
               "flag_fraction_all": float(flags.mean()) if len(values) else None,
               "flag_fraction_finite": float(flags[finite].mean()) if finite.any() else None}
    if opportunity is not None:
        hits = opportunity & flags
        summary.update({"positive_opportunities": int(opportunity.sum()),
                        "opportunity_unavailable": int((opportunity & ~finite).sum()),
                        "overlap_hits": int(hits.sum()),
                        "overlap_fraction_all_opportunities": float(hits.sum() / opportunity.sum()) if opportunity.any() else None,
                        "background_flagged_windows": int((flags & ~opportunity).sum()),
                        "background_windows": int((~opportunity).sum())})
        if attributed is not None:
            n = int((opportunity & attributed).sum())
            summary.update({"attributed_opportunity_hits": n,
                            "attributed_fraction_all_opportunities": n / int(opportunity.sum()) if opportunity.any() else None,
                            "attributed_hits_outside_opportunities": int((attributed & ~opportunity).sum()),
                            "background_only_overlap_hits": int((hits & ~attributed).sum())})
    return summary


def union_intervals(intervals):
    merged = []
    for left, right in sorted(intervals):
        if merged and left <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([left, right])
    return merged


def score_arrays(frames, result, origins, synthetic, predecessor_injected, baseline, threshold, bus_threshold, target_id):
    fs = result["frame_scores"]
    eligible = (fs["flags"] & FLAG_ELIGIBLE) != 0
    cross = eligible & (fs["score"] > threshold)
    bf = baseline["frame_scores"]
    base_eligible = (bf["flags"] & FLAG_ELIGIBLE) != 0
    base_cross = base_eligible & (bf["score"] > threshold)
    retained = origins >= 0
    inserted = ~retained
    target = frames["can_id"] == target_id if target_id is not None else np.zeros(len(frames), bool)
    new_successor = np.zeros(len(frames), bool)
    unknown_counterfactual = np.zeros(len(frames), bool)
    unchanged_target_cross = np.zeros(len(frames), bool)
    rows = np.flatnonzero(retained & target)
    old = origins[rows]
    new_successor[rows] = predecessor_injected[rows] & cross[rows] & base_eligible[old] & ~base_cross[old]
    unknown_counterfactual[rows] = predecessor_injected[rows] & cross[rows] & ~base_eligible[old]
    unchanged_target_cross[rows] = cross[rows] & base_cross[old]
    attributed = (inserted & target & cross) | new_successor
    windows = result["windows"]
    bounds = np.array([[w["start_frame"], w["end_frame"]] for w in windows], dtype=np.int64).reshape(-1, 2)
    scores = np.array([np.nan if w["score"] is None else w["score"] for w in windows])
    rates = np.array([bus_rate(frames["timestamp"], a, b) for a, b in bounds])
    opportunity = np.array([bool(synthetic[a:b].any()) for a, b in bounds])
    attributed_window = np.array([bool(attributed[a:b].any()) for a, b in bounds])
    anchors = paired_bounds(origins)
    paired_clean = np.array([max_score(bf["score"], a, b) for a, b, _, _ in anchors])
    paired_case = np.array([max_score(fs["score"], c, d) for _, _, c, d in anchors])
    paired_bus_clean = np.array([bus_rate(baseline["timestamps"], a, b) for a, b, _, _ in anchors])
    paired_bus_case = np.array([bus_rate(frames["timestamp"], c, d) for _, _, c, d in anchors])
    paired_opportunity = np.array([bool(synthetic[c:d].any()) for _, _, c, d in anchors])
    paired_attributed = np.array([bool(attributed[c:d].any()) for _, _, c, d in anchors])
    paired_new_flag = np.isfinite(paired_clean) & (paired_clean <= threshold) & (paired_case > threshold)
    bus_new_flag = np.isfinite(paired_bus_clean) & (paired_bus_clean <= bus_threshold) & (paired_bus_case > bus_threshold)
    arrays = {"frame_scores": fs, "origins": origins, "synthetic": synthetic,
              "predecessor_injected": predecessor_injected, "attributed_crossing": attributed,
              "new_successor_crossing": new_successor, "unknown_counterfactual_crossing": unknown_counterfactual,
              "timestamps": frames["timestamp"], "can_ids": frames["can_id"],
              "native_bounds": bounds, "native_scores": scores, "native_bus_rates": rates,
              "native_opportunity": opportunity, "native_attributed": attributed_window,
              "paired_bounds": anchors, "paired_clean_scores": paired_clean, "paired_case_scores": paired_case,
              "paired_bus_clean_rates": paired_bus_clean, "paired_bus_case_rates": paired_bus_case,
              "paired_opportunity": paired_opportunity, "paired_attributed": paired_attributed,
              "paired_new_flag": paired_new_flag, "paired_bus_new_flag": bus_new_flag}
    summary = {"frames": len(frames), "eligible_frames": int(eligible.sum()), "unavailable_frames": int((~eligible).sum()),
               "frame_crossings": int(cross.sum()), "inserted_frames": int(inserted.sum()),
               "inserted_eligible_frames": int((inserted & eligible).sum()),
               "inserted_unavailable_frames": int((inserted & ~eligible).sum()),
               "inserted_crossings": int((inserted & cross).sum()),
               "affected_retained_target_successors": int((retained & target & predecessor_injected).sum()),
               "clean_target_eligible_frames": int((base_eligible & (bf["can_id"] == target_id)).sum()) if target_id is not None else 0,
               "clean_target_crossing_frames": int((base_cross & (bf["can_id"] == target_id)).sum()) if target_id is not None else 0,
               "new_successor_crossings": int(new_successor.sum()),
               "unknown_counterfactual_crossings": int(unknown_counterfactual.sum()),
               "unchanged_target_crossings": int(unchanged_target_cross.sum()),
               "unrelated_id_crossings": int((cross & ~target).sum()),
               "frame_reason_counts": {name: int(((fs["flags"] & flag) != 0).sum()) for name, flag in [
                   ("first_observation", FLAG_FIRST_OBSERVATION), ("gap_reset_first", FLAG_GAP_RESET_FIRST),
                   ("semantically_excluded", FLAG_SEMANTICALLY_EXCLUDED_ID), ("timestamp_tie", FLAG_TIMESTAMP_TIE),
                   ("unsupported_id", FLAG_UNSUPPORTED_ID)]},
               "fully_covered_native_windows": sum(w["fully_covered"] for w in windows),
               "source_gap_crossing_native_windows": sum(w["crosses_source_gap"] for w in windows),
               "native_timing": summarize_decisions(scores, threshold, opportunity, attributed_window),
               "native_bus_rate": summarize_decisions(rates, bus_threshold, opportunity),
               "paired_timing": summarize_decisions(paired_case, threshold, paired_opportunity, paired_attributed),
               "paired_clean_timing": summarize_decisions(paired_clean, threshold, paired_opportunity),
               "paired_clean_bus_rate": summarize_decisions(paired_bus_clean, bus_threshold, paired_opportunity),
               "paired_case_bus_rate": summarize_decisions(paired_bus_case, bus_threshold, paired_opportunity),
               "paired_clean_finite_nonflagged_opportunities": int((paired_opportunity & np.isfinite(paired_clean) & (paired_clean <= threshold)).sum()),
               "paired_new_flagged_opportunities": int((paired_new_flag & paired_opportunity).sum()),
               "paired_bus_clean_finite_nonflagged_opportunities": int((paired_opportunity & np.isfinite(paired_bus_clean) & (paired_bus_clean <= bus_threshold)).sum()),
               "paired_bus_new_flagged_opportunities": int((bus_new_flag & paired_opportunity).sum()),
               "paired_anchors_with_added_arrivals": int(((anchors[:, 3] - anchors[:, 2]) > (anchors[:, 1] - anchors[:, 0])).sum()),
               "native_unwindowed_tail_rows": len(frames) - int(bounds[-1, 1]) if len(bounds) else len(frames)}
    return arrays, summary


def clean_alert_burden(frames, arrays, threshold, gap_s):
    times = frames["timestamp"]
    elapsed = float(times[-1] - times[0]) if len(times) > 1 else 0.0
    differences = np.diff(times)
    observed = float(differences[differences <= gap_s].sum())
    intervals = [(float(times[a]), float(times[b-1])) for (a, b), v in zip(arrays["native_bounds"], arrays["native_scores"])
                 if np.isfinite(v) and v > threshold]
    merged = union_intervals(intervals)
    gaps = [(float(times[i]), float(times[i+1])) for i in np.flatnonzero(differences > gap_s)]
    occupied = sum(b-a for a,b in merged)
    occupied -= sum(max(0.0, min(b,d)-max(a,c)) for a,b in merged for c,d in gaps)
    return {"elapsed_s": elapsed, "observed_support_s_excluding_gaps": observed,
            "connected_alert_episodes": len(merged), "occupied_alert_s_excluding_gaps": occupied,
            "occupied_fraction_of_observed_support": occupied / observed if observed > 0 else None,
            "episodes_per_observed_hour": len(merged) * 3600 / observed if observed > 0 else None,
            "episode_definition": "union of flagged complete window timestamp spans; no debounce; can bridge gaps; occupancy subtracts source gaps"}


def export_case(directory, arrays, summary):
    directory.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(directory / "scores.npz", **arrays)
    write_json(directory / "summary.json", summary)
    with np.load(directory / "scores.npz", allow_pickle=False) as saved:
        for key, expected in arrays.items():
            actual = saved[key]
            if actual.dtype.names:
                assert actual.tobytes() == expected.tobytes(), key
            else:
                assert np.array_equal(actual, expected, equal_nan=True), key


def accept(config_path, receipt_path):
    initial_code = code_hashes()
    initial_config = sha256(config_path)
    root = Path(__file__).resolve().parents[1]
    suite = unittest.defaultTestLoader.discover(str(root / "tests"), pattern="test_can_synthetic_mechanisms.py")
    def case_ids(group):
        return [item.id() for item in group if isinstance(item, unittest.TestCase)] + [name for item in group if not isinstance(item, unittest.TestCase) for name in case_ids(item)]
    ids = case_ids(suite)
    required = {"test_targets_use_support_exclusion_floor_count_and_numeric_ties",
                "test_schedule_is_deterministic_and_independent_of_target_arrivals",
                "test_removing_additions_exactly_reconstructs_original_and_template",
                "test_originals_precede_additions_at_duplicate_timestamp_ties",
                "test_predecessor_history_resets_for_whole_bus_gap_strictly_above_one_second",
                "test_manual_event_cannot_bridge_source_gap",
                "test_absent_target_is_unavailable_without_replacement",
                "test_payload_changes_only_first_real_byte_in_half_open_event",
                "test_payload_has_exact_detector_invariance_including_unavailable_values",
                "test_paired_bounds_include_only_additions_between_original_anchors",
                "test_finite_nondecreasing_source_order_is_required",
                "test_missing_or_malformed_payload_fields_are_rejected"}
    if not required.issubset({name.rsplit(".", 1)[-1] for name in ids}):
        raise RuntimeError("required fixture case missing from acceptance")
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if not result.wasSuccessful() or result.testsRun == 0 or result.skipped:
        raise RuntimeError("synthetic transform fixture acceptance failed")
    assert not positive_decision(0.5, 0.5)
    saturated = calibrate_threshold([1.0, 1.0], quantile=0.99)
    assert saturated["threshold"] == 1.0 and not positive_decision(1.0, 1.0)
    dtype = [("timestamp", "f8"), ("can_id", "u4"), ("dlc", "u1"), ("payload", "u1", (8,)),
             ("label", "u1"), ("dt_bus", "f4"), ("dt_id", "f4")]
    frames = np.zeros(128, dtype=dtype)
    frames["timestamp"] = np.arange(128) * .01
    frames["can_id"] = 10
    frames["dlc"] = 8
    profile = {"schema_version": 1, "minimum_intervals": 100, "max_source_gap_s": 1.0,
               "ticks_per_second": None, "timestamp_representation": "float_seconds", "excluded_ids": {},
               "ids": {"10": {"supported": True, "interval_count": 1000, "median_interval_s": .01}}}
    baseline = score_capture(frames, profile)
    baseline["timestamps"] = frames["timestamp"]
    frames["label"] = 1
    again = score_capture(frames, profile)
    assert baseline["frame_scores"].tobytes() == again["frame_scores"].tobytes()
    assert baseline["windows"] == again["windows"]
    event = plan_event(frames)
    transform = insert_messages(frames, 10, .01, 4, event)
    scored = score_capture(transform["frames"], profile)
    arrays, summary = score_arrays(transform["frames"], scored, transform["origins"], transform["synthetic"],
                                    transform["predecessor_injected"], baseline, .9, 150, 10)
    assert summary["inserted_frames"] > 0
    assert len(arrays["paired_bounds"]) == len(baseline["windows"])
    assert summary["new_successor_crossings"] == int(arrays["new_successor_crossing"].sum())
    with tempfile.TemporaryDirectory() as tmp:
        export_case(Path(tmp) / "fixture", arrays, summary)
    assert initial_code == code_hashes() and initial_config == sha256(config_path), "implementation changed during acceptance"
    receipt = {"status": "passed", "verified_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
               "transform_fixture_tests": result.testsRun, "fixture_case_ids": ids,
               "failures": len(result.failures), "errors": len(result.errors), "skips": len(result.skipped),
               "additional_assertions": ["strict cutoff equality", "saturated calibration",
               "label-blind scores and windows", "metrics attribution wiring", "paired anchor count", "saved NPZ round-trip"],
               "config_sha256": initial_config, "code_sha256": initial_code,
               "python": platform.python_version(), "numpy": np.__version__, "actual_capture_scoring_performed": False}
    write_json(receipt_path, receipt)


def run(config_path, source_root, receipt_path, output):
    started = time.perf_counter()
    if output.exists():
        raise FileExistsError("output already exists; preserve it and use a fresh directory")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt_hash = sha256(receipt_path)
    assert receipt["status"] == "passed" and receipt["config_sha256"] == sha256(config_path)
    assert receipt["code_sha256"] == code_hashes(), "code changed after fixture acceptance"
    assert config["window_size"] == 64 and config["hop_size"] == 32
    for record in config["inputs"].values():
        assert sha256(source_root / record["path"]) == record["sha256"], record["path"]
    profile_doc = json.loads((source_root / config["inputs"]["profile"]["path"]).read_text(encoding="utf-8"))
    profile = profile_doc["profiles"][config["profile_key"]]
    cutoff_doc = json.loads((source_root / config["inputs"]["threshold"]["path"]).read_text(encoding="utf-8"))
    assert cutoff_doc["all_saved_before_test_labels_and_attack_metadata"] is True
    threshold = cutoff_doc["conditions"][config["threshold_condition"]]["threshold"]
    bus_doc = json.loads((source_root / config["inputs"]["bus_threshold"]["path"]).read_text(encoding="utf-8"))
    bus_threshold = bus_doc["whole_bus_rate_q99_higher"]
    assert threshold == config["threshold"] and bus_threshold == config["bus_threshold"]
    targets = select_targets(profile, config["target_selection"]["count"], config["target_selection"]["minimum_median_s"])
    assert targets == config["target_selection"]["selected"], "target selection changed"
    output.mkdir(parents=True)
    write_json(output / "frozen_config.json", config)
    write_json(output / "fixture_acceptance.json", receipt)
    snapshot_root = Path(__file__).resolve().parents[1]
    for name in receipt["code_sha256"]:
        destination = output / "source_snapshot" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(snapshot_root / name, destination)
    manifest = {"schema_version": 1, "status": "running", "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "source_commit": config["source_commit"], "source_has_existing_uncommitted_work": True,
                "code_sha256": code_hashes(), "config_sha256": sha256(config_path),
                "python": platform.python_version(), "numpy": np.__version__,
                "runtime_scope": "single CPU offline transform, scoring, analysis, verification and writing; no neural training or online acquisition latency",
                "completed_cases": []}
    write_json(output / "manifest.json", manifest)
    summaries = []
    try:
        for capture in config["captures"]:
            for path_key, hash_key in [("prepared_path", "prepared_sha256"), ("raw_path", "raw_sha256")]:
                assert sha256(source_root / capture[path_key]) == capture[hash_key], capture[path_key]
            all_frames = np.load(source_root / capture["prepared_path"], mmap_mode="r", allow_pickle=False)
            assert len(all_frames) == capture["total_prepared_rows"]
            frames = all_frames[capture["clip_start_row"]:capture["clip_end_row"]].copy()
            assert len(frames) == capture["clip_end_row"] - capture["clip_start_row"]
            assert np.all(frames["label"] == 0), "assigned clean prefix contains attack labels"
            before = hashlib.sha256(frames.tobytes()).hexdigest()
            tick = time.perf_counter()
            baseline = score_capture(frames, profile, window_size=config["window_size"], hop_size=config["hop_size"])
            baseline_s = time.perf_counter() - tick
            baseline["timestamps"] = frames["timestamp"]
            event = plan_event(frames, **{k: config["event"][k] for k in
                                        ["onset_fraction", "duration_s", "max_duration_fraction", "gap_s"]})
            control = {"frames": frames, "origins": np.arange(len(frames)), "synthetic": np.zeros(len(frames), bool),
                       "predecessor_injected": np.zeros(len(frames), bool), "metadata": {"status": "applied"}}
            cases = [("control", None, None, control)]
            for target in targets:
                target_id = target["target_id"]
                for multiplier in config["additional_rate_multipliers"]:
                    cases.append(("insertion", target_id, multiplier,
                                  insert_messages(frames, target_id, target["median_interval_s"], multiplier, event)))
                cases.append(("payload", target_id, None, mutate_payload(frames, target_id, event)))
            for mechanism, target_id, multiplier, transformed in cases:
                suffix = "control" if target_id is None else f"{mechanism}-id{target_id}" + (f"-rate{multiplier:g}" if multiplier is not None else "")
                case_id = capture["capture"] + "--" + suffix
                changed = transformed["frames"]
                if transformed["metadata"]["status"] != "applied":
                    summary = {"case_id": case_id, "capture": capture["capture"], "mechanism": mechanism,
                               "target_id": target_id, "rate_multiplier": multiplier, "status": "unavailable",
                               "event": event, "transform": transformed["metadata"]}
                    write_json(output / (case_id + ".unavailable.json"), summary)
                else:
                    if mechanism == "insertion":
                        assert changed[transformed["origins"] >= 0].tobytes() == frames.tobytes()
                    tick = time.perf_counter()
                    scored = baseline if mechanism == "control" else score_capture(changed, profile, window_size=config["window_size"], hop_size=config["hop_size"])
                    scoring_s = baseline_s if mechanism == "control" else time.perf_counter() - tick
                    payload_invariant = None
                    if mechanism == "payload":
                        expected = frames.copy()
                        expected["payload"][transformed["synthetic"], 0] ^= np.uint8(0x80)
                        assert changed.tobytes() == expected.tobytes(), "payload transform changed unexpected fields"
                        actual_changes = np.any(changed["payload"] != frames["payload"], axis=1)
                        assert np.array_equal(actual_changes, transformed["synthetic"])
                        assert scored["frame_scores"].tobytes() == baseline["frame_scores"].tobytes()
                        assert scored["windows"] == baseline["windows"]
                        payload_invariant = True
                    original_positions = np.flatnonzero(transformed["origins"] >= 0)
                    non_target_positions = original_positions[changed["can_id"][original_positions] != target_id] if target_id is not None else original_positions
                    for name in ["can_id", "interval_s", "reference_interval_s", "score", "flags"]:
                        assert np.array_equal(scored["frame_scores"][name][non_target_positions],
                                              baseline["frame_scores"][name][transformed["origins"][non_target_positions]],
                                              equal_nan=True), "non-target timing changed: " + name
                    arrays, summary = score_arrays(changed, scored, transformed["origins"], transformed["synthetic"],
                                                  transformed["predecessor_injected"], baseline, threshold, bus_threshold, target_id)
                    summary.update({"case_id": case_id, "capture": capture["capture"], "mechanism": mechanism,
                                    "target_id": target_id, "rate_multiplier": multiplier, "status": "complete",
                                    "clip_source_sha256": before, "event": event, "transform": transformed["metadata"],
                                    "transformed_frames_sha256": hashlib.sha256(changed.tobytes()).hexdigest(),
                                    "changed_or_added_rows": int(transformed["synthetic"].sum()),
                                    "payload_change_observable_in_input": bool(transformed["synthetic"].any()) if mechanism == "payload" else None,
                                    "non_target_timing_parity": True,
                                    "payload_timing_invariant": payload_invariant, "scoring_wall_s": scoring_s,
                                    "scoring_scope": "offline score_capture CPU, frame and window outputs; excludes transform, analysis and IO"})
                    where = np.flatnonzero(arrays["attributed_crossing"])
                    elapsed = changed["timestamp"] - frames["timestamp"][0]
                    event_where = where[(elapsed[where] >= event["onset_s"]) & (elapsed[where] < event["end_s"])]
                    spillover = where[elapsed[where] >= event["end_s"]]
                    summary["event_has_attributed_crossing"] = bool(len(event_where))
                    summary["attributed_successor_crossings_after_event_end"] = int(len(spillover))
                    summary["first_attributed_crossing_delay_s_recorded_clock"] = float(elapsed[event_where[0]] - event["onset_s"]) if len(event_where) else None
                    if mechanism == "control":
                        summary["clean_alert_burden"] = clean_alert_burden(frames, arrays, threshold, config["event"]["gap_s"])
                    export_case(output / case_id, arrays, summary)
                summaries.append(summary)
                manifest["completed_cases"].append(case_id)
                write_json(output / "manifest.json", manifest)
            assert hashlib.sha256(frames.tobytes()).hexdigest() == before, "input prefix changed"
            print("completed", capture["capture"], flush=True)
        assert len(summaries) == config["expected_case_count"]
        assert sha256(config_path) == receipt["config_sha256"] and sha256(receipt_path) == receipt_hash
        assert code_hashes() == receipt["code_sha256"], "implementation changed during scoring"
        for record in config["inputs"].values():
            assert sha256(source_root / record["path"]) == record["sha256"], record["path"]
        for capture in config["captures"]:
            for path_key, hash_key in [("prepared_path", "prepared_sha256"), ("raw_path", "raw_sha256")]:
                assert sha256(source_root / capture[path_key]) == capture[hash_key], capture[path_key]
        write_json(output / "summary.json", {"scope": config["scope"], "case_count": len(summaries), "cases": summaries})
        manifest.update({"status": "complete", "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                         "total_wall_s": time.perf_counter() - started, "complete_cases": sum(x["status"] == "complete" for x in summaries),
                         "unavailable_cases": sum(x["status"] == "unavailable" for x in summaries)})
        write_json(output / "manifest.json", manifest)
        files = sorted(p for p in output.rglob("*") if p.is_file())
        (output / "checksums.sha256").write_text("".join(sha256(p) + "  " + p.relative_to(output).as_posix() + "\n" for p in files), encoding="utf-8")
        print(json.dumps({"status": "complete", "cases": len(summaries), "wall_s": manifest["total_wall_s"]}), flush=True)
    except BaseException as exc:
        manifest.update({"status": "failed", "error_type": type(exc).__name__, "error": str(exc)})
        write_json(output / "manifest.json", manifest)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--accept-only", action="store_true")
    args = parser.parse_args()
    if args.accept_only:
        accept(args.config, args.receipt)
    else:
        if args.source_root is None or args.out is None:
            parser.error("--source-root and --out are required for scoring")
        run(args.config, args.source_root, args.receipt, args.out)


if __name__ == "__main__":
    main()
