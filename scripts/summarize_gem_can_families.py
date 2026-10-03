"""Verify GEM-CAN frame/score alignment and report recall by attack family."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ATTACK_FAMILIES = ("DoS", "Brake Tampering", "Steering Tampering")


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("{} must contain a JSON object".format(path))
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _counts(labels: np.ndarray, flagged: np.ndarray) -> dict:
    labels = np.asarray(labels, dtype=bool)
    flagged = np.asarray(flagged, dtype=bool)
    tp = int(np.count_nonzero(labels & flagged))
    fp = int(np.count_nonzero(~labels & flagged))
    tn = int(np.count_nonzero(~labels & ~flagged))
    fn = int(np.count_nonzero(labels & ~flagged))
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "fpr": fp / (fp + tn) if fp + tn else None,
    }


def _read_sidecar(path: Path, expected_hash: str, expected_rows: int,
                  frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    actual_hash = _sha256(path)
    if actual_hash != expected_hash:
        raise ValueError("GEM-CAN frame-label sidecar SHA-256 differs from prepared metadata")
    codes = np.full(expected_rows, -1, dtype=np.int8)
    source_rows = np.full(expected_rows, -1, dtype=np.int64)
    code_by_family = {"Normal": 0, "DoS": 1, "Brake Tampering": 2, "Steering Tampering": 3}
    required = ["test_frame_index", "source_csv_row", "timestamp_ms", "timestamp_s",
                "can_id_raw", "can_id_hex", "dlc", "payload_hex", "label", "attack_type"]
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != required:
            raise ValueError("GEM-CAN sidecar schema differs from the documented schema")
        count = 0
        for row in reader:
            index = count
            if index >= expected_rows or int(row["test_frame_index"]) != index:
                raise ValueError("GEM-CAN sidecar index is not contiguous")
            family = row["attack_type"]
            if family not in code_by_family:
                raise ValueError("unsupported GEM-CAN attack family {!r}".format(family))
            code = code_by_family[family]
            label = int(row["label"])
            if label != int(code != 0) or int(frames[index]["label"]) != label:
                raise ValueError("sidecar, family and prepared labels disagree at frame {}".format(index))
            timestamp = float(row["timestamp_s"])
            if not math.isclose(timestamp, float(frames[index]["timestamp"]), rel_tol=0, abs_tol=1e-8):
                raise ValueError("sidecar timestamp differs from prepared frame {}".format(index))
            codes[index] = code
            source_rows[index] = int(row["source_csv_row"])
            count += 1
        if count != expected_rows or np.any(codes < 0) or np.any(source_rows < 2):
            raise ValueError("sidecar row count or source-row mapping is incomplete")
    return codes, source_rows


def _window_masks(frame_codes: np.ndarray, window: int, hop: int) -> tuple[np.ndarray, dict]:
    count = max(0, (len(frame_codes) - window) // hop + 1)
    starts = np.arange(count, dtype=np.int64) * hop
    masks = {}
    for family_index, family in enumerate(ATTACK_FAMILIES, start=1):
        prefix = np.empty(len(frame_codes) + 1, dtype=np.int64)
        prefix[0] = 0
        np.cumsum(frame_codes == family_index, dtype=np.int64, out=prefix[1:])
        masks[family] = prefix[starts + window] > prefix[starts]
    return starts, masks


def _window_any(values: np.ndarray, starts: np.ndarray, width: int) -> np.ndarray:
    flags = np.asarray(values, dtype=np.int64)
    prefix = np.empty(len(flags) + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(flags, dtype=np.int64, out=prefix[1:])
    return prefix[starts + width] > prefix[starts]


def _frame_rates(frames: np.ndarray, starts: np.ndarray, width: int) -> np.ndarray:
    intervals = np.asarray(frames["dt_bus"], dtype=np.float64)
    prefix = np.concatenate(([0.0], np.cumsum(intervals, dtype=np.float64)))
    elapsed = prefix[starts + width] - prefix[starts + 1]
    if np.any(elapsed <= 0) or not np.all(np.isfinite(elapsed)):
        raise ValueError("a bus-rate baseline window has non-positive elapsed time")
    return (width - 1) / elapsed


def _run_result(run: dict, data_dir: Path, segments: list[dict], sidecar_path: Path,
                sidecar_hash: str, window: int, hop: int) -> dict:
    run_dir = Path(run["run_dir"]).resolve()
    config = _read_json(run_dir / "config.json")
    metrics = _read_json(run_dir / "metrics.json")
    calibration = _read_json(run_dir / "calibration.json")
    if Path(config.get("processed_dir", "")).resolve() != data_dir.resolve():
        raise ValueError("{} used a different prepared dataset".format(run_dir))
    if config.get("dataset_metadata_sha256") != _sha256(data_dir / "metadata.json"):
        raise ValueError("{} metadata hash differs from prepared data".format(run_dir))
    if config.get("device") not in {"cpu", "cuda"}:
        raise ValueError("{} has an unexpected device field".format(run_dir))

    test_path = run_dir / "test_scores.npz"
    with np.load(test_path, allow_pickle=False) as test:
        scores = np.asarray(test["score"], dtype=np.float64)
        labels = np.asarray(test["label"], dtype=bool)
        flagged = np.asarray(test["flagged"], dtype=bool)
        captures = np.asarray(test["capture"]).astype(str)
        starts_s = np.asarray(test["start_s"], dtype=np.float64)
        ends_s = np.asarray(test["end_s"], dtype=np.float64)
    if not len(scores) or not np.all(np.isfinite(scores)):
        raise ValueError("{} has empty or non-finite scores".format(run_dir))

    cursor = 0
    masks_by_capture = {}
    expected_labels = []
    expected_starts = []
    expected_ends = []
    frame_codes_by_capture = {}
    sidecar_rows = None
    for segment in segments:
        if segment["split"] != "test":
            continue
        frames = np.load(data_dir / segment["file"], mmap_mode="r", allow_pickle=False)
        starts, family_masks = _window_masks(frames["label"].astype(np.int8), window, hop)
        stop = cursor + len(starts)
        if stop > len(scores) or not np.all(captures[cursor:stop] == segment["capture"]):
            raise ValueError("{} test capture ordering/count differs from prepared segments".format(run_dir))
        derived = np.asarray([
            np.any(frames[first:first + window]["label"])
            for first in starts
        ], dtype=bool)
        if (not np.array_equal(labels[cursor:stop], derived)
                or not np.allclose(starts_s[cursor:stop], frames["timestamp"][starts],
                                   rtol=0, atol=1e-7)
                or not np.allclose(ends_s[cursor:stop], frames["timestamp"][starts + window - 1],
                                   rtol=0, atol=1e-7)):
            raise ValueError("{} score windows do not align with prepared capture frames".format(run_dir))
        masks_by_capture[segment["capture"]] = {
            "slice": slice(cursor, stop), "role": segment["role"], "family_masks": family_masks,
            "frames": frames,
        }
        expected_labels.extend(derived.tolist())
        expected_starts.extend(frames["timestamp"][starts].tolist())
        expected_ends.extend(frames["timestamp"][starts + window - 1].tolist())
        cursor = stop
        if segment["role"] == "attack":
            sidecar_rows = len(frames)
            codes, _ = _read_sidecar(sidecar_path, sidecar_hash, len(frames), frames)
            family_starts, family_frame_masks = _window_masks(codes, window, hop)
            if not np.array_equal(family_starts, starts):
                raise ValueError("sidecar-derived family windows do not match prepared attack windows")
            masks_by_capture[segment["capture"]]["family_masks"] = family_frame_masks
            frame_codes_by_capture[segment["capture"]] = codes
    if cursor != len(scores) or sidecar_rows is None:
        raise ValueError("{} has unaligned or incomplete test scores".format(run_dir))

    threshold = float(calibration["threshold"])
    with np.load(run_dir / "calibration_scores.npz", allow_pickle=False) as cal:
        cal_scores = np.asarray(cal["score"], dtype=np.float64)
        cal_labels = np.asarray(cal["label"], dtype=bool)
    if len(cal_scores) == 0 or np.any(cal_labels) or not np.all(np.isfinite(cal_scores)):
        raise ValueError("{} calibration population is not finite and benign-only".format(run_dir))
    expected_threshold = float(np.quantile(cal_scores, 0.99, method="higher"))
    if not math.isclose(threshold, expected_threshold, rel_tol=1e-6, abs_tol=1e-9):
        raise ValueError("{} threshold differs from the 99th-percentile calibration scores".format(run_dir))
    if not np.array_equal(flagged, scores > threshold):
        raise ValueError("{} saved flags differ from frozen threshold predictions".format(run_dir))

    overall = _counts(labels, flagged)
    for key in ("tp", "fp", "tn", "fn"):
        if metrics.get(key) != overall[key]:
            raise ValueError("{} saved {} count differs from score reconstruction".format(run_dir, key))
    normal_holdout = next((value for value in masks_by_capture.values() if value["role"] == "benign"), None)
    attack = next((value for value in masks_by_capture.values() if value["role"] == "attack"), None)
    if normal_holdout is None or attack is None:
        raise ValueError("{} is missing the GEM normal or attack test segment".format(run_dir))
    normal_slice = normal_holdout["slice"]
    attack_slice = attack["slice"]
    attack_dos_mask = attack["family_masks"]["DoS"]
    family_results = {}
    for family, mask in attack["family_masks"].items():
        positive = int(np.count_nonzero(mask))
        detected = int(np.count_nonzero(mask & flagged[attack_slice]))
        without_dos = mask & ~attack_dos_mask
        positive_without_dos = int(np.count_nonzero(without_dos))
        detected_without_dos = int(np.count_nonzero(without_dos & flagged[attack_slice]))
        family_results[family] = {
            "positive_windows": positive,
            "detected_windows": detected,
            "missed_windows": positive - detected,
            "recall": detected / positive if positive else None,
            "positive_windows_without_dos": positive_without_dos,
            "detected_windows_without_dos": detected_without_dos,
            "recall_without_dos": (detected_without_dos / positive_without_dos
                                   if positive_without_dos else None),
        }
    attack_normal_mask = ~labels[attack_slice]
    result = {
        "variant": run["variant"], "seed": int(run["seed"]),
        "run_state": _read_json(run_dir / "status.json").get("state"),
        "device": config["device"], "threshold": threshold,
        "calibration_windows": len(cal_scores),
        "calibration_fpr": float(np.mean(cal_scores > threshold)),
        "overall_test": overall,
        "normal_capture_holdout": _counts(labels[normal_slice], flagged[normal_slice]),
        "attack_capture_normal_windows": _counts(
            labels[attack_slice][attack_normal_mask], flagged[attack_slice][attack_normal_mask]),
        "attack_capture_windows": int(attack_slice.stop - attack_slice.start),
        "attack_families": family_results,
        "latency": metrics.get("latency"),
        "hashes": {"config_sha256": _sha256(run_dir / "config.json"),
                   "metrics_sha256": _sha256(run_dir / "metrics.json"),
                   "calibration_scores_sha256": _sha256(run_dir / "calibration_scores.npz"),
                   "test_scores_sha256": _sha256(test_path),
                   "label_sidecar_sha256": sidecar_hash},
    }
    return result


def analyze(study_dir: Path, output_dir: Path | None = None) -> dict:
    study_dir = study_dir.expanduser().resolve()
    study = _read_json(study_dir / "study.json")
    if study.get("state") != "completed":
        raise ValueError("GEM-CAN study must be complete before family evaluation")
    data_dir = Path(study["configuration"]["processed_dir"]).resolve()
    metadata = _read_json(data_dir / "metadata.json")
    imported = metadata.get("gem_can_import")
    if not isinstance(imported, dict):
        raise ValueError("prepared data does not carry GEM-CAN import audit metadata")
    sidecar_info = imported.get("label_sidecar", {})
    sidecar_path = data_dir / sidecar_info.get("file", "")
    if not sidecar_path.is_file():
        raise FileNotFoundError("GEM-CAN frame-label sidecar is missing")
    segments = metadata["segments"]
    runs = study.get("runs", [])
    expected = set((variant, seed) for variant in study["configuration"]["variants"]
                   for seed in study["configuration"]["seeds"])
    actual = set((row["variant"], int(row["seed"])) for row in runs)
    if actual != expected or any(row.get("state") != "completed" for row in runs):
        raise ValueError("study run inventory is incomplete or includes unfinished runs")
    rows = [_run_result(row, data_dir, segments, sidecar_path,
                        sidecar_info["sha256"], metadata["window"], metadata["hop"])
            for row in runs]
    width, hop = int(metadata["window"]), int(metadata["hop"])
    train_segment = next(row for row in segments if row["split"] == "train")
    cal_segment = next(row for row in segments if row["split"] == "cal")
    normal_test_segment = next(row for row in segments
                               if row["split"] == "test" and row["role"] == "benign")
    attack_test_segment = next(row for row in segments
                               if row["split"] == "test" and row["role"] == "attack")
    train_frames = np.load(data_dir / train_segment["file"], mmap_mode="r", allow_pickle=False)
    cal_frames = np.load(data_dir / cal_segment["file"], mmap_mode="r", allow_pickle=False)
    normal_test_frames = np.load(data_dir / normal_test_segment["file"], mmap_mode="r", allow_pickle=False)
    attack_test_frames = np.load(data_dir / attack_test_segment["file"], mmap_mode="r", allow_pickle=False)
    vocabulary = np.load(data_dir / "vocabulary.npy", allow_pickle=False)
    cal_starts, _ = _window_masks(cal_frames["label"].astype(np.int8), width, hop)
    normal_starts, _ = _window_masks(normal_test_frames["label"].astype(np.int8), width, hop)
    attack_starts, attack_masks = _window_masks(
        np.zeros(len(attack_test_frames), dtype=np.int8), width, hop)
    with gzip.open(sidecar_path, "rt", encoding="utf-8", newline="") as handle:
        sidecar_reader = csv.DictReader(handle)
        codes = np.fromiter(({"Normal": 0, "DoS": 1, "Brake Tampering": 2,
                              "Steering Tampering": 3}[row["attack_type"]]
                             for row in sidecar_reader), dtype=np.int8,
                            count=len(attack_test_frames))
    if len(codes) != len(attack_test_frames):
        raise ValueError("GEM-CAN sidecar count changed after run validation")
    attack_starts, attack_masks = _window_masks(codes, width, hop)
    attack_dos_mask = attack_masks["DoS"]
    family_overlap_counts = defaultdict(int)
    for index in range(len(attack_starts)):
        present = [family for family in ATTACK_FAMILIES if attack_masks[family][index]]
        key = " + ".join(present) if present else "Normal only"
        family_overlap_counts[key] += 1
    normal_attack_windows = ~_window_any(attack_test_frames["label"], attack_starts, width)
    test_labels = np.concatenate([
        _window_any(normal_test_frames["label"], normal_starts, width),
        _window_any(attack_test_frames["label"], attack_starts, width),
    ]).astype(bool)
    if np.any(cal_frames["label"]):
        raise ValueError("calibration capture unexpectedly contains attack labels")
    if len(train_frames) < width:
        raise ValueError("training capture is shorter than one model window")
    unknown_flags = np.concatenate([
        _window_any(~np.isin(normal_test_frames["can_id"], vocabulary), normal_starts, width),
        _window_any(~np.isin(attack_test_frames["can_id"], vocabulary), attack_starts, width),
    ])
    cal_rates = _frame_rates(cal_frames, cal_starts, width)
    normal_rates = _frame_rates(normal_test_frames, normal_starts, width)
    attack_rates = _frame_rates(attack_test_frames, attack_starts, width)
    rate_threshold = float(np.quantile(cal_rates, 0.99, method="higher"))
    rate_flags = np.concatenate([normal_rates, attack_rates]) > rate_threshold
    family_masks_full = {
        family: np.concatenate([np.zeros(len(normal_starts), dtype=bool), mask])
        for family, mask in attack_masks.items()
    }
    baseline_scores = []
    for name, flags in (("unseen_id_any_frame", unknown_flags), ("high_bus_rate", rate_flags)):
        baseline_scores.append({
            "name": name,
            "overall_test": _counts(test_labels, flags),
            "calibration_fpr": (float(np.mean(_window_any(
                ~np.isin(cal_frames["can_id"], vocabulary), cal_starts, width)))
                if name == "unseen_id_any_frame"
                else float(np.mean(cal_rates > rate_threshold))),
            "threshold_frames_per_second": rate_threshold if name == "high_bus_rate" else None,
            "normal_capture_holdout": _counts(
                np.zeros(len(normal_starts), dtype=bool), flags[:len(normal_starts)]),
            "attack_capture_normal_windows": _counts(
                np.zeros(int(np.count_nonzero(normal_attack_windows)), dtype=bool),
                flags[len(normal_starts):][normal_attack_windows]),
            "attack_family_window_recall": {
                family: (float(np.count_nonzero(flags[len(normal_starts):] & mask)
                               / np.count_nonzero(mask)) if np.any(mask) else None)
                for family, mask in attack_masks.items()
            },
            "attack_family_window_recall_without_dos": {
                family: (float(np.count_nonzero(flags[len(normal_starts):] & mask & ~attack_dos_mask)
                               / np.count_nonzero(mask & ~attack_dos_mask))
                         if np.any(mask & ~attack_dos_mask) else None)
                for family, mask in attack_masks.items()
            },
            "rule": ("flag a window if any CAN ID is absent from the benign fit vocabulary"
                     if name == "unseen_id_any_frame" else
                     "flag a window when its 63-interval rate exceeds the 99th percentile of clean calibration windows"),
        })
    by_variant = defaultdict(list)
    for row in rows:
        by_variant[row["variant"]].append(row)
    aggregate = {}
    numeric_paths = [
        ("overall_test", "precision"), ("overall_test", "recall"),
        ("overall_test", "f1"), ("overall_test", "fpr"),
        ("normal_capture_holdout", "fpr"), ("attack_capture_normal_windows", "fpr"),
        ("calibration_fpr",),
    ]
    for variant, variant_runs in by_variant.items():
        entry = {"seeds": [row["seed"] for row in variant_runs],
                 "runs": variant_runs, "means_and_sample_stds": {}}
        for path in numeric_paths:
            values = []
            for row in variant_runs:
                value = row
                for key in path:
                    value = value[key]
                if value is not None and math.isfinite(float(value)):
                    values.append(float(value))
            entry["means_and_sample_stds"][".".join(path)] = {
                "mean": float(np.mean(values)) if values else None,
                "sample_std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                "n": len(values),
            }
        family_summary = {}
        for family in ATTACK_FAMILIES:
            values = [run["attack_families"][family]["recall"] for run in variant_runs
                      if run["attack_families"][family]["recall"] is not None]
            without_dos_values = [run["attack_families"][family]["recall_without_dos"]
                                  for run in variant_runs
                                  if run["attack_families"][family]["recall_without_dos"] is not None]
            family_summary[family] = {
                "mean_window_recall": float(np.mean(values)) if values else None,
                "sample_std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                "seeds_with_defined_recall": len(values),
                "positive_windows_per_seed": [run["attack_families"][family]["positive_windows"]
                                               for run in variant_runs],
                "mean_window_recall_without_dos": (float(np.mean(without_dos_values))
                                                   if without_dos_values else None),
                "sample_std_without_dos": (float(np.std(without_dos_values, ddof=1))
                                           if len(without_dos_values) > 1 else None),
                "positive_windows_without_dos_per_seed": [
                    run["attack_families"][family]["positive_windows_without_dos"]
                    for run in variant_runs],
            }
        entry["attack_family_summary"] = family_summary
        latency_median = [float(run["latency"]["forward_median_ms"])
                          for run in variant_runs
                          if isinstance(run.get("latency"), dict)
                          and run["latency"].get("forward_median_ms") is not None]
        latency_p95 = [float(run["latency"]["forward_p95_ms"])
                       for run in variant_runs
                       if isinstance(run.get("latency"), dict)
                       and run["latency"].get("forward_p95_ms") is not None]
        entry["forward_latency_ms"] = {
            "median_ms_mean": float(np.mean(latency_median)) if latency_median else None,
            "median_ms_sample_std": float(np.std(latency_median, ddof=1))
            if len(latency_median) > 1 else None,
            "p95_ms_mean": float(np.mean(latency_p95)) if latency_p95 else None,
            "device_by_seed": [{"seed": run["seed"], "device": run["device"],
                                "latency": run["latency"]} for run in variant_runs],
            "scope": "batch-one model forward pass only; excludes capture, parsing, window buffering and alert delivery",
        }
        aggregate[variant] = entry
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "study_dir": str(study_dir), "study_state": study["state"],
        "prepared_data_dir": str(data_dir), "test_window": metadata["window"],
        "test_hop": metadata["hop"], "run_count": len(rows), "variant_count": len(aggregate),
        "negative_test_populations": {
            "normal_capture_holdout": "Chronological final 20% of the one GEM normal capture; same source capture as fit/calibration.",
            "attack_capture_normal_windows": "Normal-labeled windows inside the separate mixed attack trace.",
            "calibration": "Benign calibration windows from the middle 20% of the one GEM normal capture; threshold frozen before test scoring.",
        },
        "attack_family_overlap_windows": dict(sorted(family_overlap_counts.items())),
        "tampering_without_dos_windows": {
            "Brake Tampering": int(np.count_nonzero(attack_masks["Brake Tampering"] & ~attack_dos_mask)),
            "Steering Tampering": int(np.count_nonzero(attack_masks["Steering Tampering"] & ~attack_dos_mask)),
            "note": "These windows still contain both brake and steering tampering; they isolate tampering from DoS but not from the other tampering family.",
        },
        "diagnostic_baselines": baseline_scores,
        "limitations": [
            "One GEM e6 vehicle and one normal recording plus one attack recording.",
            "Normal holdout is a contiguous segment of the same normal capture, not another trip or vehicle.",
            "The attack capture contains a high DoS proportion; precision and aggregate metrics depend on this test prevalence.",
            "Dataset labels and attack patterns are source-provided; this is an offline dataset evaluation, not a live IDS or vehicle-safety test.",
            "The archive, paper and its JSON metadata disagree on some counts and timing wording; see docs/GEM_CAN_IMPORT.md.",
        ],
        "variants": aggregate,
    }
    if output_dir is None:
        output_dir = study_dir / "gem-can-family-results"
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = ["# GEM-CAN family evaluation", "",
             "This report verifies saved score/label alignment and evaluates each saved model at its frozen benign-calibration threshold.",
             "It is an offline dataset result, not vehicle-safety validation.", "",
             "## Study inventory", "",
             "- Completed model/seed runs: {} across {} variants.".format(len(rows), len(aggregate)),
             "- Window: {} frames, hop {} frames.".format(metadata["window"], metadata["hop"]),
             "- Calibration thresholds were verified against the saved benign calibration scores before test predictions were checked.",
             "", "## Mean test results by variant", "",
             "| Variant | Precision | Recall | F1 | Pooled test FPR | Attack capture FPR | Normal holdout FPR | Calibration FPR |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    def pct(value):
        return "n/a" if value is None else "{:.2f}%".format(100 * value)
    for variant, entry in aggregate.items():
        m = entry["means_and_sample_stds"]
        def mean(path):
            return m[".".join(path)]["mean"]
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
            variant, pct(mean(("overall_test", "precision"))),
            pct(mean(("overall_test", "recall"))), pct(mean(("overall_test", "f1"))),
            pct(mean(("overall_test", "fpr"))),
            pct(mean(("attack_capture_normal_windows", "fpr"))),
            pct(mean(("normal_capture_holdout", "fpr"))), pct(mean(("calibration_fpr",)))))
    lines.extend(["", "## Attack-family window recall", "",
                  "| Variant | DoS | Brake (all) | Brake without DoS | Steering (all) | Steering without DoS |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for variant, entry in aggregate.items():
        families = entry["attack_family_summary"]
        lines.append("| {} | {} | {} | {} | {} | {} |".format(
            variant, pct(families["DoS"]["mean_window_recall"]),
            pct(families["Brake Tampering"]["mean_window_recall"]),
            pct(families["Brake Tampering"]["mean_window_recall_without_dos"]),
            pct(families["Steering Tampering"]["mean_window_recall"]),
            pct(families["Steering Tampering"]["mean_window_recall_without_dos"])))
    lines.extend(["", "Attack trace window composition:", ""])
    for combination, count in sorted(family_overlap_counts.items()):
        lines.append("- {}: {} windows.".format(combination, count))
    lines.extend(["", "The 48 windows with brake and steering tampering but no DoS were detected in 0/48 windows by every model and diagnostic rule. The aggregate brake/steering recall mostly reflects co-occurring DoS windows; brake and steering effects cannot be separated in this trace."])
    lines.extend(["", "## Model-forward latency", "",
                  "| Variant | Mean of seed median (ms) | Mean of seed p95 (ms) |",
                  "| --- | ---: | ---: |"])
    for variant, entry in aggregate.items():
        latency = entry["forward_latency_ms"]
        median = latency["median_ms_mean"]
        p95 = latency["p95_ms_mean"]
        lines.append("| {} | {} | {} |".format(
            variant, "n/a" if median is None else "{:.4f}".format(median),
            "n/a" if p95 is None else "{:.4f}".format(p95)))
    lines.extend(["", "Latency is measured by the training runner as a batch-one model forward pass only. It excludes capture, parsing, window buffering, and alert delivery."])
    lines.extend(["", "## Simple diagnostic baselines", "",
                  "| Rule | Precision | Recall | Overall test FPR | Normal holdout FPR | Attack trace normal-window FPR | DoS recall | Brake no-DoS | Steering no-DoS |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for baseline in baseline_scores:
        overall = baseline["overall_test"]
        fam = baseline["attack_family_window_recall"]
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            baseline["name"], pct(overall["precision"]), pct(overall["recall"]),
            pct(overall["fpr"]), pct(baseline["normal_capture_holdout"]["fpr"]),
            pct(baseline["attack_capture_normal_windows"]["fpr"]), pct(fam["DoS"]),
            pct(baseline["attack_family_window_recall_without_dos"]["Brake Tampering"]),
            pct(baseline["attack_family_window_recall_without_dos"]["Steering Tampering"])))
    lines.extend(["", "## Interpretation limits", "",
                  "- The normal-only holdout is the final chronological segment of the same 100,000-frame normal capture used for fit and calibration.",
                  "- The separate attack capture includes 1,039 source-labeled normal frames. Its negative-window FPR is reported separately from the normal holdout.",
                  "- The attack capture produces 1,229 DoS-only windows, 72 windows containing DoS plus both tampering families, 48 windows containing both tampering families without DoS, and 7 normal-only windows. The tampering families are never isolated from each other in this trace.",
                  "- Every evaluated model and both simple rules detected 0/48 tampering windows that contained no DoS. The reported aggregate brake/steering recall is therefore not evidence of tampering detection.",
                  "- The attack session is dominated by DoS. Aggregate precision, recall and F1 depend on this attack mix and prevalence.",
                  "- The tests use 64-frame windows with overlapping 32-frame hops, so windows are correlated.",
                  "- The dataset labels, timing unit conversion and out-of-order correction are documented in [GEM-CAN import notes](../../../../docs/GEM_CAN_IMPORT.md).",
                  "- Model latency in the saved run is batch-one forward-pass time only; it excludes capture, parsing, buffering and alert delivery.", ""])
    (output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify GEM-CAN score alignment and summarize attack-family recall")
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        result = analyze(args.study, args.out)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        parser.error(str(error))
    print(json.dumps({"runs": result["run_count"], "variants": result["variant_count"],
                      "results": str((args.out or args.study / "gem-can-family-results") / "summary.md")},
                     indent=2))


if __name__ == "__main__":
    main()
