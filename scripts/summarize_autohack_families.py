"""Validate AutoHack test alignment and summarize detection by attack family."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ATTACK_FAMILIES = ("DoS", "Fuzzing", "Replay", "Spoofing", "UDS_Spoofing")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("{} must contain a JSON object".format(path))
    return value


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


def _load_frame_labels(sidecar: Path, expected_sha256: str, frame_count: int,
                       binary_labels: np.ndarray) -> tuple[np.ndarray, Counter]:
    actual_sha256 = _sha256(sidecar)
    if actual_sha256 != expected_sha256:
        raise ValueError("test label sidecar SHA-256 differs from prepared metadata")
    codes = np.full(frame_count, -1, dtype=np.int8)
    counts = Counter()
    code_by_family = {"Normal": 0}
    code_by_family.update({family: index + 1 for index, family in enumerate(ATTACK_FAMILIES)})
    with gzip.open(sidecar, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        expected_header = [
            "c_can_row", "source_csv_row", "timestamp", "arbitration_id_raw",
            "arbitration_id_hex", "dlc", "payload_hex", "label_raw", "label_family",
        ]
        if reader.fieldnames != expected_header:
            raise ValueError("test label sidecar header differs from its documented schema")
        for index, row in enumerate(reader):
            if index >= frame_count or int(row["c_can_row"]) != index:
                raise ValueError("test label sidecar row order is not contiguous")
            family = row["label_family"]
            if family not in code_by_family:
                raise ValueError("unsupported test label family {!r}".format(family))
            code = code_by_family[family]
            codes[index] = code
            counts[family] += 1
            if int(binary_labels[index]) != int(code != 0):
                raise ValueError("frame labels disagree with the prepared binary labels at row {}".format(index))
        if len(codes) != frame_count or np.any(codes < 0):
            raise ValueError("test label sidecar row count differs from prepared test frames")
    return codes, counts


def _window_family_masks(frame_codes: np.ndarray, window: int, hop: int) -> dict:
    window_count = max(0, (len(frame_codes) - window) // hop + 1)
    starts = np.arange(window_count, dtype=np.int64) * hop
    masks = {}
    for family in ATTACK_FAMILIES:
        family_code = ATTACK_FAMILIES.index(family) + 1
        prefix = np.empty(len(frame_codes) + 1, dtype=np.int64)
        prefix[0] = 0
        np.cumsum(frame_codes == family_code, dtype=np.int64, out=prefix[1:])
        masks[family] = prefix[starts + window] > prefix[starts]
    return starts, masks


def _run_result(run: dict, run_dir: Path, sidecar_hash: str,
                metadata_hash: str, window: int, hop: int,
                frame_codes: np.ndarray, frame_timestamps: np.ndarray,
                family_frame_counts: Counter,
                data_artifact_hashes: dict) -> dict:
    config = _read_json(run_dir / "config.json")
    metrics = _read_json(run_dir / "metrics.json")
    calibration = _read_json(run_dir / "calibration.json")
    if config.get("dataset_metadata_sha256") != metadata_hash:
        raise ValueError("{} used a different prepared metadata file".format(run_dir))
    if config.get("device") != "cuda":
        raise ValueError("{} was not trained on CUDA as requested".format(run_dir))
    if config.get("dataset_artifacts_sha256") != data_artifact_hashes:
        raise ValueError("{} used a different set of prepared data artifacts".format(run_dir))

    test_path = run_dir / "test_scores.npz"
    with np.load(test_path, allow_pickle=False) as test:
        scores = np.asarray(test["score"], dtype=np.float64)
        labels = np.asarray(test["label"], dtype=bool)
        flagged = np.asarray(test["flagged"], dtype=bool)
        starts_s = np.asarray(test["start_s"], dtype=np.float64)
        ends_s = np.asarray(test["end_s"], dtype=np.float64)
    if (not len(scores) or not np.all(np.isfinite(scores))
            or not np.all(np.isfinite(starts_s)) or not np.all(np.isfinite(ends_s))):
        raise ValueError("{} has empty or non-finite test scores".format(run_dir))
    starts, family_masks = _window_family_masks(frame_codes, window, hop)
    if (len(scores) != len(starts) or len(labels) != len(starts)
            or len(flagged) != len(starts) or len(starts_s) != len(starts)
            or len(ends_s) != len(starts)):
        raise ValueError("{} score count does not match the derived window population".format(run_dir))
    if np.any(np.diff(starts_s) < 0):
        raise ValueError("{} test score windows are not in source order".format(run_dir))
    if (not np.allclose(starts_s, frame_timestamps[starts], rtol=0, atol=1e-7)
            or not np.allclose(ends_s, frame_timestamps[starts + window - 1], rtol=0, atol=1e-7)):
        raise ValueError("{} score timestamps do not match the source-frame windows".format(run_dir))

    test_binary = np.zeros(len(frame_codes), dtype=np.int64)
    test_binary[frame_codes != 0] = 1
    prefix = np.empty(len(test_binary) + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(test_binary, dtype=np.int64, out=prefix[1:])
    derived_labels = prefix[starts + window] > prefix[starts]
    if not np.array_equal(labels, derived_labels):
        raise ValueError("{} binary score labels do not align with the frame-label sidecar".format(run_dir))

    threshold = float(calibration["threshold"])
    if not math.isfinite(threshold) or not np.array_equal(flagged, scores > threshold):
        raise ValueError("{} flags do not match the saved frozen threshold".format(run_dir))
    with np.load(run_dir / "calibration_scores.npz", allow_pickle=False) as cal:
        calibration_scores = np.asarray(cal["score"], dtype=np.float64)
        calibration_labels = np.asarray(cal["label"], dtype=bool)
    if np.any(calibration_labels) or not np.all(np.isfinite(calibration_scores)):
        raise ValueError("{} calibration population is not finite and benign-only".format(run_dir))
    expected_threshold = float(np.quantile(calibration_scores, 0.99, method="higher"))
    if not math.isclose(threshold, expected_threshold, rel_tol=1e-6, abs_tol=1e-9):
        raise ValueError("{} threshold does not match the recorded calibration protocol".format(run_dir))

    overall = _counts(labels, flagged)
    for key in ("tp", "fp", "tn", "fn"):
        if metrics[key] != overall[key]:
            raise ValueError("{} saved {} count differs from its predictions".format(run_dir, key))
    family_windows = {}
    for family in ATTACK_FAMILIES:
        mask = family_masks[family]
        support = int(np.count_nonzero(mask))
        detected = int(np.count_nonzero(mask & flagged))
        family_windows[family] = {
            "frames": int(family_frame_counts[family]),
            "positive_windows": support,
            "detected_windows": detected,
            "missed_windows": support - detected,
            "window_recall": detected / support if support else None,
        }

    return {
        "variant": run["variant"], "seed": int(run["seed"]),
        "run_dir": str(run_dir), "run_state": _read_json(run_dir / "status.json").get("state"),
        "device": config["device"], "torch_version": config["torch_version"],
        "threshold": threshold, "calibration_windows": len(calibration_scores),
        "calibration_fpr": float(np.mean(calibration_scores > threshold)),
        "test_windows": len(scores), "overall": overall,
        "negative_test_windows": overall["fp"] + overall["tn"],
        "negative_test_window_population": "Normal-labeled windows inside the official mixed C-CAN test session",
        "normal_only_test_capture_available": False,
        "family_windows": family_windows,
        "reported_metrics_sha256": _sha256(run_dir / "metrics.json"),
        "test_scores_sha256": _sha256(test_path),
        "calibration_scores_sha256": _sha256(run_dir / "calibration_scores.npz"),
        "test_label_sidecar_sha256": sidecar_hash,
        "model_latency": metrics.get("latency"),
    }


def analyze_study(study_dir: Path, output_dir: Path | None = None) -> dict:
    study_dir = study_dir.expanduser().resolve()
    study = _read_json(study_dir / "study.json")
    if study.get("state") != "completed":
        raise ValueError("study must be complete before family evaluation")
    data_dir = Path(study["configuration"]["processed_dir"]).resolve()
    metadata_path = data_dir / "metadata.json"
    metadata = _read_json(metadata_path)
    metadata_hash = _sha256(metadata_path)
    imported = metadata["autohack_import"]
    label_info = imported["per_frame_label_sidecar"]
    sidecar = data_dir / label_info["file"]
    test_segment = next(segment for segment in metadata["segments"] if segment["split"] == "test")
    frames_path = data_dir / test_segment["file"]
    frames = np.load(frames_path, mmap_mode="r", allow_pickle=False)
    frame_codes, family_counts = _load_frame_labels(
        sidecar, label_info["sha256"], len(frames), frames["label"])
    if len(frame_codes) != int(imported["validation"]["frames"]["test"]["total_frames"]):
        raise ValueError("test sidecar and importer metadata frame counts differ")
    expected_frame_counts = imported["validation"]["test_label_counts"]
    if dict(family_counts) != expected_frame_counts:
        raise ValueError("test sidecar family totals differ from import metadata")

    if not study.get("runs"):
        raise ValueError("study has no model runs")
    first_config = _read_json(Path(study["runs"][0]["run_dir"]) / "config.json")
    data_artifact_hashes = first_config.get("dataset_artifacts_sha256")
    if not isinstance(data_artifact_hashes, dict) or not data_artifact_hashes:
        raise ValueError("run config lacks prepared-data artifact hashes")
    for name, digest in data_artifact_hashes.items():
        if Path(name).name != name or _sha256(data_dir / name) != digest:
            raise ValueError("prepared data artifact hash mismatch: {}".format(name))
    if data_artifact_hashes.get(test_segment["file"]) != _sha256(frames_path):
        raise ValueError("test frame array hash differs from the run's data identity")
    if data_artifact_hashes.get("metadata.json") != metadata_hash:
        raise ValueError("run metadata hash differs from the prepared dataset")

    runs = []
    for item in study["runs"]:
        if item.get("state") != "completed":
            raise ValueError("study contains a non-completed run: {} seed {} ({})".format(
                item["variant"], item["seed"], item.get("state")))
        runs.append(_run_result(
            item, Path(item["run_dir"]), label_info["sha256"],
            metadata_hash, int(metadata["window"]), int(metadata["hop"]),
            frame_codes, frames["timestamp"], family_counts, data_artifact_hashes))

    if len(runs) != len(study["configuration"]["variants"]) * len(study["configuration"]["seeds"]):
        raise ValueError("study does not contain the expected number of variant/seed runs")
    summaries = []
    for variant in study["configuration"]["variants"]:
        rows = [row for row in runs if row["variant"] == variant]
        if len(rows) != len(study["configuration"]["seeds"]):
            raise ValueError("{} has an incomplete seed set".format(variant))
        per_family = {}
        for family in ATTACK_FAMILIES:
            recalls = [row["family_windows"][family]["window_recall"] for row in rows]
            defined = [value for value in recalls if value is not None]
            per_family[family] = {
                "mean_window_recall": float(np.mean(defined)) if defined else None,
                "sample_sd_window_recall": float(np.std(defined, ddof=1)) if len(defined) > 1 else None,
                "per_seed_window_recall": recalls,
                "positive_windows_per_seed": [row["family_windows"][family]["positive_windows"] for row in rows],
            }
        summaries.append({
            "variant": variant,
            "overall_window_recall_mean": float(np.mean([row["overall"]["recall"] for row in rows])),
            "overall_window_fpr_mean": float(np.mean([row["overall"]["fpr"] for row in rows])),
            "calibration_fpr_mean": float(np.mean([row["calibration_fpr"] for row in rows])),
            "attack_family_window_recall": per_family,
        })

    result = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "study_dir": str(study_dir),
        "study_state": study["state"],
        "study_configuration": study["configuration"],
        "processed_metadata_sha256": _sha256(metadata_path),
        "test_frame_array_sha256": _sha256(frames_path),
        "test_label_sidecar_sha256": label_info["sha256"],
        "test_frames": len(frame_codes),
        "test_windows": int(max(0, (len(frame_codes) - int(metadata["window"])) // int(metadata["hop"]) + 1)),
        "test_frame_counts_by_family": dict(family_counts),
        "normal_only_test_capture_available": False,
        "protocol_notes": [
            "Per-family recall counts test windows containing at least one frame of that family; overlapping family windows can count for more than one type.",
            "Overall false-positive rate uses Normal-labeled test windows inside the mixed official test session; there is no separate normal-only test capture.",
            "Calibration uses only the benign calibration windows; the official test labels do not set or tune thresholds.",
            "This is one vehicle, one C-CAN bus, and one independent test session. It is not vehicle-safety validation or a live deployment benchmark.",
        ],
        "runs": runs,
        "variant_summaries": summaries,
    }

    if output_dir is None:
        output_dir = study_dir / "autohack-family-results"
    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError("refusing to overwrite family results: {}".format(output_dir))
    output_dir.mkdir(parents=True)
    (output_dir / "family_results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (output_dir / "attack_family_recall.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["variant", "seed", "family", "frames", "positive_windows",
                         "detected_windows", "missed_windows", "window_recall"])
        for row in runs:
            for family in ATTACK_FAMILIES:
                values = row["family_windows"][family]
                writer.writerow([row["variant"], row["seed"], family, values["frames"],
                                 values["positive_windows"], values["detected_windows"],
                                 values["missed_windows"], values["window_recall"]])
    with (output_dir / "summary.md").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# AutoHack C-CAN attack-family results\n\n")
        handle.write("This post-processing validates the row-aligned test labels and reports how often each binary alert model flags windows that overlap each attack type. It does not turn the detector into a multiclass classifier.\n\n")
        handle.write("| Variant | Aggregate recall (mean) | Mixed-test negative-window FPR (mean) | Calibration FPR (mean) | " + " | ".join(ATTACK_FAMILIES) + " |\n")
        handle.write("|---|---:|---:|---:|" + "---:|" * len(ATTACK_FAMILIES) + "\n")
        for row in summaries:
            recalls = [row["attack_family_window_recall"][family]["mean_window_recall"]
                       for family in ATTACK_FAMILIES]
            def show(value):
                return "n/a" if value is None else "{:.4f}".format(value)
            handle.write("| {} | {:.4f} | {:.4f} | {:.4f} | {} |\n".format(
                row["variant"], row["overall_window_recall_mean"], row["overall_window_fpr_mean"],
                row["calibration_fpr_mean"], " | ".join(show(value) for value in recalls)))
        handle.write("\n## Limits\n\n")
        for note in result["protocol_notes"]:
            handle.write("- {}\n".format(note))
    return {"output_dir": str(output_dir), "test_frames": len(frame_codes),
            "test_windows": result["test_windows"], "runs": len(runs),
            "summary": str(output_dir / "summary.md")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True, help="completed CAN study output directory")
    parser.add_argument("--out", type=Path, help="new output directory; defaults inside the study directory")
    args = parser.parse_args()
    print(json.dumps(analyze_study(args.study, args.out), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
