"""Compare simple CAN signals with the saved AutoHack detector results.

This is an exploratory analysis of a test session already used for model
development. It must not be presented as untouched validation evidence.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


FAMILIES = ("DoS", "Fuzzing", "Replay", "Spoofing", "UDS_Spoofing")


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


def _windows(values: np.ndarray, starts: np.ndarray, width: int) -> np.ndarray:
    prefix = np.empty(len(values) + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(values, dtype=np.int64, out=prefix[1:])
    return prefix[starts + width] - prefix[starts]


def _window_starts(frame_count: int, width: int, hop: int) -> np.ndarray:
    count = max(0, (frame_count - width) // hop + 1)
    return np.arange(count, dtype=np.int64) * hop


def _counts(labels: np.ndarray, flagged: np.ndarray) -> dict:
    labels = np.asarray(labels, dtype=bool)
    flagged = np.asarray(flagged, dtype=bool)
    if labels.shape != flagged.shape:
        raise ValueError("labels and predictions have different shapes")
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


def _frame_labels(sidecar: Path, expected_sha: str, frames: np.ndarray) -> tuple[np.ndarray, dict]:
    if _sha256(sidecar) != expected_sha:
        raise ValueError("test sidecar SHA-256 differs from prepared metadata")
    codes_by_family = {"Normal": 0, **{name: i + 1 for i, name in enumerate(FAMILIES)}}
    codes = np.full(len(frames), -1, dtype=np.int8)
    counts = {name: 0 for name in codes_by_family}
    with gzip.open(sidecar, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = ["c_can_row", "source_csv_row", "timestamp", "arbitration_id_raw",
                    "arbitration_id_hex", "dlc", "payload_hex", "label_raw", "label_family"]
        if reader.fieldnames != required:
            raise ValueError("test sidecar schema differs from its documented columns")
        for index, row in enumerate(reader):
            if index >= len(frames) or int(row["c_can_row"]) != index:
                raise ValueError("test sidecar rows are not contiguous and aligned")
            family = row["label_family"]
            if family not in codes_by_family:
                raise ValueError("unsupported attack family: {}".format(family))
            frame = frames[index]
            if int(row["arbitration_id_hex"], 16) != int(frame["can_id"]):
                raise ValueError("CAN ID differs between sidecar and test frame {}".format(index))
            if not np.isclose(float(row["timestamp"]), float(frame["timestamp"]), rtol=0, atol=1e-7):
                raise ValueError("timestamp differs between sidecar and test frame {}".format(index))
            code = codes_by_family[family]
            codes[index] = code
            counts[family] += 1
            if int(frame["label"]) != int(code != 0):
                raise ValueError("binary label differs from sidecar at frame {}".format(index))
        if len(codes) != len(frames) or np.any(codes < 0):
            raise ValueError("sidecar frame count differs from test array")
    return codes, counts


def _evaluate(name: str, flagged: np.ndarray, labels: np.ndarray,
              family_masks: dict[str, np.ndarray]) -> dict:
    return {
        "name": name,
        "overall": _counts(labels, flagged),
        "family_window_recall": {
            family: (float(np.count_nonzero(flagged & mask) / np.count_nonzero(mask))
                     if np.any(mask) else None)
            for family, mask in family_masks.items()
        },
    }


def analyze(study_dir: Path, output_dir: Path | None = None) -> dict:
    study_dir = study_dir.expanduser().resolve()
    study = _read_json(study_dir / "study.json")
    if study.get("state") != "completed" or len(study.get("runs", [])) != 15:
        raise ValueError("expected a completed five-variant, three-seed study")
    data_dir = Path(study["configuration"]["processed_dir"]).resolve()
    metadata_path = data_dir / "metadata.json"
    metadata = _read_json(metadata_path)
    first_config = _read_json(Path(study["runs"][0]["run_dir"]) / "config.json")
    for filename, expected in first_config["dataset_artifacts_sha256"].items():
        if _sha256(data_dir / filename) != expected:
            raise ValueError("prepared-data hash mismatch: {}".format(filename))

    segment_by_split = {row["split"]: row for row in metadata["segments"]}
    width, hop = int(metadata["window"]), int(metadata["hop"])
    cal = np.load(data_dir / segment_by_split["cal"]["file"], mmap_mode="r", allow_pickle=False)
    test = np.load(data_dir / segment_by_split["test"]["file"], mmap_mode="r", allow_pickle=False)
    sidecar_info = metadata["autohack_import"]["per_frame_label_sidecar"]
    frame_codes, frame_family_counts = _frame_labels(
        data_dir / sidecar_info["file"], sidecar_info["sha256"], test)
    if frame_family_counts != metadata["autohack_import"]["validation"]["test_label_counts"]:
        raise ValueError("sidecar family totals differ from import validation")

    cal_starts = _window_starts(len(cal), width, hop)
    cal_attacks = _windows(cal["label"], cal_starts, width)
    cal_starts = cal_starts[cal_attacks == 0]
    if len(cal_starts) != int(first_config["split_windows"]["cal"]):
        raise ValueError("clean calibration window count differs from the trained protocol")
    test_starts = _window_starts(len(test), width, hop)
    test_attacks = _windows(test["label"], test_starts, width)
    labels = test_attacks > 0
    if len(test_starts) != int(first_config["split_windows"]["test"]):
        raise ValueError("test window count differs from the trained protocol")

    codes_by_family = {name: i + 1 for i, name in enumerate(FAMILIES)}
    family_masks = {
        family: _windows((frame_codes == code).astype(np.int64), test_starts, width) > 0
        for family, code in codes_by_family.items()
    }
    vocabulary = np.load(data_dir / "vocabulary.npy", allow_pickle=False)

    # A fixed novelty rule: alert if any frame uses an ID absent from benign fit.
    cal_unknown = ~np.isin(cal["can_id"], vocabulary)
    test_unknown = ~np.isin(test["can_id"], vocabulary)
    unknown_cal_windows = _windows(cal_unknown, cal_starts, width) > 0
    unknown_test_windows = _windows(test_unknown, test_starts, width) > 0
    unknown_result = _evaluate("unseen_id_any_frame", unknown_test_windows, labels, family_masks)
    unknown_result["calibration_fpr"] = float(np.mean(unknown_cal_windows))
    unknown_result["rule"] = "flag a window if any CAN ID is absent from the benign training vocabulary"

    # A one-sided flood baseline: threshold high 64-frame rates on clean calibration only.
    def frame_rates(frames: np.ndarray, starts: np.ndarray) -> np.ndarray:
        intervals = np.asarray(frames["dt_bus"], dtype=np.float64)
        prefix = np.concatenate(([0.0], np.cumsum(intervals, dtype=np.float64)))
        elapsed = prefix[starts + width] - prefix[starts + 1]
        if np.any(elapsed <= 0) or not np.all(np.isfinite(elapsed)):
            raise ValueError("non-positive or non-finite elapsed time in a window")
        return (width - 1) / elapsed

    cal_rates = frame_rates(cal, cal_starts)
    test_rates = frame_rates(test, test_starts)
    rate_threshold = float(np.quantile(cal_rates, 0.99, method="higher"))
    rate_flags = test_rates > rate_threshold
    rate_result = _evaluate("high_bus_rate", rate_flags, labels, family_masks)
    rate_result.update({
        "calibration_fpr": float(np.mean(cal_rates > rate_threshold)),
        "threshold_frames_per_second": rate_threshold,
        "rule": "flag a window when its 63-interval frame rate exceeds the 99th percentile of clean calibration windows",
    })

    baselines = [unknown_result, rate_result]
    model_summaries = []
    for summary_path in sorted((study_dir / "summaries").glob("*/summary.json")):
        summary = _read_json(summary_path)
        model_summaries.append({
            "variant": summary["variant"],
            "metrics": {
                key: summary["metrics"][key]
                for key in ("aggregate/precision", "aggregate/recall", "aggregate/f1",
                            "aggregate/fpr", "calibration/fpr")
            },
        })
    if len(model_summaries) != 5:
        raise ValueError("expected five completed model summaries")

    result = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "Exploratory baseline diagnosis; this test session has already informed model development.",
        "study_dir": str(study_dir),
        "data_dir": str(data_dir),
        "metadata_sha256": _sha256(metadata_path),
        "test_sidecar_sha256": _sha256(data_dir / sidecar_info["file"]),
        "test_frames": len(test),
        "test_windows": len(test_starts),
        "positive_test_windows": int(np.count_nonzero(labels)),
        "negative_test_windows": int(np.count_nonzero(~labels)),
        "normal_only_test_capture_available": False,
        "vocabulary_size": len(vocabulary),
        "test_unknown_id_windows": int(np.count_nonzero(unknown_test_windows)),
        "negative_test_windows_with_unknown_id": int(np.count_nonzero(unknown_test_windows & ~labels)),
        "frame_family_counts": frame_family_counts,
        "family_window_support": {family: int(np.count_nonzero(mask))
                                  for family, mask in family_masks.items()},
        "baselines": baselines,
        "saved_model_means": model_summaries,
        "limitations": [
            "Window-level test results are exploratory because this session already informed model development.",
            "Windows overlap by 32 frames and can overlap multiple attack families.",
            "The high-rate baseline detects only unusually fast traffic, not slower or payload-only attacks.",
            "There is no normal-only test capture; test FPR uses Normal-labeled windows in the mixed official session.",
            "The CAN-ID radix assumption for digit-only raw source tokens remains unresolved.",
        ],
    }
    if output_dir is None:
        output_dir = study_dir / "autohack-family-results"
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "baseline-diagnostics.json"
    report_path = output_dir / "baseline-diagnostics.md"
    if json_path.exists() or report_path.exists():
        raise FileExistsError("refusing to overwrite baseline diagnostic outputs")
    result["report"] = str(report_path)
    result["json"] = str(json_path)
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    rows = ["# AutoHack simple baseline diagnostics", "",
            "Exploratory analysis only: this test session has already informed model development.",
            "Thresholds for the rate rule come from clean calibration windows; test labels do not set thresholds.", "",
            "| Detector | Precision | Recall | Mixed-test negative-window FPR | Calibration FPR | DoS | Fuzzing | Replay | Spoofing | UDS spoofing |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for baseline in baselines:
        overall = baseline["overall"]
        def pct(value):
            return "—" if value is None else "{:.2f}%".format(100 * value)
        family_cells = [pct(baseline["family_window_recall"][family]) for family in FAMILIES]
        rows.append("| {} | {} | {} | {} | {} | {} |".format(
            baseline["name"], pct(overall["precision"]), pct(overall["recall"]),
            pct(overall["fpr"]), pct(baseline["calibration_fpr"]), " | ".join(family_cells)))
    rows.extend([
        "",
        "The unseen-ID rule alerts when any frame in a window is absent from the benign training vocabulary. The rate rule uses 63 inter-frame intervals to estimate frames per second and alerts above the 99th percentile measured on clean calibration windows.",
        "",
        "DoS and Fuzzing test windows all contain an ID absent from benign training. Such novelty can explain those detections but does not establish that a detector learned attack behavior. UDS spoofing windows contain one attack frame each among 64; average window reconstruction error may dilute sparse events, which remains a hypothesis.",
        "",
        "This dataset is one vehicle, one C-CAN interface, and one official test session. No normal-only test capture exists. The CAN-ID radix assumption for digit-only source tokens also remains unresolved.",
        "",
        "## Saved model comparison means",
        "",
        "| Variant | Precision | Recall | Mixed-test negative-window FPR | F1 | Calibration FPR |",
        "|---|---:|---:|---:|---:|---:|"])
    for model in model_summaries:
        metrics = model["metrics"]
        cells = []
        for key in ("aggregate/precision", "aggregate/recall", "aggregate/fpr", "aggregate/f1", "calibration/fpr"):
            cells.append(pct(metrics[key]["mean"]))
        rows.append("| {} | {} |".format(model["variant"], " | ".join(cells)))
    report_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True, help="completed study directory")
    parser.add_argument("--output", type=Path, help="output directory; defaults to the study's family-results folder")
    args = parser.parse_args()
    result = analyze(args.study, args.output)
    print(json.dumps({key: result[key] for key in (
        "report", "json", "test_frames", "test_windows", "positive_test_windows",
        "negative_test_windows", "test_unknown_id_windows", "negative_test_windows_with_unknown_id")}, indent=2))


if __name__ == "__main__":
    main()
