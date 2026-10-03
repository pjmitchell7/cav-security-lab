"""Add capture-level context to a completed ROAD study's saved scores."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np


COUNTS = ("tp", "fp", "tn", "fn")


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _counts(labels, flags):
    labels = np.asarray(labels, dtype=bool)
    flags = np.asarray(flags, dtype=bool)
    tp = int(np.count_nonzero(labels & flags))
    fp = int(np.count_nonzero(~labels & flags))
    tn = int(np.count_nonzero(~labels & ~flags))
    fn = int(np.count_nonzero(labels & ~flags))
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "fpr": fp / (fp + tn) if fp + tn else None,
    }


def _episodes(starts, ends, flags):
    intervals = sorted((float(start), float(end)) for start, end, flag
                       in zip(starts, ends, flags) if flag)
    count = 0
    previous_end = -math.inf
    for start, end in intervals:
        if start > previous_end:
            count += 1
            previous_end = end
        else:
            previous_end = max(previous_end, end)
    return count


def _capture_report(study: dict, metadata: dict, data_dir: Path) -> tuple[list[dict], list[dict]]:
    segment_rows = {row["capture"]: row for row in metadata["segments"]
                    if row["split"] == "test"}
    timing_rows = {row["capture"]: row for row in metadata["timing_audit"]
                   if row["split"] == "test"}
    detailed = []
    run_summaries = []
    for run in study.get("runs", []):
        if run.get("state") != "completed":
            raise ValueError("study must contain only completed runs")
        run_dir = Path(run["run_dir"])
        score_path = run_dir / "test_scores.npz"
        metrics_path = run_dir / "metrics.json"
        config_path = run_dir / "config.json"
        with np.load(score_path, allow_pickle=False) as data:
            scores = {key: data[key] for key in data.files}
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        expected_threshold = float(metrics["threshold"])
        if not np.array_equal(scores["flagged"], scores["score"] > expected_threshold):
            raise ValueError("saved flags do not agree with the frozen threshold: {}".format(run_dir))
        if (config["dataset_metadata_sha256"] != _hash(data_dir / "metadata.json")
                or config["data_manifest_sha256"] != metadata["manifest_sha256"]):
            raise ValueError("run dataset metadata hash differs from ROAD preparation")
        names = np.asarray(scores["capture"]).astype(str)
        if set(names.tolist()) != set(segment_rows):
            raise ValueError("saved test captures differ from prepared ROAD test captures")
        labels = np.asarray(scores["label"], dtype=bool)
        flags = np.asarray(scores["flagged"], dtype=bool)
        total = _counts(labels, flags)
        for key in COUNTS:
            if total[key] != metrics[key]:
                raise ValueError("capture counts do not sum to the saved aggregate metric: {}".format(key))
        normal_rows = []
        for capture in sorted(set(names.tolist())):
            if capture not in segment_rows:
                raise ValueError("saved test score capture missing from ROAD metadata: {}".format(capture))
            mask = names == capture
            segment = segment_rows[capture]
            timing = timing_rows[capture]
            block = _counts(labels[mask], flags[mask])
            seconds = max(0.0, timing["last_timestamp_s"] - timing["first_timestamp_s"])
            role = segment["role"]
            row = {
                "variant": run["variant"], "seed": int(run["seed"]),
                "capture": capture, "family": segment["family"], "role": role,
                "windows": int(np.count_nonzero(mask)),
                "positive_windows": block["tp"] + block["fn"],
                "negative_windows": block["tn"] + block["fp"],
                **block,
                "negative_population": ("benign ambient holdout" if role == "benign"
                                        else "unlabeled windows in an attack capture"),
                "test_exposure_seconds": seconds if role == "benign" else None,
                "false_alert_episodes": (_episodes(scores["start_s"][mask], scores["end_s"][mask],
                                                    flags[mask]) if role == "benign" else None),
            }
            row["false_alerts_per_hour"] = (
                row["false_alert_episodes"] / (seconds / 3600)
                if role == "benign" and seconds > 0 else None)
            detailed.append(row)
            if role == "benign":
                normal_rows.append(row)
        normal_totals = {key: sum(row[key] for row in normal_rows) for key in COUNTS}
        if normal_totals != {key: metrics["normal_holdout"][key] for key in COUNTS}:
            raise ValueError("per-capture benign counts do not match saved normal_holdout counts")
        normal_fprs = [row["fpr"] for row in normal_rows if row["fpr"] is not None]
        run_summaries.append({
            "variant": run["variant"], "seed": int(run["seed"]),
            "normal_holdout": metrics["normal_holdout"],
            "capture_macro_normal_fpr": mean(normal_fprs) if normal_fprs else None,
            "capture_macro_false_alerts_per_hour": mean(
                [row["false_alerts_per_hour"] for row in normal_rows]) if normal_rows else None,
            "benign_test_captures": len(normal_rows),
            "false_alert_episodes": sum(row["false_alert_episodes"] for row in normal_rows),
            "benign_test_hours": sum(row["test_exposure_seconds"] for row in normal_rows) / 3600,
            "overall_test_fpr": metrics["fpr"],
            "test_scores_sha256": _hash(score_path),
            "metrics_sha256": _hash(metrics_path),
            "source_identity": config.get("source_identity"),
            "device": config.get("device"), "torch_version": config.get("torch_version"),
        })
    return detailed, run_summaries


def _mean_sd(values):
    values = [float(value) for value in values if value is not None]
    return {"mean": mean(values) if values else None,
            "sample_sd": stdev(values) if len(values) > 1 else None,
            "n_seeds": len(values)}


def _summarize(detailed: list[dict], runs: list[dict]) -> dict:
    variants = {}
    for variant in sorted({row["variant"] for row in runs}):
        current = [row for row in runs if row["variant"] == variant]
        captures = {}
        for capture in sorted({row["capture"] for row in detailed
                               if row["variant"] == variant and row["role"] == "benign"}):
            values = [row for row in detailed if row["variant"] == variant
                      and row["capture"] == capture]
            captures[capture] = {
                "fpr": _mean_sd([row["fpr"] for row in values]),
                "false_alert_episodes": _mean_sd([row["false_alert_episodes"] for row in values]),
                "false_alerts_per_hour": _mean_sd([row["false_alerts_per_hour"] for row in values]),
                "negative_windows": values[0]["negative_windows"],
            }
        variants[variant] = {
            "seeds": [row["seed"] for row in current],
            "overall_test_fpr": _mean_sd([row["overall_test_fpr"] for row in current]),
            "pooled_normal_holdout_fpr": _mean_sd(
                [row["normal_holdout"]["fpr"] for row in current]),
            "capture_macro_normal_fpr": _mean_sd(
                [row["capture_macro_normal_fpr"] for row in current]),
            "capture_macro_false_alerts_per_hour": _mean_sd(
                [row["capture_macro_false_alerts_per_hour"] for row in current]),
            "false_alert_episodes": _mean_sd([row["false_alert_episodes"] for row in current]),
            "benign_test_hours_per_seed": _mean_sd([row["benign_test_hours"] for row in current]),
            "benign_captures": captures,
        }
    return {"study_runs": len(runs), "variants": variants,
            "interpretation": "Seed variability reuses the same capture split. The three benign test captures all come from one vehicle; report pooled normal FPR and equal-weight capture-macro FPR separately.",
            "source_script_sha256": _hash(Path(__file__).resolve())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True,
                        help="completed study results directory containing study.json")
    parser.add_argument("--data", type=Path, required=True,
                        help="prepared ROAD dataset used by the study")
    parser.add_argument("--out", type=Path, required=True,
                        help="new output directory for capture-level reports")
    args = parser.parse_args()
    study_dir, data_dir, out_dir = args.study.resolve(), args.data.resolve(), args.out.resolve()
    study = json.loads((study_dir / "study.json").read_text(encoding="utf-8"))
    if study.get("state") != "completed":
        parser.error("study must be completed before capture reporting")
    metadata = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    if (out_dir.exists() or out_dir in study_dir.parents or study_dir in out_dir.parents
            or out_dir in data_dir.parents or data_dir in out_dir.parents):
        parser.error("out must be a new directory outside the study and data")
    detailed, run_summaries = _capture_report(study, metadata, data_dir)
    summary = _summarize(detailed, run_summaries)
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "summary.json").write_text(json.dumps({
        "dataset_metadata_sha256": metadata["manifest_sha256"],
        "study_sha256": _hash(study_dir / "study.json"),
        "summary": summary, "runs": run_summaries,
    }, indent=2) + "\n", encoding="utf-8")
    columns = list(detailed[0]) if detailed else []
    with (out_dir / "capture_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(detailed)
    report = ["# ROAD capture-level benign results", "",
              "Pooled normal-holdout FPR and equal-weight capture-macro FPR are shown separately. Each seed reuses the same captures, and ROAD contains one vehicle. Values are mean across seeds.", "",
              "| Model | Pooled benign FPR | Capture-macro benign FPR | False-alert episodes | Benign test hours per seed |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for variant, values in summary["variants"].items():
        def show(block, scale=1.0, digits=2):
            return "—" if block["mean"] is None else "{:.{digits}f}".format(
                scale * block["mean"], digits=digits)
        def show_percent(block):
            return "—" if block["mean"] is None else "{:.2f}%".format(100 * block["mean"])
        report.append("| {} | {} | {} | {} | {} |".format(
            variant, show_percent(values["pooled_normal_holdout_fpr"]),
            show_percent(values["capture_macro_normal_fpr"]),
            show(values["false_alert_episodes"], 1),
            show(values["benign_test_hours_per_seed"], 1)))
    report.extend(["", "See `capture_metrics.csv` for the per-capture denominators and counts. "
                   "These measures characterize this capture split; they do not establish behavior on another vehicle or driver."])
    (out_dir / "summary.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("Wrote capture-level ROAD report to {}".format(out_dir))


if __name__ == "__main__":
    main()
