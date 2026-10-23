"""Score frozen set_01 models on attack-free Silverado captures.

This is a test-only follow-up. It reuses the saved model weights and Impala
calibration thresholds; it does not train, recalibrate, or select on these
Silverado captures.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from cavlab.can_data import WindowDataset
from cavlab.can_experiment import _loader, _merged, _score
from cavlab.can_models import build_model


CAPTURES = ("silverado_benign_3", "silverado_benign_4")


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
        "fpr": fp / (fp + tn) if fp + tn else None,
    }


def _mean_sd(values: list[float]) -> dict:
    return {
        "mean": float(np.mean(values)),
        "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
    }


def _assert_same_preprocessing(baseline_dir: Path, evaluation_dir: Path) -> None:
    if not np.array_equal(
        np.load(baseline_dir / "vocabulary.npy", allow_pickle=False),
        np.load(evaluation_dir / "vocabulary.npy", allow_pickle=False),
    ):
        raise ValueError("evaluation vocabulary differs from the original Impala vocabulary")
    with np.load(baseline_dir / "scaler.npz", allow_pickle=False) as old:
        with np.load(evaluation_dir / "scaler.npz", allow_pickle=False) as new:
            if not np.array_equal(old["mean"], new["mean"]) or not np.array_equal(old["std"], new["std"]):
                raise ValueError("evaluation scaler differs from the original Impala scaler")

    old_meta = _read_json(baseline_dir / "metadata.json")
    new_meta = _read_json(evaluation_dir / "metadata.json")
    new_segments = {
        (row["capture"], row["split"]): row for row in new_meta["segments"]
    }
    for old_row in old_meta["segments"]:
        key = (old_row["capture"], old_row["split"])
        new_row = new_segments.get(key)
        if new_row is None:
            raise ValueError("evaluation data is missing baseline segment {}".format(key))
        if _sha256(baseline_dir / old_row["file"]) != _sha256(evaluation_dir / new_row["file"]):
            raise ValueError("reprepared baseline segment changed: {}".format(key))


def analyze(study_dir: Path, baseline_data: Path, evaluation_data: Path,
            output_dir: Path) -> dict:
    study_dir = study_dir.resolve()
    baseline_data = baseline_data.resolve()
    evaluation_data = evaluation_data.resolve()
    output_dir = output_dir.resolve()
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError("output directory must be new or empty: {}".format(output_dir))

    study = _read_json(study_dir / "study.json")
    if study.get("state") != "completed":
        raise ValueError("baseline study must be completed")
    run_items = study.get("runs", [])
    variants = study["configuration"]["variants"]
    seeds = study["configuration"]["seeds"]
    expected = len(variants) * len(seeds)
    if len(run_items) != expected or any(item.get("state") != "completed" for item in run_items):
        raise ValueError("baseline study does not contain every completed model/seed run")
    _assert_same_preprocessing(baseline_data, evaluation_data)

    evaluation_meta = _read_json(evaluation_data / "metadata.json")
    target_segments = {
        row["capture"]: row for row in evaluation_meta["segments"]
        if row.get("split") == "test" and row.get("capture") in CAPTURES
    }
    if set(target_segments) != set(CAPTURES):
        raise ValueError("both attack-free Silverado test captures must be present")
    durations = {}
    for capture, row in target_segments.items():
        frames = np.load(evaluation_data / row["file"], mmap_mode="r", allow_pickle=False)
        if len(frames) != row["rows"] or np.any(frames["label"]):
            raise ValueError("{} is not a complete attack-free test capture".format(capture))
        durations[capture] = float(frames["timestamp"][-1] - frames["timestamp"][0])
        if not math.isfinite(durations[capture]) or durations[capture] <= 0:
            raise ValueError("{} has no positive elapsed duration".format(capture))

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    run_evidence = []
    for item in run_items:
        variant, seed = item["variant"], int(item["seed"])
        run_dir = Path(item["run_dir"]).resolve()
        config = _read_json(run_dir / "config.json")
        if config.get("variant") != variant or int(config.get("seed")) != seed:
            raise ValueError("run identity differs from study ledger: {}".format(run_dir))
        torch.set_num_threads(int(config["num_threads"]))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        vocab = np.load(evaluation_data / "vocabulary.npy", allow_pickle=False)
        model = build_model(variant, len(vocab))
        model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device, weights_only=True))
        model.to(device)

        calibration = _read_json(run_dir / "calibration.json")
        threshold = float(calibration["threshold"])
        cal_dataset = WindowDataset(evaluation_data, "cal", variant)
        cal_scores = _score(model, _loader(cal_dataset, 256, False), device)
        with np.load(run_dir / "calibration_scores.npz", allow_pickle=False) as saved_cal:
            if np.any(cal_scores["label"]):
                raise ValueError("calibration split contains an attack label")
            if not np.allclose(cal_scores["score"], saved_cal["score"], rtol=1e-5, atol=1e-6):
                raise ValueError("recomputed calibration scores differ from the saved baseline")
        recomputed_threshold = float(np.quantile(cal_scores["score"], 0.99, method="higher"))
        if not math.isclose(threshold, recomputed_threshold, rel_tol=1e-6, abs_tol=1e-7):
            raise ValueError("saved threshold is not reproduced by benign Impala calibration")

        test_dataset = WindowDataset(evaluation_data, "test", variant)
        scored = _score(model, _loader(test_dataset, 256, False), device)
        pooled_counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
        pooled_exposure_s = 0.0
        pooled_episodes = 0
        for capture in CAPTURES:
            mask = scored["capture"] == capture
            if not np.any(mask):
                raise ValueError("no scored windows for {}".format(capture))
            labels = scored["label"][mask].astype(bool)
            flagged = scored["score"][mask] > threshold
            if np.any(labels):
                raise ValueError("{} test windows are not all negative".format(capture))
            counts = _counts(labels, flagged)
            intervals = [
                (float(scored["start_s"][index]), float(scored["end_s"][index]))
                for index in np.flatnonzero(mask & (scored["score"] > threshold))
            ]
            episodes = len(_merged(intervals))
            duration = durations[capture]
            rows.append({
                "variant": variant, "seed": seed, "capture": capture,
                "windows": int(np.count_nonzero(mask)), "duration_s": duration,
                "false_positive_windows": counts["fp"], "true_negative_windows": counts["tn"],
                "window_fpr": counts["fpr"], "false_alert_episodes": episodes,
                "false_alert_episodes_per_hour": episodes / (duration / 3600),
                "threshold": threshold,
            })
            for name, count in counts.items():
                if name in pooled_counts:
                    pooled_counts[name] += count
            pooled_exposure_s += duration
            pooled_episodes += episodes
        run_evidence.append({
            "variant": variant, "seed": seed,
            "model_sha256": _sha256(run_dir / "model.pt"),
            "calibration_score_sha256": _sha256(run_dir / "calibration_scores.npz"),
            "threshold": threshold,
            "calibration_reproduction": "passed",
            "silverado_clean_windows": pooled_counts["fp"] + pooled_counts["tn"],
            "silverado_clean_fpr": pooled_counts["fp"] /
                (pooled_counts["fp"] + pooled_counts["tn"]),
            "silverado_clean_false_alert_episodes": pooled_episodes,
            "silverado_clean_exposure_s": pooled_exposure_s,
            "silverado_clean_false_alert_episodes_per_hour": pooled_episodes /
                (pooled_exposure_s / 3600),
        })

    summaries = {}
    for variant in variants:
        selected = [entry for entry in run_evidence if entry["variant"] == variant]
        if len(selected) != len(seeds):
            raise ValueError("{} is missing a seed result".format(variant))
        summaries[variant] = {
            "seeds": [entry["seed"] for entry in selected],
            "window_fpr": _mean_sd([entry["silverado_clean_fpr"] for entry in selected]),
            "false_alert_episodes_per_hour": _mean_sd([
                entry["silverado_clean_false_alert_episodes_per_hour"] for entry in selected
            ]),
            "false_alert_episodes": _mean_sd([
                float(entry["silverado_clean_false_alert_episodes"]) for entry in selected
            ]),
            "clean_windows": selected[0]["silverado_clean_windows"],
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_meta = _read_json(baseline_data / "metadata.json")
    result = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "study": str(study_dir),
        "baseline_data": str(baseline_data),
        "evaluation_data": str(evaluation_data),
        "evaluation_metadata_sha256": _sha256(evaluation_data / "metadata.json"),
        "baseline_metadata_sha256": _sha256(baseline_data / "metadata.json"),
        "source": {
            "repository": "https://bitbucket.org/brooke-lampe/can-train-and-test",
            "commit": "2d293b6d0439c9a3d73c2e24b57943f9a6032162",
            "license": "CC BY 4.0",
            "capture_role": "set_03/train_01/attack-free-3.csv and attack-free-4.csv",
            "candidate_source_sha256": {
                row["capture"]: row["source_sha256"] for row in target_segments.values()
            },
            "vehicle": "2016 Chevrolet Silverado, based on the source repository's set_03 mapping",
            "session_independence": "distinct source files; source materials do not establish independent drive/date provenance",
        },
        "protocol": {
            "weights": "reused from the completed set_01 study",
            "threshold": "reused unchanged; 99th percentile of benign Impala calibration scores",
            "test_population": "two attack-free Silverado captures, scored separately and pooled",
            "training_or_threshold_tuning_on_candidate_captures": False,
            "calibration_reproduction": "checked against every saved model/seed calibration score array",
            "window_frames": evaluation_meta["window"],
            "hop_frames": evaluation_meta["hop"],
            "timestamps": "stable bounded 1 ms reorder, same declared source-format policy",
        },
        "captures": {
            capture: {
                "rows": target_segments[capture]["rows"],
                "duration_s": durations[capture],
                "unique_ids": None,
                "source_sha256": target_segments[capture]["source_sha256"],
            } for capture in CAPTURES
        },
        "baseline_capture_count": len(baseline_meta["segments"]),
        "model_seed_results": run_evidence,
        "summary_by_variant": summaries,
        "capture_results": rows,
        "limitations": [
            "This is an offline CAN dataset evaluation, not hardware, CARLA, or vehicle-safety validation.",
            "The two clean Silverado files are distinct source captures, but public metadata does not establish distinct trips or collection dates.",
            "False-alert rates describe these roughly 19.5 minutes of recorded traffic, not an operational rate.",
            "Repeated seeds measure initialization variation over the same data, not independent vehicles or drives.",
        ],
    }
    for capture, row in target_segments.items():
        frames = np.load(evaluation_data / row["file"], mmap_mode="r", allow_pickle=False)
        result["captures"][capture]["unique_ids"] = int(len(np.unique(frames["can_id"])))

    with (output_dir / "capture_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    lines = [
        "# Frozen-model evaluation on clean Silverado captures", "",
        "This test-only follow-up reuses every set_01 model checkpoint and its benign Impala calibration threshold. No training or threshold tuning used these Silverado captures.", "",
        "The source labels these files attack-free and maps set_03 to a 2016 Chevrolet Silverado. The two files contain {:,} and {:,} frames ({:.1f} minutes combined). Source metadata does not prove they are separate drives or collection dates.".format(
            target_segments[CAPTURES[0]]["rows"], target_segments[CAPTURES[1]]["rows"],
            sum(durations.values()) / 60),
        "",
        "| Model | Clean Silverado window FPR (mean ± seed SD) | False-alert episodes/hour (mean ± seed SD) |",
        "| --- | ---: | ---: |",
    ]
    for variant in variants:
        summary = summaries[variant]
        lines.append("| {} | {:.2%} ± {:.2%} | {:.1f} ± {:.1f} |".format(
            variant, summary["window_fpr"]["mean"], summary["window_fpr"]["sample_sd"],
            summary["false_alert_episodes_per_hour"]["mean"],
            summary["false_alert_episodes_per_hour"]["sample_sd"]))
    lines += [
        "", "Window FPR is pooled over the two captures for each seed. Episode rates merge overlapping flagged windows within each capture and divide by that capture's elapsed source duration before pooling. Neighboring 64-frame windows overlap by 32 frames. With the ID and combined variants, every window is flagged, so their low episode count means one continuous alarm per capture, not a low false-alarm burden.", "",
        "## Limits", "",
        "- These are saved model forward scores on recorded CAN, not a live monitor, CARLA test, or vehicle-safety result.",
        "- Distinct files do not prove independent drives; the source does not document collection dates/session independence.",
        "- The exposure is only {:.1f} minutes. Treat false-alert rates as descriptive for these captures, not operational estimates.".format(sum(durations.values()) / 60),
        "- Three seeds reuse one fit/calibration split and one pair of clean captures.",
        "", "## Reproduction", "",
        "Run scripts/analyze_can_train_test_set01_silverado_benign.py with the same study, baseline-data, evaluation-data, and output paths used for this report. The script verifies that original prepared segments, vocabulary, scaler, and saved calibration scores match before reporting test results.",
        "",
    ]
    (output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--baseline-data", type=Path, required=True)
    parser.add_argument("--evaluation-data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.study, args.baseline_data, args.evaluation_data, args.out)
    print("Saved clean Silverado evaluation to {}".format(args.out.resolve()))
    for variant, metrics in result["summary_by_variant"].items():
        fpr = metrics["window_fpr"]
        episodes = metrics["false_alert_episodes_per_hour"]
        print("{} FPR {:.2%} ± {:.2%}; false-alert episodes/hour {:.1f} ± {:.1f}".format(
            variant, fpr["mean"], fpr["sample_sd"],
            episodes["mean"], episodes["sample_sd"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
