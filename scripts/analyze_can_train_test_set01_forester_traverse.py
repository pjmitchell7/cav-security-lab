"""Score frozen set_01 models on Forester and Traverse CAN captures."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from torch.utils.data import Subset

import numpy as np
import torch

from cavlab.can_data import WindowDataset
from cavlab.can_experiment import _counts, _loader, _score
from cavlab.can_models import build_model


TARGETS = {
    "forester": "2017 Subaru Forester",
    "traverse": "2011 Chevrolet Traverse",
}
COUNT_FIELDS = ("tp", "fp", "tn", "fn")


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


def _mean_sd(values: list[float]) -> dict:
    return {
        "mean": float(np.mean(values)),
        "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
    }


def _sum_counts(rows: list[dict]) -> dict:
    sums = {name: sum(int(row[name]) for row in rows) for name in COUNT_FIELDS}
    tp, fp, tn, fn = (sums[name] for name in COUNT_FIELDS)
    sums.update({
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "fpr": fp / (fp + tn) if fp + tn else None,
    })
    return sums


def _vehicle(capture: str) -> str | None:
    if capture.startswith("forester_"):
        return TARGETS["forester"]
    if capture.startswith("traverse_"):
        return TARGETS["traverse"]
    return None


def _assert_preprocessing(baseline_dir: Path, evaluation_dir: Path) -> dict:
    if not np.array_equal(
        np.load(baseline_dir / "vocabulary.npy", allow_pickle=False),
        np.load(evaluation_dir / "vocabulary.npy", allow_pickle=False),
    ):
        raise ValueError("evaluation vocabulary differs from the Impala-trained vocabulary")
    with np.load(baseline_dir / "scaler.npz", allow_pickle=False) as old:
        with np.load(evaluation_dir / "scaler.npz", allow_pickle=False) as new:
            if not np.array_equal(old["mean"], new["mean"]) or not np.array_equal(old["std"], new["std"]):
                raise ValueError("evaluation scaler differs from the Impala-trained scaler")

    old_meta = _read_json(baseline_dir / "metadata.json")
    new_meta = _read_json(evaluation_dir / "metadata.json")
    new_segments = {(row["capture"], row["split"]): row for row in new_meta["segments"]}
    shared = []
    for row in old_meta["segments"]:
        key = (row["capture"], row["split"])
        new_row = new_segments.get(key)
        if new_row is None:
            raise ValueError("evaluation data is missing baseline segment {}".format(key))
        old_hash = _sha256(baseline_dir / row["file"])
        new_hash = _sha256(evaluation_dir / new_row["file"])
        if old_hash != new_hash:
            raise ValueError("reprepared baseline segment changed: {}".format(key))
        shared.append({"capture": key[0], "split": key[1], "sha256": old_hash})
    return {
        "vocabulary_equal": True,
        "scaler_equal": True,
        "baseline_segments_equal": True,
        "shared_segment_count": len(shared),
        "shared_segments": shared,
    }


def _target_window_indices(dataset: WindowDataset) -> list[int]:
    indices: list[int] = []
    offset = 0
    for (row, _frames), starts in zip(dataset.segments, dataset.window_starts):
        count = len(starts)
        if _vehicle(row["capture"]):
            indices.extend(range(offset, offset + count))
        offset += count
    if not indices:
        raise ValueError("no Forester or Traverse test windows were prepared")
    if offset != len(dataset):
        raise ValueError("test window offsets do not match dataset length")
    return indices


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

    preprocess_evidence = _assert_preprocessing(baseline_data, evaluation_data)
    evaluation_meta = _read_json(evaluation_data / "metadata.json")
    manifest_path = Path("examples/can_train_test_set01_multi_vehicle_manifest.json").resolve()
    manifest = _read_json(manifest_path)
    if _sha256(manifest_path) != evaluation_meta.get("manifest_sha256"):
        raise ValueError("prepared evaluation metadata refers to a different manifest")
    if manifest.get("provenance", {}).get("source_commit") != "2d293b6d0439c9a3d73c2e24b57943f9a6032162":
        raise ValueError("evaluation manifest is not pinned to the reviewed source commit")
    spec_by_capture = {row["id"]: row for row in manifest["captures"]}
    expected_source_hashes = dict(manifest["provenance"].get("selected_source_hashes", {}))
    expected_source_hashes.update(manifest["provenance"].get("additional_selected_source_hashes", {}))
    test_segments = {row["capture"]: row for row in evaluation_meta["segments"]
                     if row.get("split") == "test"}
    target_captures = {name: row for name, row in test_segments.items() if _vehicle(name)}
    expected_captures = {spec["id"] for spec in manifest["captures"] if _vehicle(spec["id"])}
    if set(target_captures) != expected_captures or len(target_captures) != 30:
        raise ValueError("evaluation must contain all 30 test captures for Forester and Traverse")

    capture_metadata = {}
    for name, row in target_captures.items():
        spec = spec_by_capture.get(name)
        if spec is None or spec.get("vehicle") != _vehicle(name):
            raise ValueError("capture-to-vehicle mapping differs from the manifest: {}".format(name))
        expected_hash = expected_source_hashes.get(spec.get("source_path"))
        if not expected_hash or row.get("source_sha256") != expected_hash:
            raise ValueError("pinned source hash differs for {}".format(name))
        frames = np.load(evaluation_data / row["file"], mmap_mode="r", allow_pickle=False)
        if len(frames) != row["rows"] or np.any(frames["label"] > 1):
            raise ValueError("incomplete capture or invalid labels: {}".format(name))
        role = row["role"]
        if role == "benign" and np.any(frames["label"]):
            raise ValueError("attack-free capture contains an attack label: {}".format(name))
        if role == "attack" and not np.any(frames["label"]):
            raise ValueError("attack capture has no positive labels: {}".format(name))
        audit = row.get("timestamp_order_audit", {})
        buffer_s = float(spec["timestamp_reorder_window_s"])
        if audit.get("maximum_lateness_s", 0.0) > buffer_s + 1e-12:
            raise ValueError("timestamp lateness exceeds the declared buffer: {}".format(name))
        duration = float(frames["timestamp"][-1] - frames["timestamp"][0])
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("capture has no positive elapsed duration: {}".format(name))
        capture_metadata[name] = {
            "vehicle": _vehicle(name), "family": row["family"], "role": role,
            "rows": int(row["rows"]), "duration_s": duration,
            "source_path": spec["source_path"], "source_sha256": expected_hash,
            "prepared_segment_sha256": _sha256(evaluation_data / row["file"]),
            "unique_can_ids": int(len(np.unique(frames["can_id"]))),
            "timestamp_order_audit": audit,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    vehicle_rows = []
    family_rows = []
    run_evidence = []
    vocab = np.load(evaluation_data / "vocabulary.npy", allow_pickle=False)
    test_dataset = WindowDataset(evaluation_data, "test", "combined")
    target_indices = _target_window_indices(test_dataset)
    expected_target_windows = sum(max(0, (row["rows"] - 64) // 32 + 1)
                                  for row in target_captures.values())
    if len(target_indices) != expected_target_windows:
        raise ValueError("target window count differs from prepared row metadata")
    target_loader = lambda variant: _loader(
        Subset(WindowDataset(evaluation_data, "test", variant), target_indices), 256, False)

    for item in run_items:
        variant, seed = item["variant"], int(item["seed"])
        run_dir = Path(item["run_dir"]).resolve()
        config = _read_json(run_dir / "config.json")
        if config.get("variant") != variant or int(config.get("seed")) != seed:
            raise ValueError("run identity differs from study ledger: {}".format(run_dir))
        torch.set_num_threads(int(config["num_threads"]))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
                raise ValueError("recomputed Impala calibration scores differ from the saved baseline")
        reproduced = float(np.quantile(cal_scores["score"], 0.99, method="higher"))
        if not math.isclose(threshold, reproduced, rel_tol=1e-6, abs_tol=1e-7):
            raise ValueError("saved threshold is not reproduced by benign Impala calibration")
        cal_fpr = float(np.mean(cal_scores["score"] > threshold))

        scored = _score(model, target_loader(variant), device)
        if len(scored["score"]) != expected_target_windows:
            raise ValueError("model did not score every target window")
        if set(scored["capture"].tolist()) != set(capture_metadata):
            raise ValueError("scored target capture set differs from the verified manifest")
        for capture, details in capture_metadata.items():
            mask = scored["capture"] == capture
            if not np.any(mask):
                raise ValueError("no scored windows for {}".format(capture))
            labels = scored["label"][mask].astype(bool)
            flagged = scored["score"][mask] > threshold
            counts = _counts(labels, flagged)
            expected_role = details["role"]
            if expected_role == "benign" and counts["tp"] + counts["fn"]:
                raise ValueError("attack-free capture produced positive windows: {}".format(capture))
            if expected_role == "attack" and not counts["tp"] + counts["fn"]:
                raise ValueError("attack capture has no positive windows: {}".format(capture))
            rows.append({
                "variant": variant, "seed": seed, "vehicle": details["vehicle"],
                "capture": capture, "role": expected_role, "family": details["family"],
                "windows": len(labels), "positive_windows": counts["tp"] + counts["fn"],
                "negative_windows": counts["fp"] + counts["tn"],
                "tp": counts["tp"], "fp": counts["fp"], "tn": counts["tn"], "fn": counts["fn"],
                "precision": counts["precision"], "recall": counts["recall"],
                "fpr": counts["fpr"], "duration_s": details["duration_s"],
                "threshold": threshold,
            })

        for vehicle in TARGETS.values():
            selected = [row for row in rows if row["variant"] == variant and row["seed"] == seed
                        and row["vehicle"] == vehicle]
            clean = _sum_counts([row for row in selected if row["role"] == "benign"])
            attack = _sum_counts([row for row in selected if row["role"] == "attack"])
            combined = _sum_counts(selected)
            vehicle_rows.append({
                "variant": variant, "seed": seed, "vehicle": vehicle,
                "clean_windows": clean["fp"] + clean["tn"],
                "clean_false_positive_windows": clean["fp"], "clean_fpr": clean["fpr"],
                "attack_capture_windows": sum(row["windows"] for row in selected if row["role"] == "attack"),
                "attack_positive_windows": attack["tp"] + attack["fn"],
                "attack_negative_windows": attack["fp"] + attack["tn"],
                "attack_tp": attack["tp"], "attack_fp": attack["fp"],
                "attack_tn": attack["tn"], "attack_fn": attack["fn"],
                "attack_precision": attack["precision"], "attack_recall": attack["recall"],
                "attack_negative_window_fpr": attack["fpr"],
                "all_test_windows": sum(row["windows"] for row in selected),
                "all_test_precision": combined["precision"],
                "all_test_recall": combined["recall"], "all_test_fpr": combined["fpr"],
                "calibration_fpr": cal_fpr, "threshold": threshold,
            })
            for family in sorted({row["family"] for row in selected if row["role"] == "attack"}):
                family_counts = _sum_counts([row for row in selected
                                             if row["role"] == "attack" and row["family"] == family])
                family_rows.append({
                    "variant": variant, "seed": seed, "vehicle": vehicle, "family": family,
                    "windows": family_counts["tp"] + family_counts["fp"] + family_counts["tn"] + family_counts["fn"],
                    "positive_windows": family_counts["tp"] + family_counts["fn"],
                    "negative_windows": family_counts["fp"] + family_counts["tn"],
                    "tp": family_counts["tp"], "fp": family_counts["fp"],
                    "tn": family_counts["tn"], "fn": family_counts["fn"],
                    "precision": family_counts["precision"], "recall": family_counts["recall"],
                    "negative_window_fpr": family_counts["fpr"],
                    "calibration_fpr": cal_fpr, "threshold": threshold,
                })
        run_evidence.append({
            "variant": variant, "seed": seed,
            "model_sha256": _sha256(run_dir / "model.pt"),
            "calibration_scores_sha256": _sha256(run_dir / "calibration_scores.npz"),
            "threshold": threshold, "calibration_fpr": cal_fpr,
            "calibration_reproduction": "passed",
            "scored_test_windows": len(scored["score"]),
        })
        print("Scored {} seed {}: {:,} Forester/Traverse windows".format(
            variant, seed, len(scored["score"])), flush=True)

    if len(run_evidence) != expected:
        raise ValueError("not all baseline model/seed runs were evaluated")

    vehicle_summary = {}
    for variant in variants:
        vehicle_summary[variant] = {}
        for vehicle in TARGETS.values():
            group = [row for row in vehicle_rows if row["variant"] == variant and row["vehicle"] == vehicle]
            if len(group) != len(seeds):
                raise ValueError("{} {} is missing a seed result".format(variant, vehicle))
            vehicle_summary[variant][vehicle] = {
                metric: _mean_sd([float(row[metric]) for row in group])
                for metric in ("clean_fpr", "attack_negative_window_fpr", "attack_recall",
                               "attack_precision", "all_test_precision", "all_test_recall",
                               "all_test_fpr", "calibration_fpr")
            }
            vehicle_summary[variant][vehicle]["clean_windows"] = group[0]["clean_windows"]
            vehicle_summary[variant][vehicle]["attack_positive_windows"] = group[0]["attack_positive_windows"]
            vehicle_summary[variant][vehicle]["attack_negative_windows"] = group[0]["attack_negative_windows"]

    family_summary = {}
    for variant in variants:
        family_summary[variant] = {}
        for vehicle in TARGETS.values():
            family_summary[variant][vehicle] = {}
            families = sorted({row["family"] for row in family_rows
                               if row["variant"] == variant and row["vehicle"] == vehicle})
            for family in families:
                group = [row for row in family_rows if row["variant"] == variant
                         and row["vehicle"] == vehicle and row["family"] == family]
                family_summary[variant][vehicle][family] = {
                    "recall": _mean_sd([float(row["recall"]) for row in group]),
                    "negative_window_fpr": _mean_sd([float(row["negative_window_fpr"]) for row in group]),
                    "positive_windows": group[0]["positive_windows"],
                    "negative_windows": group[0]["negative_windows"],
                }

    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, data in (("capture_metrics.csv", rows), ("vehicle_metrics.csv", vehicle_rows),
                           ("family_metrics.csv", family_rows)):
        with (output_dir / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    evaluation_segments = {(row["capture"], row["split"]): row
                           for row in evaluation_meta["segments"]}
    extra_specs = [spec for spec in manifest["captures"]
                   if spec.get("source_path") in manifest["provenance"].get(
                       "additional_selected_source_hashes", {})
                   and spec.get("split") == "test"]
    audit_files = []
    for spec in extra_specs:
        row = evaluation_segments.get((spec["id"], "test"))
        if row is None or "timestamp_order_audit" not in row:
            raise ValueError("missing timestamp audit for added capture {}".format(spec["id"]))
        observed = row["timestamp_order_audit"]
        audit_files.append({
            "file": Path(spec["source_path"]).name,
            "capture": spec["id"],
            "rows": int(observed["source_rows"]),
            "adjacent_backsteps": int(observed["adjacent_backsteps"]),
            "largest_adjacent_backstep_ms": float(observed["largest_adjacent_backstep_s"] * 1000),
            "maximum_lateness_ms": float(observed["maximum_lateness_s"] * 1000),
        })
    audit = {
        "files": audit_files,
        "file_count": len(audit_files),
        "total_rows": sum(row["rows"] for row in audit_files),
        "total_adjacent_backsteps": sum(row["adjacent_backsteps"] for row in audit_files),
        "max_lateness_ms": max(row["maximum_lateness_ms"] for row in audit_files),
    }
    result = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "study": str(study_dir), "baseline_data": str(baseline_data),
        "evaluation_data": str(evaluation_data),
        "manifest": str(manifest_path), "manifest_sha256": _sha256(manifest_path),
        "source": {
            "repository": "https://bitbucket.org/brooke-lampe/can-train-and-test",
            "commit": "2d293b6d0439c9a3d73c2e24b57943f9a6032162",
            "record": "https://doi.org/10.11583/DTU.24805533", "license": "CC BY 4.0",
            "vehicle_mappings": manifest["provenance"]["vehicle_mapping"],
            "timestamp_audit": audit,
        },
        "protocol": {
            "weights": "reused from the completed Impala-trained set_01 study",
            "threshold": "reused unchanged; 99th percentile of benign Impala calibration scores",
            "calibration_reproduction": "every saved calibration array and threshold was recomputed",
            "fit_or_calibration_on_target_captures": False,
            "window_frames": evaluation_meta["window"], "hop_frames": evaluation_meta["hop"],
            "target_captures_scored": len(target_captures),
            "target_windows_scored_per_model_seed": expected_target_windows,
            "timestamp_reorder": "the original 10 set_01 captures retain the 1 ms bound; added target captures use a 6 ms bound on every file. A full source-file audit found maximum lateness {:.6f} ms; timestamps are stably sorted within the declared bound.".format(audit["max_lateness_ms"]),
        },
        "verification": {
            **preprocess_evidence,
            "model_seed_run_count": len(run_evidence),
            "all_runs_completed": True,
            "all_target_sources_match_pinned_hashes": True,
            "all_labels_binary_and_roles_valid": True,
            "all_timestamp_audits_within_declared_bound": True,
        },
        "capture_metadata": capture_metadata,
        "model_seed_results": run_evidence,
        "per_capture_results": rows,
        "per_vehicle_results": vehicle_rows,
        "per_family_results": family_rows,
        "summary_by_variant_and_vehicle": vehicle_summary,
        "summary_by_variant_vehicle_family": family_summary,
        "limitations": [
            "This is offline evaluation on labeled recorded CAN, not hardware, CARLA, or vehicle-safety validation.",
            "Each target uses two attack-free files and the source's unknown-vehicle attack files; source metadata does not establish independent trips or collection dates.",
            "Thresholds remain calibrated on benign Impala traffic. Cross-vehicle FPR is reported separately on attack-free captures and negative windows inside attack files.",
            "A window is positive if any of its 64 frames is attack-labeled; adjacent windows overlap by 32 frames and are not independent observations.",
            "Three seeds reuse identical training, calibration, and test captures. Seed variation is initialization sensitivity, not variation across drives or vehicles.",
            "For one Traverse interval file, source timestamp lateness reaches 5.339 ms. Added captures use the documented stable 6 ms bounded reorder; results are sensitive to temporal preprocessing and this rule is not source-clock accuracy.",
            "These results do not show how a live CAN monitor parses, schedules, or responds to frames.",
        ],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    lines = [
        "# Frozen Impala model evaluation on Forester and Traverse CAN captures", "",
        "All values use the saved Impala-trained weights and their original benign Impala calibration thresholds. The baseline fit used 60,342 benign windows; calibration used 20,113 benign windows at the saved 99th-percentile rule. The 15 model/seed runs use five variants and seeds 42, 43, and 44. No Forester or Traverse traffic was used for fitting, scaling, vocabulary construction, or threshold selection.", "",
        "This is recorded-CAN model evaluation, not CARLA, hardware, or vehicle-safety validation. Vehicle mappings follow the pinned dataset repository README and the [dataset record](https://doi.org/10.11583/DTU.24805533). Source metadata does not establish independent trips or collection dates.", "",
        "The Forester set contains 2 attack-free captures (39,258 windows) and 12 attack captures (263,901 windows, 5,161 positive windows). The Traverse set contains 2 attack-free captures (45,725 windows) and 14 attack captures (543,982 windows, 27,560 positive windows). The script scores 892,866 target windows per model/seed.", "",
        "## Results by vehicle", "",
        "Mean ± sample SD across seeds 42, 43, and 44. Clean FPR uses only attack-free target files. Attack-file negative FPR uses normal-labeled windows inside attack captures. Recall uses attack-labeled windows.", "",
        "| Model | Target vehicle | Clean FPR | Attack-file negative FPR | Attack recall | Attack precision | All-test P / R / FPR |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for variant in variants:
        for vehicle in TARGETS.values():
            metrics = vehicle_summary[variant][vehicle]
            lines.append("| {} | {} | {:.2%} ± {:.2%} | {:.2%} ± {:.2%} | {:.2%} ± {:.2%} | {:.2%} ± {:.2%} | {:.2%} / {:.2%} / {:.2%} |".format(
                variant, vehicle,
                metrics["clean_fpr"]["mean"], metrics["clean_fpr"]["sample_sd"],
                metrics["attack_negative_window_fpr"]["mean"], metrics["attack_negative_window_fpr"]["sample_sd"],
                metrics["attack_recall"]["mean"], metrics["attack_recall"]["sample_sd"],
                metrics["attack_precision"]["mean"], metrics["attack_precision"]["sample_sd"],
                metrics["all_test_precision"]["mean"], metrics["all_test_recall"]["mean"],
                metrics["all_test_fpr"]["mean"]))
    lines += ["", "## Attack-family recall", "", "Mean ± sample SD across the three seeds; positive-window counts are shown because families are imbalanced.", ""]
    for vehicle in TARGETS.values():
        lines += ["### {}".format(vehicle), "", "| Model | Family | Positive windows | Recall | Negative-window FPR |", "| --- | --- | ---: | ---: | ---: |"]
        for variant in variants:
            for family, metrics in family_summary[variant][vehicle].items():
                lines.append("| {} | {} | {:,} | {:.2%} ± {:.2%} | {:.2%} ± {:.2%} |".format(
                    variant, family, metrics["positive_windows"],
                    metrics["recall"]["mean"], metrics["recall"]["sample_sd"],
                    metrics["negative_window_fpr"]["mean"], metrics["negative_window_fpr"]["sample_sd"]))
        lines.append("")
    lines += [
        "## Protocol and limits", "",
        "- Original set_01 fit/calibration/test arrays, vocabulary, and scaler were checked against the completed baseline. Each of the 15 frozen model/seed runs reproduced its saved Impala calibration scores and threshold before target scoring.",
        "- The source's unknown-vehicle test captures were scored together with two test-only attack-free files for each target vehicle. The clean captures are not claimed to be independent drives.",
        "- Source timestamps in added captures were audited. Maximum lateness was {:.6f} ms in `set_04_interval-1.csv`; the added files use a stable 6 ms reorder bound. The original ten set_01 files keep their original 1 ms bound.".format(audit["max_lateness_ms"]),
        "- A window is positive if any of 64 frames is attack-labeled; neighboring windows overlap by 32 frames. Counts are therefore window-level and not independent event counts.",
        "- The source labels these as `test_02_unknown_vehicle_known_attack`, but the frozen models were fit only on benign Impala traffic; no target attack examples entered training.",
        "- This does not validate a live CAN monitor, a CARLA integration, physical collision behavior, or vehicle safety. It does not estimate fleet-wide generalization.",
        "", "## Local artifacts", "",
        "`capture_metrics.csv`, `vehicle_metrics.csv`, and `family_metrics.csv` contain the raw per-capture, per-vehicle, and per-family counts. `summary.json` includes run, threshold, source-hash, timestamp-audit, and preprocessing verification evidence.",
        "", "## Reproduction", "",
        "From the repository root, prepare the data into new empty output directories. `--download-missing` fetches selected files from the pinned public source commit; existing files with a hash mismatch are preserved and cause an error.", "",
        "```powershell",
        ".\\.venv-road-gpu\\Scripts\\python.exe -m scripts.prepare_can_train_test_set01_multi_vehicle --manifest examples\\can_train_test_set01_multi_vehicle_manifest.json --out data\\processed\\can-train-test-set01-multi-vehicle-rebuild-v1 --download-missing",
        ".\\.venv-road-gpu\\Scripts\\python.exe -m scripts.analyze_can_train_test_set01_forester_traverse --study runs\\can\\can-train-test-set01-cross-vehicle-v1-retry-20260924\\results --baseline-data data\\processed\\can-train-test-set01-cross-vehicle-v1 --evaluation-data data\\processed\\can-train-test-set01-multi-vehicle-rebuild-v1 --out runs\\reports\\can-train-test-set01-forester-traverse-rebuild-v1",
        "```",
        "",
    ]
    (output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    artifacts = ["summary.md", "capture_metrics.csv", "vehicle_metrics.csv", "family_metrics.csv"]
    result["report_artifacts_sha256"] = {name: _sha256(output_dir / name) for name in artifacts}
    (output_dir / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--baseline-data", type=Path, required=True)
    parser.add_argument("--evaluation-data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.study, args.baseline_data, args.evaluation_data, args.out)
    print("Saved Forester/Traverse evaluation to {}".format(args.out.resolve()))
    for variant, vehicles in result["summary_by_variant_and_vehicle"].items():
        for vehicle, metrics in vehicles.items():
            print("{} / {}: clean FPR {:.2%}; attack recall {:.2%}; attack-negative FPR {:.2%}".format(
                variant, vehicle, metrics["clean_fpr"]["mean"],
                metrics["attack_recall"]["mean"], metrics["attack_negative_window_fpr"]["mean"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
