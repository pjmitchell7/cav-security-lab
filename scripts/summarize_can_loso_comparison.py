"""Verify and summarize the multi-vehicle leave-one-vehicle-out CAN study."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from datetime import datetime, timezone
from statistics import mean, stdev

import numpy as np


VARIANTS = ("dense", "sequence", "id", "timing", "combined")
SEEDS = (42, 43, 44)
TARGETS = (
    "2016 Chevrolet Silverado",
    "2017 Subaru Forester",
    "2011 Chevrolet Traverse",
)
OUTPUTS = (
    "config.json", "status.json", "train_loss.json", "model.pt",
    "calibration.json", "calibration_scores.npz", "metrics.json",
    "test_scores.npz", "precision_recall.npz", "per_family_pr.npz",
)


def _read(path: Path) -> dict:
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


def _counts(labels: np.ndarray, flags: np.ndarray) -> dict:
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
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "fpr": fp / (fp + tn) if fp + tn else None,
    }


def _assert_block(saved: dict, actual: dict, label: str) -> None:
    for key in ("tp", "fp", "tn", "fn"):
        if int(saved.get(key, -1)) != actual[key]:
            raise ValueError("saved {} {} count differs from scored windows".format(label, key))
    for key in ("precision", "recall", "f1", "fpr"):
        left, right = saved.get(key), actual[key]
        if left is None or right is None:
            if left is not None or right is not None:
                raise ValueError("saved {} {} differs from scored windows".format(label, key))
        elif not math.isclose(float(left), float(right), rel_tol=1e-7, abs_tol=1e-9):
            raise ValueError("saved {} {} differs from scored windows".format(label, key))


def _verify_dataset(data_dir: Path, manifest: dict, metadata: dict) -> dict:
    specs = {row["id"]: row for row in manifest["captures"]}
    if len(specs) != len(manifest["captures"]):
        raise ValueError("capture IDs are not unique")
    target = manifest["provenance"]["fold_target_vehicle"]
    pinned = manifest["provenance"].get("selected_source_hashes", {})
    target_clean_count = target_attack_count = 0
    for spec in specs.values():
        expected_hash = pinned.get(spec.get("source_path"))
        if not expected_hash or _sha256(Path(spec["path"])) != expected_hash:
            raise ValueError("raw capture differs from its pinned-source hash")
        if spec.get("vehicle") == target and spec.get("role") == "benign":
            target_clean_count += 1
        if spec.get("vehicle") == target and spec.get("role") == "attack":
            target_attack_count += 1
    expected_attacks = {"2016 Chevrolet Silverado": 8,
                        "2017 Subaru Forester": 12,
                        "2011 Chevrolet Traverse": 14}
    if target_clean_count != 2 or target_attack_count != expected_attacks.get(target):
        raise ValueError("target clean/attack capture inventory is incomplete")
    for segment in metadata["segments"]:
        spec = specs.get(segment["capture"])
        if spec is None:
            raise ValueError("prepared segment is absent from its source manifest")
        is_target = spec.get("vehicle") == target
        if is_target and segment["split"] != "test":
            raise ValueError("target vehicle leaked into fit or calibration split")
        if segment["split"] in ("train", "cal"):
            if is_target or spec.get("role") != "benign":
                raise ValueError("fit/calibration contains target or attack traffic")
        if spec.get("role") == "attack" and segment["split"] != "test":
            raise ValueError("attack capture is not test-only")
    return specs


def _expected_split(metadata: dict, data_dir: Path, split: str) -> dict:
    rows = []
    window, hop = int(metadata["window"]), int(metadata["hop"])
    for segment in metadata["segments"]:
        if segment["split"] != split:
            continue
        frames = np.load(data_dir / segment["file"], mmap_mode="r", allow_pickle=False)
        count = max(0, (len(frames) - window) // hop + 1)
        starts = np.arange(count, dtype=np.int64) * hop
        prefix = np.empty(len(frames) + 1, dtype=np.int64)
        prefix[0] = 0
        np.cumsum(frames["label"], dtype=np.int64, out=prefix[1:])
        rows.append({
            "capture": np.full(count, segment["capture"], dtype="U96"),
            "family": np.full(count, segment["family"], dtype="U64"),
            "label": prefix[starts + window] > prefix[starts],
            "start_s": frames["timestamp"][starts].astype(np.float64),
            "end_s": frames["timestamp"][starts + window - 1].astype(np.float64),
        })
    if not rows:
        raise ValueError("prepared fold has no {} windows".format(split))
    return {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}


def _check_scores(scores: dict, expected: dict, flags: np.ndarray, threshold: float,
                  run_dir: Path) -> None:
    if len(scores["score"]) != len(expected["label"]):
        raise ValueError("scored window count is wrong in {}".format(run_dir))
    for key in ("capture", "family", "label"):
        actual = scores[key].astype(str) if key in {"capture", "family"} else scores[key].astype(bool)
        if not np.array_equal(actual, expected[key].astype(str) if key in {"capture", "family"}
                              else expected[key]):
            raise ValueError("saved {} is not row-aligned in {}".format(key, run_dir))
    for key in ("start_s", "end_s"):
        if not np.allclose(scores[key], expected[key], rtol=0, atol=1e-7):
            raise ValueError("saved {} is not row-aligned in {}".format(key, run_dir))
    if not np.array_equal(flags.astype(bool), scores["score"] > threshold):
        raise ValueError("saved alert decisions do not match the frozen threshold")


def _verify_source(study_dir: Path, launcher: dict) -> dict:
    state = launcher.get("state")
    if state == "completed":
        if (launcher.get("child_exit_code") != 0 or launcher.get("launcher_exit_code") != 0
                or launcher.get("source_validity") != "verified_at_boundaries"):
            raise ValueError("study launcher did not complete with a verified source snapshot")
    elif state == "completed_after_recovery":
        recovery = launcher.get("recovery", {})
        original = launcher.get("original_attempt", {})
        if (recovery.get("exit_code") != 0 or not recovery.get("source_snapshot_unchanged")
                or not recovery.get("original_attempt_preserved")
                or launcher.get("source_validity") != "verified_at_boundaries"
                or original.get("state") != "running"):
            raise ValueError("recovered launcher lacks a successful, provenance-preserving recovery record")
    else:
        raise ValueError("study launcher did not reach a verified completion state")
    snapshot = _read(study_dir / "source_manifest.json")
    if not snapshot.get("copy_verified") or not snapshot.get("snapshot_unchanged"):
        raise ValueError("frozen source copy failed its boundary hash checks")
    if not (snapshot.get("original_before_copy") == snapshot.get("original_after_copy")
            == snapshot.get("snapshot_before_run") == snapshot.get("snapshot_after_run")):
        raise ValueError("frozen source hashes disagree")
    return snapshot


def _check_run(run: dict, data_dir: Path, manifest: dict, metadata: dict,
               expected: dict, expected_calibration: dict, specs: dict
               ) -> tuple[dict, list[dict], list[dict], dict]:
    run_dir = Path(run["run_dir"])
    status = _read(run_dir / "status.json")
    config = _read(run_dir / "config.json")
    metrics = _read(run_dir / "metrics.json")
    calibration = _read(run_dir / "calibration.json")
    if run.get("state") != "completed" or status.get("state") != "completed":
        raise ValueError("incomplete run {}".format(run_dir))
    if config.get("variant") != run.get("variant") or int(config.get("seed", -1)) != int(run.get("seed", -2)):
        raise ValueError("run identity differs from study ledger")
    if config.get("dataset_metadata_sha256") != _sha256(data_dir / "metadata.json"):
        raise ValueError("run references a different prepared metadata file")
    protocol = config.get("protocol", {})
    protocol_hash = hashlib.sha256(json.dumps(
        protocol, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")).hexdigest()
    if config.get("protocol_sha256") != protocol_hash:
        raise ValueError("run protocol hash does not match its recorded protocol")
    if protocol.get("calibration") != {"population": "benign calibration windows",
                                       "quantile": 0.99, "method": "higher",
                                       "decision": "score > threshold"}:
        raise ValueError("run does not use the documented benign-only calibration rule")
    if protocol.get("selection") != "fixed final epoch; no selection or threshold tuning on test attacks":
        raise ValueError("run protocol does not freeze model selection before test attacks")
    artifacts = config.get("dataset_artifacts_sha256")
    if not isinstance(artifacts, dict):
        raise ValueError("run config lacks prepared input hashes")
    if not all(name == Path(name).name and len(digest) == 64 for name, digest in artifacts.items()):
        raise ValueError("prepared artifact hash inventory is malformed")
    hashes = {"metadata.json": _sha256(data_dir / "metadata.json"),
              **{name: _sha256(data_dir / name) for name in artifacts if name != "metadata.json"}}
    if artifacts != hashes:
        raise ValueError("prepared input artifacts differ from the run's recorded hashes")

    with np.load(run_dir / "test_scores.npz", allow_pickle=False) as archive:
        scores = {key: archive[key] for key in archive.files}
    threshold = float(calibration["threshold"])
    flags = scores["flagged"].astype(bool)
    _check_scores(scores, expected, flags, threshold, run_dir)
    all_metrics = _counts(expected["label"], flags)
    _assert_block(metrics, all_metrics, "all-test")
    if not math.isclose(float(metrics["threshold"]), threshold, rel_tol=0, abs_tol=1e-12):
        raise ValueError("reported evaluation threshold differs from calibration")

    cal_scores_path = run_dir / "calibration_scores.npz"
    with np.load(cal_scores_path, allow_pickle=False) as archive:
        cal_saved = {key: archive[key] for key in archive.files}
    cal_scores = cal_saved["score"].astype(np.float64)
    cal_labels = cal_saved["label"].astype(bool)
    if len(cal_scores) != len(expected_calibration["label"]):
        raise ValueError("calibration score count is not aligned to prepared windows")
    for key in ("capture", "family", "label"):
        actual = (cal_saved[key].astype(str) if key in {"capture", "family"}
                  else cal_saved[key].astype(bool))
        wanted = (expected_calibration[key].astype(str) if key in {"capture", "family"}
                  else expected_calibration[key])
        if not np.array_equal(actual, wanted):
            raise ValueError("calibration {} is not row-aligned".format(key))
    for key in ("start_s", "end_s"):
        if not np.allclose(cal_saved[key], expected_calibration[key], rtol=0, atol=1e-7):
            raise ValueError("calibration {} is not row-aligned".format(key))
    if len(cal_scores) != config["split_windows"]["cal"] or np.any(cal_labels):
        raise ValueError("calibration artifact is incomplete or includes a positive window")
    reproduced = float(np.quantile(cal_scores, 0.99, method="higher"))
    if not math.isclose(reproduced, threshold, rel_tol=0, abs_tol=1e-7):
        raise ValueError("threshold is not reproduced by benign-only calibration scores")
    calibration_fpr = float(np.mean(cal_scores > threshold))
    if not math.isclose(calibration_fpr, float(metrics["calibration_fpr"]),
                        rel_tol=1e-7, abs_tol=1e-9):
        raise ValueError("saved calibration FPR differs from calibration scores")

    captures = scores["capture"].astype(str)
    labels = expected["label"].astype(bool)
    target = manifest["provenance"]["fold_target_vehicle"]
    target_clean_ids = {key for key, spec in specs.items()
                        if spec.get("vehicle") == target and spec.get("role") == "benign"}
    target_attack_ids = {key for key, spec in specs.items()
                         if spec.get("vehicle") == target and spec.get("role") == "attack"}
    source_clean_ids = {key for key, spec in specs.items()
                        if spec.get("vehicle") != target and spec.get("role") == "benign"}
    target_clean = np.isin(captures, list(target_clean_ids))
    target_attacks = np.isin(captures, list(target_attack_ids))
    source_clean = np.isin(captures, list(source_clean_ids))
    blocks = {
        "target_all": _counts(labels[target_clean | target_attacks], flags[target_clean | target_attacks]),
        "target_clean": _counts(labels[target_clean], flags[target_clean]),
        "target_attack_captures": _counts(labels[target_attacks], flags[target_attacks]),
        "source_normal_holdout": _counts(labels[source_clean], flags[source_clean]),
    }
    if np.any(labels[target_clean]) or np.any(labels[source_clean]):
        raise ValueError("a benign capture contains a positive test window")
    family_rows = []
    for family in sorted({str(spec.get("family", "normal")) for spec in manifest["captures"]
                          if spec.get("vehicle") == target and spec.get("role") == "attack"}):
        ids = {key for key in target_attack_ids if specs[key].get("family") == family}
        mask = np.isin(captures, list(ids))
        block = _counts(labels[mask], flags[mask])
        blocks["family/" + family] = block
        family_rows.append({
            "target_vehicle": target, "variant": run["variant"], "seed": run["seed"],
            "family": family, "captures": len(ids), "windows": int(np.count_nonzero(mask)),
            "positive_windows": block["tp"] + block["fn"],
            **{key: block[key] for key in ("tp", "fp", "tn", "fn", "precision", "recall", "fpr")},
        })

    capture_rows = []
    for capture in sorted(set(captures)):
        spec = specs[capture]
        mask = captures == capture
        block = _counts(labels[mask], flags[mask])
        capture_rows.append({
            "target_vehicle": target, "vehicle": spec.get("vehicle"),
            "capture": capture, "role": spec.get("role"), "family": spec.get("family"),
            "variant": run["variant"], "seed": run["seed"],
            "windows": int(np.count_nonzero(mask)), "positive_windows": block["tp"] + block["fn"],
            **{key: block[key] for key in ("tp", "fp", "tn", "fn", "precision", "recall", "fpr")},
        })

    seed_row = {"target_vehicle": target, "variant": run["variant"], "seed": run["seed"],
                "target_clean_windows": int(np.count_nonzero(target_clean)),
                "target_attack_windows": int(np.count_nonzero(target_attacks)),
                "calibration_windows": len(cal_scores), "threshold": threshold,
                "calibration_fpr": calibration_fpr,
                "forward_median_ms": metrics["latency"]["forward_median_ms"],
                "forward_p95_ms": metrics["latency"]["forward_p95_ms"]}
    for block_name, block in blocks.items():
        for key, value in block.items():
            seed_row[block_name + "_" + key] = value

    output_hashes = {}
    for name in OUTPUTS:
        path = run_dir / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError("missing or empty run artifact {}".format(path))
        output_hashes[name] = {"sha256": _sha256(path), "bytes": path.stat().st_size}
    return seed_row, capture_rows, family_rows, output_hashes


def _mean_sd(rows: list[dict], field: str) -> tuple[float | None, float | None]:
    values = [float(row[field]) for row in rows if row.get(field) is not None]
    return (mean(values), stdev(values) if len(values) > 1 else None) if values else (None, None)


def _csv_read(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _normal_counts(row: dict, clean_report: bool = False) -> dict:
    if clean_report:
        return {"tp": 0, "fp": int(row["false_positive_windows"]),
                "tn": int(row["true_negative_windows"]), "fn": 0,
                "windows": int(row["windows"]), "positive_windows": 0}
    counts = {key: int(row[key]) for key in ("tp", "fp", "tn", "fn")}
    counts["windows"] = int(row["windows"])
    counts["positive_windows"] = int(row["positive_windows"])
    return counts


def _rates(counts: dict) -> dict:
    tp, fp, tn, fn = (counts[key] for key in ("tp", "fp", "tn", "fn"))
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "fpr": fp / (fp + tn) if fp + tn else None,
    }


def _baseline_comparison(repository: Path, root: Path, seed_rows: list[dict],
                         capture_rows: list[dict], family_rows: list[dict]
                         ) -> tuple[list[dict], list[dict]]:
    reports = repository / "runs" / "reports"
    cross_dir = repository / "runs" / "can" / "can-train-test-set01-cross-vehicle-v1-retry-20260924" / "results"
    cross_summary = _read(reports / "can-train-test-set01-cross-vehicle-v1-retry-20260924" / "summary.json")
    cross_study = _read(cross_dir / "study.json")
    if cross_study.get("state") != "completed" or len(cross_study.get("runs", [])) != 15:
        raise ValueError("saved Impala-only baseline study is incomplete")
    baseline_runs = {(row["variant"], int(row["seed"])): row for row in cross_summary["runs"]}
    if len(baseline_runs) != 15:
        raise ValueError("saved Impala-only baseline summary lacks all model/seed runs")
    for key, row in baseline_runs.items():
        run_dir = Path(row["run_dir"])
        for filename, field in (("model.pt", "model_sha256"),
                                ("metrics.json", "metrics_sha256"),
                                ("test_scores.npz", "test_scores_sha256")):
            if _sha256(run_dir / filename) != row[field]:
                raise ValueError("saved Impala-only baseline {} hash changed".format(filename))

    silver_clean_dir = reports / "can-train-test-set01-silverado-clean-v1"
    forester_dir = reports / "can-train-test-set01-forester-traverse-v1"
    silver_summary = _read(silver_clean_dir / "summary.json")
    forester_summary = _read(forester_dir / "summary.json")
    for result_summary in (silver_summary, forester_summary):
        identities = {(row["variant"], int(row["seed"])): row
                      for row in result_summary.get("model_seed_results", [])}
        if set(identities) != set(baseline_runs):
            raise ValueError("a saved baseline extension is missing model/seed records")
        for key, row in identities.items():
            if row.get("model_sha256") != baseline_runs[key].get("model_sha256"):
                raise ValueError("baseline extension used a different saved model")
            if (row.get("calibration_reproduction") != "passed"
                    or not math.isclose(float(row.get("threshold", float("nan"))),
                                        float(baseline_runs[key]["threshold"]),
                                        rel_tol=0, abs_tol=1e-7)):
                raise ValueError("baseline extension did not reproduce the original threshold")
    for name, digest in forester_summary.get("report_artifacts_sha256", {}).items():
        if _sha256(forester_dir / name) != digest:
            raise ValueError("saved Forester/Traverse baseline report hash changed")

    baseline_capture: dict[tuple[str, str, int], dict] = {}
    baseline_family: dict[tuple[str, str, int, str], dict] = {}
    cross_rows = _csv_read(reports / "can-train-test-set01-cross-vehicle-v1-retry-20260924" / "capture_metrics.csv")
    silver_clean_rows = _csv_read(silver_clean_dir / "capture_metrics.csv")
    ft_rows = _csv_read(forester_dir / "capture_metrics.csv")
    target_specs = {}
    for target in TARGETS:
        fold_root = root / target.split()[0].lower()
        manifest = _read(fold_root / "manifest.json")
        target_specs[target] = {row["id"]: row for row in manifest["captures"]
                                if row.get("vehicle") == target}
    for target in TARGETS:
        if target == "2016 Chevrolet Silverado":
            selected = [row for row in cross_rows if row["capture"].startswith("silverado_")
                        and row["role"] == "attack"]
            normalized = [(row, False) for row in selected]
            normalized.extend((row, True) for row in silver_clean_rows)
        else:
            normalized = [(row, False) for row in ft_rows if row.get("vehicle") == target]
        records = {}
        for row, clean_report in normalized:
            key = (row["variant"], int(row["seed"]), row["capture"])
            record = _normal_counts(row, clean_report)
            if key in records:
                raise ValueError("duplicate baseline capture metrics for {}".format(key))
            records[key] = record
            spec = target_specs[target].get(row["capture"])
            if spec is None:
                raise ValueError("baseline contains a target capture absent from new fold: {}".format(key))
            if clean_report and spec.get("role") != "benign":
                raise ValueError("Silverado clean report capture role does not match the fold")
        wanted_captures = set(target_specs[target])
        for variant in VARIANTS:
            for seed in SEEDS:
                rows = [capture_rows_i for capture_rows_i in capture_rows
                        if capture_rows_i["target_vehicle"] == target
                        and capture_rows_i["capture"] in wanted_captures
                        and capture_rows_i["variant"] == variant
                        and int(capture_rows_i["seed"]) == seed]
                new_by_capture = {row["capture"]: row for row in rows}
                if set(new_by_capture) != wanted_captures:
                    raise ValueError("new scored windows lack target captures for {}".format(target))
                if {key[2] for key in records if key[:2] == (variant, seed)} != wanted_captures:
                    raise ValueError("saved baseline lacks the same target capture cohort")
                for capture in sorted(wanted_captures):
                    old = records[(variant, seed, capture)]
                    new = new_by_capture[capture]
                    if (old["windows"], old["positive_windows"]) != (
                            int(new["windows"]), int(new["positive_windows"])):
                        raise ValueError("baseline/new input windows differ for {}".format(capture))
                    spec = target_specs[target][capture]
                    family_key = (target, variant, seed, str(spec.get("family", "normal")))
                    entry = baseline_family.setdefault(family_key, {"tp": 0, "fp": 0, "tn": 0, "fn": 0,
                                                                      "windows": 0, "positive_windows": 0})
                    for count in ("tp", "fp", "tn", "fn", "windows", "positive_windows"):
                        entry[count] += old[count]

        for variant in VARIANTS:
            for seed in SEEDS:
                chosen = [records[(variant, seed, capture)] for capture in wanted_captures]
                totals = {field: sum(row[field] for row in chosen)
                          for field in ("tp", "fp", "tn", "fn", "windows", "positive_windows")}
                clean = [records[(variant, seed, capture)] for capture in wanted_captures
                         if target_specs[target][capture].get("role") == "benign"]
                attacks = [records[(variant, seed, capture)] for capture in wanted_captures
                           if target_specs[target][capture].get("role") == "attack"]
                def sum_counts(group):
                    return {field: sum(row[field] for row in group)
                            for field in ("tp", "fp", "tn", "fn")}
                base_blocks = {"target_all": _rates(totals),
                               "target_clean": _rates(sum_counts(clean)),
                               "target_attack_captures": _rates(sum_counts(attacks))}
                base_row = {"target_vehicle": target, "variant": variant, "seed": seed,
                            "target_clean_windows": sum(row["windows"] for row in clean),
                            "target_attack_windows": sum(row["windows"] for row in attacks)}
                for block_name, block in base_blocks.items():
                    for metric, value in block.items():
                        base_row[block_name + "_" + metric] = value
                baseline_capture[(target, variant, seed)] = base_row

    comparison_rows = []
    for row in seed_rows:
        target, variant, seed = row["target_vehicle"], row["variant"], int(row["seed"])
        baseline = baseline_capture[(target, variant, seed)]
        comparison = {"target_vehicle": target, "variant": variant, "seed": seed,
                      "baseline_model": "Impala-only, original frozen threshold",
                      "new_model": "three-vehicle benign training, target excluded"}
        for block in ("target_all", "target_clean", "target_attack_captures"):
            metrics = ("precision", "recall", "fpr")
            for metric in metrics:
                old = baseline.get(block + "_" + metric)
                new = row.get(block + "_" + metric)
                comparison[block + "_baseline_" + metric] = old
                comparison[block + "_multi_vehicle_" + metric] = new
                comparison[block + "_change_" + metric] = (
                    float(new) - float(old) if new is not None and old is not None else None)
        comparison_rows.append(comparison)

    baseline_family_rows = [
        {"target_vehicle": target, "variant": variant, "seed": seed, "family": family,
         **_rates(counts), "windows": counts["windows"],
         "positive_windows": counts["positive_windows"]}
        for (target, variant, seed, family), counts in baseline_family.items()
        if any(spec.get("vehicle") == target and spec.get("role") == "attack"
               and spec.get("family") == family
               for spec in target_specs[target].values())
    ]
    return comparison_rows, baseline_family_rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    columns = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarize(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    if output.exists():
        raise ValueError("report output must be a new directory")
    orchestrator = _read(root / "orchestrator.json")
    if orchestrator.get("state") != "completed" or len(orchestrator.get("folds", [])) != len(TARGETS):
        raise ValueError("orchestrator must have completed all three target-vehicle folds")
    if [row.get("target_vehicle") for row in orchestrator["folds"]] != list(TARGETS):
        raise ValueError("fold inventory or order differs from the fixed comparison")
    seed_rows, capture_rows, family_rows, inventories = [], [], [], {}
    completed_runs = completed_summaries = 0
    for fold_row in orchestrator["folds"]:
        if fold_row.get("state") != "completed" or fold_row.get("launcher_exit_code") != 0:
            raise ValueError("fold did not complete cleanly: {}".format(fold_row.get("target_vehicle")))
        fold_root = root / fold_row["target_vehicle"].split()[0].lower()
        manifest_path, data_dir = fold_root / "manifest.json", fold_root / "prepared"
        manifest, metadata = _read(manifest_path), _read(data_dir / "metadata.json")
        preparation = _read(fold_root / "preparation.json")
        if preparation.get("manifest_sha256") != _sha256(manifest_path):
            raise ValueError("fold preparation record does not match manifest")
        if preparation.get("metadata_sha256") != _sha256(data_dir / "metadata.json"):
            raise ValueError("fold preparation record does not match metadata")
        if manifest.get("provenance", {}).get("fold_target_vehicle") != fold_row["target_vehicle"]:
            raise ValueError("fold target is inconsistent")
        specs = _verify_dataset(data_dir, manifest, metadata)
        expected = _expected_split(metadata, data_dir, "test")
        expected_calibration = _expected_split(metadata, data_dir, "cal")
        study_dir = fold_root / "study"
        launcher = _read(study_dir / "launcher.json")
        source_manifest = _verify_source(study_dir, launcher)
        study = _read(study_dir / "results" / "study.json")
        if study.get("state") != "completed":
            raise ValueError("fold model study is not completed")
        configuration = study.get("configuration", {})
        if (configuration.get("variants") != list(VARIANTS)
                or configuration.get("seeds") != list(SEEDS)
                or configuration.get("epochs") != orchestrator["configuration"]["epochs"]
                or configuration.get("batch_size") != 256
                or configuration.get("requested_device") != "cuda"):
            raise ValueError("fold comparison config differs from the fixed design")
        runs = study.get("runs", [])
        summaries = study.get("summaries", [])
        if len(runs) != 15 or len(summaries) != 5:
            raise ValueError("fold must have 15 runs and five model summaries")
        if not all(row.get("state") == "completed" for row in summaries):
            raise ValueError("fold contains an incomplete model summary")
        for summary_row in summaries:
            for kind in ("json", "csv", "markdown"):
                path = Path(summary_row.get("artifacts", {}).get(kind, ""))
                if not path.is_file() or path.stat().st_size == 0:
                    raise ValueError("missing {} summary for {}".format(kind, summary_row.get("variant")))
            summary_json = _read(Path(summary_row["artifacts"]["json"]))
            if summary_json.get("variant") != summary_row.get("variant") or summary_json.get("seed_count") != 3:
                raise ValueError("model summary content differs from the study ledger")
            completed_summaries += 1
        pairs = {(row.get("variant"), int(row.get("seed", -1))) for row in runs}
        expected_pairs = {(variant, seed) for variant in VARIANTS for seed in SEEDS}
        if pairs != expected_pairs:
            raise ValueError("fold model/seed run inventory is incomplete")

        expected_hashes = None
        run_artifacts = {}
        for run in runs:
            seed_row, capture_part, family_part, hashes = _check_run(
                run, data_dir, manifest, metadata, expected, expected_calibration, specs)
            seed_rows.append(seed_row)
            capture_rows.extend(capture_part)
            family_rows.extend(family_part)
            completed_runs += 1
            run_artifacts["{}/seed-{}".format(run["variant"], run["seed"])] = hashes
            config = _read(Path(run["run_dir"]) / "config.json")
            if expected_hashes is None:
                expected_hashes = config["dataset_artifacts_sha256"]
            elif expected_hashes != config["dataset_artifacts_sha256"]:
                raise ValueError("runs within a fold record different prepared input hashes")
        inventories[fold_row["target_vehicle"]] = {
            "source_manifest_sha256": _sha256(manifest_path),
            "prepared_metadata_sha256": _sha256(data_dir / "metadata.json"),
            "test_windows": len(expected["label"]),
            "target_test_capture_count": len({key for key, spec in specs.items()
                                               if spec.get("vehicle") == fold_row["target_vehicle"]}),
            "source_copy_verified": source_manifest["copy_verified"],
            "source_unchanged": source_manifest["snapshot_unchanged"],
            "launcher_child_exit_code": launcher.get("child_exit_code"),
            "launcher_exit_code": launcher.get("launcher_exit_code"),
            "completion_method": ("recovered" if launcher.get("state") == "completed_after_recovery"
                                  else "original_launcher"),
            "original_launcher_child_exit_code": launcher.get("original_attempt", {}).get(
                "child_exit_code", launcher.get("child_exit_code")),
            "original_launcher_exit_code": launcher.get("original_attempt", {}).get(
                "launcher_exit_code", launcher.get("launcher_exit_code")),
            "recovery_exit_code": launcher.get("recovery", {}).get("exit_code"),
            "effective_completion_exit_code": (launcher.get("recovery", {}).get("exit_code")
                                                if launcher.get("state") == "completed_after_recovery"
                                                else launcher.get("launcher_exit_code")),
            "run_artifacts": run_artifacts,
        }
    if completed_runs != 45 or completed_summaries != 15:
        raise ValueError("complete comparison requires 45 runs and 15 summaries")

    comparison_rows, baseline_family_rows = _baseline_comparison(
        Path(__file__).resolve().parents[1], root, seed_rows, capture_rows, family_rows)
    baseline_families = {(row["target_vehicle"], row["variant"], int(row["seed"]), row["family"]): row
                         for row in baseline_family_rows}
    for row in family_rows:
        key = (row["target_vehicle"], row["variant"], int(row["seed"]), row["family"])
        baseline = baseline_families.get(key)
        if baseline is None or row["windows"] != baseline["windows"] or row["positive_windows"] != baseline["positive_windows"]:
            raise ValueError("baseline family metrics do not match the target capture population")
        for metric in ("precision", "recall", "fpr"):
            old, new = baseline[metric], row[metric]
            row["baseline_" + metric] = old
            row["change_" + metric] = float(new) - float(old) if new is not None and old is not None else None

    grouped = []
    grouping_fields = (
        "target_all_precision", "target_all_recall", "target_all_fpr",
        "target_clean_fpr", "target_attack_captures_precision",
        "target_attack_captures_recall", "target_attack_captures_fpr",
        "source_normal_holdout_fpr", "calibration_fpr", "forward_median_ms",
        "forward_p95_ms",
    )
    for target in TARGETS:
        for variant in VARIANTS:
            rows = [row for row in seed_rows if row["target_vehicle"] == target
                    and row["variant"] == variant]
            output_row = {"target_vehicle": target, "variant": variant, "n_seeds": len(rows)}
            for field in grouping_fields:
                avg, sd = _mean_sd(rows, field)
                output_row[field + "_mean"] = avg
                output_row[field + "_sample_sd"] = sd
            paired = [row for row in comparison_rows if row["target_vehicle"] == target
                      and row["variant"] == variant]
            for block in ("target_all", "target_clean", "target_attack_captures"):
                for metric in ("precision", "recall", "fpr"):
                    for kind in ("baseline", "multi_vehicle", "change"):
                        field = block + "_" + kind + "_" + metric
                        avg, sd = _mean_sd(paired, field)
                        output_row[field + "_mean"] = avg
                        output_row[field + "_sample_sd"] = sd
            grouped.append(output_row)

    output.mkdir(parents=True)
    _write_csv(output / "seed_metrics.csv", seed_rows)
    _write_csv(output / "vehicle_model_summary.csv", grouped)
    _write_csv(output / "baseline_comparison.csv", comparison_rows)
    _write_csv(output / "capture_metrics.csv", capture_rows)
    _write_csv(output / "family_metrics.csv", family_rows)
    summary = {
        "schema_version": 1, "state": "verified_completed",
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "study_root": str(root), "study_sha256": _sha256(root / "orchestrator.json"),
        "configuration": orchestrator["configuration"], "folds": inventories,
        "run_count": completed_runs, "summary_count": completed_summaries,
        "metrics": grouped,
        "baseline_comparison": {
            "model": "previously evaluated Impala-only weights and their original Impala-calibrated thresholds",
            "new_model": "three-vehicle benign fit/calibration with the target vehicle excluded",
            "same_capture_windows_verified": True,
            "paired_seed_rows": comparison_rows,
        },
        "protocol": {
            "window_positive": "any source-labeled attack frame in a 64-frame window",
            "window_frames": 64, "hop_frames": 32,
            "threshold": "higher-method 99th percentile of benign-only calibration scores; alert when score > threshold",
            "target_clean_fpr": "negative windows from the target vehicle's two clean, test-only captures",
            "target_attack_capture_fpr": "negative-labeled windows inside target attack captures",
            "target_attack_capture_precision_recall": "all windows in target attack captures, including negative context",
            "source_normal_holdout_fpr": "negative windows in chronological test tails of non-target benign captures",
            "latency": "batch-one model forward-pass timing only; excludes parsing, windowing, host/device transfer, and alert delivery",
        },
        "limitations": orchestrator.get("limitations", []),
        "artifact_inventory": {"seed_metrics.csv": {"sha256": _sha256(output / "seed_metrics.csv"),
                                                       "bytes": (output / "seed_metrics.csv").stat().st_size},
                               "vehicle_model_summary.csv": {"sha256": _sha256(output / "vehicle_model_summary.csv"),
                                                            "bytes": (output / "vehicle_model_summary.csv").stat().st_size},
                               "baseline_comparison.csv": {"sha256": _sha256(output / "baseline_comparison.csv"),
                                                          "bytes": (output / "baseline_comparison.csv").stat().st_size},
                               "capture_metrics.csv": {"sha256": _sha256(output / "capture_metrics.csv"),
                                                       "bytes": (output / "capture_metrics.csv").stat().st_size},
                               "family_metrics.csv": {"sha256": _sha256(output / "family_metrics.csv"),
                                                      "bytes": (output / "family_metrics.csv").stat().st_size}},
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                          encoding="utf-8")
    lines = [
        "# Multi-vehicle leave-one-vehicle-out CAN comparison",
        "",
        "All rows are mean ± sample SD over seeds 42, 43, and 44. The test population is recorded CAN windows; adjacent windows overlap by half.",
        "",
        "| Held-out vehicle | Model | Clean FPR, Impala → multi | Attack-context FPR, Impala → multi | Attack recall, Impala → multi | Attack precision, Impala → multi | Source normal-holdout FPR | Calibration FPR | Forward median / p95 (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    def pct(value, sd):
        return "n/a" if value is None else "{:.2f}% ± {:.2f}%".format(100 * value, 100 * (sd or 0))
    def latency(row, field):
        value, sd = row[field + "_mean"], row[field + "_sample_sd"]
        return "n/a" if value is None else "{:.3f} ± {:.3f}".format(value, sd or 0)
    def pair_pct(row, block, metric):
        old = row[block + "_baseline_" + metric + "_mean"]
        new = row[block + "_multi_vehicle_" + metric + "_mean"]
        old_sd = row[block + "_baseline_" + metric + "_sample_sd"]
        new_sd = row[block + "_multi_vehicle_" + metric + "_sample_sd"]
        return "{} → {}".format(pct(old, old_sd), pct(new, new_sd))
    for row in grouped:
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} / {} |".format(
            row["target_vehicle"], row["variant"],
            pair_pct(row, "target_clean", "fpr"),
            pair_pct(row, "target_attack_captures", "fpr"),
            pair_pct(row, "target_attack_captures", "recall"),
            pair_pct(row, "target_attack_captures", "precision"),
            pct(row["source_normal_holdout_fpr_mean"], row["source_normal_holdout_fpr_sample_sd"]),
            pct(row["calibration_fpr_mean"], row["calibration_fpr_sample_sd"]),
            latency(row, "forward_median_ms"), latency(row, "forward_p95_ms")))
    lines.extend([
        "", "## Scope and limits", "",
        "This is exploratory offline analysis of previously inspected public recorded-CAN captures. It does not validate CARLA, live hardware, end-to-end monitor latency, physical attack feasibility, vehicle safety, or fleet-wide generalization. The source does not establish independent trips or collection sessions. The 64-frame windows overlap by 50%, so window counts are not independent observations.",
        "",
        "The target vehicle is excluded from fitting, feature scaling, CAN-ID vocabulary construction, and threshold calibration. Its clean captures and attack captures are test-only. Calibration and source-normal holdout use benign captures from the other vehicles. The paired comparison reuses the same target captures and seeds against previously saved Impala-only weights and thresholds; those captures have already been inspected, so this is exploratory rather than confirmatory evidence. Per-capture, per-family, and paired baseline details are in the accompanying CSV files.",
        "",
        "Model latency is batch-one scoring only; parsing, feature construction, transfer, and alert delivery are excluded.",
        "",
        "Verified inventory: {} model/seed runs across three folds, {} model summaries, with prepared-input and frozen-source hashes checked.".format(completed_runs, completed_summaries),
    ])
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    checksum_files = sorted(path for path in output.iterdir() if path.is_file())
    (output / "checksums.sha256").write_text(
        "".join("{}  {}\n".format(_sha256(path), path.name) for path in checksum_files),
        encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.root, args.out)
    print(json.dumps({"state": result["state"], "run_count": result["run_count"],
                      "summary_count": result["summary_count"], "out": str(args.out.resolve())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
