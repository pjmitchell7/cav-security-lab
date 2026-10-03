"""Verify and report the set_01 cross-vehicle CAN comparison."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from cavlab.can_experiment import PROTOCOL


VARIANTS = ("dense", "sequence", "id", "timing", "combined")
SEEDS = (42, 43, 44)
FAMILIES = ("DoS", "force-neutral", "rpm", "standstill")
COUNTS = ("tp", "fp", "tn", "fn")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_hash(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode("utf-8")).hexdigest()


def _read(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("{} must contain a JSON object".format(path))
    return value


def _counts(labels, flags) -> dict:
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


def _windows(metadata: dict, data_dir: Path, split: str):
    blocks = []
    window = int(metadata["window"])
    hop = int(metadata["hop"])
    for segment in metadata["segments"]:
        if segment["split"] != split:
            continue
        frames = np.load(data_dir / segment["file"], mmap_mode="r", allow_pickle=False)
        count = max(0, (len(frames) - window) // hop + 1)
        starts = np.arange(count, dtype=np.int64) * hop
        prefix = np.empty(len(frames) + 1, dtype=np.int64)
        prefix[0] = 0
        np.cumsum(frames["label"], dtype=np.int64, out=prefix[1:])
        labels = prefix[starts + window] > prefix[starts]
        durations = frames["timestamp"][starts + window - 1] - frames["timestamp"][starts]
        if np.any(durations <= 0):
            raise ValueError("a window has zero or negative duration in {}".format(segment["capture"]))
        blocks.append({
            "capture": np.full(count, segment["capture"], dtype="U64"),
            "family": np.full(count, segment["family"], dtype="U48"),
            "role": np.full(count, segment["role"], dtype="U16"),
            "label": labels,
            "start_s": frames["timestamp"][starts].astype(np.float64),
            "end_s": frames["timestamp"][starts + window - 1].astype(np.float64),
            "bus_rate": 63.0 / durations,
        })
    if not blocks:
        raise ValueError("no {} windows in prepared metadata".format(split))
    return {key: np.concatenate([block[key] for block in blocks]) for key in blocks[0]}


def _verify_data_hashes(run_config: dict, data_dir: Path, metadata_path: Path,
                        metadata: dict) -> None:
    if run_config.get("dataset_metadata_sha256") != _sha256(metadata_path):
        raise ValueError("run metadata hash differs from the prepared dataset")
    hashes = run_config.get("dataset_artifacts_sha256")
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("run configuration lacks prepared-artifact hashes")
    expected_names = {"metadata.json", "scaler.npz", "vocabulary.npy"}
    expected_names.update(segment["file"] for segment in metadata["segments"])
    if set(hashes) != expected_names:
        raise ValueError("run configuration does not hash the complete prepared dataset artifact set")
    for name, digest in hashes.items():
        if Path(name).name != name or _sha256(data_dir / name) != digest:
            raise ValueError("prepared-data artifact hash mismatch: {}".format(name))


def _check_alignment(scores: dict, expected: dict, run_dir: Path) -> None:
    if len(scores["score"]) != len(expected["label"]):
        raise ValueError("score count differs from the prepared test-window count: {}".format(run_dir))
    for key in ("capture", "family", "label"):
        actual = scores[key].astype(str) if key in {"capture", "family"} else scores[key].astype(bool)
        wanted = expected[key].astype(str) if key in {"capture", "family"} else expected[key]
        if not np.array_equal(actual, wanted):
            raise ValueError("saved {} does not align to prepared windows: {}".format(key, run_dir))
    for key in ("start_s", "end_s"):
        if not np.allclose(scores[key], expected[key], rtol=0, atol=1e-7):
            raise ValueError("saved {} does not align to prepared frames: {}".format(key, run_dir))


def _metric_summary(values) -> dict:
    present = [float(value) for value in values if value is not None]
    return {"mean": mean(present) if present else None,
            "sample_sd": stdev(present) if len(present) > 1 else None,
            "n_seeds": len(present)}


def _assert_rates(saved: dict, derived: dict, label: str) -> None:
    for key in ("precision", "recall", "f1", "fpr"):
        actual, expected = saved.get(key), derived.get(key)
        if actual is None or expected is None:
            if actual is not None or expected is not None:
                raise ValueError("{} {} is defined in only one saved/computed metric".format(label, key))
        elif not math.isclose(float(actual), float(expected), rel_tol=1e-7, abs_tol=1e-9):
            raise ValueError("{} {} differs from saved predictions".format(label, key))


def _evaluate_runs(study: dict, study_dir: Path, data_dir: Path,
                   metadata: dict, metadata_path: Path, expected: dict,
                   expected_calibration: dict) -> tuple[list[dict], list[dict]]:
    launcher = _read(study_dir.parent / "launcher.json")
    if launcher.get("child_exit_code") != 0 or launcher.get("state") != "completed":
        raise ValueError("launcher is not recorded as completed with exit code 0")
    source_root = Path(launcher.get("cwd", ""))
    if not source_root.is_dir():
        raise ValueError("launcher frozen source snapshot is missing")
    if study.get("state") != "completed":
        raise ValueError("study is not completed")
    if len(study.get("runs", [])) != len(VARIANTS) * len(SEEDS):
        raise ValueError("study does not contain all 15 variant/seed runs")
    if len(study.get("summaries", [])) != len(VARIANTS):
        raise ValueError("study does not contain all five model summaries")
    completed_summaries = [row for row in study["summaries"] if row.get("state") == "completed"]
    if len(completed_summaries) != len(VARIANTS):
        raise ValueError("one or more model summaries did not complete")
    summary_variants = {row.get("variant") for row in completed_summaries}
    if summary_variants != set(VARIANTS):
        raise ValueError("model-summary inventory differs from the fixed comparison")
    for summary_row in completed_summaries:
        artifacts = summary_row.get("artifacts", {})
        for kind in ("json", "csv", "markdown"):
            path = Path(artifacts.get(kind, ""))
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError("missing or empty {} summary for {}".format(kind, summary_row["variant"]))
        stored_summary = _read(Path(artifacts["json"]))
        if stored_summary.get("variant") != summary_row["variant"] or stored_summary.get("seed_count") != len(SEEDS):
            raise ValueError("summary content does not match its study record")

    study_config = study.get("configuration", {})
    if (study_config.get("variants") != list(VARIANTS)
            or study_config.get("seeds") != list(SEEDS)
            or study_config.get("epochs") != 30
            or study_config.get("batch_size") != 256
            or not math.isclose(float(study_config.get("learning_rate", 0)), 0.001)
            or study_config.get("requested_device") != "cuda"
            or study_config.get("threads") != 2):
        raise ValueError("study-level configuration differs from the reviewed fixed design")

    variant_seed_pairs = {(row.get("variant"), int(row.get("seed", -1)))
                          for row in study["runs"]}
    expected_pairs = {(variant, seed) for variant in VARIANTS for seed in SEEDS}
    if variant_seed_pairs != expected_pairs:
        raise ValueError("variant/seed inventory does not match the fixed 5 by 3 design")

    actual_runs = []
    capture_rows = []
    reference_data_hashes = None
    reference_source_sha256 = None
    reference_git_revision = None
    expected_captures = sorted(set(expected["capture"].tolist()))
    segment_metadata = {row["capture"]: row for row in metadata["segments"]
                        if row["split"] == "test"}
    if expected_captures != sorted(segment_metadata):
        raise ValueError("prepared test captures differ from the expected capture inventory")

    for item in study["runs"]:
        if item.get("state") != "completed":
            raise ValueError("run is not completed: {} seed {}".format(item.get("variant"), item.get("seed")))
        run_dir = Path(item["run_dir"])
        status = _read(run_dir / "status.json")
        config = _read(run_dir / "config.json")
        metrics = _read(run_dir / "metrics.json")
        calibration = _read(run_dir / "calibration.json")
        if status.get("state") != "completed":
            raise ValueError("run status is not completed: {}".format(run_dir))
        if (config.get("variant") != item["variant"] or int(config.get("seed", -1)) != int(item["seed"])
                or int(config.get("epochs", -1)) != 30 or config.get("device") != "cuda"
                or int(config.get("batch_size", -1)) != 256
                or not math.isclose(float(config.get("learning_rate", 0)), 0.001)
                or int(config.get("num_threads", -1)) != 2):
            raise ValueError("run configuration differs from the declared study: {}".format(run_dir))
        if (config.get("protocol") != PROTOCOL
                or config.get("protocol_sha256") != _json_hash(PROTOCOL)):
            raise ValueError("run protocol differs from the reviewed v3 protocol: {}".format(run_dir))
        source_hashes = config.get("source_files_sha256")
        source_names = {"can_data.py", "can_models.py", "can_experiment.py", "can_reporting.py"}
        if (not isinstance(source_hashes, dict) or set(source_hashes) != source_names
                or any(not isinstance(digest, str) or len(digest) != 64
                       or any(char not in "0123456789abcdef" for char in digest)
                       for digest in source_hashes.values())
                or config.get("source_sha256") != _json_hash(source_hashes)):
            raise ValueError("run source-code provenance is missing or inconsistent: {}".format(run_dir))
        if any(_sha256(source_root / "cavlab" / name) != digest
               for name, digest in source_hashes.items()):
            raise ValueError("run source-code hashes do not match the launcher snapshot: {}".format(run_dir))
        if reference_source_sha256 is None:
            reference_source_sha256 = config["source_sha256"]
            reference_git_revision = config.get("git_revision")
        elif (config["source_sha256"] != reference_source_sha256
              or config.get("git_revision") != reference_git_revision):
            raise ValueError("runs do not share one source-code provenance identity")
        _verify_data_hashes(config, data_dir, metadata_path, metadata)
        hashes = config["dataset_artifacts_sha256"]
        if reference_data_hashes is None:
            reference_data_hashes = hashes
        elif hashes != reference_data_hashes:
            raise ValueError("runs did not use identical prepared data")

        score_path = run_dir / "test_scores.npz"
        required = ("score", "label", "capture", "family", "start_s", "end_s", "flagged")
        with np.load(score_path, allow_pickle=False) as archive:
            scores = {key: archive[key] for key in required}
        _check_alignment(scores, expected, run_dir)
        if not np.all(np.isfinite(scores["score"])):
            raise ValueError("test score contains non-finite values: {}".format(run_dir))
        threshold = float(calibration["threshold"])
        if (calibration.get("decision") != "score > threshold"
                or float(calibration.get("quantile", -1)) != 0.99
                or calibration.get("method") != "higher"
                or int(calibration.get("attack_windows", -1)) != 0
                or calibration.get("dataset_metadata_sha256") != _sha256(metadata_path)):
            raise ValueError("calibration record does not match the benign-only frozen-threshold protocol")
        if not np.array_equal(scores["flagged"], scores["score"] > threshold):
            raise ValueError("saved predictions do not match the frozen threshold: {}".format(run_dir))
        calibration_path = run_dir / "calibration_scores.npz"
        cal_required = ("score", "label", "capture", "family", "start_s", "end_s")
        with np.load(calibration_path, allow_pickle=False) as archive:
            cal_scores_record = {key: archive[key] for key in cal_required}
        _check_alignment(cal_scores_record, expected_calibration, run_dir)
        cal_scores = cal_scores_record["score"].astype(np.float64)
        cal_labels = cal_scores_record["label"].astype(bool)
        if np.any(cal_labels) or not np.all(np.isfinite(cal_scores)):
            raise ValueError("calibration population is not benign-only and finite: {}".format(run_dir))
        expected_threshold = float(np.quantile(cal_scores, 0.99, method="higher"))
        if not math.isclose(threshold, expected_threshold, rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError("threshold is not the 99th percentile of saved calibration scores: {}".format(run_dir))
        realized_cal_fpr = float(np.mean(cal_scores > threshold))
        if (int(calibration.get("windows", -1)) != len(cal_scores)
                or not math.isclose(float(calibration.get("realized_fpr", -1)), realized_cal_fpr,
                                    rel_tol=1e-7, abs_tol=1e-9)
                or not math.isclose(float(metrics.get("calibration_fpr", -1)), realized_cal_fpr,
                                    rel_tol=1e-7, abs_tol=1e-9)):
            raise ValueError("saved calibration counts or realized FPR do not match calibration scores")
        if int(metrics["tp"]) + int(metrics["fp"]) + int(metrics["tn"]) + int(metrics["fn"]) != len(scores["score"]):
            raise ValueError("saved aggregate confusion counts do not cover every test window")

        overall = _counts(scores["label"], scores["flagged"])
        for key in COUNTS:
            if int(metrics[key]) != overall[key]:
                raise ValueError("saved aggregate {} count differs from scores: {}".format(key, run_dir))
        _assert_rates(metrics, overall, "overall")
        capture_names = scores["capture"].astype(str)
        family_names = scores["family"].astype(str)
        role_names = expected["role"].astype(str)
        target_mask = role_names == "attack"
        target_negative = target_mask & ~scores["label"].astype(bool)
        target_metrics = _counts(scores["label"][target_mask], scores["flagged"][target_mask])
        target_fpr = _counts(scores["label"][target_negative], scores["flagged"][target_negative])["fpr"]
        normal_holdout_mask = role_names == "benign"
        normal_metrics = _counts(scores["label"][normal_holdout_mask], scores["flagged"][normal_holdout_mask])
        saved_normal = metrics.get("normal_holdout", {})
        for key in COUNTS:
            if int(saved_normal.get(key, -1)) != normal_metrics[key]:
                raise ValueError("saved source-vehicle normal-holdout counts do not align")
        _assert_rates(saved_normal, normal_metrics, "normal holdout")

        family_recall = {}
        for family in FAMILIES:
            mask = target_mask & (family_names == family)
            block = _counts(scores["label"][mask], scores["flagged"][mask])
            saved = metrics.get("per_family", {}).get(family)
            if not isinstance(saved, dict) or any(int(saved[key]) != block[key] for key in COUNTS):
                raise ValueError("saved family metrics do not match test scores: {} / {}".format(run_dir, family))
            _assert_rates(saved, block, "family {}".format(family))
            family_recall[family] = block

        for capture in expected_captures:
            mask = capture_names == capture
            block = _counts(scores["label"][mask], scores["flagged"][mask])
            info = segment_metadata[capture]
            capture_rows.append({
                "variant": item["variant"], "seed": int(item["seed"]),
                "capture": capture, "family": info["family"], "role": info["role"],
                "windows": int(np.count_nonzero(mask)),
                "positive_windows": block["tp"] + block["fn"],
                "negative_windows": block["tn"] + block["fp"],
                **block,
            })

        actual_runs.append({
            "variant": item["variant"], "seed": int(item["seed"]),
            "run_dir": str(run_dir), "test_windows": len(scores["score"]),
            "overall": overall, "target_silverado": target_metrics,
            "silverado_negative_window_fpr": target_fpr,
            "impala_normal_holdout": normal_metrics,
            "calibration_fpr": realized_cal_fpr,
            "calibration_windows": len(cal_scores), "threshold": threshold,
            "attack_family": family_recall, "latency": metrics.get("latency"),
            "attack_episodes": metrics.get("episodes"),
            "git_revision": config.get("git_revision"),
            "source_sha256": config.get("source_sha256"),
            "test_scores_sha256": _sha256(score_path),
            "metrics_sha256": _sha256(run_dir / "metrics.json"),
            "model_sha256": _sha256(run_dir / "model.pt"),
        })
    return actual_runs, capture_rows


def _baselines(metadata: dict, data_dir: Path, test: dict, calibration: dict) -> dict:
    vocabulary = set(np.load(data_dir / "vocabulary.npy", allow_pickle=False).tolist())
    window = int(metadata["window"])
    hop = int(metadata["hop"])
    novelty_blocks = []
    for segment in metadata["segments"]:
        if segment["split"] != "test":
            continue
        frames = np.load(data_dir / segment["file"], mmap_mode="r", allow_pickle=False)
        count = max(0, (len(frames) - window) // hop + 1)
        starts = np.arange(count, dtype=np.int64) * hop
        unfamiliar = ~np.isin(frames["can_id"], np.fromiter(vocabulary, dtype=np.uint32))
        prefix = np.empty(len(frames) + 1, dtype=np.int64)
        prefix[0] = 0
        np.cumsum(unfamiliar, dtype=np.int64, out=prefix[1:])
        novelty_blocks.append(prefix[starts + window] > prefix[starts])
    novelty_flags = np.concatenate(novelty_blocks)
    if len(novelty_flags) != len(test["label"]):
        raise ValueError("unseen-ID baseline does not align to test windows")

    rate_threshold = float(np.quantile(calibration["bus_rate"], 0.99, method="higher"))
    rate_flags = test["bus_rate"] > rate_threshold
    target = test["role"] == "attack"
    target_negative = target & ~test["label"]
    normal = test["role"] == "benign"
    results = {}
    for name, flags, threshold in (
        ("unseen_id_any", novelty_flags, None),
        ("bus_rate_99th_percentile", rate_flags, rate_threshold),
    ):
        overall = _counts(test["label"], flags)
        target_block = _counts(test["label"][target], flags[target])
        normal_block = _counts(test["label"][normal], flags[normal])
        calibration_fpr = None
        if name == "unseen_id_any":
            cal_novelty_blocks = []
            for segment in metadata["segments"]:
                if segment["split"] != "cal":
                    continue
                frames = np.load(data_dir / segment["file"], mmap_mode="r", allow_pickle=False)
                count = max(0, (len(frames) - window) // hop + 1)
                starts = np.arange(count, dtype=np.int64) * hop
                unfamiliar = ~np.isin(frames["can_id"], np.fromiter(vocabulary, dtype=np.uint32))
                prefix = np.empty(len(frames) + 1, dtype=np.int64)
                prefix[0] = 0
                np.cumsum(unfamiliar, dtype=np.int64, out=prefix[1:])
                cal_novelty_blocks.append(prefix[starts + window] > prefix[starts])
            calibration_fpr = float(np.mean(np.concatenate(cal_novelty_blocks)))
        else:
            calibration_fpr = float(np.mean(calibration["bus_rate"] > rate_threshold))
        family_results = {}
        for family in FAMILIES:
            mask = target & (test["family"] == family)
            family_results[family] = _counts(test["label"][mask], flags[mask])
        results[name] = {
            "overall_test": overall,
            "silverado_attack_captures": target_block,
            "silverado_negative_window_fpr": _counts(
                test["label"][target_negative], flags[target_negative])["fpr"],
            "impala_normal_holdout": normal_block,
            "calibration_fpr": calibration_fpr,
            "threshold": threshold,
            "threshold_definition": ("any CAN ID absent from benign Impala training vocabulary"
                                     if threshold is None else
                                     "99th percentile, higher method, of 63-interval CAN frames/s in benign Impala calibration windows"),
            "attack_families": family_results,
        }
    return results


def _summary(run_rows: list[dict], capture_rows: list[dict]) -> dict:
    result = {}
    for variant in VARIANTS:
        rows = [row for row in run_rows if row["variant"] == variant]
        by_family = {}
        for family in FAMILIES:
            by_family[family] = {
                "recall": _metric_summary([row["attack_family"][family]["recall"] for row in rows]),
                "positive_windows": rows[0]["attack_family"][family]["tp"] + rows[0]["attack_family"][family]["fn"],
            }
        target_macro = []
        for seed in SEEDS:
            local = [row for row in capture_rows if row["variant"] == variant
                     and row["seed"] == seed and row["role"] == "attack"]
            fprs = [row["fpr"] for row in local if row["fpr"] is not None]
            target_macro.append(mean(fprs) if fprs else None)
        result[variant] = {
            "overall_test_precision": _metric_summary([row["overall"]["precision"] for row in rows]),
            "overall_test_recall": _metric_summary([row["overall"]["recall"] for row in rows]),
            "overall_test_fpr": _metric_summary([row["overall"]["fpr"] for row in rows]),
            "silverado_attack_capture_precision": _metric_summary(
                [row["target_silverado"]["precision"] for row in rows]),
            "silverado_attack_capture_recall": _metric_summary(
                [row["target_silverado"]["recall"] for row in rows]),
            "silverado_negative_window_fpr": _metric_summary(
                [row["silverado_negative_window_fpr"] for row in rows]),
            "silverado_capture_macro_negative_fpr": _metric_summary(target_macro),
            "impala_normal_holdout_fpr": _metric_summary(
                [row["impala_normal_holdout"]["fpr"] for row in rows]),
            "calibration_fpr": _metric_summary([row["calibration_fpr"] for row in rows]),
            "batch_one_forward_median_ms": _metric_summary(
                [row["latency"]["forward_median_ms"] for row in rows]),
            "batch_one_forward_p95_ms": _metric_summary(
                [row["latency"]["forward_p95_ms"] for row in rows]),
            "attack_families": by_family,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True,
                        help="study results directory containing study.json")
    parser.add_argument("--data", type=Path, required=True,
                        help="prepared set_01 dataset used by the study")
    parser.add_argument("--out", type=Path, required=True,
                        help="new local output directory for detailed reports")
    args = parser.parse_args()
    study_dir, data_dir, out_dir = args.study.resolve(), args.data.resolve(), args.out.resolve()
    if out_dir.exists() or out_dir in study_dir.parents or study_dir in out_dir.parents:
        parser.error("out must be new and outside the study directory")
    study = _read(study_dir / "study.json")
    metadata_path = data_dir / "metadata.json"
    metadata = _read(metadata_path)
    expected = _windows(metadata, data_dir, "test")
    calibration = _windows(metadata, data_dir, "cal")
    run_rows, capture_rows = _evaluate_runs(study, study_dir, data_dir,
                                            metadata, metadata_path, expected, calibration)
    summary = _summary(run_rows, capture_rows)
    baselines = _baselines(metadata, data_dir, expected, calibration)
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "summary.json").write_text(json.dumps({
        "study_sha256": _sha256(study_dir / "study.json"),
        "dataset_metadata_sha256": _sha256(metadata_path),
        "launcher_sha256": _sha256(study_dir.parent / "launcher.json"),
        "summary": summary, "baselines": baselines, "runs": run_rows,
        "known_limits": [
            "One Impala training vehicle and one Silverado target vehicle.",
            "Only two source-vehicle benign captures and eight target attack captures.",
            "Repeated benign traffic prefixes exist across some test files.",
            "The source labels injected CAN frames; it does not provide a CARLA trajectory or measured collision outcome.",
            "Three seeds reuse the same captures and do not add independent vehicle or drive evidence.",
        ],
    }, indent=2) + "\n", encoding="utf-8")
    columns = list(capture_rows[0]) if capture_rows else []
    with (out_dir / "capture_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(capture_rows)

    lines = ["# Set_01 cross-vehicle CAN results", "",
             "Mean across three seeds; thresholds were calibrated on benign Impala traffic. Silverado negative-window FPR uses only normal-labeled windows in the eight Silverado test captures. This is an offline dataset result.", "",
             "| Model | Silverado attack-window recall | Silverado negative-window FPR | Impala normal-holdout FPR | Calibration FPR | Batch-one median / p95 (ms) |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    def pct(block):
        return "—" if block["mean"] is None else "{:.2f}%".format(100 * block["mean"])
    def ms(block):
        return "—" if block["mean"] is None else "{:.2f}".format(block["mean"])
    for variant in VARIANTS:
        row = summary[variant]
        lines.append("| {} | {} | {} | {} | {} | {} / {} |".format(
            variant, pct(row["silverado_attack_capture_recall"]),
            pct(row["silverado_negative_window_fpr"]),
            pct(row["impala_normal_holdout_fpr"]), pct(row["calibration_fpr"]),
            ms(row["batch_one_forward_median_ms"]), ms(row["batch_one_forward_p95_ms"])))
    lines.extend(["", "## Attack-family window recall", "",
                  "| Model | DoS | Force neutral | RPM | Standstill |", "| --- | ---: | ---: | ---: | ---: |"])
    for variant in VARIANTS:
        families = summary[variant]["attack_families"]
        lines.append("| {} | {} | {} | {} | {} |".format(
            variant, *(pct(families[name]["recall"]) for name in FAMILIES)))
    lines.extend(["", "Per-capture confusion counts are in `capture_metrics.csv`. Model-scoring latency is a batch-one forward pass only; it excludes parsing, buffering, and alert delivery.",
                  "The benchmark uses one Impala and one Silverado, with repeated normal traffic prefixes in some test captures. It does not validate deployment, collision prevention, or performance across a vehicle fleet.", ""])
    lines.extend(["## Simple baselines", "",
                  "| Rule | Silverado attack-window recall | Silverado negative-window FPR | Impala normal-holdout FPR | Calibration FPR |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for name, row in baselines.items():
        lines.append("| {} | {} | {} | {} | {} |".format(
            name, "—" if row["silverado_attack_captures"]["recall"] is None else
            "{:.2f}%".format(100 * row["silverado_attack_captures"]["recall"]),
            "—" if row["silverado_negative_window_fpr"] is None else
            "{:.2f}%".format(100 * row["silverado_negative_window_fpr"]),
            "—" if row["impala_normal_holdout"]["fpr"] is None else
            "{:.2f}%".format(100 * row["impala_normal_holdout"]["fpr"]),
            "—" if row["calibration_fpr"] is None else
            "{:.2f}%".format(100 * row["calibration_fpr"])))
    lines.extend(["", "`unseen_id_any` flags a window containing any CAN ID absent from training. `bus_rate_99th_percentile` flags above the threshold calibrated on the Impala. These are comparison rules, not trained detectors.", ""])
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("Verified {} completed runs and wrote reports to {}".format(len(run_rows), out_dir))


if __name__ == "__main__":
    main()
