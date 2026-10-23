"""Resume the interrupted set_01 leave-one-vehicle-out comparison safely.

This recovery runner keeps completed artifacts, scores a saved checkpoint when
training and benign-only calibration finished before interruption, and records
the original and recovered launcher outcomes separately.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_can_loso_comparison import (  # noqa: E402
    DEFAULT_MANIFEST, FOLDS, SEEDS, VARIANTS, _fold_manifest, _now,
    _set_awake, _write_json,
)


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tree_hashes(directory: Path) -> dict[str, str]:
    return {path.relative_to(directory).as_posix(): _hash(path)
            for path in sorted(directory.rglob("*")) if path.is_file()}


def _archive(path: Path, history: Path, label: str) -> Path:
    history.mkdir(parents=True, exist_ok=True)
    target = history / (label + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    shutil.move(str(path), str(target))
    return target


def _load_frozen(source: Path):
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    source = str(source.resolve())
    if source in sys.path:
        sys.path.remove(source)
    sys.path.insert(0, source)
    for name in tuple(sys.modules):
        if name == "cavlab" or name.startswith("cavlab."):
            del sys.modules[name]
    return (importlib.import_module("cavlab.can_experiment"),
            importlib.import_module("cavlab.can_models"),
            importlib.import_module("cavlab.can_reporting"))


def _verify_frozen_source(study_dir: Path) -> tuple[dict, dict[str, str]]:
    manifest_path = study_dir / "source_manifest.json"
    manifest = _read(manifest_path)
    source = study_dir / "source"
    if not manifest.get("copy_verified"):
        raise ValueError("frozen source was not verified when copied")
    before = manifest.get("snapshot_before_run")
    if not isinstance(before, dict) or not before:
        raise ValueError("frozen source lacks its pre-run snapshot")
    actual = _tree_hashes(source)
    if actual != before or actual != manifest.get("original_after_copy"):
        raise ValueError("frozen source changed or no longer matches its recorded copy")
    return manifest, actual


def _verify_data(data_dir: Path, config: dict) -> dict[str, str]:
    actual = {name: _hash(data_dir / name)
              for name in config["dataset_artifacts_sha256"]}
    if actual != config["dataset_artifacts_sha256"]:
        raise ValueError("prepared data no longer matches the model run's recorded hashes")
    return actual


def _archive_eval_outputs(run_dir: Path, history: Path, prefix: str) -> None:
    names = ("metrics.json", "test_scores.npz", "precision_recall.npz", "per_family_pr.npz",
             "recovery.json", "failure.txt")
    present = [run_dir / name for name in names if (run_dir / name).exists()]
    if present:
        target = history / (prefix + "-evaluation-artifacts-" +
                            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
        target.mkdir(parents=True, exist_ok=False)
        for path in present:
            shutil.move(str(path), str(target / path.name))


def _resume_from_checkpoint(run: dict, study: dict, data_dir: Path,
                            source_dir: Path, fold_history: Path) -> None:
    """Finish calibration/evaluation from a completed training checkpoint."""
    import numpy as np
    import torch

    experiment, models, _reporting = _load_frozen(source_dir)
    run_dir = Path(run["run_dir"])
    config = _read(run_dir / "config.json")
    status_path = run_dir / "status.json"
    previous_status = _read(status_path)
    if previous_status.get("state") != "running" or previous_status.get("phase") not in {
            "calibrating", "evaluating"}:
        raise ValueError("checkpoint recovery requires an interrupted calibration/evaluation phase")
    if config.get("variant") != run.get("variant") or int(config.get("seed", -1)) != int(run["seed"]):
        raise ValueError("checkpoint identity differs from the study ledger")
    if len(_read(run_dir / "train_loss.json")) != int(config["epochs"]):
        raise ValueError("checkpoint does not have the configured number of completed epochs")
    if not (run_dir / "model.pt").is_file():
        raise ValueError("interrupted run has no saved model checkpoint")
    if config.get("source_files_sha256") != {
            name.removeprefix("cavlab/"): _hash(source_dir / name)
            for name in ("cavlab/can_data.py", "cavlab/can_models.py",
                         "cavlab/can_experiment.py", "cavlab/can_reporting.py")}:
        raise ValueError("run source hashes do not match the frozen experiment source")
    data_hashes = _verify_data(data_dir, config)
    if config.get("dataset_metadata_sha256") != data_hashes.get("metadata.json"):
        raise ValueError("model configuration does not identify this prepared metadata")

    original_status_bytes = status_path.read_bytes()
    original_status_hash = hashlib.sha256(original_status_bytes).hexdigest()
    attempt = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    staging = fold_history / "staging" / (run["variant"] + "-seed-" + str(run["seed"]) + "-" + attempt)
    staging.mkdir(parents=True, exist_ok=False)
    started = _now()
    t0 = time.perf_counter()

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(int(config["num_threads"]))
    torch.use_deterministic_algorithms(bool(config["deterministic"]))
    experiment._seed(int(config["seed"]))
    device = torch.device(config["requested_device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("the recorded CUDA device is unavailable; refusing a different-device recovery")
    train = experiment.WindowDataset(data_dir, "train", run["variant"])
    calibration = experiment.WindowDataset(data_dir, "cal", run["variant"])
    test = experiment.WindowDataset(data_dir, "test", run["variant"])
    for split, dataset in (("train", train), ("cal", calibration), ("test", test)):
        if len(dataset) != int(config["split_windows"][split]):
            raise ValueError("{} window count differs from the saved model configuration".format(split))

    model = models.build_model(run["variant"], len(train.vocabulary)).to(device)
    state_dict = torch.load(run_dir / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state_dict, strict=True)

    # Recompute benign calibration scores from the saved checkpoint and verify
    # the frozen operating point before touching the held-out test split.
    calibrated = experiment._score(model, experiment._loader(
        calibration, int(config["batch_size"]), False), device)
    if np.any(calibrated["label"]):
        raise ValueError("calibration data contains positive windows")
    calibration_path = run_dir / "calibration_scores.npz"
    calibration_json_path = run_dir / "calibration.json"
    if calibration_path.is_file() and calibration_json_path.is_file():
        with np.load(calibration_path, allow_pickle=False) as archive:
            saved_calibration = {key: archive[key] for key in archive.files}
        for key in ("label", "capture", "family", "start_s", "end_s"):
            left, right = saved_calibration[key], calibrated[key]
            equal = (np.array_equal(left.astype(str), right.astype(str))
                     if key in {"capture", "family"} else np.array_equal(left, right))
            if not equal:
                raise ValueError("saved calibration {} is not row-aligned to the prepared data".format(key))
        if not np.allclose(saved_calibration["score"], calibrated["score"], rtol=1e-5, atol=1e-6):
            raise ValueError("recomputed calibration scores do not match the saved checkpoint scores")
        calibration_json = _read(calibration_json_path)
        threshold = float(calibration_json["threshold"])
        if (calibration_json.get("decision") != "score > threshold"
                or calibration_json.get("method") != "higher"
                or float(calibration_json.get("quantile", -1)) != 0.99
                or int(calibration_json.get("windows", -1)) != len(calibrated["score"])
                or int(calibration_json.get("attack_windows", -1)) != 0):
            raise ValueError("saved calibration rule or population differs from the planned protocol")
        reproduced = float(np.quantile(calibrated["score"], 0.99, method="higher"))
        if abs(reproduced - threshold) > 1e-7:
            raise ValueError("saved threshold is not reproduced by the benign-only calibration scores")
    else:
        threshold = float(np.quantile(calibrated["score"], 0.99, method="higher"))
        calibration_json = {
            "threshold": threshold, "decision": "score > threshold", "quantile": 0.99,
            "method": "higher", "windows": len(calibrated["score"]), "attack_windows": 0,
            "realized_fpr": float(np.mean(calibrated["score"] > threshold)),
            "frozen_at": _now(), "dataset_metadata_sha256": config["dataset_metadata_sha256"],
        }
        np.savez_compressed(staging / "calibration_scores.npz", **calibrated)
        _write_json(staging / "calibration.json", calibration_json)

    scored = experiment._score(model, experiment._loader(
        test, int(config["batch_size"]), False), device)
    if len(scored["score"]) != len(test):
        raise ValueError("test scoring returned an incomplete result")
    flagged = scored["score"] > threshold
    metrics = experiment._counts(scored["label"], flagged)
    metrics.update(average_precision=experiment._average_precision(scored["label"], scored["score"]),
                   threshold=threshold,
                   calibration_fpr=float(np.mean(calibrated["score"] > threshold)), per_family={})
    family_curves = {}
    families = sorted(set(scored["family"]))
    for index, family in enumerate(families):
        mask = scored["family"] == family
        metrics["per_family"][str(family)] = experiment._counts(scored["label"][mask], flagged[mask])
        curve = experiment._precision_recall(scored["label"][mask], scored["score"][mask])
        if curve is not None:
            for key, values in curve.items():
                family_curves["family{}_{}".format(index, key)] = values
    np.savez_compressed(staging / "per_family_pr.npz",
                        family_names=np.asarray(families), **family_curves)
    normal_captures = [row["capture"] for row in train.meta["segments"]
                       if row["split"] == "test" and row["role"] == "benign"]
    normal_mask = np.isin(scored["capture"], normal_captures)
    metrics["normal_holdout"] = experiment._counts(scored["label"][normal_mask], flagged[normal_mask])
    metrics["metric_populations"] = {
        "fpr": "all nonattack-labeled test windows, including normal windows in attack captures",
        "normal_holdout": "test windows from benign-role captures only",
        "calibration_fpr": "benign calibration windows used to set the frozen threshold",
        "recall": "test windows with at least one injected frame",
    }
    metrics["episodes"] = experiment._episodes(data_dir, scored, flagged)
    metrics["latency"] = experiment._latency(model, test, device)
    _write_json(staging / "metrics.json", metrics)
    np.savez_compressed(staging / "test_scores.npz", **scored, flagged=flagged)
    curve = experiment._precision_recall(scored["label"], scored["score"])
    np.savez_compressed(staging / "precision_recall.npz", **(
        curve if curve is not None else {key: np.asarray([], dtype=np.float64)
                                          for key in ("threshold", "precision", "recall")}))

    recovery = {
        "schema_version": 1, "method": "evaluation resumed from saved model checkpoint",
        "started_at": started, "finished_at": _now(),
        "original_interruption": {"status": previous_status,
                                  "status_sha256": original_status_hash},
        "checkpoint_sha256": _hash(run_dir / "model.pt"),
        "calibration_checkpoint_sha256": _hash(calibration_path) if calibration_path.is_file() else None,
        "dataset_artifacts_sha256": data_hashes,
        "source_sha256": _tree_hashes(source_dir),
        "recomputed_calibration_verified_before_test": True,
        "test_windows_scored": len(scored["score"]),
        "recovery_scoring_seconds": time.perf_counter() - t0,
        "downtime_excluded_from_elapsed": True,
    }
    if not recovery["source_sha256"]:
        raise ValueError("recovery source snapshot is empty")
    for filename in ("metrics.json", "test_scores.npz", "precision_recall.npz", "per_family_pr.npz"):
        if not (staging / filename).is_file() or (staging / filename).stat().st_size == 0:
            raise ValueError("recovery did not produce complete {}".format(filename))

    history = fold_history / "prior-artifacts"
    _archive_eval_outputs(run_dir, history, run["variant"] + "-seed-" + str(run["seed"]))
    if (staging / "calibration_scores.npz").exists():
        shutil.copy2(staging / "calibration_scores.npz", run_dir / "calibration_scores.npz")
        shutil.copy2(staging / "calibration.json", run_dir / "calibration.json")
    recovery["calibration_artifacts_sha256"] = {
        name: _hash(run_dir / name) for name in ("calibration.json", "calibration_scores.npz")}
    for filename in ("metrics.json", "test_scores.npz", "precision_recall.npz", "per_family_pr.npz"):
        os.replace(staging / filename, run_dir / filename)
    recovery["recovered_artifacts"] = {
        name: {"sha256": _hash(run_dir / name), "bytes": (run_dir / name).stat().st_size}
        for name in ("metrics.json", "test_scores.npz", "precision_recall.npz", "per_family_pr.npz")}
    _write_json(run_dir / "recovery.json", recovery)
    elapsed = float(previous_status.get("elapsed_s", 0.0)) + recovery["recovery_scoring_seconds"]
    _write_json(status_path, {
        "schema_version": 2, "state": "completed", "phase": "completed",
        "started_at": previous_status.get("started_at", config["run_time"]),
        "updated_at": _now(), "elapsed_s": elapsed,
        "recovered_after_power_loss": True,
        "recovery_method": recovery["method"],
    })
    run.update(state="completed", finished_at=_now(),
               recovered_after_power_loss=True, recovery_artifact=str(run_dir / "recovery.json"))
    study["updated_at"] = _now()


def _complete_study(study_dir: Path, fold_history: Path) -> dict:
    launcher_path = study_dir / "launcher.json"
    launcher = _read(launcher_path)
    study_path = study_dir / "results" / "study.json"
    study = _read(study_path)
    if launcher.get("state") not in {"running", "completed", "completed_after_recovery"}:
        raise ValueError("cannot resume a launcher in state {}".format(launcher.get("state")))
    source_manifest, source_hashes = _verify_frozen_source(study_dir)
    data_dir = Path(study["configuration"]["processed_dir"]).resolve()
    source_dir = study_dir / "source"
    experiment, _models, reporting = _load_frozen(source_dir)
    configuration = study["configuration"]
    run_by_key = {(row["variant"], int(row["seed"])): row for row in study["runs"]}
    if set(run_by_key) != {(variant, seed) for variant in VARIANTS for seed in SEEDS}:
        raise ValueError("study run inventory is not the planned five variants by three seeds")

    for variant in VARIANTS:
        for seed in SEEDS:
            run = run_by_key[(variant, seed)]
            if run.get("state") == "completed":
                run_dir = Path(run["run_dir"])
                if _read(run_dir / "status.json").get("state") != "completed":
                    raise ValueError("ledger says completed but run status does not: {}".format(run_dir))
                continue
            run_dir = Path(run["run_dir"])
            status_path = run_dir / "status.json"
            status = _read(status_path) if status_path.is_file() else None
            if status and status.get("state") == "completed":
                required = ("config.json", "train_loss.json", "model.pt", "calibration.json",
                            "calibration_scores.npz", "metrics.json", "test_scores.npz",
                            "precision_recall.npz", "per_family_pr.npz")
                if not all((run_dir / name).is_file() and (run_dir / name).stat().st_size > 0
                           for name in required):
                    raise ValueError("completed status has an incomplete artifact set: {}".format(run_dir))
                run.update(state="completed", finished_at=status.get("updated_at"),
                           recovered_ledger_after_completion=True)
                _write_json(study_path, study)
                continue
            if run.get("state") == "running" and status and status.get("state") == "running" \
                    and status.get("phase") in {"calibrating", "evaluating"} \
                    and (run_dir / "model.pt").is_file():
                _resume_from_checkpoint(run, study, data_dir, source_dir, fold_history)
                _write_json(study_path, study)
                continue

            if run_dir.exists():
                if status and status.get("state") == "completed":
                    raise ValueError("run artifacts are complete but the study ledger is inconsistent")
                archived = _archive(run_dir, fold_history / "interrupted-runs",
                                    variant + "-seed-" + str(seed))
                run["prior_interrupted_attempt"] = str(archived)
            run.update(state="running", started_at=_now(), recovery_attempt=True)
            study.update(state="running", phase="running_model", active_run=variant + "/seed-" + str(seed),
                         updated_at=_now())
            _write_json(study_path, study)
            try:
                experiment.run_once(data_dir, variant, seed, configuration["epochs"],
                                    configuration["batch_size"], configuration["learning_rate"],
                                    configuration["requested_device"], run_dir,
                                    num_threads=configuration["threads"])
            except BaseException as error:
                run.update(state="failed", error=str(error), error_type=type(error).__name__,
                           finished_at=_now())
                study.update(state="failed", phase="failed", error=str(error),
                             error_type=type(error).__name__, updated_at=_now())
                _write_json(study_path, study)
                raise
            run.update(state="completed", finished_at=_now())
            study.pop("active_run", None)
            study["updated_at"] = _now()
            _write_json(study_path, study)

        summary_item = next(row for row in study["summaries"] if row["variant"] == variant)
        if summary_item.get("state") == "completed":
            for kind in ("json", "csv", "markdown"):
                artifact = Path(summary_item["artifacts"][kind])
                if not artifact.is_file() or artifact.stat().st_size == 0:
                    raise ValueError("completed summary is missing {}".format(artifact))
            continue
        output_dir = Path(summary_item["output_dir"])
        if output_dir.exists():
            _archive(output_dir, fold_history / "interrupted-summaries", variant)
        summary_item.update(state="running", started_at=_now())
        study.update(state="running", phase="writing_summary", active_summary=variant, updated_at=_now())
        _write_json(study_path, study)
        summary = reporting.summarize_runs(Path(summary_item["runs_dir"]))
        paths = reporting.write_summary(summary, output_dir)
        summary_item.update(state="completed", finished_at=_now(), artifacts=paths)
        study.pop("active_summary", None)
        study["updated_at"] = _now()
        _write_json(study_path, study)

    study.update(state="completed", phase="completed", finished_at=_now(), updated_at=_now())
    study.pop("active_run", None)
    study.pop("active_summary", None)
    _write_json(study_path, study)

    after = _tree_hashes(source_dir)
    if after != source_hashes or after != source_manifest["snapshot_before_run"]:
        raise ValueError("frozen source changed while recovering or completing the study")
    source_manifest["snapshot_after_run"] = after
    source_manifest["snapshot_unchanged"] = True
    source_manifest["recovery_verified_at"] = _now()
    _write_json(study_dir / "source_manifest.json", source_manifest)

    if launcher.get("state") == "running":
        original = dict(launcher)
        launcher["original_attempt"] = {
            "state": original.get("state"), "child_pid": original.get("child_pid"),
            "child_exit_code": original.get("child_exit_code"),
            "launcher_exit_code": original.get("launcher_exit_code"),
            "started_at": original.get("started_at"),
        }
    if launcher.get("state") == "running":
        launcher.update(state="completed_after_recovery", finished_at=_now(),
                        source_validity="verified_at_boundaries",
                        recovery={"method": "completed study from verified frozen source; resumed saved checkpoint where available",
                                  "exit_code": 0, "finished_at": _now(),
                                  "original_attempt_preserved": True,
                                  "source_snapshot_unchanged": True})
    elif launcher.get("state") == "completed_after_recovery":
        launcher["recovery"].update(exit_code=0, finished_at=_now(),
                                    source_snapshot_unchanged=True)
    elif launcher.get("state") == "completed":
        if launcher.get("child_exit_code") != 0 or launcher.get("launcher_exit_code") != 0:
            raise ValueError("completed launcher has a nonzero or missing original exit code")
    _write_json(launcher_path, launcher)
    return launcher


def _prepare_fold(target: str, fold_root: Path, manifest: dict, trusted_source: Path) -> None:
    from_source, models, reporting = _load_frozen(trusted_source)
    del from_source, models, reporting
    # Import preparation only from the source copy already checked against the
    # completed Silverado fold, so the third fold uses the same implementation.
    from cavlab.can_data import prepare

    fold_root.mkdir(parents=True, exist_ok=False)
    manifest_path = fold_root / "manifest.json"
    _write_json(manifest_path, manifest)
    prepared_dir = fold_root / "prepared"
    prepared = prepare(manifest_path, prepared_dir)
    _write_json(fold_root / "preparation.json", {
        "state": "completed", "finished_at": _now(),
        "manifest_sha256": _hash(manifest_path),
        "metadata_sha256": _hash(prepared_dir / "metadata.json"),
        "metadata": prepared,
    })


def _run_new_fold(target: str, fold_root: Path, manifest: dict, args, ledger: dict,
                  fold_row: dict) -> dict:
    _prepare_fold(target, fold_root, manifest,
                  Path(ledger["folds"][0]["study_dir"]) / "source")
    command = [sys.executable, "-B", "-m", "scripts.run_frozen_can_study",
               "--data", str(fold_root / "prepared"), "--out", str(fold_root / "study"),
               "--variants", *VARIANTS, "--seeds", *map(str, SEEDS),
               "--epochs", str(ledger["configuration"]["epochs"]),
               "--batch-size", "256", "--learning-rate", "0.001",
               "--device", ledger["configuration"]["requested_device"],
               "--threads", str(ledger["configuration"]["threads"]), "--run"]
    started = _now()
    fold_row.update(state="running", phase="model_comparison", started_at=started,
                    prepared_dir=str(fold_root / "prepared"), manifest=str(fold_root / "manifest.json"),
                    study_dir=str(fold_root / "study"), launcher_exit_code=None)
    _write_json(Path(ledger["out"]) / "orchestrator.json", ledger)
    stdout_path, stderr_path = fold_root / "launcher_stdout.log", fold_root / "launcher_stderr.log"
    with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
        result = subprocess.run(command, cwd=ROOT, stdout=stdout, stderr=stderr, check=False,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    launcher_path = fold_root / "study" / "launcher.json"
    if not launcher_path.is_file():
        raise RuntimeError("frozen-study launcher did not write launcher.json")
    launcher = _read(launcher_path)
    if result.returncode != 0:
        raise RuntimeError("new fold launcher failed with exit code {}".format(result.returncode))
    return {"target_vehicle": target, "state": "completed", "started_at": started,
            "finished_at": _now(), "launcher_exit_code": 0,
            "prepared_dir": str(fold_root / "prepared"), "manifest": str(fold_root / "manifest.json"),
            "study_dir": str(fold_root / "study"), "launcher": launcher}


def _lock(path: Path):
    try:
        descriptor = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            old = _read(path)
            old_pid = int(old.get("pid", -1))
        except Exception:
            old_pid = -1
        alive = False
        if old_pid > 0:
            try:
                os.kill(old_pid, 0)
                alive = True
            except OSError:
                pass
        if alive:
            raise RuntimeError("another recovery runner is already active (PID {})".format(old_pid))
        stale = path.with_name(path.name + ".stale-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
        os.replace(path, stale)
        descriptor = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump({"pid": os.getpid(), "started_at": _now()}, handle)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    out = args.root.expanduser().resolve()
    ledger_path = out / "orchestrator.json"
    if not ledger_path.is_file():
        parser.error("existing comparison orchestrator.json is required")
    lock_path = out / "resume.lock"
    _lock(lock_path)
    awake = False
    try:
        _set_awake(True)
        awake = os.name == "nt"
        ledger = _read(ledger_path)
        expected_manifest_hash = ledger.get("base_manifest_sha256")
        base_path = Path(ledger["base_manifest"])
        if _hash(base_path) != expected_manifest_hash:
            raise ValueError("pinned base manifest has changed")
        if ledger.get("git_revision") != subprocess.run(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                text=True, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
        ).stdout.strip():
            raise ValueError("repository commit differs from the original experiment")
        if ledger.get("state") == "completed":
            print("Comparison was already complete; nothing to resume.", flush=True)
            return 0
        if ledger.get("state") not in {"running", "resuming"}:
            raise ValueError("comparison is not in a resumable state: {}".format(ledger.get("state")))

        before = dict(ledger)
        if not (out / "orchestrator.before-recovery.json").exists():
            _write_json(out / "orchestrator.before-recovery.json", before)
        ledger.setdefault("recovery_attempts", []).append({"pid": os.getpid(), "started_at": _now(),
                                                            "reason": "host shutdown interrupted a running fold"})
        ledger["state"] = "resuming"
        ledger["updated_at"] = _now()
        _write_json(ledger_path, ledger)

        # Verify the already-finished first fold and all fixed identities before
        # acting on any partial work.
        first = ledger["folds"][0]
        if first.get("state") != "completed" or first.get("launcher_exit_code") != 0:
            raise ValueError("the completed Silverado fold failed its recorded outcome check")
        historical_source = out / "2016" / "study" / "source_manifest.json"
        sm = _read(historical_source)
        if not sm.get("copy_verified") or sm.get("snapshot_before_run") != sm.get("snapshot_after_run"):
            raise ValueError("the Silverado fold's frozen source snapshot is not verified")
        trust_source = out / "2016" / "study" / "source"
        if _tree_hashes(trust_source) != sm["snapshot_after_run"]:
            raise ValueError("the completed fold's frozen source changed after its run")

        base = _read(base_path)
        manifest_by_target = {target: _fold_manifest(base_path, base, target) for target in FOLDS}
        for target in FOLDS[:2]:
            fold_root = out / target.split()[0].lower()
            existing_manifest = _read(fold_root / "manifest.json")
            if existing_manifest != manifest_by_target[target]:
                raise ValueError("existing fold manifest differs from the pinned fixed design")

        # Finish/recover the Forester fold from its original verified source copy.
        forester_row = ledger["folds"][1]
        forester_root = out / "2017"
        forester_row.update(state="resuming", phase="recovering_saved_results")
        _write_json(ledger_path, ledger)
        forester_launcher = _complete_study(forester_root / "study", forester_root / "study" / "recovery")
        forester_row.update(state="completed", finished_at=_now(), launcher_exit_code=0,
                            recovered_after_power_loss=True,
                            recovery_exit_code=forester_launcher.get("recovery", {}).get("exit_code", 0),
                            launcher=forester_launcher)
        _write_json(ledger_path, ledger)

        # Run or resume the final Traverse fold. A new fold gets a fresh data
        # directory; an existing partial fold is only resumed after identity checks.
        target = FOLDS[2]
        fold_row = ledger["folds"][2]
        fold_root = out / target.split()[0].lower()
        if fold_root.exists():
            if not (fold_root / "manifest.json").is_file():
                raise ValueError("partial Traverse fold exists without a manifest; preserved for inspection")
            if _read(fold_root / "manifest.json") != manifest_by_target[target]:
                raise ValueError("existing Traverse fold manifest differs from the fixed design")
            if not (fold_root / "preparation.json").is_file():
                raise ValueError("partial Traverse preparation has no completion record; preserved for inspection")
            if not (fold_root / "study" / "launcher.json").is_file():
                raise ValueError("partial Traverse study lacks a launcher record; preserved for inspection")
            launcher = _complete_study(fold_root / "study", fold_root / "study" / "recovery")
            fold_row.update(state="completed", finished_at=_now(), launcher_exit_code=0,
                            recovered_after_power_loss=launcher.get("state") == "completed_after_recovery",
                            recovery_exit_code=launcher.get("recovery", {}).get("exit_code"), launcher=launcher)
        else:
            fold_row.update(state="preparing", started_at=_now())
            _write_json(ledger_path, ledger)
            result = _run_new_fold(target, fold_root, manifest_by_target[target], None, ledger, fold_row)
            fold_row.update(result)

        ledger.update(state="completed", phase="completed", finished_at=_now(), updated_at=_now())
        ledger["recovery_attempts"][-1].update(state="completed", finished_at=_now(), exit_code=0)
        _write_json(ledger_path, ledger)
        print("Resumed comparison completed and saved to {}".format(ledger_path), flush=True)
        return 0
    except BaseException as error:
        try:
            ledger = _read(ledger_path)
            ledger.update(state="failed", recovery_error=str(error),
                          recovery_error_type=type(error).__name__, updated_at=_now())
            if ledger.get("recovery_attempts"):
                ledger["recovery_attempts"][-1].update(state="failed", error=str(error),
                                                        error_type=type(error).__name__, finished_at=_now())
            _write_json(ledger_path, ledger)
        except Exception:
            pass
        traceback.print_exc()
        return 1
    finally:
        if awake:
            _set_awake(False)
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
