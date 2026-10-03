"""Prepare captures, train the five models, and report frozen-threshold results."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import time
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .can_data import WINDOW, WindowDataset, prepare
from .can_models import build_model


PROTOCOL = {
    "version": 3, "window_frames": WINDOW, "hop_frames": 32,
    "splits": "benign chronological 60/20/20 before windowing; attacks test only; mixed train/cal captures require positive-window exclusion",
    "preprocessing": "training-only vocabulary and benign-frame population z-score; log1p timing in seconds; timing history resets after positive frames in mixed train/cal captures; source ordering transformations are declared in the input manifest and retained in prepared metadata",
    "positive_window": "test window is positive when any frame is attack-labeled; mixed train/cal positive windows are excluded",
    "calibration": {"population": "benign calibration windows", "quantile": 0.99,
                    "method": "higher", "decision": "score > threshold"},
    "optimizer": {"name": "Adam", "weight_decay": 1e-5},
    "loss": "mean continuous reconstruction MSE; embedding variants add 0.2 mean categorical ID cross-entropy",
    "attack_episode_gap_s": 1.0,
    "episode_hit": "flagged window contains an injected frame from that episode; score available at window end",
    "false_alert_episode": "merge overlapping flagged windows in benign-role test captures",
    "latency": "batch-one forward pass, 10 warmup and 100 measured repetitions; excludes parsing/windowing",
    "selection": "fixed final epoch; no selection or threshold tuning on test attacks",
}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _provenance(processed_dir, metadata):
    source = Path(__file__).resolve().parent
    files = ("can_data.py", "can_models.py", "can_experiment.py", "can_reporting.py")
    source_hashes = {name: _sha256(source / name) for name in files}
    artifacts = {"metadata.json", "scaler.npz", "vocabulary.npy"}
    artifacts.update(segment["file"] for segment in metadata["segments"])
    artifact_hashes = {name: _sha256(processed_dir / name) for name in sorted(artifacts)}
    revision = None
    try:
        result = subprocess.run(["git", "-C", str(source.parent), "rev-parse", "HEAD"],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                timeout=3, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode == 0:
            revision = result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return {"git_revision": revision, "source_files_sha256": source_hashes,
            "source_sha256": _json_hash(source_hashes),
            "dataset_artifacts_sha256": artifact_hashes,
            "dataset_metadata_sha256": artifact_hashes["metadata.json"],
            "data_manifest_sha256": metadata["manifest_sha256"],
            "protocol": PROTOCOL, "protocol_sha256": _json_hash(PROTOCOL)}


def _loader(dataset, batch_size, shuffle):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, pin_memory=torch.cuda.is_available())


def _inputs(batch, device):
    return batch["x"].to(device=device, dtype=torch.float32), batch["ids"].to(
        device=device, dtype=torch.long)


def _seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def _score(model, loader, device):
    model.eval()
    scores = []
    labels = []
    captures = []
    families = []
    starts = []
    ends = []
    with torch.no_grad():
        for batch in loader:
            x, ids = _inputs(batch, device)
            values = model.score(x, ids)
            if not torch.isfinite(values).all():
                raise ValueError("Model produced non-finite anomaly scores")
            scores.extend(values.cpu().numpy().tolist())
            labels.extend(batch["label"].numpy().tolist())
            captures.extend(batch["capture"])
            families.extend(batch["family"])
            starts.extend(batch["start_s"].numpy().tolist())
            ends.extend(batch["end_s"].numpy().tolist())
    return {"score": np.asarray(scores, dtype=np.float32),
            "label": np.asarray(labels, dtype=np.int8),
            "capture": np.asarray(captures), "family": np.asarray(families),
            "start_s": np.asarray(starts), "end_s": np.asarray(ends)}


def _counts(labels, flagged):
    labels = np.asarray(labels, dtype=bool)
    flagged = np.asarray(flagged, dtype=bool)
    tp = int(np.count_nonzero(labels & flagged))
    fp = int(np.count_nonzero(~labels & flagged))
    tn = int(np.count_nonzero(~labels & ~flagged))
    fn = int(np.count_nonzero(labels & ~flagged))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    fpr = fp / (fp + tn) if fp + tn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": precision, "recall": recall,
            "f1": f1, "fpr": fpr}


def _average_precision(labels, scores):
    positives = int(np.count_nonzero(labels))
    if positives == 0:
        return None
    curve = _precision_recall(labels, scores)
    increments = np.diff(np.r_[0, curve["recall"]])
    return float(np.sum(increments * curve["precision"]))


def _precision_recall(labels, scores):
    positives = int(np.count_nonzero(labels))
    if not positives:
        return None
    order = np.argsort(-scores, kind="stable")
    ordered_scores = scores[order]
    true_so_far = np.cumsum(labels[order].astype(bool))
    ranks = np.arange(1, len(labels) + 1)
    last_for_score = np.r_[np.flatnonzero(np.diff(ordered_scores) != 0), len(scores) - 1]
    return {"threshold": ordered_scores[last_for_score],
            "precision": true_so_far[last_for_score] / ranks[last_for_score],
            "recall": true_so_far[last_for_score] / positives}


def _merged(intervals):
    result = []
    for first, last in sorted(intervals):
        if result and first <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], last))
        else:
            result.append((first, last))
    return result


def _episodes(processed_dir, scored, flagged):
    metadata = json.loads((Path(processed_dir) / "metadata.json").read_text(encoding="utf-8"))
    by_capture = defaultdict(list)
    for i, capture in enumerate(scored["capture"]):
        if flagged[i]:
            by_capture[str(capture)].append((float(scored["start_s"][i]),
                                             float(scored["end_s"][i])))
    false_count = 0
    benign_seconds = 0.0
    found = 0
    attacks = 0
    delays = []
    for segment in metadata["segments"]:
        if segment["split"] != "test":
            continue
        frames = np.load(Path(processed_dir) / segment["file"], mmap_mode="r")
        alerts = by_capture[segment["capture"]]
        if segment["role"] == "benign":
            false_count += len(_merged(alerts))
            benign_seconds += max(0, float(frames["timestamp"][-1] - frames["timestamp"][0]))
            continue
        attack_times = frames["timestamp"][frames["label"] == 1]
        if len(attack_times):
            boundaries = np.flatnonzero(np.diff(attack_times) > 1.0) + 1
            attack_groups = np.split(attack_times, boundaries)
        else:
            attack_groups = []
        for group in attack_groups:
            attack_start = float(group[0])
            attack_end = float(group[-1])
            attacks += 1
            candidates = [(start, end) for start, end in alerts if start <= attack_end and end >= attack_start]
            hits = []
            for start, end in candidates:
                position = np.searchsorted(group, start, side="left")
                if position < len(group) and group[position] <= end:
                    hits.append(end)
            if hits:
                found += 1
                delays.append(max(0, min(hits) - attack_start))
    return {"false_alert_episodes": false_count,
            "benign_test_hours": benign_seconds / 3600,
            "false_alert_episodes_per_hour": false_count / (benign_seconds / 3600)
            if benign_seconds else None,
            "attack_episodes": attacks, "detected_attack_episodes": found,
            "attack_episode_detection_rate": found / attacks if attacks else None,
            "detection_delay_s_median": float(np.median(delays)) if delays else None,
            "detection_delay_s_all": delays,
            "method": {"attack_gap_s": 1.0, "hit_requires_injected_frame_in_flagged_window": True,
                       "delay_population": "detected episodes only; undetected episodes excluded",
                       "false_alert_exposure": "elapsed duration of benign-role test captures, including internal gaps"}}


def _latency(model, dataset, device):
    x = torch.from_numpy(dataset[0]["x"]).unsqueeze(0).to(device)
    ids = torch.from_numpy(dataset[0]["ids"]).unsqueeze(0).long().to(device)
    model.eval()
    durations = []
    with torch.no_grad():
        for i in range(110):
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            model.score(x, ids)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if i >= 10:
                durations.append((time.perf_counter() - start) * 1000)
    return {"batch_size": 1, "forward_median_ms": float(np.median(durations)),
            "forward_p95_ms": float(np.percentile(durations, 95)),
            "device": str(device), "note": "model forward pass only"}


def run_once(processed_dir, variant, seed, epochs, batch_size, learning_rate, device_name, run_dir,
             num_threads=2, deterministic=True):
    processed_dir, run_dir = Path(processed_dir).resolve(), Path(run_dir).resolve()
    if epochs < 1 or batch_size < 1 or num_threads < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Epochs, batch size, thread count and learning rate must be positive")
    if not 0 <= seed <= 4294967295:
        raise ValueError("Seed must fit an unsigned 32-bit integer")
    # Reserve output before loading data or training; never overwrite a prior run.
    run_dir.mkdir(parents=True, exist_ok=False)
    started = _now()
    clock = time.perf_counter()
    phase = "initializing"
    def progress(current, **fields):
        _write_json(run_dir / "status.json", dict(
            schema_version=2, state="running", phase=current, started_at=started,
            updated_at=_now(), elapsed_s=time.perf_counter() - clock, **fields))
    try:
        progress(phase)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.set_num_threads(num_threads)
        torch.use_deterministic_algorithms(deterministic)
        _seed(seed)
        device = torch.device(device_name if device_name != "auto" else
                              ("cuda" if torch.cuda.is_available() else "cpu"))
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in this Python environment; use --device cpu or a CUDA-enabled environment")
        train = WindowDataset(processed_dir, "train", variant)
        cal = WindowDataset(processed_dir, "cal", variant)
        test = WindowDataset(processed_dir, "test", variant)
        if not min(len(train), len(cal), len(test)):
            raise ValueError("All three splits need at least one window")
        # Enforce benign-only fitting even when consuming externally prepared arrays.
        for dataset in (train, cal):
            for segment_index, (row, frames) in enumerate(dataset.segments):
                if row["role"] == "benign":
                    if np.any(frames["label"]):
                        raise ValueError("Benign training/calibration segments contain attack frames")
                    continue
                if row["role"] != "mixed" or row.get("exclude_attack_windows") is not True:
                    raise ValueError("Training and calibration must use benign data or masked mixed data")
                starts = dataset.window_starts[segment_index]
                prefix = np.empty(len(frames) + 1, dtype=np.int64)
                prefix[0] = 0
                np.cumsum(frames["label"], dtype=np.int64, out=prefix[1:])
                if np.any(prefix[starts + WINDOW] != prefix[starts]):
                    raise ValueError("A training/calibration window includes attack-labeled frames")
        config = _provenance(processed_dir, train.meta)
        model = build_model(variant, len(train.vocabulary)).to(device)
        config.update(schema_version=2, variant=variant, seed=seed, epochs=epochs,
                      batch_size=batch_size, learning_rate=learning_rate, num_threads=num_threads,
                      deterministic=deterministic, device=str(device), requested_device=device_name,
                      parameters=sum(p.numel() for p in model.parameters()),
                      torch_version=torch.__version__, numpy_version=np.__version__,
                      python_version=platform.python_version(), platform=platform.platform(),
                      processed_dir=str(processed_dir), run_time=started,
                      split_windows={"train": len(train), "cal": len(cal), "test": len(test)})
        _write_json(run_dir / "config.json", config)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
        history = []
        phase = "training"
        for epoch in range(epochs):
            model.train()
            total_loss, windows = 0.0, 0
            for batch in _loader(train, batch_size, True):
                x, ids = _inputs(batch, device)
                optimizer.zero_grad(set_to_none=True)
                loss = model.score(x, ids).mean()
                if not torch.isfinite(loss):
                    raise ValueError("Training produced non-finite loss")
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach()) * len(x)
                windows += len(x)
            mean_loss = total_loss / windows
            history.append(mean_loss)
            _write_json(run_dir / "train_loss.json", history)
            progress(phase, epoch=epoch + 1, epochs=epochs, train_loss=mean_loss)
            print("{} seed {} epoch {}/{} train loss {:.6f}".format(
                variant, seed, epoch + 1, epochs, mean_loss), flush=True)
        torch.save(model.state_dict(), run_dir / "model.pt")
        phase = "calibrating"
        progress(phase)
        calibrated = _score(model, _loader(cal, batch_size, False), device)
        if np.any(calibrated["label"]):
            raise ValueError("Calibration split contains attack labels")
        threshold = float(np.quantile(calibrated["score"], 0.99, method="higher"))
        # Freeze and persist the operating point before evaluating attacks.
        np.savez_compressed(run_dir / "calibration_scores.npz", **calibrated)
        _write_json(run_dir / "calibration.json", {
            "threshold": threshold, "decision": "score > threshold", "quantile": 0.99,
            "method": "higher", "windows": len(calibrated["score"]), "attack_windows": 0,
            "realized_fpr": float(np.mean(calibrated["score"] > threshold)),
            "frozen_at": _now(), "dataset_metadata_sha256": config["dataset_metadata_sha256"]})
        phase = "evaluating"
        progress(phase)
        scored = _score(model, _loader(test, batch_size, False), device)
        flagged = scored["score"] > threshold
        metrics = _counts(scored["label"], flagged)
        metrics.update(average_precision=_average_precision(scored["label"], scored["score"]),
                       threshold=threshold,
                       calibration_fpr=float(np.mean(calibrated["score"] > threshold)), per_family={})
        family_curves = {}
        families = sorted(set(scored["family"]))
        for index, family in enumerate(families):
            mask = scored["family"] == family
            metrics["per_family"][str(family)] = _counts(scored["label"][mask], flagged[mask])
            curve = _precision_recall(scored["label"][mask], scored["score"][mask])
            if curve is not None:
                for key, values in curve.items():
                    family_curves["family{}_{}".format(index, key)] = values
        np.savez_compressed(run_dir / "per_family_pr.npz", family_names=np.asarray(families), **family_curves)
        normal_captures = [row["capture"] for row in train.meta["segments"]
                           if row["split"] == "test" and row["role"] == "benign"]
        normal_mask = np.isin(scored["capture"], normal_captures)
        metrics["normal_holdout"] = _counts(scored["label"][normal_mask], flagged[normal_mask])
        metrics["metric_populations"] = {
            "fpr": "all nonattack-labeled test windows, including normal windows in attack captures",
            "normal_holdout": "test windows from benign-role captures only",
            "calibration_fpr": "benign calibration windows used to set the frozen threshold",
            "recall": "test windows with at least one injected frame"}
        metrics["episodes"] = _episodes(processed_dir, scored, flagged)
        metrics["latency"] = _latency(model, test, device)
        _write_json(run_dir / "metrics.json", metrics)
        np.savez_compressed(run_dir / "test_scores.npz", **scored, flagged=flagged)
        curve = _precision_recall(scored["label"], scored["score"])
        np.savez_compressed(run_dir / "precision_recall.npz", **(
            curve if curve is not None else {key: np.asarray([], dtype=np.float64)
                                              for key in ("threshold", "precision", "recall")}))
        _write_json(run_dir / "status.json", {
            "schema_version": 2, "state": "completed", "phase": "completed",
            "started_at": started, "updated_at": _now(), "elapsed_s": time.perf_counter() - clock})
        print("Saved {}".format(run_dir), flush=True)
        return metrics
    except BaseException as error:
        _write_json(run_dir / "status.json", {
            "schema_version": 2, "state": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            "phase": phase, "started_at": started, "updated_at": _now(),
            "elapsed_s": time.perf_counter() - clock, "error": str(error),
            "error_type": type(error).__name__})
        (run_dir / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


def main():
    parser = argparse.ArgumentParser(description="CAN IDS thesis experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--manifest", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    run = commands.add_parser("run")
    run.add_argument("--data", type=Path, required=True)
    run.add_argument("--variant", choices=["dense", "sequence", "id", "timing", "combined"],
                     required=True)
    run.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    run.add_argument("--epochs", type=int, default=30)
    run.add_argument("--batch-size", type=int, default=256)
    run.add_argument("--learning-rate", type=float, default=0.001)
    run.add_argument("--device", default="auto")
    run.add_argument("--threads", type=int, default=2, help="CPU compute threads (also recorded in each run)")
    run.add_argument("--out", type=Path, default=Path("runs") / "can")
    report = commands.add_parser("summarize")
    report.add_argument("--runs", type=Path, required=True,
                        help="directory containing seed-* folders")
    report.add_argument("--out", type=Path, help="new directory for JSON, CSV and Markdown summary")
    report.add_argument("--allow-legacy", action="store_true", help="explicitly summarize old runs with incomplete provenance")
    args = parser.parse_args()
    if args.command == "prepare":
        meta = prepare(args.manifest, args.out)
        print("Prepared {} segments for {}".format(len(meta["segments"]), meta["dataset"]))
        return
    if args.command == "summarize":
        from .can_reporting import summarize_runs, write_summary
        try:
            summary = summarize_runs(args.runs, allow_legacy=args.allow_legacy)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(json.dumps(summary, indent=2))
        if args.out:
            print(json.dumps(write_summary(summary, args.out), indent=2))
        return
    if args.epochs < 1 or args.batch_size < 1 or args.threads < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("epochs, batch size, thread count and learning rate must be positive")
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed <= 4294967295 for seed in args.seeds):
        parser.error("seeds must be distinct unsigned 32-bit integers")
    destinations = [args.out / args.data.name / args.variant / "seed-{}".format(seed) for seed in args.seeds]
    if any(path.exists() for path in destinations):
        parser.error("a seed output directory already exists; choose a fresh --out before training")
    for seed in args.seeds:
        run_dir = args.out / args.data.name / args.variant / "seed-{}".format(seed)
        run_once(args.data, args.variant, seed, args.epochs, args.batch_size,
                 args.learning_rate, args.device, run_dir, num_threads=args.threads)


if __name__ == "__main__":
    main()
