"""Prepare captures, train the five models, and report frozen-threshold results."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .can_data import WindowDataset, prepare
from .can_models import build_model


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
            scores.extend(model.score(x, ids).cpu().numpy().tolist())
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
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and precision + recall else None)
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
        alerts = _merged(by_capture[segment["capture"]])
        if segment["role"] == "benign":
            false_count += len(alerts)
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
            hits = [end for start, end in alerts if start <= attack_end and end >= attack_start]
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
            "detection_delay_s_all": delays}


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


def run_once(processed_dir, variant, seed, epochs, batch_size, learning_rate, device_name, run_dir):
    _seed(seed)
    device = torch.device(device_name if device_name != "auto" else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    train = WindowDataset(processed_dir, "train", variant)
    cal = WindowDataset(processed_dir, "cal", variant)
    test = WindowDataset(processed_dir, "test", variant)
    if not min(len(train), len(cal), len(test)):
        raise ValueError("all three splits need at least one window")
    model = build_model(variant, len(train.vocabulary)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    history = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        windows = 0
        for batch in _loader(train, batch_size, True):
            x, ids = _inputs(batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = model.score(x, ids).mean()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(x)
            windows += len(x)
        mean_loss = total_loss / windows
        history.append(mean_loss)
        print("{} seed {} epoch {}/{} train loss {:.6f}".format(
            variant, seed, epoch + 1, epochs, mean_loss), flush=True)
    run_dir.mkdir(parents=True, exist_ok=False)
    torch.save(model.state_dict(), run_dir / "model.pt")
    calibrated = _score(model, _loader(cal, batch_size, False), device)
    if np.any(calibrated["label"]):
        raise ValueError("calibration split contains attack labels")
    threshold = float(np.quantile(calibrated["score"], 0.99, method="higher"))
    scored = _score(model, _loader(test, batch_size, False), device)
    flagged = scored["score"] > threshold
    metrics = _counts(scored["label"], flagged)
    metrics["average_precision"] = _average_precision(scored["label"], scored["score"])
    metrics["threshold"] = threshold
    metrics["calibration_fpr"] = float(np.mean(calibrated["score"] > threshold))
    metrics["per_family"] = {}
    for family in sorted(set(scored["family"])):
        mask = scored["family"] == family
        metrics["per_family"][str(family)] = _counts(scored["label"][mask], flagged[mask])
    metrics["episodes"] = _episodes(processed_dir, scored, flagged)
    metrics["latency"] = _latency(model, test, device)
    prepared = json.loads((Path(processed_dir) / "metadata.json").read_text(encoding="utf-8"))
    config = {"variant": variant, "seed": seed, "epochs": epochs,
              "batch_size": batch_size, "learning_rate": learning_rate,
              "device": str(device), "parameters": sum(p.numel() for p in model.parameters()),
              "torch_version": torch.__version__, "numpy_version": np.__version__,
              "processed_dir": str(Path(processed_dir).resolve()),
              "data_manifest_sha256": prepared["manifest_sha256"],
              "run_time": datetime.now().isoformat()}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (run_dir / "train_loss.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    np.savez_compressed(run_dir / "test_scores.npz", **scored, flagged=flagged)
    curve = _precision_recall(scored["label"], scored["score"])
    if curve is not None:
        np.savez_compressed(run_dir / "precision_recall.npz", **curve)
    print("Saved {}".format(run_dir))
    return metrics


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
    run.add_argument("--out", type=Path, default=Path("runs") / "can")
    report = commands.add_parser("summarize")
    report.add_argument("--runs", type=Path, required=True,
                        help="directory containing seed-* folders")
    args = parser.parse_args()
    if args.command == "prepare":
        meta = prepare(args.manifest, args.out)
        print("Prepared {} segments for {}".format(len(meta["segments"]), meta["dataset"]))
        return
    if args.command == "summarize":
        values = defaultdict(list)
        paths = sorted(args.runs.glob("seed-*/metrics.json"))
        if not paths:
            parser.error("no seed-*/metrics.json files found")
        for path in paths:
            metrics = json.loads(path.read_text(encoding="utf-8"))
            for key in ("precision", "recall", "f1", "fpr", "average_precision"):
                if metrics[key] is not None:
                    values[key].append(metrics[key])
            for family, family_metrics in metrics["per_family"].items():
                if family_metrics["recall"] is not None:
                    values["family/" + family + "/recall"].append(family_metrics["recall"])
        summary = {key: {"mean": float(np.mean(items)),
                         "sample_sd": float(np.std(items, ddof=1)) if len(items) > 1 else None,
                         "runs": len(items)} for key, items in values.items()}
        print(json.dumps(summary, indent=2))
        return
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch size, and learning rate must be positive")
    for seed in args.seeds:
        run_dir = args.out / args.data.name / args.variant / "seed-{}".format(seed)
        run_once(args.data, args.variant, seed, args.epochs, args.batch_size,
                 args.learning_rate, args.device, run_dir)


if __name__ == "__main__":
    main()
