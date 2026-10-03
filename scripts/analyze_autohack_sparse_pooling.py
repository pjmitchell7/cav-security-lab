"""Compare mean and sparse-event pooling on saved AutoHack model checkpoints.

This is exploratory development analysis. It reuses trained weights, calibrates
each pooling rule on clean calibration windows, and evaluates the already-used
official test session. It does not train or select a model on test labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cavlab.can_data import WindowDataset
from cavlab.can_experiment import _inputs, _loader
from cavlab.can_models import build_model
from scripts.summarize_autohack_families import _load_frame_labels, _window_family_masks


POOLING = ("mean", "top4_mean", "max")
FAMILIES = ("DoS", "Fuzzing", "Replay", "Spoofing", "UDS_Spoofing")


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


def _per_frame_loss(model, x: torch.Tensor, ids: torch.Tensor, variant: str) -> torch.Tensor:
    """Return one reconstruction/anomaly contribution for each frame."""
    if variant == "dense":
        flat = x.reshape(x.shape[0], -1)
        reconstructed = model.layers(flat).reshape_as(x)
        return (reconstructed - x).square().mean(dim=-1)

    encoded = torch.cat([x, model.embedding(ids)], dim=-1) if model.use_id_embedding else x
    _, hidden = model.encoder(encoded)
    code = torch.tanh(model.latent(hidden[-1]))
    steps = code.unsqueeze(1).expand(-1, x.shape[1], -1)
    decoded, _ = model.decoder(steps)
    continuous = model.continuous_head(decoded)
    frame_loss = (continuous - x).square().mean(dim=-1)
    if model.use_id_embedding:
        logits = model.id_head(decoded)
        frame_loss = frame_loss + 0.2 * F.cross_entropy(
            logits.transpose(1, 2), ids, reduction="none")
    return frame_loss


def _pool(frame_loss: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        "mean": frame_loss.mean(dim=1),
        "top4_mean": torch.topk(frame_loss, k=4, dim=1).values.mean(dim=1),
        "max": frame_loss.max(dim=1).values,
    }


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


def _score_dataset(model, dataset: WindowDataset, variant: str, device: torch.device) -> tuple[dict, np.ndarray]:
    outputs = {name: [] for name in POOLING}
    labels = []
    model.eval()
    with torch.inference_mode():
        for batch in _loader(dataset, 256, False):
            x, ids = _inputs(batch, device)
            frame_loss = _per_frame_loss(model, x, ids, variant)
            if not torch.isfinite(frame_loss).all():
                raise ValueError("non-finite per-frame loss in {}".format(variant))
            for name, values in _pool(frame_loss).items():
                outputs[name].append(values.cpu().numpy())
            labels.append(batch["label"].numpy().astype(bool))
    return ({name: np.concatenate(values) for name, values in outputs.items()},
            np.concatenate(labels))


def analyze(study_dir: Path, variants: tuple[str, ...] = ("id", "combined"),
            output_dir: Path | None = None) -> dict:
    study_dir = study_dir.expanduser().resolve()
    study = _read_json(study_dir / "study.json")
    if study.get("state") != "completed":
        raise ValueError("study must be completed")
    if any(name not in study["configuration"]["variants"] for name in variants):
        raise ValueError("requested variants are not present in this study")
    data_dir = Path(study["configuration"]["processed_dir"]).resolve()
    metadata = _read_json(data_dir / "metadata.json")
    sidecar_info = metadata["autohack_import"]["per_frame_label_sidecar"]
    test_segment = next(row for row in metadata["segments"] if row["split"] == "test")
    test_frames = np.load(data_dir / test_segment["file"], mmap_mode="r", allow_pickle=False)
    frame_codes, frame_family_counts = _load_frame_labels(
        data_dir / sidecar_info["file"], sidecar_info["sha256"],
        len(test_frames), test_frames["label"])
    if frame_family_counts != metadata["autohack_import"]["validation"]["test_label_counts"]:
        raise ValueError("sidecar family counts differ from import metadata")
    family_starts, family_masks = _window_family_masks(
        frame_codes, int(metadata["window"]), int(metadata["hop"]))

    run_items = [item for item in study["runs"] if item["variant"] in variants]
    if len(run_items) != len(variants) * len(study["configuration"]["seeds"]):
        raise ValueError("requested variants do not have complete seed sets")
    run_results = []
    for item in run_items:
        run_dir = Path(item["run_dir"])
        config = _read_json(run_dir / "config.json")
        if config.get("device") != "cuda" or config.get("variant") != item["variant"]:
            raise ValueError("run configuration differs from this study")
        for filename, expected in config["dataset_artifacts_sha256"].items():
            if _sha256(data_dir / filename) != expected:
                raise ValueError("prepared data hash mismatch: {}".format(filename))
        torch.set_num_threads(int(config["num_threads"]))
        device = torch.device(config["device"])
        model = build_model(item["variant"], len(np.load(data_dir / "vocabulary.npy", allow_pickle=False)))
        model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device, weights_only=True))
        model.to(device)

        cal_dataset = WindowDataset(data_dir, "cal", item["variant"])
        test_dataset = WindowDataset(data_dir, "test", item["variant"])
        cal_scores, cal_labels = _score_dataset(model, cal_dataset, item["variant"], device)
        test_scores, test_labels = _score_dataset(model, test_dataset, item["variant"], device)
        if np.any(cal_labels) or len(test_labels) != len(family_starts):
            raise ValueError("window labels/counts do not match the calibration/test protocol")

        # Mean pooling must reproduce the original stored model score exactly
        # within floating-point tolerance before alternate pooling is considered.
        with np.load(run_dir / "calibration_scores.npz", allow_pickle=False) as stored:
            if not np.allclose(cal_scores["mean"], stored["score"], rtol=1e-5, atol=1e-6):
                raise ValueError("reconstructed mean score differs from saved calibration scores")
        with np.load(run_dir / "test_scores.npz", allow_pickle=False) as stored:
            if (not np.array_equal(test_labels, stored["label"].astype(bool))
                    or not np.allclose(test_scores["mean"], stored["score"], rtol=1e-5, atol=1e-6)):
                raise ValueError("reconstructed mean score/labels differ from saved test outputs")

        for pool_name in POOLING:
            threshold = float(np.quantile(cal_scores[pool_name], 0.99, method="higher"))
            flagged = test_scores[pool_name] > threshold
            overall = _counts(test_labels, flagged)
            family_recall = {
                family: float(np.count_nonzero(flagged & family_masks[family]) /
                              np.count_nonzero(family_masks[family]))
                for family in FAMILIES
            }
            run_results.append({
                "variant": item["variant"], "seed": int(item["seed"]),
                "pooling": pool_name, "threshold": threshold,
                "calibration_fpr": float(np.mean(cal_scores[pool_name] > threshold)),
                "test_windows": len(test_labels), "overall": overall,
                "family_window_recall": family_recall,
                "mean_score_reproduction_max_abs_error": float(np.max(np.abs(
                    test_scores["mean"] - np.load(run_dir / "test_scores.npz", allow_pickle=False)["score"]))),
                "model_sha256": _sha256(run_dir / "model.pt"),
            })
        del model, cal_dataset, test_dataset
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summaries = []
    for variant in variants:
        for pool_name in POOLING:
            rows = [row for row in run_results
                    if row["variant"] == variant and row["pooling"] == pool_name]
            def mean_sd(values):
                return {"mean": float(np.mean(values)),
                        "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                        "per_seed": values}
            summaries.append({
                "variant": variant, "pooling": pool_name, "seed_count": len(rows),
                "precision": mean_sd([row["overall"]["precision"] for row in rows]),
                "recall": mean_sd([row["overall"]["recall"] for row in rows]),
                "f1": mean_sd([row["overall"]["f1"] for row in rows]),
                "negative_window_fpr": mean_sd([row["overall"]["fpr"] for row in rows]),
                "calibration_fpr": mean_sd([row["calibration_fpr"] for row in rows]),
                "family_window_recall": {
                    family: mean_sd([row["family_window_recall"][family] for row in rows])
                    for family in FAMILIES
                },
            })

    result = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "Exploratory pooling comparison on an already-used test session; saved model weights reused, no training performed.",
        "study_dir": str(study_dir), "data_dir": str(data_dir),
        "metadata_sha256": _sha256(data_dir / "metadata.json"),
        "test_label_sidecar_sha256": sidecar_info["sha256"],
        "test_frames": len(test_frames), "test_windows": len(family_starts),
        "test_positive_windows": int(np.count_nonzero(test_labels)),
        "test_negative_windows": int(np.count_nonzero(~test_labels)),
        "window_frames": int(metadata["window"]), "hop_frames": int(metadata["hop"]),
        "calibration_quantile": 0.99, "calibration_method": "higher",
        "variants": list(variants), "run_results": run_results,
        "variant_pooling_summaries": summaries,
        "limitations": [
            "The official test session already informed model development; these comparisons are diagnostic, not untouched validation.",
            "Thresholds are recalibrated for each pooling rule on benign calibration windows, not tuned on test labels.",
            "Windows overlap by 32 frames and family supports overlap where attack types meet.",
            "No normal-only test capture is available; FPR is over negative windows in the mixed test session.",
            "An improvement in window recall can increase false alerts and does not demonstrate vehicle safety.",
        ],
    }
    output_dir = (output_dir or study_dir / "sparse-pooling-diagnostics").expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError("refusing to overwrite sparse pooling results: {}".format(output_dir))
    output_dir.mkdir(parents=True)
    (output_dir / "results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def pct(value):
        return "—" if value is None else "{:.2f}%".format(value * 100)
    lines = [
        "# AutoHack sparse-event pooling diagnostics", "",
        "Exploratory only: this official test session has already informed model development. No model was retrained. Each rule's threshold was set from clean calibration windows at the 99th percentile.", "",
        "| Variant | Pooling | Precision | Recall | Negative-window FPR | F1 | DoS | Fuzzing | Replay | Spoofing | UDS spoofing |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for summary in summaries:
        lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
            summary["variant"], summary["pooling"], pct(summary["precision"]["mean"]),
            pct(summary["recall"]["mean"]), pct(summary["negative_window_fpr"]["mean"]),
            pct(summary["f1"]["mean"]),
            " | ".join(pct(summary["family_window_recall"][family]["mean"])
                       for family in FAMILIES)))
    lines.extend([
        "",
        "The mean-pooling path was checked against each run's stored calibration and test scores before computing top-four-mean and maximum per-frame scores. Calibration FPR describes the same windows used to choose each threshold; it is not a held-out estimate.",
        "",
        "A window is positive when any frame is labeled as attack. Family recall counts windows containing at least one frame of that family; overlapping windows and family masks are correlated.",
        "",
        "This is offline single-vehicle C-CAN analysis, not live monitoring or vehicle-safety validation.",
    ])
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"output_dir": str(output_dir), "runs": len(run_results),
            "summary": str(output_dir / "summary.md"), "test_windows": len(family_starts)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True, help="completed study directory")
    parser.add_argument("--variants", nargs="+", choices=("id", "combined"),
                        default=("id", "combined"), help="saved checkpoint families to analyze")
    parser.add_argument("--output", type=Path, help="new output directory")
    args = parser.parse_args()
    print(json.dumps(analyze(args.study, tuple(args.variants), args.output), indent=2))


if __name__ == "__main__":
    main()
