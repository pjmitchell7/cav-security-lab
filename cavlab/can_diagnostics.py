"""Describe a saved CAN result without fitting models or changing its threshold."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


QUANTILES = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)
FRACTION_BINS = (("0", 0, 0), ("(0, 0.10]", 0, 0.10),
                 ("(0.10, 0.25]", 0.10, 0.25),
                 ("(0.25, 0.50]", 0.25, 0.50),
                 ("(0.50, 0.75]", 0.50, 0.75), ("(0.75, 1]", 0.75, 1.0))


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _artifact(path):
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256": _sha256(path)}


def _dataset_identity(config, directory, metadata, metadata_bytes):
    """Match current inputs to training provenance before attributing saved scores."""
    schema = config.get("schema_version")
    if schema is not None and (type(schema) is not int or schema not in (1, 2)):
        raise ValueError("Unsupported saved run schema: {!r}".format(schema))
    required = {"metadata.json", "vocabulary.npy", "scaler.npz"}
    for segment in metadata["segments"]:
        name = segment["file"]
        if not isinstance(name, str) or (directory / name).resolve().parent != directory:
            raise ValueError("Prepared segment path must stay within the prepared dataset directory")
        required.add(name)
    recorded = config.get("dataset_artifacts_sha256")
    if schema == 2:
        if not isinstance(recorded, dict) or set(recorded) != required:
            raise ValueError("Schema-2 run must record exactly metadata, vocabulary, scaler, "
                             "and every prepared segment in dataset_artifacts_sha256")
        for name, digest in recorded.items():
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(char not in "0123456789abcdef" for char in digest.lower())):
                raise ValueError("Invalid saved prepared-data hash for {}".format(name))
        recorded = {name: digest.lower() for name, digest in recorded.items()}
        metadata_digest = config.get("dataset_metadata_sha256")
        if not isinstance(metadata_digest, str) or metadata_digest.lower() != recorded["metadata.json"]:
            raise ValueError("Saved metadata identity disagrees with its artifact hash")
    elif recorded is not None or config.get("dataset_metadata_sha256") is not None:
        raise ValueError("Prepared-data hashes require an explicit supported schema-2 run")
    current = {name: _artifact(directory / name) for name in sorted(required)}
    if hashlib.sha256(metadata_bytes).hexdigest() != current["metadata.json"]["sha256"]:
        raise ValueError("Prepared metadata changed while being read")
    if schema == 2:
        changed = [name for name in sorted(required) if current[name]["sha256"] != recorded[name]]
        if changed:
            raise ValueError("Prepared inputs differ from the saved training artifacts: " + ", ".join(changed))
    status = "verified_against_training_hashes" if schema == 2 else "legacy_training_hashes_unavailable"
    return {"run_schema_version": schema, "status": status,
            "verified_against_training": schema == 2,
            "artifact_count": len(current), "recorded_sha256": recorded,
            "current_sha256": {name: item["sha256"] for name, item in current.items()},
            "checked_before_feature_analysis": True,
            "rechecked_unchanged_after_feature_analysis": False}, current


def _quantiles(values):
    if len(values) == 0:
        return None
    return {"p{:g}".format(q * 100): float(value)
            for q, value in zip(QUANTILES, np.quantile(values, QUANTILES))}


def _score_group(values, threshold):
    count = len(values)
    flagged = int(np.count_nonzero(values > threshold))
    return {"windows": count, "above_threshold": flagged,
            "above_threshold_rate": flagged / count if count else None,
            "score_quantiles_exact": _quantiles(values)}


def _score_summary(scores, labels, families, fractions, threshold):
    result = {}
    for family in sorted(set(families.tolist())):
        family_mask = families == family
        label_results = {}
        for label, name in ((0, "unlabeled_windows"), (1, "attack_windows")):
            mask = family_mask & (labels == label)
            label_results[name] = _score_group(scores[mask], threshold)
        bins = []
        for name, lower, upper in FRACTION_BINS:
            mask = family_mask & ((fractions == 0) if upper == 0 else
                                  ((fractions > lower) & (fractions <= upper)))
            entry = _score_group(scores[mask], threshold)
            entry["labeled_frame_fraction"] = name
            bins.append(entry)
        result[family] = {"labels": label_results, "attack_fraction_bins": bins}
    return result


def _align_windows(segments, directory, scored, window, hop):
    """Reconstruct every saved row in dataset order before attaching frame fractions."""
    fractions = np.empty(len(scored["score"]), dtype=np.float64)
    offset = 0
    details = []
    for segment in segments:
        if segment["split"] != "test":
            continue
        frames = np.load(directory / segment["file"], mmap_mode="r", allow_pickle=False)
        expected = max(0, (len(frames) - window) // hop + 1)
        if offset + expected > len(fractions):
            raise ValueError("Prepared windows exceed saved scores")
        for first in range(0, expected, 2048):
            count = min(2048, expected - first)
            starts = np.arange(first, first + count) * hop
            frame_labels = frames["label"][starts[:, None] + np.arange(window)]
            if not np.all((frame_labels == 0) | (frame_labels == 1)):
                raise ValueError("Prepared frame labels are not binary")
            observed_fraction = np.count_nonzero(frame_labels, axis=1) / window
            rows = slice(offset + first, offset + first + count)
            checks = {
                "capture": np.all(scored["capture"][rows] == segment["capture"]),
                "family": np.all(scored["family"][rows] == segment["family"]),
                "label": np.array_equal(scored["label"][rows], observed_fraction > 0),
                "start timestamp": np.array_equal(scored["start_s"][rows], frames["timestamp"][starts]),
                "end timestamp": np.array_equal(scored["end_s"][rows], frames["timestamp"][starts + window - 1]),
            }
            failed = [name for name, passed in checks.items() if not passed]
            if failed:
                raise ValueError("Cannot attribute scores to {}: mismatched {} at row {}".format(
                    segment["file"], ", ".join(failed), offset + first))
            fractions[rows] = observed_fraction
        details.append({"capture": segment["capture"], "file": segment["file"],
                        "score_first_row": offset, "score_end_row_exclusive": offset + expected,
                        "windows": expected, "frames_not_in_complete_windows":
                        len(frames) - ((expected - 1) * hop + window) if expected else len(frames)})
        offset += expected
    if offset != len(fractions):
        raise ValueError("Saved scores contain rows not present in the prepared test windows")
    return fractions, details


def _empty_frame_group():
    return {"frames": 0, "oov_frames": 0, "ids": Counter(),
            "dlc_counts": np.zeros(9, dtype=np.int64),
            "valid_payload_bytes": 0, "zero_payload_bytes": 0,
            "all_zero_payload_frames": 0, "empty_payload_frames": 0,
            "payload_byte_histogram": np.zeros(256, dtype=np.int64),
            "payload_position_sum": np.zeros(8, dtype=np.int64),
            "payload_position_count": np.zeros(8, dtype=np.int64),
            "dt_bus_sum": 0.0, "dt_id_sum": 0.0,
            "dt_bus_zero_count": 0, "dt_id_zero_count": 0,
            "dt_bus_max": 0.0, "dt_id_max": 0.0}


def _frame_summary(path, vocabulary, chunk_size, sample_limit):
    frames = np.load(path, mmap_mode="r", allow_pickle=False)
    required = {"timestamp", "can_id", "dlc", "payload", "label", "dt_bus", "dt_id"}
    if not required.issubset(set(frames.dtype.names or ())):
        raise ValueError("{} is missing prepared frame fields".format(path))
    groups = {0: _empty_frame_group(), 1: _empty_frame_group()}
    previous_timestamp = None
    for first in range(0, len(frames), chunk_size):
        chunk = frames[first:first + chunk_size]
        timestamps = chunk["timestamp"]
        if (not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) < 0)
                or (previous_timestamp is not None and timestamps[0] < previous_timestamp)):
            raise ValueError("{} contains invalid/nonmonotonic timestamps".format(path))
        previous_timestamp = float(timestamps[-1])
        if not np.all((chunk["label"] == 0) | (chunk["label"] == 1)) or np.any(chunk["dlc"] > 8):
            raise ValueError("{} has invalid labels or DLC".format(path))
        for label in (0, 1):
            selected = chunk[chunk["label"] == label]
            if not len(selected):
                continue
            group = groups[label]
            group["frames"] += len(selected)
            ids, counts = np.unique(selected["can_id"], return_counts=True)
            group["ids"].update({int(key): int(count) for key, count in zip(ids, counts)})
            group["oov_frames"] += int(counts[~np.isin(ids, vocabulary)].sum())
            group["dlc_counts"] += np.bincount(selected["dlc"], minlength=9)
            valid = np.arange(8)[None, :] < selected["dlc"][:, None]
            payload = selected["payload"]
            valid_bytes = payload[valid]
            group["valid_payload_bytes"] += len(valid_bytes)
            group["zero_payload_bytes"] += int(np.count_nonzero(valid_bytes == 0))
            group["all_zero_payload_frames"] += int(np.count_nonzero(
                ((payload == 0) | ~valid).all(axis=1) & (selected["dlc"] > 0)))
            group["empty_payload_frames"] += int(np.count_nonzero(selected["dlc"] == 0))
            group["payload_byte_histogram"] += np.bincount(valid_bytes, minlength=256)
            group["payload_position_sum"] += (payload * valid).sum(axis=0, dtype=np.int64)
            group["payload_position_count"] += valid.sum(axis=0, dtype=np.int64)
            for name in ("dt_bus", "dt_id"):
                values = selected[name]
                if not np.isfinite(values).all() or np.any(values < 0):
                    raise ValueError("{} has invalid {}".format(path, name))
                group[name + "_sum"] += float(values.sum(dtype=np.float64))
                group[name + "_zero_count"] += int(np.count_nonzero(values == 0))
                group[name + "_max"] = max(group[name + "_max"], float(values.max()))
    # Sample deterministic evenly spaced ranks within each label, not a prefix of the capture.
    sample_ranks = {label: np.linspace(0, group["frames"] - 1,
                    min(sample_limit, group["frames"]), dtype=np.int64)
                    for label, group in groups.items() if group["frames"]}
    samples = {label: {name: [] for name in ("dt_bus", "dt_id")} for label in sample_ranks}
    seen = {0: 0, 1: 0}
    for first in range(0, len(frames), chunk_size):
        chunk = frames[first:first + chunk_size]
        for label, ranks in sample_ranks.items():
            indices = np.flatnonzero(chunk["label"] == label)
            a = np.searchsorted(ranks, seen[label], side="left")
            b = np.searchsorted(ranks, seen[label] + len(indices), side="left")
            local = indices[ranks[a:b] - seen[label]]
            for name in samples[label]:
                samples[label][name].append(chunk[name][local])
            seen[label] += len(indices)
    result = {}
    for label, group in groups.items():
        count = group["frames"]
        byte_count = group["valid_payload_bytes"]
        payload_counts = group.pop("payload_position_count")
        payload_sums = group.pop("payload_position_sum")
        group["can_ids"] = [{"id_hex": "0x{:03X}".format(key), "frames": value,
                             "rate": value / count, "in_training_vocabulary": bool(key in vocabulary)}
                            for key, value in group.pop("ids").most_common()]
        group["oov_rate"] = group["oov_frames"] / count if count else None
        group["zero_payload_byte_rate"] = group["zero_payload_bytes"] / byte_count if byte_count else None
        group["all_zero_payload_frame_rate"] = group["all_zero_payload_frames"] / count if count else None
        group["payload_position_mean_exact"] = [float(total / n) if n else None
                                                for total, n in zip(payload_sums, payload_counts)]
        group["payload_position_byte_counts"] = payload_counts.tolist()
        group["payload_byte_histogram"] = group["payload_byte_histogram"].tolist()
        group["dlc_counts"] = group["dlc_counts"].tolist()
        group["timing"] = {}
        for name in ("dt_bus", "dt_id"):
            sample = np.concatenate(samples[label][name]) if label in samples else np.empty(0)
            group["timing"][name] = {
                "mean_s_exact": group.pop(name + "_sum") / count if count else None,
                "max_s_exact": group.pop(name + "_max") if count else None,
                "zero_count_exact": group.pop(name + "_zero_count"),
                "quantile_sample_frames": len(sample),
                "quantiles_s_sampled": _quantiles(sample)}
        result["attack_frames" if label else "unlabeled_frames"] = group
    return {"frames": len(frames), "duration_s": float(frames["timestamp"][-1] - frames["timestamp"][0])
            if len(frames) else None, "labels": result}


def _percent(value):
    return "—" if value is None else "{:.4f}%".format(value * 100)


def _number(value):
    return "—" if value is None else "{:.6g}".format(value)


def _markdown(report):
    identity = report["input_identity"]
    provenance = ("**Prepared inputs verified against the saved training hashes.** All {} metadata, "
                  "vocabulary, scaler, and prepared-array artifacts matched before feature analysis and "
                  "were rechecked unchanged afterward.".format(identity["artifact_count"])
                  if identity["verified_against_training"] else
                  "**Legacy input identity is limited.** The saved run has no training-time prepared-file "
                  "hashes. This report records the current inputs and checks their stability during analysis, "
                  "but cannot prove their payloads, timing, vocabulary, or scaling match original training.")
    lines = ["# Saved CAN run diagnostics", "", "Generated: {}".format(report["generated_utc"]), "",
             "Run: `{}`".format(report["run_directory"]), "",
             "This is a descriptive analysis of a saved run. It does not fit a model, "
             "select a threshold, or establish an independent research result.", "",
             "## Input identity", "", provenance, "",
             "## Frozen decision rule", "",
             "A window is flagged only when its saved score is **greater than {}**. "
             "The threshold comes unchanged from the saved metrics.".format(_number(report["threshold"])), "",
             "All {:,} saved score rows matched the prepared capture, family, binary window label, "
             "and exact start/end timestamps. Windows contain {} frames with hop {}.".format(
                 report["score_rows"], report["window"], report["hop"]), "",
             "## Scores by capture family and window label", "",
             "`Attack` means at least one frame has an attack label. `Unlabeled` means no frame has one; "
             "in attack captures this does not establish an independent benign holdout. "
             "Above-threshold rates are recall for attack windows and false-positive rates for unlabeled windows.", "",
             "| Family | Window label | Windows | Flagged | Rate | Score p50 | p90 | p99 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for family, record in report["families"].items():
        for label, title in (("unlabeled_windows", "Unlabeled"), ("attack_windows", "Attack")):
            row = record["labels"][label]
            q = row["score_quantiles_exact"] or {}
            lines.append("| {} | {} | {:,} | {:,} | {} | {} | {} | {} |".format(
                family, title, row["windows"], row["above_threshold"], _percent(row["above_threshold_rate"]),
                _number(q.get("p50")), _number(q.get("p90")), _number(q.get("p99"))))
    lines += ["", "## Labeled attack density within windows", "",
              "Counts and quantiles use all aligned score rows. The bins describe the proportion of labeled "
              "frames in each window; adjacent windows overlap, so these observations are dependent.", "",
              "| Family | Labeled frame fraction | Windows | Above threshold | Rate | Score p50 | p99 |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for family, record in report["families"].items():
        for row in record["attack_fraction_bins"]:
            if row["windows"]:
                q = row["score_quantiles_exact"]
                lines.append("| {} | {} | {:,} | {:,} | {} | {} | {} |".format(
                    family, row["labeled_frame_fraction"], row["windows"], row["above_threshold"],
                    _percent(row["above_threshold_rate"]), _number(q["p50"]), _number(q["p99"])))
    lines += ["", "## Frame distributions", "",
              "ID/OOV, payload, frame counts, timing means, and timing maxima are exact. Payload statistics "
              "include only bytes within DLC. OOV means an ID absent from the saved training vocabulary. "
              "Timing quantiles use at most {:,} deterministic evenly spaced frames **within each label and "
              "segment**, and are descriptive samples without sampling error estimates. Prepared timing resets "
              "at each segment boundary; zero per-ID intervals include first-seen IDs.".format(report["sample_limit"]), "",
              "| Capture / split | Frame label | Frames | OOV | Zero payload bytes | Bus gap p50 (s), sampled | Per-ID gap p50 (s), sampled |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for segment in report["segments"]:
        for label, title in (("unlabeled_frames", "Unlabeled"), ("attack_frames", "Attack")):
            row = segment["frames"]["labels"][label]
            if not row["frames"]:
                continue
            dt = row["timing"]
            lines.append("| {} / {} | {} | {:,} | {} | {} | {} | {} |".format(
                segment["capture"], segment["split"], title, row["frames"], _percent(row["oov_rate"]),
                _percent(row["zero_payload_byte_rate"]),
                _number(dt["dt_bus"]["quantiles_s_sampled"]["p50"]),
                _number(dt["dt_id"]["quantiles_s_sampled"]["p50"])))
    lines += ["", "## Interpretation limits", ""]
    lines += ["- " + note for note in report["limitations"]]
    lines += ["", "## Provenance", "",
              "The companion JSON contains full ID histograms, payload byte histograms, quantiles, "
              "window alignment ranges, source artifact hashes, and the saved run configuration. "
              "Raw-capture hashes are copied from preparation metadata and were not recalculated for this report.", "",
              "| Artifact | SHA-256 |", "| --- | --- |"]
    for artifact in report["artifacts"]:
        lines.append("| `{}` | `{}` |".format(artifact["path"], artifact["sha256"]))
    return "\n".join(lines) + "\n"


def analyze(run_directory, prepared_directory, output_directory, chunk_size=100000, sample_limit=20000):
    run = Path(run_directory).resolve()
    data = Path(prepared_directory).resolve()
    output = Path(output_directory).resolve()
    if chunk_size < 1 or sample_limit < 1:
        raise ValueError("chunk size and timing sample limit must be positive")
    if output.exists():
        raise FileExistsError("Use a new output directory to preserve existing evidence: {}".format(output))
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    metadata_bytes = (data / "metadata.json").read_bytes()
    metadata = json.loads(metadata_bytes.decode("utf-8"))
    if config.get("data_manifest_sha256") != metadata.get("manifest_sha256"):
        raise ValueError("Saved run and prepared metadata have different manifest identities")
    window, hop = metadata["window"], metadata["hop"]
    if (window, hop) != (64, 32):
        raise ValueError("This diagnostic supports the current 64-frame / 32-hop dataset contract")
    for segment in metadata["segments"]:
        if (data / segment["file"]).resolve().parent != data:
            raise ValueError("Prepared segment path must stay within the prepared dataset directory")
    identity, prepared_artifacts = _dataset_identity(config, data, metadata, metadata_bytes)
    vocabulary = np.load(data / "vocabulary.npy", allow_pickle=False)
    if vocabulary.ndim != 1 or not len(vocabulary) or not np.array_equal(vocabulary, np.unique(vocabulary)):
        raise ValueError("Training vocabulary must be nonempty, unique, and sorted")
    threshold = float(metrics["threshold"])
    if not math.isfinite(threshold):
        raise ValueError("Saved threshold is not finite")
    with np.load(run / "test_scores.npz", allow_pickle=False) as archive:
        scored = {key: archive[key] for key in ("score", "label", "family", "capture", "start_s", "end_s", "flagged")}
    length = len(scored["score"])
    if not length or any(value.ndim != 1 or len(value) != length for value in scored.values()):
        raise ValueError("Saved scores must have nonempty aligned one-dimensional arrays")
    if not all(np.isfinite(scored[key]).all() for key in ("score", "start_s", "end_s")):
        raise ValueError("Saved scores or timestamps are not finite")
    if not np.all((scored["label"] == 0) | (scored["label"] == 1)):
        raise ValueError("Saved window labels are not binary")
    if not np.array_equal(scored["flagged"], scored["score"] > threshold):
        raise ValueError("Saved flags disagree with the saved frozen threshold")
    fractions, alignment = _align_windows(metadata["segments"], data, scored, window, hop)
    families = _score_summary(scored["score"], scored["label"], scored["family"], fractions, threshold)
    # Check saved confusion counts independently of distribution summaries.
    for family, summary in families.items():
        saved = metrics.get("per_family", {}).get(family)
        if saved is None:
            raise ValueError("Saved metrics do not include family {}".format(family))
        positive, negative = summary["labels"]["attack_windows"], summary["labels"]["unlabeled_windows"]
        counts = {"tp": positive["above_threshold"], "fn": positive["windows"] - positive["above_threshold"],
                  "fp": negative["above_threshold"], "tn": negative["windows"] - negative["above_threshold"]}
        if any(saved[key] != value for key, value in counts.items()):
            raise ValueError("Saved metrics disagree with scored counts for {}".format(family))
    paths = [run / name for name in ("config.json", "metrics.json", "test_scores.npz", "model.pt", "train_loss.json")
             if (run / name).is_file()]
    paths.append(Path(__file__))
    segments = []
    for segment in metadata["segments"]:
        path = (data / segment["file"]).resolve()
        if path.parent != data:
            raise ValueError("Prepared segment path must stay within the prepared dataset directory")
        print("Analyzing {} / {}...".format(segment["capture"], segment["split"]), flush=True)
        frames = _frame_summary(path, vocabulary, chunk_size, sample_limit)
        if frames["frames"] != segment["rows"]:
            raise ValueError("Prepared frame count disagrees with metadata for {}".format(path))
        segments.append({"capture": segment["capture"], "family": segment["family"],
                         "role": segment["role"], "split": segment["split"], "file": segment["file"],
                         "raw_source_sha256_from_metadata": segment.get("source_sha256"), "frames": frames})
    final_prepared_artifacts = []
    for name, initial in prepared_artifacts.items():
        final = _artifact(data / name)
        if final["sha256"] != initial["sha256"]:
            raise ValueError("Prepared input changed during feature analysis: {}".format(name))
        final_prepared_artifacts.append(final)
    identity["rechecked_unchanged_after_feature_analysis"] = True
    identity_limit = (
        "Every prepared dataset artifact matched the schema-2 hashes recorded at training startup and "
        "remained unchanged through this analysis. This establishes input identity, not model quality or "
        "independent validation. Raw captures were not rehashed here."
        if identity["verified_against_training"] else
        "Current hashes establish the artifacts analyzed now. Legacy run files did not record prepared-file "
        "hashes at training time; matching manifests and window timestamps/labels do not prove every prepared "
        "payload byte, timing value, vocabulary entry, or scaler value was unchanged since training.")
    limitations = [
        "This describes one saved run, not an independent evaluation or a repeated-seed comparison. "
        "Labels are used only to describe the saved result; the decision threshold and weights are unchanged.",
        "Window overlap creates dependent observations. Window recall is not frame recall or attack-episode detection probability.",
        "A frame with no attack label in an attack capture can still reflect the capture's operating conditions or attack effects.",
        identity_limit,
        "Feature distributions can motivate predeclared follow-up comparisons, but do not identify which feature caused reconstruction error. "
        "Do not lower the threshold using these held-out labels.",
        "The dense and sequence variants use payload, DLC, and numeric ID code without timing. "
        "OOV IDs map to code zero; an unknown ID is not automatically an alert.",
        "This offline model is not connected to CARLA or a live CAN interface. Physical simulation alerts are separate.",
    ]
    report = {"schema": "cavlab.can_diagnostics.v2", "generated_utc": datetime.now(timezone.utc).isoformat(),
              "run_directory": str(run), "prepared_directory": str(data), "config": config,
              "input_identity": identity,
              "analysis_environment": {"python": platform.python_version(), "numpy": np.__version__},
              "threshold": threshold, "threshold_rule": "score > saved threshold", "score_rows": length,
              "window": window, "hop": hop, "sample_limit": sample_limit, "chunk_size": chunk_size,
              "method": {"score_quantiles": "exact; numpy linear quantile over all matching saved windows",
                         "timing_quantiles": "numpy linear quantile over deterministic evenly spaced ranks within each frame label and segment",
                         "counts": "exact; prepared frames processed in bounded chunks",
                         "alignment": "all windows checked in metadata test segment order; exact capture/family/labels/start_s/end_s",
                         "payload": "only bytes within DLC; zero-padding excluded"},
              "families": families, "window_alignment": alignment, "segments": segments,
              "artifacts": [_artifact(path) for path in paths] + final_prepared_artifacts,
              "limitations": limitations}
    output.mkdir(parents=True, exist_ok=False)
    (output / "diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (output / "diagnostics.md").write_text(_markdown(report), encoding="utf-8")
    print("Saved {}".format(output), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="existing seed directory")
    parser.add_argument("--data", type=Path, required=True, help="prepared capture directory")
    parser.add_argument("--out", type=Path, required=True, help="new analysis directory")
    parser.add_argument("--chunk-size", type=int, default=100000)
    parser.add_argument("--timing-sample-limit", type=int, default=20000)
    args = parser.parse_args()
    analyze(args.run, args.data, args.out, args.chunk_size, args.timing_sample_limit)


if __name__ == "__main__":
    main()
