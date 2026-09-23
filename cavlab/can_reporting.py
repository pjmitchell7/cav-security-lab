"""Compare repeated CAN runs without mixing protocols or hiding missing metrics."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


_BASE_CONFIG = (
    "variant", "epochs", "batch_size", "learning_rate", "device", "parameters",
    "data_manifest_sha256", "torch_version", "numpy_version",
)
_CURRENT_CONFIG = (
    "schema_version", "dataset_metadata_sha256", "dataset_artifacts_sha256",
    "protocol_sha256", "source_sha256", "protocol", "num_threads", "split_windows",
    "deterministic",
)
_LEGACY_ARTIFACTS = (
    "config.json", "metrics.json", "model.pt", "train_loss.json", "test_scores.npz",
    "precision_recall.npz",
)
_CURRENT_ARTIFACTS = _LEGACY_ARTIFACTS + (
    "status.json", "calibration.json", "calibration_scores.npz",
)
_WINDOW_METRICS = ("precision", "recall", "f1", "fpr", "tp", "fp", "tn", "fn")
_COUNTS = {"tp", "fp", "tn", "fn"}


def _json(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"), parse_constant=_invalid_constant)
    except (OSError, ValueError) as exc:
        raise ValueError("Cannot read {}: {}".format(path, exc)) from exc
    if not isinstance(value, dict):
        raise ValueError("{} must contain a JSON object".format(path))
    return value


def _invalid_constant(value):
    raise ValueError("Non-finite JSON value: {}".format(value))


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(
        char in "0123456789abcdef" for char in value.lower())


def _require_artifacts(directory, names):
    missing = [name for name in names
               if not (directory / name).is_file() or (directory / name).stat().st_size == 0]
    if missing:
        raise ValueError("{} is incomplete; missing or empty: {}".format(
            directory.name, ", ".join(missing)))


def _comparison_config(config, legacy, directory):
    required = _BASE_CONFIG if legacy else _BASE_CONFIG + _CURRENT_CONFIG
    missing = [key for key in required if key not in config or config[key] is None]
    if missing:
        raise ValueError("{} config lacks comparison fields: {}".format(
            directory.name, ", ".join(missing)))
    comparison = {key: config[key] for key in required}
    if legacy:
        # Legacy files do not identify the prepared arrays, source, or full protocol.
        if not config.get("processed_dir"):
            raise ValueError("{} legacy config lacks processed_dir".format(directory.name))
        comparison["processed_dir"] = str(config["processed_dir"])
        for key in _CURRENT_CONFIG:
            comparison[key] = config.get(key)
        return comparison
    if config["schema_version"] != 2:
        raise ValueError("Unsupported run schema in {}".format(directory.name))
    for key in ("data_manifest_sha256", "dataset_metadata_sha256", "protocol_sha256"):
        if not _is_digest(config[key]):
            raise ValueError("{} has invalid {}".format(directory.name, key))
    artifacts = config["dataset_artifacts_sha256"]
    if not isinstance(artifacts, dict) or not artifacts or not all(
            isinstance(name, str) and _is_digest(digest)
            for name, digest in artifacts.items()):
        raise ValueError("{} lacks valid prepared-data hashes".format(directory.name))
    source = config["source_sha256"]
    if not (_is_digest(source) or (isinstance(source, dict) and source and all(
            isinstance(name, str) and _is_digest(digest) for name, digest in source.items()))):
        raise ValueError("{} lacks valid source hashes".format(directory.name))
    if not isinstance(config["protocol"], dict) or not config["protocol"]:
        raise ValueError("{} protocol must be a nonempty object".format(directory.name))
    digest = hashlib.sha256(_canonical(config["protocol"]).encode("utf-8")).hexdigest()
    if digest != config["protocol_sha256"]:
        raise ValueError("{} protocol content does not match its hash".format(directory.name))
    return comparison


def _numeric(value, name, seed):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Seed {} has an invalid value for {}".format(seed, name))
    return float(value)


def _extract(metrics, config, legacy):
    """Each value retains the population over which it was computed."""
    result = {}
    seed = config["seed"]

    def add(name, value, unit, population):
        value = _numeric(value, name, seed)
        if value is not None and (value < 0 or (unit == "fraction" and value > 1)):
            raise ValueError("Seed {} has an out-of-range value for {}".format(seed, name))
        if unit in {"windows", "episodes"} and (value is None or not value.is_integer()):
            raise ValueError("Seed {} has a non-integer count for {}".format(seed, name))
        result[name] = {"value": value,
                        "unit": unit, "population": population}

    def window_block(prefix, block, population):
        if not isinstance(block, dict):
            raise ValueError("Seed {} lacks {} metrics".format(seed, prefix))
        for key in _WINDOW_METRICS:
            if key not in block:
                raise ValueError("Seed {} lacks {}/{}".format(seed, prefix, key))
            add(prefix + "/" + key, block[key], "windows" if key in _COUNTS else "fraction",
                population + ("; negative-labeled windows only" if key == "fpr" else ""))

    window_block("aggregate", metrics,
                 "All evaluated test windows, including attack captures and normal holdout")
    for key in ("average_precision", "calibration_fpr", "threshold"):
        if key not in metrics:
            raise ValueError("Seed {} lacks {}".format(seed, key))
    add("aggregate/average_precision", metrics["average_precision"], "fraction",
        "All evaluated test windows; ranking metric independent of the frozen threshold")
    add("calibration/fpr", metrics.get("calibration_fpr"), "fraction",
        "Benign calibration windows used to set the threshold; not a holdout estimate")
    add("calibration/threshold", metrics.get("threshold"), "reconstruction score",
        "Threshold frozen from each seed's benign calibration scores")
    families = metrics.get("per_family")
    if not isinstance(families, dict) or not families:
        raise ValueError("Seed {} lacks per_family metrics".format(seed))
    for family in sorted(families):
        window_block("family/" + family, families[family],
                     "Test windows from captures labeled family '{}'; includes any benign windows".format(family))
    normal = metrics.get("normal_holdout")
    if normal is None and legacy:
        normal = families.get("normal")
    if normal is not None:
        window_block("normal_holdout", normal,
                     "Test windows from benign-only holdout captures" if not legacy else
                     "Legacy test windows labeled family 'normal'; capture-role identity not verified")
    elif not legacy:
        raise ValueError("Seed {} lacks normal_holdout metrics".format(seed))
    episodes = metrics.get("episodes")
    if not isinstance(episodes, dict):
        raise ValueError("Seed {} lacks episode metrics".format(seed))
    episode_fields = {
        "false_alert_episodes": ("episodes", "Merged false alerts in benign-only test captures"),
        "benign_test_hours": ("hours", "Benign-only test capture exposure used for the false-alert rate"),
        "false_alert_episodes_per_hour": ("episodes/hour", "Benign-only test capture exposure"),
        "attack_episodes": ("episodes", "Labeled attack episodes under the recorded episode protocol"),
        "detected_attack_episodes": ("episodes", "Attack episodes with a qualifying alert"),
        "attack_episode_detection_rate": ("fraction", "Detected / all labeled attack episodes"),
        "detection_delay_s_median": ("seconds", "Within-seed median over detected episodes only; misses excluded"),
    }
    for key, (unit, population) in episode_fields.items():
        if key not in episodes:
            raise ValueError("Seed {} lacks episodes/{}".format(seed, key))
        add("episodes/" + key, episodes[key], unit, population)
    delays = episodes.get("detection_delay_s_all", [])
    if not isinstance(delays, list):
        raise ValueError("Seed {} episode delays must be a list".format(seed))
    numeric_delays = [_numeric(value, "episode delay", seed) for value in delays]
    if any(value is None or value < 0 for value in numeric_delays):
        raise ValueError("Seed {} contains missing or negative episode delays".format(seed))
    if len(numeric_delays) != episodes["detected_attack_episodes"]:
        raise ValueError("Seed {} delay count differs from detected attack episodes".format(seed))
    if episodes["detected_attack_episodes"] > episodes["attack_episodes"]:
        raise ValueError("Seed {} detected more attack episodes than exist".format(seed))
    add("episodes/detection_delay_s_p95",
        float(np.percentile(numeric_delays, 95)) if numeric_delays else None, "seconds",
        "Within-seed 95th percentile over detected episodes only; misses excluded")
    latency = metrics.get("latency")
    if not isinstance(latency, dict):
        raise ValueError("Seed {} lacks latency metrics".format(seed))
    if latency.get("batch_size") != 1:
        raise ValueError("Seed {} latency is not measured at batch size one".format(seed))
    for key in ("forward_median_ms", "forward_p95_ms"):
        if key not in latency:
            raise ValueError("Seed {} lacks latency/{}".format(seed, key))
        add("latency/" + key, latency[key], "milliseconds",
            "Batch-one model forward pass only; excludes parsing, feature preparation, and alert delivery")
    split_windows = config.get("split_windows", {})
    if isinstance(split_windows, dict):
        for split, count in sorted(split_windows.items()):
            add("population/{}_windows".format(split), count, "windows", "Evaluated dataset split")
    return result


def _populations(metrics):
    """Training randomness must not change which test windows or episodes were evaluated."""
    blocks = {"aggregate": metrics, **{
        "family/" + family: block for family, block in metrics["per_family"].items()}}
    if isinstance(metrics.get("normal_holdout"), dict):
        blocks["normal_holdout"] = metrics["normal_holdout"]
    populations = {name: {"positive_windows": block["tp"] + block["fn"],
                           "negative_windows": block["tn"] + block["fp"]}
                   for name, block in blocks.items()}
    populations["episodes"] = {key: metrics["episodes"][key]
                               for key in ("attack_episodes", "benign_test_hours")}
    return populations


def summarize_runs(runs_dir, allow_legacy=False):
    """Summarize one configuration across seed-* directories; reject partial or mixed runs.

    Completion and identity checks concern saved artifacts. They do not independently
    rerun evaluation or certify the provenance of a dataset or a trained checkpoint.
    """
    runs_dir = Path(runs_dir).resolve()
    directories = sorted(path for path in runs_dir.glob("seed-*") if path.is_dir())
    if not directories:
        raise ValueError("No seed-* run directories found under {}".format(runs_dir))
    records = []
    baseline = None
    mode = None
    seeds = set()
    columns = None
    methods = None
    populations = None
    for directory in directories:
        config = _json(directory / "config.json")
        seed = config.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("{} config needs an integer seed".format(directory.name))
        if seed in seeds:
            raise ValueError("Duplicate seed {} in {}".format(seed, runs_dir))
        seeds.add(seed)
        if directory.name != "seed-{}".format(seed):
            raise ValueError("{} does not match config seed {}".format(directory.name, seed))
        legacy = config.get("schema_version") is None
        if legacy and not allow_legacy:
            raise ValueError("{} is a legacy run; use --allow-legacy for a labeled development summary".format(directory.name))
        if mode is not None and mode != legacy:
            raise ValueError("Legacy and current-protocol runs cannot be combined")
        mode = legacy
        _require_artifacts(directory, _LEGACY_ARTIFACTS if legacy else _CURRENT_ARTIFACTS)
        if (directory / "status.json").exists():
            status = _json(directory / "status.json")
            if status.get("state") != "completed":
                raise ValueError("{} is not completed (state: {})".format(directory.name, status.get("state")))
        comparison = _comparison_config(config, legacy, directory)
        if baseline is None:
            baseline = comparison
        elif _canonical(comparison) != _canonical(baseline):
            different = [key for key in baseline if _canonical(comparison[key]) != _canonical(baseline[key])]
            raise ValueError("{} differs from the first run: {}. Summarize each configuration separately.".format(
                directory.name, ", ".join(different)))
        metrics = _json(directory / "metrics.json")
        values = _extract(metrics, config, legacy)
        current_columns = sorted(values)
        current_populations = _populations(metrics)
        current_methods = {"episodes": metrics.get("episodes", {}).get("method"),
                           "metric_populations": metrics.get("metric_populations"),
                           "latency_note": metrics.get("latency", {}).get("note")}
        if columns is not None and current_columns != columns:
            raise ValueError("{} has different metric populations or families".format(directory.name))
        if methods is not None and _canonical(current_methods) != _canonical(methods):
            raise ValueError("{} has different metric definitions".format(directory.name))
        if populations is not None and _canonical(current_populations) != _canonical(populations):
            raise ValueError("{} evaluated different window counts or episode exposure".format(directory.name))
        columns, methods = current_columns, current_methods
        populations = current_populations
        records.append({"seed": seed, "run_dir": str(directory),
                        "processed_dir": config.get("processed_dir"), "metrics": values})
    records.sort(key=lambda record: record["seed"])
    aggregated = {}
    for name in columns:
        observed = [record["metrics"][name]["value"] for record in records
                    if record["metrics"][name]["value"] is not None]
        first = records[0]["metrics"][name]
        aggregated[name] = {
            "mean": float(np.mean(observed)) if observed else None,
            "sample_sd": float(np.std(observed, ddof=1)) if len(observed) > 1 else None,
            "n": len(observed), "total_seeds": len(records),
            "unit": first["unit"], "population": first["population"],
            "values": [{"seed": record["seed"], "value": record["metrics"][name]["value"]}
                       for record in records],
        }
    notes = [
        "Means and sample standard deviations describe variation across seeds on the same split, not independent datasets.",
        "n counts seeds with a defined metric. Undefined metrics remain null; one seed has no sample standard deviation.",
        "Counts and exposure are reported per seed. Reusing a dataset across seeds does not increase independent capture exposure.",
        "Delay summaries include detected episodes only; interpret them with detection rate and missed-episode counts.",
        "Latency measures only a batch-one model forward pass, not end-to-end detector latency.",
        "Artifact presence and recorded configuration identities were checked; checkpoint predictions and raw-data provenance were not recomputed.",
    ]
    if len(records) < 3:
        notes.append("Fewer than three seeds are available. Treat this as a development summary, not the planned repeated-seed comparison.")
    if mode:
        notes.append("LEGACY / NOT FULLY VERIFIABLE: these runs predate completion tracking, saved calibration scores, and full data/source/protocol identities. Their metrics retain the historical evaluation method.")
    return {"schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
            "runs_dir": str(runs_dir), "variant": baseline["variant"],
            "verification": "legacy_not_fully_verifiable" if mode else "completed_artifacts_and_matching_config",
            "seed_count": len(records), "seeds": [record["seed"] for record in records],
            "comparison_config": baseline, "metric_definitions": methods,
            "evaluation_populations": populations,
            "metrics": aggregated, "runs": records, "notes": notes}


def _cell(value):
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _display(value):
    return "—" if value is None else "{:.6g}".format(value)


def write_summary(summary, output_dir):
    """Write JSON, CSV and Markdown to a new directory; never replace existing evidence."""
    output_dir = Path(output_dir).resolve()
    json_text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    csv_buffer = io.StringIO(newline="")
    fields = ["metric", "mean", "sample_sd", "n", "total_seeds", "unit", "population", "values_by_seed"]
    writer = csv.DictWriter(csv_buffer, fieldnames=fields)
    writer.writeheader()
    lines = ["# CAN repeated-seed summary", "",
             "Variant: **{}**  ".format(_cell(summary["variant"])),
             "Seeds: {}  ".format(", ".join(str(seed) for seed in summary["seeds"])),
             "Verification: `{}`".format(_cell(summary["verification"])), "",
             "## Interpretation", ""]
    lines.extend("- " + _cell(note) for note in summary["notes"])
    lines.extend(["", "## Metrics", "", "Values use the units shown; fractions are not percentages.", "",
                  "| Metric | Mean | Sample SD | n / seeds | Unit | Population |",
                  "| --- | ---: | ---: | ---: | --- | --- |"])
    for name, metric in summary["metrics"].items():
        writer.writerow({"metric": name, **{key: metric[key] for key in fields[1:-1]},
                         "values_by_seed": json.dumps(metric["values"], separators=(",", ":"))})
        lines.append("| {} | {} | {} | {} / {} | {} | {} |".format(
            _cell(name), _display(metric["mean"]), _display(metric["sample_sd"]),
            metric["n"], metric["total_seeds"], _cell(metric["unit"]), _cell(metric["population"])))
    lines.extend(["", "## Saved comparison configuration", "", "```json",
                  json.dumps(summary["comparison_config"], indent=2, allow_nan=False), "```", "",
                  "## Run locations", ""])
    lines.extend("- Seed {}: {}".format(record["seed"], _cell(record["run_dir"]))
                 for record in summary["runs"])
    output_dir.mkdir(parents=True, exist_ok=False)
    paths = {"json": output_dir / "summary.json", "csv": output_dir / "metrics.csv",
             "markdown": output_dir / "summary.md"}
    paths["json"].write_text(json_text, encoding="utf-8")
    paths["csv"].write_text(csv_buffer.getvalue(), encoding="utf-8")
    paths["markdown"].write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {kind: str(path) for kind, path in paths.items()}
