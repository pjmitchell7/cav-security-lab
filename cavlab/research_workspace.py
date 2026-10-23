"""Read-only CAN inventory and explicit experiment recipes for the desktop UI.

This module uses only Python 3.7 standard-library APIs. It never imports a model,
opens a dataset array, connects a CAN adapter, or executes an experiment command.
Saving a recipe is the only write operation. Git inspection, when available, is
read-only. Generated PowerShell commands target the separate Python 3.12 venv.
"""

from collections import deque
from datetime import datetime, timezone
import hashlib
from itertools import islice
import json
import math
import os
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("dense", "sequence", "id", "timing", "combined")
SCHEMA_VERSION = 1
MAX_JSON_BYTES = 2 * 1024 * 1024
REPRODUCIBILITY_NOTE = (
    "A recipe records settings and provenance. It does not reset the CARLA world, "
    "respawn traffic, restore random state, replay a scenario, or guarantee identical "
    "simulation or training results. Dataset metadata hashes identify metadata, "
    "not a fresh verification of the large source files or arrays."
)
LIVE_CAN_ADAPTER = {
    "status": "not_connected", "connected": False,
    "description": "No live CAN adapter is connected or implemented in this workspace. "
                   "Offline CAN models are not connected to CARLA vehicle controls.",
}


def available_variants():
    descriptions = (
        ("dense", "Dense reference", "64-frame dense autoencoder; payload, DLC, and numeric CAN-ID code."),
        ("sequence", "Sequence GRU", "GRU autoencoder; payload, DLC, and numeric CAN-ID code."),
        ("id", "GRU + CAN-ID embedding", "GRU with categorical CAN-ID embedding; payload and DLC reconstruction."),
        ("timing", "GRU + timing", "GRU with numeric CAN-ID code and bus/per-ID timing features."),
        ("combined", "GRU + ID embedding + timing", "GRU combining categorical CAN-ID embedding and timing features."),
    )
    return [{"id": key, "label": label, "description": description}
            for key, label, description in descriptions]


def _root(root):
    return Path(root).expanduser().resolve()


def _path(value, root, name):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("{} is required".format(name))
    if any(character in str(value) for character in ("\x00", "\r", "\n")):
        raise ValueError("{} must be a single filesystem path".format(name))
    target = Path(value).expanduser()
    return (target if target.is_absolute() else _root(root) / target).resolve()


def _bad_constant(value):
    raise ValueError("JSON contains a non-finite number: " + value)


def _read_json(path, max_bytes=MAX_JSON_BYTES):
    with Path(path).open("rb") as handle:
        raw = handle.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError("{} exceeds the {} byte metadata limit".format(path, max_bytes))
    value = json.loads(raw.decode("utf-8-sig"), parse_constant=_bad_constant)
    if not isinstance(value, dict):
        raise ValueError("{} must contain a JSON object".format(path))
    return value, hashlib.sha256(raw).hexdigest()


def _integer(value, name, minimum=0, maximum=None):
    if isinstance(value, bool) or not re.fullmatch(r"[+-]?\d+", str(value).strip()):
        raise ValueError("{} must be a whole number".format(name))
    number = int(value)
    if number < minimum or (maximum is not None and number > maximum):
        bounds = "{} or higher".format(minimum) if maximum is None else "between {} and {}".format(minimum, maximum)
        raise ValueError("{} must be {}".format(name, bounds))
    return number


def _number(value, name, minimum=None, maximum=None, positive=False):
    if isinstance(value, bool):
        raise ValueError("{} must be a finite number".format(name))
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("{} must be a finite number".format(name))
    if not math.isfinite(number) or (positive and number <= 0):
        raise ValueError("{} must be a finite {}number".format(name, "positive " if positive else ""))
    if minimum is not None and number < minimum or maximum is not None and number > maximum:
        raise ValueError("{} is outside its supported range".format(name))
    return number


def _boolean(value, name):
    if not isinstance(value, bool):
        raise ValueError("{} must be true or false".format(name))
    return value


def _plain(value):
    """Reject non-JSON objects, nonfinite values, and oversized recipe payloads."""
    try:
        encoded = json.dumps(value, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError) as error:
        raise ValueError("Recipe must contain plain finite JSON values: {}".format(error))
    if len(encoded.encode("utf-8")) > MAX_JSON_BYTES:
        raise ValueError("Recipe is too large")
    return json.loads(encoded)


def runtime_status(root=ROOT):
    repository = _root(root)
    executable = repository / ".venv" / "Scripts" / "python.exe"
    configuration = repository / ".venv" / "pyvenv.cfg"
    version = None
    problem = None
    try:
        with configuration.open("r", encoding="utf-8") as handle:
            for line in handle.read(16384).splitlines():
                key, separator, value = line.partition("=")
                if separator and key.strip() == "version":
                    version = value.strip()
                    break
    except (OSError, UnicodeError) as error:
        problem = str(error)
    exists = executable.is_file()
    ready = exists and bool(version and version.startswith("3.12."))
    return {"executable": str(executable), "executable_exists": exists,
            "version": version, "version_source": str(configuration),
            "ready": ready, "required_version": "3.12", "error": problem,
            "verification": "Virtual-environment metadata only; Python and dependencies were not executed."}


def dataset_status(path, root=ROOT):
    directory = _path(path, root, "Prepared dataset path")
    result = {"path": str(directory), "metadata_path": str(directory / "metadata.json"),
              "dataset": directory.name, "status": "unavailable", "ready": False,
              "errors": [], "warnings": [], "metadata_sha256": None,
              "verification": "Metadata and artifact presence only; arrays and source captures were not loaded or rehashed."}
    try:
        metadata, digest = _read_json(directory / "metadata.json")
        result["metadata_sha256"] = digest
        for field in ("dataset", "window", "hop", "feature_names", "manifest_sha256",
                      "id_vocabulary_size", "split_policy"):
            result[field] = metadata.get(field)
        window = _integer(metadata.get("window"), "Metadata window", minimum=1)
        hop = _integer(metadata.get("hop"), "Metadata hop", minimum=1)
        if (window, hop) != (64, 32):
            result["errors"].append("The current WindowDataset implementation requires window 64 and hop 32.")
        if not isinstance(metadata.get("dataset"), str) or not metadata["dataset"].strip():
            result["errors"].append("Metadata dataset name is missing.")
        segments = metadata.get("segments")
        if not isinstance(segments, list) or not segments:
            raise ValueError("Metadata segments must be a nonempty list")
        totals = {split: {"rows": 0, "windows": 0, "segments": 0} for split in ("train", "cal", "test")}
        checked = []
        missing = []
        families = set()
        has_mixed_masking = False
        for segment in segments:
            if not isinstance(segment, dict):
                raise ValueError("Every metadata segment must be an object")
            split = segment.get("split")
            if split not in totals:
                raise ValueError("Unknown segment split: {}".format(split))
            count = _integer(segment.get("rows"), "Segment rows", minimum=0)
            filename = segment.get("file")
            if not isinstance(filename, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+\.npy", filename):
                raise ValueError("Segment file must be a filename within the prepared dataset")
            role = segment.get("role")
            if role not in {"benign", "attack", "mixed"}:
                result["errors"].append("Segment {} has an unknown role.".format(segment.get("capture", filename)))
            if split in ("train", "cal"):
                valid_benign = role == "benign"
                valid_mixed = role == "mixed" and segment.get("exclude_attack_windows") is True
                if not (valid_benign or valid_mixed):
                    result["errors"].append("{} segment {} must be benign or exclude positive windows.".format(
                        split, segment.get("capture", filename)))
                has_mixed_masking = has_mixed_masking or valid_mixed
            elif role == "mixed":
                result["errors"].append("Mixed segments are only valid in train/calibration.")
            target = directory / filename
            present = target.is_file()
            if not present:
                missing.append(str(target))
            totals[split]["rows"] += count
            totals[split]["windows"] += max(0, (count - window) // hop + 1)
            totals[split]["segments"] += 1
            family = str(segment.get("family", "unknown"))
            families.add(family)
            checked.append({"capture": segment.get("capture"), "family": family,
                            "role": role, "exclude_attack_windows": segment.get("exclude_attack_windows", False),
                            "split": split, "rows": count,
                            "file": filename, "path": str(target), "present": present,
                            "source": segment.get("source"), "source_sha256": segment.get("source_sha256"),
                            "source_start_row": segment.get("source_start_row"),
                            "source_end_row": segment.get("source_end_row")})
        for filename in ("vocabulary.npy", "scaler.npz"):
            if not (directory / filename).is_file():
                missing.append(str(directory / filename))
        result.update(segments=checked, segment_count=len(checked), splits=totals,
                      families=sorted(families), missing_files=missing,
                      timing_audit=metadata.get("timing_audit", []))
        if has_mixed_masking:
            result["warnings"].append(
                "Train/calibration window totals are upper bounds; the model loader removes every positive window.")
        if missing:
            result["errors"].append("{} prepared artifact(s) are missing.".format(len(missing)))
        for split, counts in totals.items():
            if not counts["windows"]:
                result["errors"].append("{} has no declared windows.".format(split))
        if not metadata.get("manifest_sha256"):
            result["errors"].append("Metadata manifest_sha256 is missing; the run CLI requires it.")
        if not metadata.get("timing_audit"):
            result["warnings"].append("No timing audit is present in metadata.")
        for audit in metadata.get("timing_audit", []):
            if isinstance(audit, dict) and audit.get("split") in ("train", "cal"):
                labeled = _integer(audit.get("labeled_frame_count", 0), "Timing audit labeled frame count", 0)
                segment = next((row for row in checked
                                if row["capture"] == audit.get("capture")
                                and row["split"] == audit["split"]), None)
                if labeled and not (segment and segment["role"] == "mixed"
                                    and segment["exclude_attack_windows"] is True):
                    result["errors"].append("Timing audit reports attack labels in {} capture {}.".format(audit["split"], audit.get("capture", "unknown")))
        result["ready"] = not result["errors"]
        result["status"] = "prepared" if result["ready"] else "incomplete"
    except (OSError, ValueError, UnicodeError, TypeError) as error:
        result["errors"].append(str(error))
    return result


def list_datasets(root=ROOT, limit=20):
    limit = _integer(limit, "Dataset limit", 1, 200)
    base = _root(root) / "data" / "processed"
    if not base.is_dir():
        return []
    directories = sorted((path for path in base.iterdir() if path.is_dir()), key=lambda path: path.name.lower())
    return [dataset_status(path, root) for path in directories[:limit]]


def _artifact(path):
    try:
        present = path.is_file()
        return {"path": str(path), "present": present,
                "bytes": path.stat().st_size if present else None}
    except OSError:
        return {"path": str(path), "present": False, "bytes": None}


def list_run_summaries(root=ROOT, limit=40):
    """Read at most 200 run summaries from CAN/dev trees; never load weights."""
    limit = _integer(limit, "Run limit", 1, 200)
    repository = _root(root)
    pending = deque((repository / "runs" / name, 0, name == "dev") for name in ("can", "dev"))
    discovered = []
    visited = 0
    while pending and visited < 1000:
        directory, depth, development = pending.popleft()
        visited += 1
        if not directory.is_dir() or directory.is_symlink():
            continue
        if directory.name.startswith("seed-"):
            if (directory / "config.json").is_file() or (directory / "metrics.json").is_file() or (directory / "model.pt").is_file():
                discovered.append((directory, development))
            continue
        if depth < 5:
            try:
                children = sorted((item for item in directory.iterdir() if item.is_dir() and not item.is_symlink()), key=lambda item: item.name)
            except OSError:
                continue
            pending.extend((child, depth + 1, development) for child in children[:200])
    def modified(item):
        try:
            return item[0].stat().st_mtime
        except OSError:
            return 0
    output = []
    for directory, development in sorted(discovered, key=modified, reverse=True)[:limit]:
        row = {"path": str(directory), "development": development,
               "label": "Development run" if development else "Saved CAN experiment",
               "errors": [], "config": {}, "metrics": {},
               "artifacts": {name: _artifact(directory / name) for name in
                             ("config.json", "metrics.json", "model.pt", "train_loss.json", "test_scores.npz", "precision_recall.npz")},
               "verification": "Saved metadata only; models and score arrays were not loaded or rerun."}
        for name in ("config", "metrics"):
            try:
                values, _digest = _read_json(directory / (name + ".json"))
                if name == "config":
                    row[name] = values
                else:
                    row[name] = {key: values.get(key) for key in
                                 ("tp", "fp", "tn", "fn", "precision", "recall", "f1", "fpr",
                                  "average_precision", "threshold", "calibration_fpr", "per_family", "normal_holdout", "latency")}
                    row[name]["episodes"] = {key: value for key, value in values.get("episodes", {}).items()
                                             if key != "detection_delay_s_all"}
            except (OSError, ValueError, UnicodeError, TypeError, AttributeError) as error:
                row["errors"].append(str(error))
        row["variant"] = row["config"].get("variant", directory.parent.name)
        row["seed"] = row["config"].get("seed")
        row["epochs"] = row["config"].get("epochs")
        processed = row["config"].get("processed_dir")
        row["dataset"] = Path(processed).name if isinstance(processed, str) and processed else directory.parent.parent.name
        row["run_time"] = row["config"].get("run_time")
        row["config_path"] = str(directory / "config.json")
        row["metrics_path"] = str(directory / "metrics.json")
        row["model_path"] = str(directory / "model.pt")
        row["status"] = "artifacts_present" if all(row["artifacts"][name]["present"] for name in
                                                   ("config.json", "metrics.json", "model.pt")) and not row["errors"] else "incomplete"
        row["execution_state"] = "legacy / unrecorded"
        if (directory / "status.json").is_file():
            try:
                state, _digest = _read_json(directory / "status.json")
                row["execution_state"] = str(state.get("state", "unknown"))
                row["phase"] = state.get("phase")
                row["epoch"] = state.get("epoch")
            except (OSError, ValueError, TypeError) as error:
                row["errors"].append(str(error))
                row["execution_state"] = "unreadable state"
        output.append(row)
    return output


def list_carla_sessions(root=ROOT, limit=20):
    """List session folders and artifact sizes without reading event logs."""
    limit = _integer(limit, "Session limit", 1, 200)
    base = _root(root) / "runs"
    if not base.is_dir():
        return []
    candidates = []
    for directory in base.iterdir():
        if directory.name.startswith("carla-") and directory.is_dir() and not directory.is_symlink():
            try:
                candidates.append((directory.stat().st_mtime, directory))
            except OSError:
                continue
    results = []
    for timestamp, directory in sorted(candidates, key=lambda item: item[0], reverse=True)[:limit]:
        try:
            files = list(islice((entry for entry in directory.iterdir() if entry.is_file()), 257))
            collision_directory = directory / "collisions"
            collision_files = list(islice((entry for entry in collision_directory.glob("*.json") if entry.is_file()), 257)) if collision_directory.is_dir() else []
        except OSError:
            files, collision_files = [], []
        events = _artifact(directory / "events.jsonl")
        results.append({"name": directory.name, "path": str(directory),
                        "status": "recorded" if events["present"] else "folder_only",
                        "modified_at": datetime.fromtimestamp(timestamp, timezone.utc).isoformat(),
                        "file_count": min(len(files), 256), "file_count_limited": len(files) > 256,
                        "collision_report_count": min(len(collision_files), 256),
                        "collision_report_count_limited": len(collision_files) > 256,
                        "events_path": events["path"], "events_bytes": events["bytes"],
                        "summary_path": str(directory / "pilot_summary.json") if (directory / "pilot_summary.json").is_file() else None,
                        "collision_directory": str(collision_directory),
                        "verification": "Folder metadata only; event logs were not scanned and completion was not inferred."})
    return results


def _validate_manifest(path):
    manifest, digest = _read_json(path)
    if not isinstance(manifest.get("dataset"), str) or not manifest["dataset"].strip():
        raise ValueError("Manifest needs a dataset name")
    captures = manifest.get("captures")
    if not isinstance(captures, list) or not captures:
        raise ValueError("Manifest needs a nonempty captures list")
    identifiers, sources = set(), set()
    benign = False
    has_train_source = False
    for capture in captures:
        if not isinstance(capture, dict):
            raise ValueError("Each capture must be an object")
        identity = capture.get("id")
        if not isinstance(identity, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", identity) or identity in identifiers:
            raise ValueError("Capture IDs must be unique and filename-safe")
        identifiers.add(identity)
        if capture.get("format") not in ("hcrl", "canonical", "candump", "can_train_test"):
            raise ValueError("Capture format must be hcrl, canonical, candump, or can_train_test")
        if capture.get("role") not in ("benign", "attack", "mixed"):
            raise ValueError("Capture role must be benign, attack, or mixed")
        role = capture["role"]
        split = capture.get("split")
        if role == "mixed":
            if split not in ("train", "cal") or capture.get("exclude_attack_windows") is not True:
                raise ValueError("Mixed captures need train/cal split and exclude_attack_windows=true")
        if role in ("benign", "mixed"):
            benign = True
            has_train_source = has_train_source or split in (None, "train")
        source = _path(capture.get("path"), path.parent, "Capture path")
        if not source.is_file():
            raise ValueError("Capture does not exist: {}".format(source))
        if source in sources:
            raise ValueError("A source capture is listed more than once; use nonoverlapping documented captures")
        sources.add(source)
        if "end_time_s" in capture:
            _number(capture["end_time_s"], "Capture end_time_s")
        intervals = capture.get("attack_intervals", [])
        if capture["format"] == "candump" and capture["role"] == "attack" and not intervals:
            raise ValueError("Attack candump captures require verified attack_intervals")
        if not isinstance(intervals, list):
            raise ValueError("attack_intervals must be a list")
        for interval in intervals:
            if not isinstance(interval, list) or len(interval) != 2:
                raise ValueError("Every attack interval needs a start and end timestamp")
            start = _number(interval[0], "Attack interval start")
            end = _number(interval[1], "Attack interval end")
            if end < start:
                raise ValueError("Attack interval ends before it starts")
    if not benign:
        raise ValueError("Preparation requires benign or masked mixed data")
    if not has_train_source:
        raise ValueError("Preparation requires benign or masked mixed training data")
    return manifest, digest


def _can_settings(action, settings, root, check_outputs=False, check_resources=True):
    if not isinstance(settings, dict):
        raise ValueError("CAN settings must be an object")
    action = str(action).strip().lower()
    action = "run" if action == "train" else action
    if action not in ("prepare", "run", "summarize"):
        raise ValueError("Action must be prepare, run, or summarize")
    result = {"action": action}
    if action == "prepare":
        manifest = _path(settings.get("manifest"), root, "Manifest path")
        if check_resources:
            _validate_manifest(manifest)
        output = _path(settings.get("out"), root, "Prepared output directory")
        if check_resources and output.exists() and not output.is_dir():
            raise ValueError("Prepared output must be a directory")
        if check_outputs and output.is_dir() and any(output.iterdir()):
            raise ValueError("Prepared output is not empty. Choose a new folder to preserve the existing data.")
        result.update(manifest=str(manifest), out=str(output))
    elif action == "run":
        dataset = _path(settings.get("data", settings.get("dataset_path")), root, "Prepared dataset path")
        if check_resources:
            status = dataset_status(dataset, root)
            if not status["ready"]:
                raise ValueError("Prepared dataset is unavailable or incomplete: " + "; ".join(status["errors"]))
        variant = str(settings.get("variant", "combined")).strip().lower()
        if variant not in VARIANTS:
            raise ValueError("Variant must be one of: " + ", ".join(VARIANTS))
        seeds = settings.get("seeds", [42, 43, 44])
        if isinstance(seeds, str):
            seeds = [value for value in re.split(r"[\s,]+", seeds.strip()) if value]
        if not isinstance(seeds, list) or not seeds or len(seeds) > 100:
            raise ValueError("Provide between 1 and 100 seeds")
        seeds = [_integer(seed, "Seed", 0, 4294967295) for seed in seeds]
        if len(set(seeds)) != len(seeds):
            raise ValueError("Seeds must be unique; repeated seeds would use the same output folder")
        output = _path(settings.get("out", "runs/can"), root, "Run output directory")
        if check_resources and output.exists() and not output.is_dir():
            raise ValueError("Run output must be a directory")
        if check_outputs:
            occupied = [str(output / dataset.name / variant / ("seed-{}".format(seed)))
                        for seed in seeds if (output / dataset.name / variant / ("seed-{}".format(seed))).exists()]
            if occupied:
                raise ValueError("Run output already exists. Choose a new output root: " + "; ".join(occupied))
        device = str(settings.get("device", "auto")).strip().lower()
        if not re.fullmatch(r"auto|cpu|cuda(?::\d+)?", device):
            raise ValueError("Device must be auto, cpu, cuda, or cuda:N")
        result.update(data=str(dataset), variant=variant, seeds=seeds,
                      epochs=_integer(settings.get("epochs", 30), "Epochs", 1),
                      batch_size=_integer(settings.get("batch_size", 256), "Batch size", 1),
                      learning_rate=_number(settings.get("learning_rate", 0.001), "Learning rate", positive=True),
                      threads=_integer(settings.get("threads", 2), "CPU threads", 1),
                      device=device, out=str(output))
    else:
        runs = _path(settings.get("runs"), root, "Variant run directory")
        if check_resources and not runs.is_dir():
            raise ValueError("Variant run directory does not exist")
        if check_resources and not any(path.is_file() for path in runs.glob("seed-*/metrics.json")):
            raise ValueError("Summarize needs a directory containing seed-*/metrics.json files")
        result["runs"] = str(runs)
        result["allow_legacy"] = _boolean(settings.get("allow_legacy", False), "allow_legacy")
    return result


def _ps_quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def build_can_command(action, settings, root=ROOT):
    """Validate and return a PowerShell command; execute nothing."""
    repository = _root(root)
    values = _can_settings(action, settings, repository, check_outputs=True)
    runtime = runtime_status(repository)
    if not runtime["ready"]:
        raise ValueError("The CAN command requires the repository .venv with Python 3.12; current metadata version: {}".format(runtime["version"] or "unavailable"))
    parts = ["&", _ps_quote(runtime["executable"]), "-m", "cavlab.can_experiment", values["action"]]
    fields = {"prepare": ("manifest", "out"),
              "run": ("data", "variant", "seeds", "epochs", "batch_size", "learning_rate", "device", "threads", "out"),
              "summarize": ("runs",)}[values["action"]]
    for field in fields:
        parts.append("--" + field.replace("_", "-"))
        entries = values[field] if field == "seeds" else [values[field]]
        parts.extend(_ps_quote(value) for value in entries)
    if values["action"] == "summarize" and values["allow_legacy"]:
        parts.append("--allow-legacy")
    return "Set-Location -LiteralPath {}\n{}".format(_ps_quote(repository), " ".join(parts))


def _carla_settings(settings):
    if not isinstance(settings, dict):
        raise ValueError("CARLA settings must be an object")
    result = {
        "speed_kmh": _number(settings.get("speed_kmh", 0), "Speed", 0, 400),
        "steer": _number(settings.get("steer", 0), "Steering", -1, 1),
        "follow_road": _boolean(settings.get("follow_road", True), "follow_road"),
        "follow_camera": _boolean(settings.get("follow_camera", True), "follow_camera"),
        "response": str(settings.get("response", "coast")).lower(),
        "policy_mode": str(settings.get("policy_mode", "observe")).lower(),
    }
    if result["response"] not in ("coast", "freeze", "unchanged"):
        raise ValueError("Collision response must be coast, freeze, or unchanged")
    if result["policy_mode"] not in ("observe", "enforce"):
        raise ValueError("Guidance policy mode must be observe or enforce")
    if settings.get("actor_id") is not None:
        result["actor_id"] = _integer(settings["actor_id"], "Actor ID", 1)
    if settings.get("map") is not None:
        if not isinstance(settings["map"], str) or len(settings["map"]) > 1024:
            raise ValueError("Map must be a short string")
        result["map"] = settings["map"]
    if "guidance_speed_kmh" in settings:
        result["guidance_speed_kmh"] = _number(settings["guidance_speed_kmh"], "Guidance speed")
    if "duration" in settings or "duration_s" in settings:
        result["duration"] = _number(settings.get("duration", settings.get("duration_s")), "Guidance duration", maximum=120, positive=True)
    if "lane_offset" in settings:
        result["lane_offset"] = _number(settings["lane_offset"], "Lane offset")
    if "brake_seconds" in settings:
        result["brake_seconds"] = _number(settings["brake_seconds"], "Brake duration", positive=True)
    if "control_path" in settings:
        control_path = str(settings["control_path"]).strip().lower()
        if control_path not in ("direct", "guidance"):
            raise ValueError("Control path must be direct or guidance")
        result["control_path"] = control_path
    return result


def validate_recipe(recipe, root=ROOT, check_resources=True):
    data = _plain(recipe)
    if not isinstance(data, dict):
        raise ValueError("Recipe must be an object")
    if data.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
        raise ValueError("Unsupported recipe schema version")
    kind = str(data.get("kind", "")).lower()
    if kind not in ("can", "carla"):
        raise ValueError("Recipe kind must be can or carla")
    name = data.get("name")
    if not isinstance(name, str) or not name.strip() or len(name) > 120:
        raise ValueError("Recipe name must contain 1 to 120 characters")
    for field in ("notes", "hypothesis"):
        if not isinstance(data.get(field, ""), str) or len(data.get(field, "")) > 20000:
            raise ValueError("{} must be text up to 20,000 characters".format(field))
    settings = data.get("settings", {})
    if kind == "can":
        if not isinstance(settings, dict):
            raise ValueError("CAN settings must be an object")
        normalized = _can_settings(settings.get("action", "run"), settings, root,
                                   check_resources=check_resources)
    else:
        normalized = _carla_settings(settings)
    provenance = data.get("provenance", {})
    if not isinstance(provenance, dict):
        raise ValueError("Recipe provenance must be an object")
    return {"schema_version": SCHEMA_VERSION, "kind": kind, "name": name.strip(),
            "notes": data.get("notes", ""), "hypothesis": data.get("hypothesis", ""),
            "settings": normalized, "provenance": provenance,
            "reproducibility_note": REPRODUCIBILITY_NOTE,
            "created_at": data.get("created_at"), "saved_at": data.get("saved_at")}


def _git_provenance(root):
    options = {"stdout": subprocess.PIPE, "stderr": subprocess.DEVNULL,
               "universal_newlines": True, "timeout": 3,
               "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    result = {"git_revision": None, "git_dirty": None}
    try:
        revision = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], **options)
        if revision.returncode == 0:
            result["git_revision"] = revision.stdout.strip()
        status = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=normal", "--",
                                 "cavlab", "scripts", "requirements-can.txt"], **options)
        if status.returncode == 0:
            result["git_dirty"] = bool(status.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        pass
    return result


def save_recipe(recipe, directory=None, root=ROOT, overwrite=False):
    """Append an immutable timestamped recipe; explicit overwrite uses a fixed name."""
    repository = _root(root)
    data = validate_recipe(recipe, repository)
    timestamp = datetime.now(timezone.utc)
    now = timestamp.isoformat()
    data["created_at"] = data.get("created_at") or now
    data["saved_at"] = now
    provenance = {"source_path": str(repository), "captured_at": now,
                  "dataset_metadata_sha256": None, "dataset_metadata_path": None,
                  "data_manifest_sha256": None, "runtime": runtime_status(repository)}
    provenance.update(_git_provenance(repository))
    if data["kind"] == "can":
        settings = data["settings"]
        if settings["action"] == "run":
            status = dataset_status(settings["data"], repository)
            provenance.update(dataset_metadata_sha256=status["metadata_sha256"],
                              dataset_metadata_path=status["metadata_path"],
                              data_manifest_sha256=status["manifest_sha256"])
        elif settings["action"] == "prepare":
            _manifest, digest = _validate_manifest(Path(settings["manifest"]))
            provenance.update(data_manifest_sha256=digest, manifest_path=settings["manifest"])
    if data.get("provenance"):
        provenance["previous_recipe_provenance"] = {key: data["provenance"].get(key) for key in
                                                     ("source_path", "git_revision", "git_dirty", "captured_at",
                                                      "dataset_metadata_path", "dataset_metadata_sha256", "data_manifest_sha256")}
    data["provenance"] = provenance
    destination = _path(directory if directory is not None else "runs/recipes", repository, "Recipe directory")
    destination.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", data["name"]).strip("-")[:80] or "experiment"
    stem = data["kind"] + "-" + slug
    if not overwrite:
        stem += "-" + timestamp.strftime("%Y%m%dT%H%M%S%fZ")
    path = destination / (stem + ".json")
    content = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if overwrite:
        temporary = path.with_suffix(".json.tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(str(temporary), str(path))
    else:
        suffix = 1
        while True:
            try:
                with path.open("x", encoding="utf-8") as handle:
                    handle.write(content)
                break
            except FileExistsError:
                suffix += 1
                path = destination / (stem + "-{}".format(suffix) + ".json")
    return str(path)


def load_recipe(path, root=ROOT):
    """Load and validate settings; preserving recorded provenance does not apply them."""
    target = _path(path, root, "Recipe file")
    data, _digest = _read_json(target)
    recipe = validate_recipe(data, root, check_resources=False)
    warnings = []
    recorded = recipe["provenance"]
    if recipe["kind"] == "can":
        try:
            _can_settings(recipe["settings"]["action"], recipe["settings"], root)
        except (OSError, ValueError, TypeError) as error:
            warnings.append("Resources need review before generating a command: {}".format(error))
    if recipe["kind"] == "can" and recipe["settings"]["action"] == "run":
        current = dataset_status(recipe["settings"]["data"], root)
        expected = recorded.get("dataset_metadata_sha256")
        if expected and current["metadata_sha256"] is not None and expected != current["metadata_sha256"]:
            warnings.append("Prepared dataset metadata has changed since this recipe was saved.")
    current_code = _git_provenance(_root(root))
    if recorded.get("git_revision") and current_code["git_revision"] and recorded["git_revision"] != current_code["git_revision"]:
        warnings.append("The current source revision differs from the revision recorded in this recipe.")
    if recorded.get("git_dirty"):
        warnings.append("This recipe was saved while source files had uncommitted changes; the recorded commit does not fully identify that source state.")
    if current_code["git_dirty"]:
        warnings.append("Current source files have uncommitted changes.")
    recipe["provenance_warnings"] = warnings
    recipe["loaded_from"] = str(target)
    return recipe
