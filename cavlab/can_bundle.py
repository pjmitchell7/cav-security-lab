"""Package a completed local CAN model for passive recorded-traffic replay."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import torch

from .can_data import FEATURE_NAMES, FRAME, frame_features
from .can_diagnostics import _dataset_identity
from .can_models import build_model


BUNDLE_FILES = {"model.pt", "config.json", "calibration.json", "vocabulary.npy", "scaler.npz"}
COLUMNS = {"dense": list(range(10)), "sequence": list(range(10)),
           "id": list(range(9)), "timing": list(range(12)),
           "combined": list(range(9)) + [10, 11]}


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _invalid_constant(value):
    raise ValueError("Non-finite JSON constant: " + value)


def _json(data):
    value = json.loads(data, parse_constant=_invalid_constant)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def _source_hashes():
    parent = Path(__file__).parent
    return {name: _digest((parent / name).read_bytes())
            for name in ("can_models.py", "can_data.py", "can_diagnostics.py",
                         "can_bundle.py", "can_monitor.py", "can_replay.py",
                         "can_windowing.py", "can_supervision.py", "can_worker.py",
                         "can_peer.py", "can_supervised_replay.py")}


def _calibration(config, calibration):
    threshold = calibration.get("threshold")
    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold) or threshold < 0):
        raise ValueError("Calibration needs a finite nonnegative threshold")
    if (config.get("schema_version") != 2 or config.get("variant") not in COLUMNS
            or calibration.get("decision") != "score > threshold"
            or calibration.get("quantile") != 0.99 or calibration.get("method") != "higher"
            or calibration.get("attack_windows") != 0
            or calibration.get("dataset_metadata_sha256") != config.get("dataset_metadata_sha256")):
        raise ValueError("The bundle requires the current benign-calibration protocol")
    return float(threshold)


def export_bundle(run_dir, data_dir, output):
    """Pin current local artifacts; hashes detect changes, not publisher authenticity."""
    run_dir, data_dir, output = (Path(p).resolve() for p in (run_dir, data_dir, output))
    if output.exists():
        raise ValueError("Bundle output must be a fresh directory")
    if data_dir == output or data_dir in output.parents or run_dir in output.parents:
        raise ValueError("Bundle output must be outside the source run and prepared data")
    if _json((run_dir / "status.json").read_bytes()).get("state") != "completed":
        raise ValueError("Only a completed run can be packaged")
    contents = {name: ((data_dir if name in {"scaler.npz", "vocabulary.npy"} else run_dir) / name).read_bytes()
                for name in BUNDLE_FILES}
    config = _json(contents["config.json"])
    calibration = _json(contents["calibration.json"])
    threshold = _calibration(config, calibration)
    metrics = _json((run_dir / "metrics.json").read_bytes())
    if metrics.get("threshold") != threshold:
        raise ValueError("Evaluation and saved calibration thresholds disagree")
    metadata_bytes = (data_dir / "metadata.json").read_bytes()
    metadata = _json(metadata_bytes)
    if metadata.get("feature_names") != FEATURE_NAMES or metadata.get("window") != 64 or metadata.get("hop") != 32:
        raise ValueError("Unsupported prepared-feature contract")
    identity, _ = _dataset_identity(config, data_dir, metadata, metadata_bytes)
    if not identity["verified_against_training"]:
        raise ValueError("Replay bundles require training-time prepared-input hashes")
    for name in ("vocabulary.npy", "scaler.npz"):
        if _digest(contents[name]) != config["dataset_artifacts_sha256"][name]:
            raise ValueError("Copied preprocessing artifact differs from training: " + name)
    source_hashes = _source_hashes()
    if source_hashes["can_models.py"] != config["source_files_sha256"]["can_models.py"]:
        raise ValueError("Model implementation differs from the recorded training source")
    manifest = {
        "schema_version": 2, "purpose": "passive_recorded_traffic_research",
        "acceptance_required": True,
        "variant": config["variant"], "threshold": threshold,
        "decision": "score > threshold", "window_frames": 64, "hop_frames": 32,
        "feature_order": FEATURE_NAMES, "runtime_source_sha256": source_hashes,
        "files_sha256": {name: _digest(value) for name, value in sorted(contents.items())},
        "source_run_config_sha256": _digest(contents["config.json"]),
        "prepared_inputs_verified_against_training": True,
        "notes": [
            "This package pins current trusted local artifacts; it is not signed or authenticated.",
            "Runtime feature construction is a separately implemented adapter, not deployment-validated parity.",
            "An absent model alert does not establish traffic safety or detector coverage.",
            "No traffic blocking, vehicle command, or automatic response is provided.",
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, value in contents.items():
        (output / name).write_bytes(value)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return manifest


class BundleScorer:
    """CPU scorer over label-free observations whose timing history is maintained upstream."""

    def __init__(self, directory, threads=2, *, allow_provisional=False):
        directory = Path(directory).resolve()
        if type(threads) is not int or threads < 1:
            raise ValueError("CPU thread count must be a positive integer")
        manifest_bytes = (directory / "manifest.json").read_bytes()
        self.manifest_sha256 = _digest(manifest_bytes)
        manifest = _json(manifest_bytes)
        if type(allow_provisional) is not bool:
            raise ValueError("allow_provisional must be boolean")
        if (type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 2
                or manifest.get("window_frames") != 64
                or manifest.get("hop_frames") != 32 or manifest.get("feature_order") != FEATURE_NAMES
                or manifest.get("decision") != "score > threshold"
                or not isinstance(manifest.get("files_sha256"), dict)
                or set(manifest["files_sha256"]) != BUNDLE_FILES):
            raise ValueError("Unsupported or incomplete bundle manifest")
        if manifest.get("runtime_source_sha256") != _source_hashes():
            raise ValueError("Runtime implementation changed; review and export a new bundle")
        if manifest["schema_version"] == 2:
            if manifest.get("acceptance_required") is not True:
                raise ValueError("Current bundles require explicit parity acceptance")
            if not allow_provisional:
                acceptance = _json((directory / "acceptance.json").read_bytes())
                if (acceptance.get("accepted") is not True
                        or acceptance.get("manifest_sha256") != self.manifest_sha256
                        or acceptance.get("historical_parity") is not True
                        or not isinstance(acceptance.get("parity_report_sha256"), str)
                        or len(acceptance["parity_report_sha256"]) != 64):
                    raise ValueError("Bundle parity acceptance is missing or inconsistent")
                report_bytes = (directory / "parity_report.json").read_bytes()
                report = _json(report_bytes)
                if (_digest(report_bytes) != acceptance["parity_report_sha256"]
                        or report.get("passed") is not True
                        or report.get("candidate_manifest_sha256") != self.manifest_sha256):
                    raise ValueError("Bundle parity report changed or did not pass")
        contents = {}
        for name in sorted(BUNDLE_FILES):
            path = directory / name
            if path.resolve().parent != directory or path.stat().st_size > 100_000_000:
                raise ValueError("Bundle artifact is outside the bundle or exceeds the size limit")
            value = path.read_bytes()
            if _digest(value) != manifest["files_sha256"][name]:
                raise ValueError("Bundle artifact hash mismatch: " + name)
            contents[name] = value
        self.config = _json(contents["config.json"])
        self.threshold = _calibration(self.config, _json(contents["calibration.json"]))
        self.variant = self.config["variant"]
        if manifest.get("variant") != self.variant or manifest.get("threshold") != self.threshold:
            raise ValueError("Manifest differs from the saved run configuration")
        if self.config.get("torch_version") != torch.__version__ or self.config.get("numpy_version") != np.__version__:
            raise ValueError("Use the recorded PyTorch and NumPy versions for this research replay")
        self.vocabulary = np.load(io.BytesIO(contents["vocabulary.npy"]), allow_pickle=False)
        if (self.vocabulary.ndim != 1 or not 0 < len(self.vocabulary) <= 65536
                or not np.issubdtype(self.vocabulary.dtype, np.integer)
                or np.any(self.vocabulary < 0) or np.any(self.vocabulary > 0x1fffffff)
                or np.any(self.vocabulary[1:] <= self.vocabulary[:-1])):
            raise ValueError("Invalid training ID vocabulary")
        with np.load(io.BytesIO(contents["scaler.npz"]), allow_pickle=False) as arrays:
            self.mean, self.std = arrays["mean"], arrays["std"]
        if (self.mean.shape != (12,) or self.std.shape != (12,)
                or not np.isfinite(self.mean).all() or not np.isfinite(self.std).all()
                or np.any(self.std <= 0)):
            raise ValueError("Invalid feature scaler")
        torch.set_num_threads(threads)
        self.model = build_model(self.variant, len(self.vocabulary))
        state = torch.load(io.BytesIO(contents["model.pt"]), map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        if any(not torch.isfinite(value).all() for value in self.model.state_dict().values()):
            raise ValueError("Model contains non-finite parameters")

    def __call__(self, window):
        if len(window) != 64:
            raise ValueError("The model requires a complete 64-frame window")
        frames = np.zeros(64, dtype=FRAME)
        for index, frame in enumerate(window):
            frames["timestamp"][index] = frame.timestamp_s
            frames["can_id"][index] = frame.can_id
            frames["dlc"][index] = frame.dlc
            frames["payload"][index, :frame.dlc] = frame.payload
            frames["dt_bus"][index] = frame.dt_bus
            frames["dt_id"][index] = frame.dt_id
        values, ids = frame_features(frames, self.vocabulary)
        values = ((values - self.mean) / self.std)[:, COLUMNS[self.variant]].astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite standardized input")
        with torch.inference_mode():
            score = self.model.score(torch.from_numpy(values).unsqueeze(0),
                                     torch.from_numpy(ids).unsqueeze(0)).item()
        if not math.isfinite(score) or score < 0:
            raise ValueError("Invalid anomaly score")
        return score


def main():
    parser = argparse.ArgumentParser(description="Export a completed local CAN model for passive replay")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = export_bundle(args.run, args.data, args.out)
    print(json.dumps({"bundle": str(args.out.resolve()), "variant": manifest["variant"],
                      "threshold": manifest["threshold"]}, indent=2))


if __name__ == "__main__":
    main()
