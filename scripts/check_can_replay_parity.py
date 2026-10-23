"""Compare historical synchronous and candidate assembled replay on fixed prefixes.

The driver imports only the standard library. Each worker imports its explicitly
selected package in a fresh process and lets BundleScorer enforce source, artifact,
and runtime pins before model deserialization.
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


REFERENCE_COMMIT = "6431985eb43f03727ae0ca7bfe8df2c85b8c4693"
REFERENCE_FILES = {"can_models.py", "can_data.py", "can_diagnostics.py",
                   "can_bundle.py", "can_monitor.py", "can_replay.py"}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def strict_json(path):
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result
    def constant(value):
        raise ValueError("nonfinite JSON constant")
    value = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=pairs,
                       parse_constant=constant)
    if type(value) is not dict:
        raise ValueError("expected a JSON object")
    return value


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def ast_hash(path, names):
    tree = ast.parse(Path(path).read_bytes())
    nodes = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    if any(name not in nodes for name in names):
        raise ValueError("required feature function missing")
    return {name: hashlib.sha256(ast.dump(nodes[name], include_attributes=False).encode()).hexdigest()
            for name in names}


def verify_reference(package, bundle):
    package, bundle = Path(package).resolve(), Path(bundle).resolve()
    manifest = strict_json(bundle / "manifest.json")
    expected = manifest.get("runtime_source_sha256")
    if type(expected) is not dict or set(expected) != REFERENCE_FILES:
        raise ValueError("historical source map must contain the six frozen files")
    observed = {name: digest(package / "cavlab" / name) for name in sorted(REFERENCE_FILES)}
    if observed != expected:
        raise ValueError("historical source snapshot differs from bundle runtime pins")
    if (package / "cavlab" / "__init__.py").read_bytes() != b"":
        raise ValueError("historical snapshot initializer must be the reviewed empty initializer")
    provenance = strict_json(package / "snapshot.json")
    if provenance.get("source_commit") != REFERENCE_COMMIT or provenance.get("files_sha256") != observed:
        raise ValueError("historical provenance does not identify the verified Git source")
    return dict(source_commit=REFERENCE_COMMIT, runtime_source_sha256=observed,
                snapshot_sha256=digest(package / "snapshot.json"))


def worker(args):
    package = args.package.resolve()
    # Explicit first import path; the other checkout is not imported in this process.
    sys.path.insert(0, str(package))
    import numpy as np
    import torch
    from cavlab import can_bundle, can_data, can_diagnostics, can_monitor
    if Path(can_bundle.__file__).resolve().parent != package / "cavlab":
        raise ValueError("wrong package imported")
    options = {"allow_provisional": True} if args.worker == "candidate" else {}
    scorer = can_bundle.BundleScorer(args.bundle, threads=2, **options)
    data = args.data.resolve()
    metadata_bytes = (data / "metadata.json").read_bytes()
    metadata = strict_json(data / "metadata.json")
    identity, artifacts = can_diagnostics._dataset_identity(scorer.config, data, metadata, metadata_bytes)
    if not identity["verified_against_training"]:
        raise ValueError("training-time dataset hashes required")
    segments = {segment["capture"]: segment for segment in metadata["segments"] if segment["split"] == "test"}
    if any(capture not in segments for capture in args.captures):
        raise ValueError("unknown test capture")
    stores = dict(capture=[], first_row=[], after_last_row=[], timing=[],
                  standardized_features=[], model_features=[], vocabulary_codes=[], scores=[], decisions=[])
    capture_details = []
    config = can_monitor.MonitorConfig(threshold=scorer.threshold, max_gap_s=1., stale_after_s=.25,
                                      max_score_latency_s=.05, known_ids=frozenset(map(int, scorer.vocabulary)))
    for name in args.captures:
        segment = segments[name]
        frames = np.load(data / segment["file"], mmap_mode="r", allow_pickle=False)
        if frames.ndim != 1 or frames.dtype != can_data.FRAME or len(frames) != segment["rows"]:
            raise ValueError("prepared frame contract differs")
        selected = min(args.max_frames, len(frames))
        current_row = -1
        def collect(window, first, after_last):
            if len(window) != 64 or after_last-first != 64:
                raise ValueError("noncontiguous scoring window")
            assembled = np.zeros(64, dtype=can_data.FRAME)
            for index, observation in enumerate(window):
                original = frames[first+index]
                if (observation.timestamp_s != float(original["timestamp"])
                        or observation.can_id != int(original["can_id"])
                        or observation.dlc != int(original["dlc"])
                        or tuple(observation.payload) != tuple(map(int, original["payload"][:observation.dlc]))):
                    raise ValueError("window support differs from original source rows")
                assembled["timestamp"][index] = observation.timestamp_s
                assembled["can_id"][index] = observation.can_id
                assembled["dlc"][index] = observation.dlc
                assembled["payload"][index, :observation.dlc] = observation.payload
                assembled["dt_bus"][index] = observation.dt_bus
                assembled["dt_id"][index] = observation.dt_id
            values, codes = can_data.frame_features(assembled, scorer.vocabulary)
            standardized = ((values-scorer.mean)/scorer.std).astype(np.float32)
            model_features = standardized[:, can_bundle.COLUMNS[scorer.variant]]
            if not np.isfinite(standardized).all():
                raise ValueError("nonfinite standardized features")
            result = scorer(window)
            stores["capture"].append(name)
            stores["first_row"].append(first)
            stores["after_last_row"].append(after_last)
            stores["timing"].append(np.column_stack((assembled["dt_bus"], assembled["dt_id"])))
            stores["standardized_features"].append(standardized)
            stores["model_features"].append(model_features)
            stores["vocabulary_codes"].append(codes)
            stores["scores"].append(result)
            stores["decisions"].append(result > scorer.threshold)
            return result
        def callback(window):
            return collect(window, current_row-63, current_row+1)
        # A frozen clock suppresses observer silence while source-time gaps retain
        # their original semantics. Wall-clock inference latency is outside this test.
        monitor = can_monitor.CANMonitor(callback, config, clock=lambda: 0.) if args.worker == "reference" else None
        if args.worker == "candidate":
            from cavlab.can_windowing import WindowAssembler
            assembler = WindowAssembler(config)
        before = len(stores["scores"])
        rejected = 0
        for current_row in range(selected):
            original = frames[current_row]
            dlc = int(original["dlc"])
            frame = can_monitor.Frame(float(original["timestamp"]), int(original["can_id"]), dlc,
                                      tuple(map(int, original["payload"][:dlc])))
            if monitor is not None:
                event = monitor.ingest(frame)
                rejected = event.counters["invalid"]
                if event.score is None and event.status == "fault":
                    raise ValueError("historical scorer callback failed")
            else:
                result = assembler.ingest(frame, current_row)
                rejected += int(not result.accepted)
                if result.window is not None:
                    collect(result.window, result.first_row, result.after_last_row)
        capture_details.append(dict(capture=name, file=segment["file"], selected_rows=selected,
                                    available_rows=len(frames), source_sha256=identity["current_sha256"][segment["file"]],
                                    windows=len(stores["scores"])-before, rejected_rows=rejected))
    count = len(stores["scores"])
    if count == 0:
        raise ValueError("no scoring windows generated")
    arrays = {"capture": np.asarray(stores["capture"], dtype="U128"),
              "first_row": np.asarray(stores["first_row"], dtype=np.int64),
              "after_last_row": np.asarray(stores["after_last_row"], dtype=np.int64),
              "timing": np.asarray(stores["timing"], dtype=np.float64),
              "standardized_features": np.asarray(stores["standardized_features"], dtype=np.float32),
              "model_features": np.asarray(stores["model_features"], dtype=np.float32),
              "vocabulary_codes": np.asarray(stores["vocabulary_codes"], dtype=np.int64),
              "scores": np.asarray(stores["scores"], dtype=np.float64),
              "decisions": np.asarray(stores["decisions"], dtype=bool)}
    for name, info in artifacts.items():
        if digest(data / name) != info["sha256"]:
            raise ValueError("prepared source changed during parity")
    with args.result.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    write_json(args.result.with_suffix(".json"), dict(
        schema_version=1, role=args.worker, package=str(package), windows=count,
        torch_version=torch.__version__, numpy_version=np.__version__, python_version=sys.version.split()[0],
        threshold=scorer.threshold, variant=scorer.variant, decision="score > threshold",
        capture_details=capture_details, array_shapes={name: list(value.shape) for name, value in arrays.items()},
        array_dtypes={name: str(value.dtype) for name, value in arrays.items()},
        input_hashes=identity["current_sha256"], bundle_manifest_sha256=digest(args.bundle / "manifest.json"),
        bundle_files_sha256=strict_json(args.bundle / "manifest.json")["files_sha256"],
        runtime_source_sha256=can_bundle._source_hashes(), output_sha256=digest(args.result)))


def compare(reference_file, candidate_file):
    import numpy as np
    expected = {"capture", "first_row", "after_last_row", "timing", "standardized_features",
                "model_features", "vocabulary_codes", "scores", "decisions"}
    with np.load(reference_file, allow_pickle=False) as reference, np.load(candidate_file, allow_pickle=False) as candidate:
        if set(reference.files) != expected or set(candidate.files) != expected:
            raise ValueError("unexpected parity arrays")
        for arrays in (reference, candidate):
            scores = arrays["scores"]
            count = len(scores)
            shapes = dict(capture=(count,), first_row=(count,), after_last_row=(count,),
                          timing=(count, 64, 2), standardized_features=(count, 64, 12),
                          vocabulary_codes=(count, 64), scores=(count,), decisions=(count,))
            if (not count or any(arrays[name].shape != shape for name, shape in shapes.items())
                    or arrays["model_features"].ndim != 3 or arrays["model_features"].shape[:2] != (count, 64)
                    or not 1 <= arrays["model_features"].shape[2] <= 12
                    or np.any(arrays["after_last_row"]-arrays["first_row"] != 64)
                    or np.any(arrays["first_row"] < 0)):
                raise ValueError("parity array shape/support contract differs")
        report = {}
        for name in sorted(expected):
            left, right = reference[name], candidate[name]
            same_shape = left.shape == right.shape
            same_dtype = left.dtype == right.dtype
            exact = same_shape and same_dtype and np.array_equal(left, right)
            details = dict(shape_equal=same_shape, dtype_equal=same_dtype, exact_equal=exact)
            if same_shape and np.issubdtype(left.dtype, np.number) and left.size:
                if not np.isfinite(left).all() or not np.isfinite(right).all():
                    raise ValueError("nonfinite parity array")
                details["max_absolute_difference"] = float(np.max(np.abs(left.astype(np.float64)-right.astype(np.float64))))
            if name == "decisions" and same_shape:
                details["disagreements"] = int(np.count_nonzero(left != right))
            report[name] = details
        return all(row["exact_equal"] for row in report.values()), report


def driver(args):
    helper_hash = digest(Path(__file__).resolve())
    package = args.reference_package.resolve()
    candidate_package = args.candidate_package.resolve()
    reference_identity = verify_reference(package, args.old_bundle)
    old_manifest, candidate_manifest = strict_json(args.old_bundle / "manifest.json"), strict_json(args.candidate_bundle / "manifest.json")
    if old_manifest["files_sha256"] != candidate_manifest["files_sha256"]:
        raise ValueError("candidate changed frozen model/preprocessing/calibration artifacts")
    if old_manifest["threshold"] != candidate_manifest["threshold"]:
        raise ValueError("candidate changed frozen threshold")
    args.out.mkdir(parents=True, exist_ok=False)
    created = datetime.now(timezone.utc).isoformat()
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    environment.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0")
    receipts = []
    for role, selected_package, bundle in (("reference", package, args.old_bundle),
                                           ("candidate", candidate_package, args.candidate_bundle)):
        result_path = args.out / (role + ".npz")
        command = [str(args.python), "-B", str(Path(__file__).resolve()), "--worker", role,
                   "--package", str(selected_package), "--bundle", str(bundle.resolve()),
                   "--data", str(args.data.resolve()), "--captures", *args.captures,
                   "--max-frames", str(args.max_frames), "--result", str(result_path.resolve())]
        try:
            result = subprocess.run(command, cwd=args.out, env=environment, capture_output=True,
                                    text=True, timeout=300, check=False)
        except subprocess.TimeoutExpired:
            receipts.append(dict(role=role, exit_code=None, timed_out=True))
            write_json(args.out / "parity.json", dict(schema_version=1, status="failed", passed=False,
                       created_utc=created, workers=receipts, failure="isolated_worker_timeout",
                       reference=reference_identity))
            raise RuntimeError(role + " worker timed out; no parity acceptance")
        receipts.append(dict(role=role, exit_code=result.returncode))
        if result.returncode:
            write_json(args.out / "parity.json", dict(schema_version=1, status="failed", passed=False,
                       created_utc=created, workers=receipts, failure="isolated_worker_failed",
                       reference=reference_identity))
            raise RuntimeError(role + " worker failed; no parity acceptance")
    reference_info, candidate_info = strict_json(args.out / "reference.json"), strict_json(args.out / "candidate.json")
    accepted, comparisons = compare(args.out / "reference.npz", args.out / "candidate.npz")
    same_inputs = reference_info["input_hashes"] == candidate_info["input_hashes"]
    same_prefixes = reference_info["capture_details"] == candidate_info["capture_details"]
    same_runtime = all(reference_info[key] == candidate_info[key] for key in ("torch_version", "numpy_version", "python_version"))
    same_threshold = reference_info["threshold"] == candidate_info["threshold"]
    reference_unchanged = verify_reference(package, args.old_bundle) == reference_identity
    candidate_sources = {name: digest(candidate_package / "cavlab" / name)
                         for name in candidate_manifest["runtime_source_sha256"]}
    candidate_unchanged = (candidate_sources == candidate_manifest["runtime_source_sha256"]
                           == candidate_info["runtime_source_sha256"]
                           and digest(args.candidate_bundle / "manifest.json") == candidate_info["bundle_manifest_sha256"])
    helper_unchanged = digest(Path(__file__).resolve()) == helper_hash
    accepted = accepted and same_inputs and same_prefixes and same_runtime and same_threshold and reference_unchanged and candidate_unchanged and helper_unchanged
    feature_functions = dict(reference=ast_hash(package / "cavlab" / "can_data.py", ("_id_codes", "frame_features")),
                             candidate=ast_hash(candidate_package / "cavlab" / "can_data.py", ("_id_codes", "frame_features")))
    report = dict(schema_version=1, status="passed" if accepted else "failed", passed=bool(accepted), created_utc=created,
                  completed_utc=datetime.now(timezone.utc).isoformat(), reference=reference_identity,
                  workers=receipts, comparisons=comparisons, identical_inputs=same_inputs,
                  identical_selected_prefixes=same_prefixes, identical_runtime=same_runtime,
                  identical_threshold=same_threshold, reference_unchanged=reference_unchanged,
                  candidate_source_unchanged=candidate_unchanged,
                  helper_sha256=helper_hash, helper_unchanged=helper_unchanged,
                  candidate_manifest_sha256=candidate_info["bundle_manifest_sha256"],
                  reference_manifest_sha256=reference_info["bundle_manifest_sha256"],
                  capture_details=reference_info["capture_details"],
                  feature_function_ast_hashes=feature_functions,
                  feature_function_asts_identical=feature_functions["reference"] == feature_functions["candidate"],
                  output_sha256={name: digest(args.out / name) for name in ("reference.npz", "reference.json", "candidate.npz", "candidate.json")},
                  limitations=["Bounded fixed-prefix adapter comparison only; no detection benchmark or retraining.",
                               "Compared historical CANMonitor to candidate WindowAssembler with observer silence suppressed.",
                               "Historical adapter agreement does not establish parity with training-time prepared timing.",
                               "No live acquisition, CARLA, end-to-end latency, or vehicle safety validation."])
    write_json(args.out / "parity.json", report)
    print(json.dumps(dict(status=report["status"], report=str((args.out / "parity.json").resolve())), separators=(",", ":")), flush=True)
    return 0 if accepted else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("reference", "candidate"))
    parser.add_argument("--package", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--reference-package", type=Path)
    parser.add_argument("--candidate-package", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--old-bundle", type=Path)
    parser.add_argument("--candidate-bundle", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--captures", nargs="+", required=True)
    parser.add_argument("--max-frames", type=int, default=4096)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    args = parser.parse_args()
    if (not 64 <= args.max_frames <= 4096 or not 1 <= len(args.captures) <= 64
            or len(set(args.captures)) != len(args.captures)
            or any(not 1 <= len(name) <= 128 for name in args.captures)):
        parser.error("distinct captures and prefix size64..4096 required")
    required = ("package", "bundle", "result") if args.worker else ("reference_package", "old_bundle", "candidate_bundle", "out")
    if any(getattr(args, key) is None for key in required):
        parser.error("missing " + ", ".join(required))
    if args.worker:
        worker(args)
        return 0
    return driver(args)


if __name__ == "__main__":
    raise SystemExit(main())
