"""Plan a CAN study, or copy its implementation before explicitly running it."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys


VARIANTS = ("dense", "sequence", "id", "timing", "combined")
SOURCES = ("cavlab/__init__.py", "cavlab/can_data.py", "cavlab/can_models.py",
           "cavlab/can_experiment.py", "cavlab/can_reporting.py",
           "scripts/__init__.py", "scripts/run_can_study.py")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_hashes(root):
    return {name: _hash(root / name) for name in SOURCES}


def _snapshot_hashes(root):
    return {path.relative_to(root).as_posix(): _hash(path)
            for path in sorted(root.rglob("*")) if path.is_file()}


def _write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _plan(args):
    if len(set(args.variants)) != len(args.variants):
        raise ValueError("variants must be distinct")
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= s <= 4294967295 for s in args.seeds):
        raise ValueError("seeds must be distinct unsigned 32-bit integers")
    if min(args.epochs, args.batch_size, args.threads) < 1:
        raise ValueError("epochs, batch size, and threads must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("learning rate must be finite and positive")
    if not re.fullmatch(r"auto|cpu|cuda(?::\d+)?", args.device):
        raise ValueError("device must be auto, cpu, cuda, or cuda:<index>")
    data, output = args.data.expanduser().resolve(), args.out.expanduser().resolve()
    if not data.is_dir() or not (data / "metadata.json").is_file():
        raise ValueError("data must be a prepared dataset directory with metadata.json")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", data.name) or data.name.lower() in {"summaries", "study.json"}:
        raise ValueError("prepared dataset directory name is unsafe or reserved")
    if output.exists() or data == output or data in output.parents:
        raise ValueError("out must be fresh and outside the prepared dataset")
    repository = Path(__file__).resolve().parents[1]
    if not all((repository / name).is_file() for name in SOURCES):
        raise ValueError("the complete study source is required")
    command = [sys.executable, "-B", "-m", "scripts.run_can_study",
               "--data", str(data), "--out", str(output / "results"),
               "--variants", *args.variants, "--seeds", *map(str, args.seeds),
               "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
               "--learning-rate", str(args.learning_rate), "--device", args.device,
               "--threads", str(args.threads), "--run"]
    config = {key: value for key, value in vars(args).items() if key not in {"data", "out", "run"}}
    config.update(data=str(data), out=str(output))
    return dict(schema_version=1, state="planned", created_at=_now(),
                configuration=config, repository=str(repository), command=command,
                cwd=str(output / "source"), python_executable=sys.executable,
                launcher_path=str(Path(__file__).resolve()), child_exit_code=None,
                environment_overrides={"PYTHONPATH": str(output / "source"),
                                       "PYTHONDONTWRITEBYTECODE": "1"})


def _execute(plan):
    output = Path(plan["configuration"]["out"])
    output.mkdir(parents=True, exist_ok=False)
    source, repository = output / "source", Path(plan["repository"])
    ledger, manifest_path = output / "launcher.json", output / "source_manifest.json"
    manifest = dict(schema_version=1, algorithm="sha256_raw_bytes", source_files=list(SOURCES))
    process = None
    plan.update(state="copying_source", started_at=_now())
    _write_json(ledger, plan)
    try:
        plan["launcher_sha256"] = _hash(Path(__file__).resolve())
        manifest["original_before_copy"] = _source_hashes(repository)
        _write_json(manifest_path, manifest)
        for name in SOURCES:
            target = source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle:
                handle.write((repository / name).read_bytes())
        manifest["original_after_copy"] = _source_hashes(repository)
        manifest["snapshot_before_run"] = _snapshot_hashes(source)
        manifest["copy_verified"] = (manifest["original_before_copy"] ==
                                     manifest["original_after_copy"] == manifest["snapshot_before_run"])
        _write_json(manifest_path, manifest)
        if not manifest["copy_verified"]:
            raise ValueError("source changed during copying; copied evidence is preserved")
        environment = os.environ.copy()
        environment.update(plan["environment_overrides"])
        plan.update(state="running", child_started_at=_now())
        _write_json(ledger, plan)
        with (output / "stdout.log").open("xb") as stdout, (output / "stderr.log").open("xb") as stderr:
            process = subprocess.Popen(plan["command"], cwd=str(source), env=environment,
                                       stdout=stdout, stderr=stderr,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            plan["child_pid"] = process.pid
            _write_json(ledger, plan)
            plan["child_exit_code"] = process.wait()
        plan["state"] = "completed" if plan["child_exit_code"] == 0 else "failed"
    except BaseException as error:
        plan.update(state="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                    error=str(error), error_type=type(error).__name__)
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            plan["child_exit_code"] = process.returncode
    finally:
        try:
            manifest["snapshot_after_run"] = _snapshot_hashes(source)
            valid = (manifest.get("copy_verified", False) and manifest["snapshot_after_run"] ==
                     manifest.get("snapshot_before_run"))
            manifest["snapshot_unchanged"] = valid
        except OSError as error:
            valid = False
            manifest.update(snapshot_unchanged=False, verification_error=str(error))
        plan["source_validity"] = "verified_at_boundaries" if valid else "invalid"
        if not valid:
            plan["state"] = "invalid_source"
        plan["finished_at"] = _now()
        plan["launcher_exit_code"] = 0 if plan["state"] == "completed" else (3 if not valid else 1)
        _write_json(manifest_path, manifest)
        _write_json(ledger, plan)
    print(json.dumps(plan, indent=2, allow_nan=False), flush=True)
    return plan["launcher_exit_code"]


def main():
    parser = argparse.ArgumentParser(description="Plan or execute a CAN study from copied source")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    try:
        plan = _plan(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(plan, indent=2, allow_nan=False), flush=True)
    if args.run:
        return _execute(plan)
    print("Plan only. No output was written. Add --run to copy source and execute.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
