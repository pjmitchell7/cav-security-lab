"""Run a leave-one-vehicle-out CAN model comparison on the pinned set_01 data.

Each fold keeps one vehicle's benign captures and labeled attack captures out
of fitting, feature scaling, and calibration. The remaining vehicles' benign
captures are split chronologically into fit, calibration, and source-holdout
sections. Every model study is run from a verified copy of the project source.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from cavlab.can_data import prepare


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "examples" / "can_train_test_set01_multi_vehicle_manifest.json"
FOLDS = (
    "2016 Chevrolet Silverado",
    "2017 Subaru Forester",
    "2011 Chevrolet Traverse",
)
VARIANTS = ("dense", "sequence", "id", "timing", "combined")
SEEDS = (42, 43, 44)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _fold_manifest(base_path: Path, base: dict, target: str) -> dict:
    captures = []
    fit_vehicles = set()
    target_benign = 0
    target_attack = 0
    for original in base["captures"]:
        vehicle = original.get("vehicle")
        role = original.get("role")
        if role == "benign":
            spec = dict(original)
            spec["path"] = str((base_path.parent / original["path"]).resolve())
            if vehicle == target:
                spec["split"] = "test"
                target_benign += 1
                captures.append(spec)
            else:
                spec.pop("split", None)
                fit_vehicles.add(vehicle)
                captures.append(spec)
        elif role == "attack" and vehicle == target:
            spec = dict(original)
            spec["path"] = str((base_path.parent / original["path"]).resolve())
            spec["split"] = "test"
            target_attack += 1
            captures.append(spec)

    expected_attacks = {
        "2016 Chevrolet Silverado": 8,
        "2017 Subaru Forester": 12,
        "2011 Chevrolet Traverse": 14,
    }
    if (target_benign != 2 or target_attack != expected_attacks.get(target)
            or len(fit_vehicles) != 3 or target in fit_vehicles):
        raise ValueError("unexpected clean/attack/fit capture inventory for {}".format(target))
    if not all(any(item.get("vehicle") == vehicle and item.get("role") == "benign"
                   for item in captures) for vehicle in fit_vehicles):
        raise ValueError("a fit vehicle has no benign captures")

    source_hash = _sha256(base_path)
    provenance = base.get("provenance", {})
    pinned_hashes = dict(provenance.get("selected_source_hashes", {}))
    pinned_hashes.update(provenance.get("additional_selected_source_hashes", {}))
    for spec in captures:
        expected_hash = pinned_hashes.get(spec.get("source_path"))
        if not expected_hash:
            raise ValueError("base manifest has no pinned hash for {}".format(spec.get("source_path")))
        if _sha256(Path(spec["path"])) != expected_hash:
            raise ValueError("raw input hash differs from pinned source for {}".format(
                spec.get("source_path")))
    return {
        "dataset": "can-train-test-set01-loso-{}".format(
            target.split()[0].lower()),
        "provenance": {
            "source": "DTU can-train-and-test set_01 through set_04",
            "source_commit": base.get("provenance", {}).get("source_commit"),
            "base_manifest": str(base_path),
            "base_manifest_sha256": source_hash,
            "selected_source_hashes": {
                spec["source_path"]: pinned_hashes[spec["source_path"]] for spec in captures
            },
            "fold_target_vehicle": target,
            "fit_vehicles": sorted(fit_vehicles),
            "split_policy": (
                "all target-vehicle benign and attack captures are test-only; "
                "each non-target benign capture is split chronologically 60/20/20 "
                "into fit/calibration/source-normal-holdout before windowing; "
                "attack captures from non-target vehicles are omitted"
            ),
            "interpretation": (
                "development comparison on previously inspected public captures; "
                "not an untouched confirmatory test, fleet validation, CARLA test, "
                "live monitor evaluation, or vehicle-safety validation"
            ),
        },
        "captures": captures,
    }


def _run_fold(target: str, fold_root: Path, manifest: dict, epochs: int,
              device: str, threads: int) -> dict:
    manifest_path = fold_root / "manifest.json"
    prepared_dir = fold_root / "prepared"
    study_dir = fold_root / "study"
    if fold_root.exists():
        raise ValueError("fold output already exists: {}".format(fold_root))
    fold_root.mkdir(parents=True)
    _write_json(manifest_path, manifest)
    prepared = prepare(manifest_path, prepared_dir)
    _write_json(fold_root / "preparation.json", {
        "state": "completed", "finished_at": _now(),
        "manifest_sha256": _sha256(manifest_path),
        "metadata_sha256": _sha256(prepared_dir / "metadata.json"),
        "metadata": prepared,
    })

    command = [
        sys.executable, "-B", "-m", "scripts.run_frozen_can_study",
        "--data", str(prepared_dir), "--out", str(study_dir),
        "--variants", *VARIANTS, "--seeds", *map(str, SEEDS),
        "--epochs", str(epochs), "--batch-size", "256",
        "--learning-rate", "0.001", "--device", device,
        "--threads", str(threads), "--run",
    ]
    started = _now()
    with (fold_root / "launcher_stdout.log").open("xb") as stdout, \
            (fold_root / "launcher_stderr.log").open("xb") as stderr:
        result = subprocess.run(command, cwd=ROOT, stdout=stdout, stderr=stderr, check=False)
    launcher_path = study_dir / "launcher.json"
    launcher = json.loads(launcher_path.read_text(encoding="utf-8")) if launcher_path.is_file() else None
    return {
        "target_vehicle": target,
        "state": "completed" if result.returncode == 0 else "failed",
        "started_at": started,
        "finished_at": _now(),
        "launcher_exit_code": result.returncode,
        "prepared_dir": str(prepared_dir),
        "manifest": str(manifest_path),
        "study_dir": str(study_dir),
        "launcher": launcher,
    }


def _set_awake(enabled: bool) -> None:
    """Keep Windows from sleeping during the requested overnight run."""
    if os.name != "nt":
        return
    flags = 0x80000000 | (0x00000001 if enabled else 0)
    if not ctypes.windll.kernel32.SetThreadExecutionState(flags):
        raise OSError("Windows could not update the current process execution state")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--run", action="store_true", help="prepare and execute the full 45-run comparison")
    args = parser.parse_args()
    manifest_path = args.manifest.expanduser().resolve()
    output = args.out.expanduser().resolve()
    if not manifest_path.is_file() or output.exists():
        parser.error("input manifest must exist and output must be a new directory")
    if args.epochs < 1 or args.threads < 1:
        parser.error("epochs and threads must be positive")
    base = json.loads(manifest_path.read_text(encoding="utf-8"))
    folds = {target: _fold_manifest(manifest_path, base, target)
             for target in FOLDS}
    plan = {
        "schema_version": 1,
        "study": "set01 multi-vehicle leave-one-vehicle-out development comparison",
        "state": "planned",
        "created_at": _now(),
        "repository": str(ROOT),
        "git_revision": subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
            text=True, check=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
        ).stdout.strip() or None,
        "base_manifest": str(manifest_path),
        "base_manifest_sha256": _sha256(manifest_path),
        "configuration": {"variants": list(VARIANTS), "seeds": list(SEEDS),
                          "epochs": args.epochs, "batch_size": 256,
                          "learning_rate": 0.001, "requested_device": args.device,
                          "threads": args.threads},
        "machine": {"platform": platform.platform(), "python": sys.version,
                    "started_with_cuda": None},
        "folds": [{"target_vehicle": target, "state": "planned",
                   "fit_vehicles": folds[target]["provenance"]["fit_vehicles"],
                   "capture_count": len(folds[target]["captures"])} for target in FOLDS],
        "limitations": [
            "set_01 to set_04 source captures have been inspected in earlier experiments, so this is exploratory development evidence",
            "only three vehicle targets have both clean captures and attack captures in the selected files",
            "capture files do not establish independent trip or collection-session provenance",
            "results are offline recorded-CAN metrics, not hardware, CARLA, end-to-end monitor, or vehicle-safety validation",
        ],
    }
    if not args.run:
        print(json.dumps(plan, indent=2))
        print("Plan only. Add --run to start preparation and training.")
        return 0

    output.mkdir(parents=True, exist_ok=False)
    ledger = output / "orchestrator.json"
    plan["out"] = str(output)
    plan["state"] = "running"
    plan["started_at"] = _now()
    try:
        import torch
        plan["machine"]["started_with_cuda"] = bool(torch.cuda.is_available())
        plan["machine"]["gpu"] = (torch.cuda.get_device_name(0)
                                   if torch.cuda.is_available() else None)
    except ImportError:
        plan["machine"]["started_with_cuda"] = False
        plan["machine"]["gpu"] = None
    _write_json(ledger, plan)
    awake = False
    try:
        _set_awake(True)
        awake = os.name == "nt"
        for index, target in enumerate(FOLDS):
            fold = plan["folds"][index]
            fold["state"] = "preparing"
            fold["started_at"] = _now()
            _write_json(ledger, plan)
            result = _run_fold(target, output / target.split()[0].lower(),
                               folds[target], args.epochs, args.device, args.threads)
            fold.update(result)
            _write_json(ledger, plan)
            if result["state"] != "completed":
                raise RuntimeError("fold failed: {} (exit {})".format(
                    target, result["launcher_exit_code"]))
        plan.update(state="completed", phase="completed", finished_at=_now())
        _write_json(ledger, plan)
        return 0
    except BaseException as error:
        plan.update(state="failed", error=str(error), error_type=type(error).__name__,
                    finished_at=_now())
        _write_json(ledger, plan)
        raise
    finally:
        if awake:
            _set_awake(False)


if __name__ == "__main__":
    raise SystemExit(main())
