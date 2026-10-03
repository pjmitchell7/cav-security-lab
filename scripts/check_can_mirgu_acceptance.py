"""Run synthetic CAN-MIRGU acceptance fixtures without opening capture data."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
FIXTURES = (
    "test_can_timing_baseline.py",
    "test_can_mirgu_reporting.py",
    "test_can_mirgu_timing_eval.py",
    "test_can_mirgu_evaluator_integration.py",
)
SOURCE_FILES = (
    "cavlab/can_timing_baseline.py",
    "cavlab/can_mirgu_reporting.py",
    "cavlab/capture_inventory.py",
    "cavlab/road_timing_sources.py",
    "scripts/audit_can_mirgu_label_alignment.py",
    "scripts/evaluate_can_mirgu_timing.py",
    "scripts/check_can_mirgu_acceptance.py",
    *("tests/" + name for name in FIXTURES),
)


def source_hashes() -> dict[str, str]:
    return {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in SOURCE_FILES
    }


class RecordingResult(unittest.TextTestResult):
    def startTest(self, test):
        super().startTest(test)
        self.case_ids.append(test.id())

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.case_ids = []


def run_acceptance_checks() -> dict:
    before = source_hashes()
    suite = unittest.TestSuite()
    loader = unittest.TestLoader()
    for fixture in FIXTURES:
        suite.addTests(loader.discover(str(ROOT / "tests"), pattern=fixture))
    stream = io.StringIO()
    started = time.perf_counter()
    result = unittest.TextTestRunner(
        stream=stream, verbosity=2, buffer=True, resultclass=RecordingResult,
    ).run(suite)
    elapsed = time.perf_counter() - started
    after = source_hashes()
    required_modules = {Path(name).stem for name in FIXTURES}
    modules = {case.split(".", 1)[0] for case in result.case_ids}
    passed = (
        result.wasSuccessful() and not result.skipped and result.testsRun > 0
        and required_modules.issubset(modules) and before == after
    )
    return {
        "schema_version": 1,
        "status": "passed" if passed else "failed",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "synthetic implementation fixtures only; no capture evaluation or model training",
        "tests_run": result.testsRun,
        "case_ids": result.case_ids,
        "fixture_modules": sorted(modules),
        "skipped": [{"test": case.id(), "reason": reason} for case, reason in result.skipped],
        "failures": [{"test": case.id(), "detail": detail} for case, detail in result.failures],
        "errors": [{"test": case.id(), "detail": detail} for case, detail in result.errors],
        "source_unchanged_during_checks": before == after,
        "source_sha256": before,
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "fixture_elapsed_seconds": elapsed,
        "historical_pre_run_gate_satisfied": False,
        "limitation": "Post-run fixtures cannot retroactively qualify the preserved completed study.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New JSON receipt; existing evidence is not overwritten.")
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    out = out.resolve()
    if not out.is_relative_to(ROOT):
        raise ValueError("acceptance receipt must remain inside the repository")
    if out.exists():
        raise FileExistsError("acceptance receipt already exists")
    receipt = run_acceptance_checks()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"Synthetic acceptance: {receipt['status']}; {receipt['tests_run']} tests")
    for failure in receipt["failures"] + receipt["errors"]:
        print(failure["test"] + "\n" + failure["detail"], file=sys.stderr)
    if receipt["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
