"""Synthetic end-to-end evaluator fixtures; no public or vehicle captures.

The fixed external 48-capture intake and annotation parser are replaced at their
boundaries. Parsing invented candump rows, fitting, calibration, scoring,
reporting, source snapshots, and output inventories use the real implementation.
The acceptance receipt is mocked to prevent this fixture recursively running
itself when it is included in the implementation acceptance gate.
"""
from contextlib import ExitStack, redirect_stdout
import csv
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from scripts import check_can_mirgu_acceptance as acceptance_gate
from scripts import evaluate_can_mirgu_timing as evaluator


REPOSITORY = Path(__file__).resolve().parents[1]
FIT_ROWS = 3264
CALIBRATION_WINDOWS = (FIT_ROWS - 64) // 32 + 1
EVALUATION_ROWS = 100
EVALUATION_WINDOWS = (EVALUATION_ROWS - 64) // 32 + 1
TICKS = 1_000_000


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def artifact_stem(capture_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", capture_id)


class EvaluatorIntegrationTests(unittest.TestCase):
    def make_fixture(self, root: Path, *, tied_calibration: bool = False) -> tuple[dict, dict]:
        # Copy source only. The synthetic tree contains no original datasets or runs.
        for directory in ("cavlab", "scripts", "tests"):
            (root / directory).mkdir(parents=True)
            for source in (REPOSITORY / directory).glob("*.py"):
                shutil.copy2(source, root / directory / source.name)
        protocol_relative = "docs/CAN_MIRGU_EVALUATION_PROTOCOL.md"
        (root / "docs").mkdir()
        shutil.copy2(REPOSITORY / protocol_relative, root / protocol_relative)
        placeholder = root / "data/raw/can-mirgu-author-drive-20260930/Attack/Attacks_metadata.json"
        placeholder.parent.mkdir(parents=True)
        placeholder.write_bytes(b"invented annotation placeholder; parser mocked at boundary\n")
        rows = []
        events = {}
        origins = {}
        definitions = [
            ("day2/Synthetic_fit", "fit", "benign", FIT_ROWS, 1000),
            ("day3/Synthetic_calibration", "calibration", "benign", FIT_ROWS, 0 if tied_calibration else 1000),
            ("day4/Synthetic_clean", "evaluation", "benign", EVALUATION_ROWS, 1000),
            ("real/Synthetic_attack", "evaluation", "real", EVALUATION_ROWS, 100),
            ("masquerade/Synthetic_attack", "evaluation", "masquerade", EVALUATION_ROWS, 100),
            ("suspension/Synthetic_attack", "evaluation", "suspension", EVALUATION_ROWS, 100),
        ]
        for capture_index, (capture_id, partition, population, count, step) in enumerate(definitions):
            origin = (1000 + 10 * capture_index) * TICKS
            origins[capture_id] = origin
            source = root / "data/invented" / (artifact_stem(capture_id) + ".log")
            source.parent.mkdir(parents=True, exist_ok=True)
            content = []
            for index in range(count):
                tick = origin + index * step
                can_id = 0x100 if index % 2 == 0 else 0x200
                if partition == "calibration" and index == 128:
                    can_id = 0x777  # No fit support; density still has complete time support.
                label = int(population != "benign" and 20 <= index < 50)
                content.append(f"({tick // TICKS}.{tick % TICKS:06d}) can0 {can_id:03X}#AA {label}\n")
            source.write_bytes("".join(content).encode("ascii"))
            row = {"capture_id": capture_id, "source_group": capture_id.split("/")[0],
                   "population": population, "partition": partition,
                   "path": source.relative_to(root).as_posix(), "bytes": source.stat().st_size,
                   "sha256": digest(source), "frame_rows": count,
                   "expected_complete_windows": (count - 64) // 32 + 1,
                   "drive_file_id": "invented-" + str(capture_index)}
            if population != "benign":
                metadata_record = "invented-interval-" + str(capture_index)
                row["metadata_record"] = metadata_record
                events[metadata_record] = {"intervals": [
                    ("injection_interval", Decimal(origin + 1900) / TICKS,
                     Decimal(origin + 8000) / TICKS)], "duplicates": {}}
            rows.append(row)
        expected = {}
        for row in rows:
            key = row["partition"] + "_" + row["population"]
            count = expected.setdefault(key, {"files": 0, "frames": 0, "complete_windows": 0})
            count["files"] += 1
            count["frames"] += row["frame_rows"]
            count["complete_windows"] += row["expected_complete_windows"]
        config = {
            "schema_version": 1, "study_id": "invented-evaluator-integration",
            "status": "design_frozen_implementation_pending", "captures": rows,
            "baseline": {"minimum_intervals": 100, "source_gap_reset_s": 1.0},
            "calibration": {"minimum_finite_windows": 100},
            "protocol": protocol_relative, "expected_counts": expected,
            "input_sha256": {placeholder.relative_to(root).as_posix(): digest(placeholder)},
            "known_real_masquerade_pairs": [{"real": "real/Synthetic_attack",
                                             "masquerade": "masquerade/Synthetic_attack"}],
        }
        config_path = root / "examples/can_mirgu_timing_v1.json"
        config_path.parent.mkdir()
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        labels = {"captures": [{"capture_id": row["capture_id"], "metadata_record": row["metadata_record"]}
                                for row in rows if "metadata_record" in row]}
        return config, {"events": events, "labels": labels, "origins": origins}

    def run_fixture(self, root: Path, config: dict, fixture: dict, *,
                    resume: bool = False, interrupt_after_archive: bool = False) -> Path:
        receipt = {"schema_version": 1, "status": "passed",
                   "scope": "mocked acceptance boundary for synthetic end-to-end fixture",
                   "source_sha256": acceptance_gate.source_hashes()}

        def git_output(command, **kwargs):
            self.assertEqual(command[0], "git")
            self.assertEqual(kwargs["cwd"], root)
            if command[-2:] == ["rev-parse", "HEAD"]:
                return "f" * 40 + "\n"
            self.assertIn("status", command)
            return ""

        original_savez = evaluator.atomic_savez

        def interrupt_savez(path, **arrays):
            original_savez(path, **arrays)
            if path.parent.name == "window_scores":
                raise RuntimeError("invented interruption after first evaluation archive")

        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(evaluator, "ROOT", root))
            stack.enter_context(mock.patch.object(evaluator, "RUN_DIR", None))
            source_boundary = stack.enter_context(mock.patch.object(evaluator, "source_records", return_value=({}, {}, fixture["labels"])))
            annotations = stack.enter_context(mock.patch.object(evaluator, "tick_intervals", return_value=fixture["events"]))
            stack.enter_context(mock.patch.object(evaluator.subprocess, "check_output", side_effect=git_output))
            accepted = stack.enter_context(mock.patch.object(acceptance_gate, "run_acceptance_checks", return_value=receipt))
            arguments = ["evaluate_can_mirgu_timing.py", "--out", "runs/invented-result"]
            if resume:
                arguments.append("--resume-existing")
                stack.enter_context(mock.patch.object(evaluator, "process_alive", return_value=False))
            if interrupt_after_archive:
                stack.enter_context(mock.patch.object(evaluator, "atomic_savez", side_effect=interrupt_savez))
            stack.enter_context(mock.patch.object(evaluator.sys, "argv", arguments))
            stack.enter_context(redirect_stdout(io.StringIO()))
            evaluator.main()
            source_boundary.assert_called_once()
            actual_config = source_boundary.call_args.args[0]
            self.assertEqual(actual_config["study_id"], config["study_id"])
            for actual, expected in zip(actual_config["captures"], config["captures"]):
                self.assertEqual({key: actual[key] for key in expected}, expected)
            annotations.assert_called_once_with(b"invented annotation placeholder; parser mocked at boundary\n")
            accepted.assert_called_once_with()
        return root / "runs/invented-result"

    def assert_output_identity(self, root: Path, out: Path, config: dict, fixture: dict) -> dict:
        manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["state"], "completed")
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["counts"], config["expected_counts"])
        self.assertEqual(summary["captures"], 4)
        self.assertEqual(manifest["source_head"], "f" * 40)
        self.assertEqual(manifest["summary_sha256"], digest(out / "summary.json"))
        self.assertEqual(manifest["thresholds_sha256"], digest(out / "frozen_thresholds.json"))
        self.assertEqual(manifest["acceptance_checks_sha256"], digest(out / manifest["acceptance_checks_path"]))
        self.assertEqual(manifest["config_sha256"], digest(root / "examples/can_mirgu_timing_v1.json"))
        self.assertEqual(manifest["evaluator_sha256"], digest(root / "scripts/evaluate_can_mirgu_timing.py"))
        for relative, expected in manifest["implementation_sha256"].items():
            self.assertEqual(digest(root / relative), expected)
            self.assertEqual(digest(out / "source_snapshot" / relative), expected)
        self.assertEqual(digest(out / "source_snapshot/examples/can_mirgu_timing_v1.json"), manifest["config_sha256"])
        self.assertEqual(digest(out / "source_snapshot/scripts/evaluate_can_mirgu_timing.py"), manifest["evaluator_sha256"])
        self.assertEqual(set(manifest["prepared"]), {row["capture_id"] for row in config["captures"]})
        for row in config["captures"]:
            prepared = manifest["prepared"][row["capture_id"]]
            self.assertEqual(prepared["source_sha256"], row["sha256"])
            self.assertEqual(prepared["timestamp_origin_tick"], fixture["origins"][row["capture_id"]])
            cache = out / prepared["cache_path"]
            self.assertEqual(prepared["prepared_sha256"], digest(cache))
            frames = np.load(cache, allow_pickle=False)
            self.assertEqual(frames.dtype, evaluator.FRAME_DTYPE)
            self.assertEqual(len(frames), row["frame_rows"])
            self.assertEqual(int(frames["timestamp"][0]), 0)
        listed = {}
        for line in (out / "checksums.sha256").read_text(encoding="utf-8").splitlines():
            expected, relative = line.split("  ", 1)
            self.assertNotIn(relative, listed)
            self.assertEqual(digest(out / relative), expected)
            listed[relative] = expected
        actual = {path.relative_to(out).as_posix() for path in out.rglob("*")
                  if path.is_file() and path.name != "checksums.sha256"}
        self.assertEqual(set(listed), actual)
        self.assertIn("calibration_window_scores/day3_Synthetic_calibration.npz", listed)
        return manifest

    def test_main_parses_calibrates_scores_and_preserves_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            config, fixture = self.make_fixture(root)
            out = self.run_fixture(root, config, fixture)
            self.assert_output_identity(root, out, config, fixture)
            calibration = csv_rows(out / "calibration_by_capture.csv")
            self.assertEqual(len(calibration), 6)
            for condition in ("per_id_timing", "whole_bus_density"):
                rows = [row for row in calibration if row["condition"] == condition]
                self.assertEqual({int(row["finite_windows"]) for row in rows}, {CALIBRATION_WINDOWS})
                expected_full = CALIBRATION_WINDOWS - 3 if condition == "per_id_timing" else CALIBRATION_WINDOWS
                self.assertEqual({int(row["full_coverage_windows"]) for row in rows}, {expected_full})
            with np.load(out / "calibration_window_scores/day3_Synthetic_calibration.npz", allow_pickle=False) as archive:
                self.assertEqual(len(archive["labels"]), CALIBRATION_WINDOWS)
                self.assertFalse(archive["labels"].any())
                self.assertEqual(int(archive["per_id_fully_covered"].sum()), CALIBRATION_WINDOWS - 3)
                self.assertEqual(int(archive["whole_bus_fully_covered"].sum()), CALIBRATION_WINDOWS)
                self.assertAlmostEqual(float(archive["observed_exposure_s"]), (FIT_ROWS - 1) / 1000)
                np.testing.assert_array_equal(archive["start_frame"], np.arange(0, FIT_ROWS - 63, 32))
                np.testing.assert_array_equal(archive["end_frame"], archive["start_frame"] + 64)
            controls = csv_rows(out / "constant_controls.csv")
            cal_positive = next(row for row in controls if row["partition"] == "calibration" and row["control"] == "always_positive")
            self.assertEqual(float(cal_positive["precision"]), 0.0)
            self.assertEqual(int(cal_positive["fp"]), CALIBRATION_WINDOWS)
            self.assertEqual(int(cal_positive["unavailable_windows"]), 0)
            self.assertAlmostEqual(float(cal_positive["retrospective_occupancy"]), 1.0)
            clean_positive = next(row for row in controls if row["partition"] == "evaluation" and row["aggregation"] == "capture" and row["population"] == "benign" and row["control"] == "always_positive")
            self.assertAlmostEqual(float(clean_positive["observed_exposure_s"]), 0.099)
            self.assertAlmostEqual(float(clean_positive["retrospective_occupancy"]), 1.0)
            self.assertEqual(int(clean_positive["false_alert_episodes"]), 1)
            metrics = csv_rows(out / "metrics_by_capture.csv")
            self.assertEqual(len(metrics), 24)
            self.assertEqual({int(row["windows"]) for row in metrics}, {EVALUATION_WINDOWS})
            per_id_real = [row for row in metrics if row["population"] == "real" and row["condition"] == "per_id_timing"]
            self.assertTrue(all(int(row["tp"]) == EVALUATION_WINDOWS for row in per_id_real))
            self.assertTrue(all(int(row["positive_crossing_frame_count"]) > 0 and int(row["background_crossing_frame_count"]) > 0 for row in per_id_real))
            suspension = [row for row in metrics if row["population"] == "suspension" and row["condition"] == "per_id_timing"]
            self.assertEqual({row["attribution_status"] for row in suspension}, {"not_applicable_suspension"})
            self.assertTrue(all(row["positive_crossing_frame_count"] == "" and row["background_crossing_frame_count"] == "" for row in suspension))
            self.assertFalse(any((out / "crossing_evidence").glob("suspension_*.npz")))
            evidence_files = list((out / "crossing_evidence").glob("*.npz"))
            self.assertEqual(len(evidence_files), 9)
            for evidence_file in evidence_files:
                with np.load(evidence_file, allow_pickle=False) as archive:
                    self.assertTrue({"positive_crossing_windows", "background_crossing_windows", "start_frame", "end_frame",
                                     "finite_score", "window_flagged", "crosses_gap"}.issubset(archive.files))
                    self.assertEqual(archive["positive_crossing_windows"].shape, (EVALUATION_WINDOWS,))
                    for field in ("finite_score", "window_flagged", "crosses_gap"):
                        self.assertEqual(archive[field].shape, (EVALUATION_WINDOWS,))
                        self.assertEqual(archive[field].dtype, np.dtype("bool"))
                    self.assertTrue(archive["finite_score"].all())
                    self.assertFalse(archive["crosses_gap"].any())
                    np.testing.assert_array_equal(archive["start_frame"], [0, 32])
                    np.testing.assert_array_equal(archive["end_frame"], [64, 96])
            with np.load(out / "window_scores/real_Synthetic_attack.npz", allow_pickle=False) as archive:
                self.assertTrue(archive["labels"].all())
                self.assertTrue(archive["in_attack_interval"].all())
                np.testing.assert_array_equal(archive["per_id_fully_covered"], [False, True])
                np.testing.assert_array_equal(archive["whole_bus_fully_covered"], [True, True])
                self.assertTrue(np.isfinite(archive["per_id_scores"]).all())
            coverage = csv_rows(out / "coverage_by_capture.csv")
            self.assertEqual(len(coverage), 8)
            self.assertEqual({int(row["trailing_unwindowed_frames"]) for row in coverage}, {4})
            self.assertEqual(len(csv_rows(out / "real_masquerade_pairs.csv")), 6)
            self.assertTrue(all(row["independent_pair"] == "False" for row in csv_rows(out / "real_masquerade_pairs.csv")))

    def test_main_saturated_calibration_stops_both_detectors_and_keeps_controls(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            config, fixture = self.make_fixture(root, tied_calibration=True)
            out = self.run_fixture(root, config, fixture)
            self.assert_output_identity(root, out, config, fixture)
            thresholds = json.loads((out / "frozen_thresholds.json").read_text(encoding="utf-8"))
            for condition in ("per_id_timing", "whole_bus_density"):
                self.assertEqual(thresholds["conditions"][condition + "_evaluation_action"], "stopped_all_off_after_calibration")
                self.assertTrue(all(item["threshold"] == 1.0 and item["saturated"] for item in thresholds["conditions"][condition].values()))
            execution = csv_rows(out / "condition_execution.csv")
            self.assertEqual(len(execution), 8)
            self.assertEqual({row["status"] for row in execution}, {"stopped_all_off_after_calibration"})
            self.assertEqual({int(row["finite_windows"]) for row in execution}, {0})
            self.assertEqual(csv_rows(out / "metrics_by_capture.csv"), [])
            self.assertEqual(csv_rows(out / "metrics_by_population.csv"), [])
            for path in (out / "window_scores").glob("*.npz"):
                with np.load(path, allow_pickle=False) as archive:
                    self.assertTrue(np.isnan(archive["per_id_scores"]).all())
                    self.assertTrue(np.isnan(archive["whole_bus_scores"]).all())
                    self.assertFalse(archive["per_id_fully_covered"].any())
                    self.assertFalse(archive["whole_bus_fully_covered"].any())
                    self.assertEqual(len(archive["labels"]), EVALUATION_WINDOWS)
            controls = [row for row in csv_rows(out / "constant_controls.csv") if row["partition"] == "evaluation" and row["aggregation"] == "capture"]
            self.assertEqual(len(controls), 8)
            self.assertEqual({int(row["finite_score_windows"]) for row in controls}, {EVALUATION_WINDOWS})
            self.assertEqual({int(row["unavailable_windows"]) for row in controls}, {0})
            self.assertEqual({int(row["per_id_finite_windows"]) for row in controls}, {0})
            self.assertEqual({int(row["whole_bus_finite_windows"]) for row in controls}, {0})
            self.assertFalse((out / "crossing_evidence").exists())

    def test_main_resume_preserves_initial_receipt_start_and_saved_archives(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            config, fixture = self.make_fixture(root)
            with self.assertRaisesRegex(RuntimeError, "invented interruption"):
                self.run_fixture(root, config, fixture, interrupt_after_archive=True)
            out = root / "runs/invented-result"
            before = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(before["state"], "evaluating")
            initial_receipt = (out / "acceptance_checks.json").read_bytes()
            first_archive = out / "window_scores/day4_Synthetic_clean.npz"
            first_digest = digest(first_archive)
            cutoff_digest = digest(out / "frozen_thresholds.json")
            self.run_fixture(root, config, fixture, resume=True)
            after = self.assert_output_identity(root, out, config, fixture)
            self.assertEqual(after["started_at_utc"], before["started_at_utc"])
            self.assertEqual((out / "acceptance_checks.json").read_bytes(), initial_receipt)
            self.assertNotEqual(after["acceptance_checks_path"], "acceptance_checks.json")
            self.assertTrue(after["acceptance_checks_path"].startswith("acceptance_receipts/"))
            self.assertEqual(after["resume_history"][-1]["previous_state"], "evaluating")
            self.assertEqual(digest(first_archive), first_digest)
            self.assertEqual(digest(out / "frozen_thresholds.json"), cutoff_digest)

    def test_main_resume_rejects_cutoff_metadata_mutation_before_manifest_write(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            config, fixture = self.make_fixture(root)
            with self.assertRaisesRegex(RuntimeError, "invented interruption"):
                self.run_fixture(root, config, fixture, interrupt_after_archive=True)
            out = root / "runs/invented-result"
            manifest_before = (out / "run_manifest.json").read_bytes()
            receipt_before = (out / "acceptance_checks.json").read_bytes()
            path = out / "frozen_thresholds.json"
            changed = json.loads(path.read_text(encoding="utf-8"))
            changed["calibrated_at_utc"] = "invented metadata-only mutation"
            path.write_text(json.dumps(changed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            changed_bytes = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "saved frozen artifact checksum changed: frozen_thresholds"):
                self.run_fixture(root, config, fixture, resume=True)
            self.assertEqual((out / "run_manifest.json").read_bytes(), manifest_before)
            self.assertEqual((out / "acceptance_checks.json").read_bytes(), receipt_before)
            self.assertEqual(path.read_bytes(), changed_bytes)
            self.assertFalse((out / "acceptance_receipts").exists())


if __name__ == "__main__":
    unittest.main()
