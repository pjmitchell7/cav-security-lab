"""Workspace command admission with invented captures and no experiment execution."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cavlab.can_data import iter_frames
from cavlab import research_workspace as workspace


def fixture(root):
    source = root / "capture's fixture.csv"
    source.write_text("timestamp,arbitration_id,data_field,attack\n"
                      "1.000,001,AA,0\n1.009,002,BB,1\n"
                      "1.003,003,CC,0\n1.020,004,DD,0\n", encoding="utf-8")
    capture = dict(id="fixture", path=source.name, format="can_train_test", role="mixed",
                   split="train", exclude_attack_windows=True, timestamp_reorder_window_s=0.01)
    document = dict(dataset="invented_fixture", captures=[capture])
    manifest = root / "manifest's fixture.json"
    manifest.write_text(json.dumps(document), encoding="utf-8")
    runtime = root / ".venv"
    (runtime / "Scripts").mkdir(parents=True)
    (runtime / "Scripts" / "python.exe").write_bytes(b"")
    (runtime / "pyvenv.cfg").write_text("version = 3.12.6\n", encoding="utf-8")
    return source, manifest, document


class ResearchWorkspaceAdmissionTests(unittest.TestCase):
    def test_can_train_test_generates_prepare_command_without_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, manifest, document = fixture(root)
            before = {path: path.read_bytes() for path in (source, manifest)}
            output = root / "prepared's folder"
            with patch.object(workspace.subprocess, "run", side_effect=AssertionError("No process should start.")):
                admitted, digest = workspace._validate_manifest(manifest)
                command = workspace.build_can_command("prepare", dict(manifest=str(manifest), out=str(output)), root)
            self.assertEqual(admitted, document)
            self.assertEqual(digest, hashlib.sha256(before[manifest]).hexdigest())
            self.assertIn("-m cavlab.can_experiment prepare", command)
            self.assertIn(workspace._ps_quote(manifest.resolve()), command)
            self.assertIn(workspace._ps_quote(output.resolve()), command)
            self.assertFalse(output.exists())
            self.assertEqual({path: path.read_bytes() for path in before}, before)

    def test_importer_preserves_ordering_labels_and_manifest_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            source, manifest, document = fixture(Path(directory))
            admitted, _digest = workspace._validate_manifest(manifest)
            spec = copy.deepcopy(admitted["captures"][0])
            frames = list(iter_frames(spec, source))
            self.assertEqual([frame[0] for frame in frames], [1.000, 1.003, 1.009, 1.020])
            self.assertEqual([frame[1] for frame in frames], [1, 3, 2, 4])
            self.assertEqual([frame[4] for frame in frames], [0, 0, 1, 0])
            self.assertEqual(spec["_timestamp_order_audit"]["adjacent_backsteps"], 1)
            self.assertEqual(admitted, document)
            self.assertEqual(json.loads(manifest.read_text(encoding="utf-8")), document)

    def test_existing_formats_and_unknown_format_admission(self):
        with tempfile.TemporaryDirectory() as directory:
            _source, manifest, document = fixture(Path(directory))
            for fmt in ("hcrl", "canonical", "candump", "can_train_test"):
                with self.subTest(format=fmt):
                    document["captures"][0]["format"] = fmt
                    manifest.write_text(json.dumps(document), encoding="utf-8")
                    admitted, _digest = workspace._validate_manifest(manifest)
                    self.assertEqual(admitted["captures"][0]["format"], fmt)
            document["captures"][0]["format"] = "unsupported"
            manifest.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Capture format must be .*can_train_test"):
                workspace._validate_manifest(manifest)

    def test_mixed_masking_and_training_requirements_remain(self):
        with tempfile.TemporaryDirectory() as directory:
            _source, manifest, document = fixture(Path(directory))
            for updates in (dict(exclude_attack_windows=False), dict(split="test"),
                            dict(role="benign", split="test"), dict(role="attack", split="test")):
                with self.subTest(updates=updates):
                    changed = copy.deepcopy(document)
                    changed["captures"][0].update(updates)
                    manifest.write_text(json.dumps(changed), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        workspace._validate_manifest(manifest)

    def test_duplicate_sources_and_existing_output_remain_protected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _source, manifest, document = fixture(root)
            duplicate = copy.deepcopy(document["captures"][0])
            duplicate["id"] = "duplicate"
            document["captures"].append(duplicate)
            manifest.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source capture is listed more than once"):
                workspace._validate_manifest(manifest)
            document["captures"].pop()
            manifest.write_text(json.dumps(document), encoding="utf-8")
            output = root / "existing-output"
            output.mkdir()
            preserved = output / "prior.json"
            preserved.write_bytes(b"prior work\n")
            with self.assertRaisesRegex(ValueError, "Prepared output is not empty"):
                workspace.build_can_command("prepare", dict(manifest=str(manifest), out=str(output)), root)
            self.assertEqual(preserved.read_bytes(), b"prior work\n")

    def test_importer_still_rejects_invalid_reorder_bounds_and_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            source, _manifest, document = fixture(Path(directory))
            for bound in (None, 0, 0.010001, 0.001):
                with self.subTest(bound=bound):
                    spec = copy.deepcopy(document["captures"][0])
                    spec["timestamp_reorder_window_s"] = bound
                    with self.assertRaises(ValueError):
                        list(iter_frames(spec, source))
            source.write_text("timestamp,arbitration_id,data_field,attack\n1.000,001,AA,2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                list(iter_frames(copy.deepcopy(document["captures"][0]), source))


if __name__ == "__main__":
    unittest.main()
