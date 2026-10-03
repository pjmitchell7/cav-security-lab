"""Reject incompatible bundle inputs before invoking model deserialization."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from cavlab import can_bundle


class BundleBoundaryTests(unittest.TestCase):
    def build(self, directory, *, source_mismatch=False, runtime_mismatch=None):
        config = dict(schema_version=2, variant="dense", dataset_metadata_sha256="metadata",
                      torch_version=can_bundle.torch.__version__, numpy_version=can_bundle.np.__version__)
        if runtime_mismatch:
            config[runtime_mismatch + "_version"] = "unsupported-runtime-build"
        calibration = dict(threshold=.5, decision="score > threshold", quantile=.99,
                           method="higher", attack_windows=0, dataset_metadata_sha256="metadata")
        contents = {
            "model.pt": b"This is deliberately not a model and must never be loaded.",
            "config.json": json.dumps(config).encode(),
            "calibration.json": json.dumps(calibration).encode(),
            "scaler.npz": b"unused-before-runtime-validation",
            "vocabulary.npy": b"unused-before-runtime-validation",
        }
        for name, data in contents.items():
            (directory / name).write_bytes(data)
        hashes = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}
        sources = can_bundle._source_hashes()
        if source_mismatch:
            sources = dict(sources, can_data="old-source-map")
        manifest = dict(schema_version=2, acceptance_required=True, window_frames=64, hop_frames=32,
                        feature_order=can_bundle.FEATURE_NAMES, decision="score > threshold",
                        runtime_source_sha256=sources, files_sha256=hashes, variant="dense", threshold=.5)
        (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def reject(self, directory, expected, fragment=None):
        with mock.patch.object(can_bundle.torch, "load", side_effect=AssertionError("deserialization reached")) as load:
            with self.assertRaises(expected) as caught:
                can_bundle.BundleScorer(directory, allow_provisional=True)
            if fragment:
                self.assertIn(fragment, str(caught.exception))
            load.assert_not_called()

    def test_old_runtime_source_map_is_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            self.build(Path(folder), source_mismatch=True)
            self.reject(folder, ValueError, "Runtime implementation changed")

    def test_missing_pinned_artifact_is_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            self.build(Path(folder))
            (Path(folder) / "model.pt").unlink()
            self.reject(folder, FileNotFoundError)

    def test_changed_pinned_artifact_is_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            self.build(Path(folder))
            (Path(folder) / "model.pt").write_bytes(b"changed")
            self.reject(folder, ValueError, "hash mismatch")

    def test_torch_build_mismatch_is_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            self.build(Path(folder), runtime_mismatch="torch")
            self.reject(folder, ValueError, "recorded PyTorch and NumPy versions")

    def test_numpy_version_mismatch_is_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            self.build(Path(folder), runtime_mismatch="numpy")
            self.reject(folder, ValueError, "recorded PyTorch and NumPy versions")

    def test_unsupported_manifest_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            self.build(directory)
            manifest = json.loads((directory / "manifest.json").read_bytes())
            manifest["schema_version"] = 99
            (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            self.reject(folder, ValueError, "Unsupported or incomplete")

    def test_default_loader_rejects_missing_current_acceptance_before_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            self.build(Path(folder))
            with mock.patch.object(can_bundle.torch, "load") as load:
                with self.assertRaises((ValueError, FileNotFoundError)):
                    can_bundle.BundleScorer(folder)
                load.assert_not_called()

    def test_schema_one_with_current_source_map_cannot_bypass_acceptance(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            self.build(directory)
            manifest = json.loads((directory / "manifest.json").read_bytes())
            manifest["schema_version"] = 1
            (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            self.reject(folder, ValueError, "Unsupported or incomplete")


if __name__ == "__main__":
    unittest.main()
