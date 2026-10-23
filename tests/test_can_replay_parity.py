"""A comparison must expose tiny score changes and original-row mismatches."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np


spec = importlib.util.spec_from_file_location("parity_helper", Path(__file__).parents[1] / "scripts/check_can_replay_parity.py")
parity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parity)


class ParityComparisonTests(unittest.TestCase):
    def arrays(self):
        return dict(capture=np.array(["capture"], dtype="U128"), first_row=np.array([0], dtype=np.int64),
                    after_last_row=np.array([64], dtype=np.int64), timing=np.zeros((1, 64, 2), dtype=np.float64),
                    standardized_features=np.zeros((1, 64, 12), dtype=np.float32),
                    model_features=np.zeros((1, 64, 10), dtype=np.float32),
                    vocabulary_codes=np.zeros((1, 64), dtype=np.int64),
                    scores=np.array([.5], dtype=np.float64), decisions=np.array([False]))

    def compare(self, left, right):
        with tempfile.TemporaryDirectory() as folder:
            first, second = Path(folder) / "left.npz", Path(folder) / "right.npz"
            np.savez_compressed(first, **left)
            np.savez_compressed(second, **right)
            return parity.compare(first, second)

    def test_exact_reference_accepts(self):
        passed, report = self.compare(self.arrays(), self.arrays())
        self.assertTrue(passed)
        self.assertEqual(report["scores"]["max_absolute_difference"], 0.)

    def test_tiny_score_difference_is_exposed_without_tolerance(self):
        candidate = self.arrays()
        candidate["scores"][0] += 1e-12
        passed, report = self.compare(self.arrays(), candidate)
        self.assertFalse(passed)
        self.assertGreater(report["scores"]["max_absolute_difference"], 0)
        self.assertEqual(report["decisions"]["disagreements"], 0)

    def test_window_shift_and_standardization_drift_reject(self):
        for change in ("span", "features", "codes", "timing"):
            candidate = self.arrays()
            if change == "span":
                candidate["first_row"][0] = 1
                candidate["after_last_row"][0] = 65
            elif change == "features":
                candidate["model_features"][0, 0, 0] = .1
            elif change == "codes":
                candidate["vocabulary_codes"][0, 0] = 1
            else:
                candidate["timing"][0, 0, 0] = .001
            with self.subTest(change=change):
                passed, _ = self.compare(self.arrays(), candidate)
                self.assertFalse(passed)

    def test_nonfinite_or_empty_arrays_reject(self):
        candidate = self.arrays()
        candidate["scores"][0] = np.inf
        with self.assertRaises(ValueError):
            self.compare(self.arrays(), candidate)
        empty = {key: value[:0] for key, value in self.arrays().items()}
        with self.assertRaises(ValueError):
            self.compare(empty, empty)


if __name__ == "__main__":
    unittest.main()
