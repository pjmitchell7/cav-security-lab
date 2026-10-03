"""Tests for CAN capture import behavior."""

import csv
import tempfile
import unittest
from pathlib import Path

from cavlab.can_data import iter_frames


class CanTrainTestImportTests(unittest.TestCase):
    def test_end_time_cutoff_is_applied_after_bounded_timestamp_ordering(self):
        rows = [
            {"timestamp": "1.000", "arbitration_id": "001", "data_field": "AA", "attack": "0"},
            {"timestamp": "1.020", "arbitration_id": "002", "data_field": "BB", "attack": "0"},
            {"timestamp": "1.011", "arbitration_id": "003", "data_field": "CC", "attack": "0"},
            {"timestamp": "1.030", "arbitration_id": "004", "data_field": "DD", "attack": "0"},
        ]
        spec = {
            "format": "can_train_test",
            "role": "benign",
            "timestamp_reorder_window_s": 0.01,
            "end_time_s": 1.015,
        }
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "capture.csv"
            with source.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

            frames = list(iter_frames(spec, source))

        self.assertEqual([frame[0] for frame in frames], [1.000, 1.011])
        self.assertEqual([frame[1] for frame in frames], [1, 3])
        self.assertEqual(spec["_timestamp_order_audit"]["source_rows"], 4)
        self.assertEqual(spec["_timestamp_order_audit"]["adjacent_backsteps"], 1)


if __name__ == "__main__":
    unittest.main()
