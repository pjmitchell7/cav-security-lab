"""Reporting edge cases for the saved-data ROAD timing comparison."""

import unittest

import numpy as np

from cavlab.can_data import FRAME
from scripts.evaluate_road_per_id_timing import capture_exposure_metrics, counts
from scripts.evaluate_road_per_id_timing_v2 import event_rows_for


class RoadTimingEvaluationReportingTests(unittest.TestCase):
    def setUp(self):
        # Two overlapping 64-frame windows at a 32-frame hop.
        self.starts = np.array([0.0, 3.2])
        self.ends = np.array([6.3, 9.5])
        self.gaps = np.array([False, False])
        self.full = np.array([True, True])
        self.available = np.array([True, True])

    def summarize(self, flags, available=None, gaps=None, full=None):
        return capture_exposure_metrics(
            self.starts,
            self.ends,
            np.asarray(flags, dtype=bool),
            self.available if available is None else np.asarray(available, dtype=bool),
            self.gaps if gaps is None else np.asarray(gaps, dtype=bool),
            self.full if full is None else np.asarray(full, dtype=bool),
            observed_exposure_s=12.0,
        )

    def test_always_on_alert_has_full_occupancy_and_one_connected_episode(self):
        result = self.summarize([True, True])
        self.assertAlmostEqual(result["window_union_exposure_s_excluding_gaps"], 9.5)
        self.assertAlmostEqual(result["flagged_union_duration_s_excluding_gaps"], 9.5)
        self.assertEqual(result["false_alert_episodes"], 1)
        self.assertAlmostEqual(result["retrospective_window_support_occupancy"], 1.0)

    def test_all_negative_windows_have_zero_alerts_and_zero_occupancy(self):
        result = self.summarize([False, False])
        self.assertEqual(result["false_alert_episodes"], 0)
        self.assertEqual(result["false_alert_episodes_per_hour"], 0.0)
        self.assertEqual(result["flagged_union_duration_s_excluding_gaps"], 0.0)
        self.assertEqual(result["retrospective_window_support_occupancy"], 0.0)

    def test_unscorable_windows_remain_unavailable_not_benign(self):
        scores = np.array([np.nan, np.nan])
        result = self.summarize([False, False], available=[False, False])
        decisions = counts(np.array([True, False]), scores, threshold=0.5)
        self.assertEqual(decisions["unavailable_windows"], 2)
        self.assertIsNone(decisions["fpr_scored"])
        self.assertIsNone(decisions["recall_scored"])
        self.assertEqual(decisions["recall_unconditional"], 0.0)
        self.assertEqual(result["scorable_union_exposure_s_excluding_gaps"], 0.0)
        self.assertEqual(result["false_alert_episodes"], 0)
        self.assertIsNone(result["false_alert_episodes_per_hour"])
        self.assertIsNone(result["retrospective_window_support_occupancy"])
        self.assertIsNone(result["flagged_union_fraction_of_observed_exposure"])

    def test_gap_crossing_window_is_excluded_from_healthy_exposure(self):
        result = self.summarize([True, True], gaps=[False, True])
        self.assertAlmostEqual(result["window_union_exposure_s_excluding_gaps"], 6.3)
        self.assertAlmostEqual(result["scorable_union_exposure_s_excluding_gaps"], 6.3)
        self.assertAlmostEqual(result["flagged_union_duration_s_excluding_gaps"], 6.3)
        self.assertEqual(result["false_alert_episodes"], 1)
        self.assertAlmostEqual(result["retrospective_window_support_occupancy"], 1.0)


    def test_event_delay_starts_at_first_positive_frame_of_whole_event(self):
        frames = np.zeros(100, dtype=FRAME)
        frames["timestamp"] = np.arange(100, dtype=np.float64) * 0.1
        frames["can_id"] = 0x100
        frames["label"][20:51] = 1
        windows = [
            {"start_frame": 0, "end_frame": 64, "end_s": 6.3, "max_ids": [0x100]},
            {"start_frame": 32, "end_frame": 96, "end_s": 9.5, "max_ids": [0x100]},
        ]
        rows = event_rows_for(
            "test", {"capture": "fixture", "family": "demo"}, frames, windows,
            np.array([False, True]), {"attack_intervals": [[0.0, 5.0]],
                                     "attack_patterns": [{"id": "0x100"}]},
            np.asarray(frames["timestamp"]), np.array([6.3, 9.5]),
        )
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["event_hit"])
        self.assertAlmostEqual(rows[0]["first_positive_frame_elapsed_s"], 2.0)
        self.assertAlmostEqual(rows[0]["event_onset_to_first_alert_window_end_s"], 7.5)


if __name__ == "__main__":
    unittest.main()
