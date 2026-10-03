"""Focused contract tests for the per-ID timing baseline."""

import json
import unittest

import numpy as np

from cavlab.can_timing_baseline import (
    FLAG_CAPTURE_START,
    FLAG_ELIGIBLE,
    FLAG_FIRST_OBSERVATION,
    FLAG_GAP_RESET_FIRST,
    FLAG_TIMESTAMP_TIE,
    FLAG_UNSUPPORTED_ID,
    FLAG_SEMANTICALLY_EXCLUDED_ID,
    calibrate_threshold,
    fit_profile,
    positive_decision,
    score_capture,
)


FRAME = np.dtype([
    ("timestamp", "f8"),
    ("can_id", "u4"),
    ("label", "u1"),
])


def capture(rows, *, labels=None):
    frames = np.zeros(len(rows), dtype=FRAME)
    for index, (timestamp, can_id) in enumerate(rows):
        frames[index]["timestamp"] = timestamp
        frames[index]["can_id"] = can_id
        frames[index]["label"] = 0 if labels is None else labels[index]
    return frames


def profile_for(references, *, gap_s=1.0, minimum=1, counts=None):
    counts = counts or {}
    return {
        "schema_version": 1,
        "minimum_intervals": minimum,
        "max_source_gap_s": gap_s,
        "ids": {
            str(can_id): {
                "interval_count": counts.get(can_id, minimum),
                "median_interval_s": reference,
                "supported": reference > 0 and counts.get(can_id, minimum) >= minimum,
            }
            for can_id, reference in references.items()
        },
    }


def flag(record, bit):
    return bool(int(record["flags"]) & bit)


class PerIdTimingBaselineTests(unittest.TestCase):
    def test_fit_keeps_measured_ties_in_inventory_and_ignores_labels(self):
        rows = [(0.0, 0x100), (1.0, 0x100), (1.0, 0x100), (2.0, 0x100), (3.0, 0x100)]
        benign = capture(rows, labels=[0, 0, 0, 0, 0])
        changed_labels = capture(rows, labels=[1, 1, 1, 1, 1])

        profile = fit_profile([benign], minimum_intervals=4)
        same_profile = fit_profile([changed_labels], minimum_intervals=4)

        self.assertEqual(profile["ids"]["256"]["interval_count"], 4)
        self.assertEqual(profile["ids"]["256"]["median_interval_s"], 1.0)
        self.assertTrue(profile["ids"]["256"]["supported"])
        self.assertEqual(profile, same_profile)
        self.assertEqual(json.loads(json.dumps(profile)), profile)

    def test_default_support_floor_is_100_valid_intervals(self):
        hundred = capture([(float(i), 0x100) for i in range(101)])
        ninety_nine = capture([(float(i), 0x101) for i in range(100)])

        profile = fit_profile([hundred, ninety_nine])

        self.assertEqual(profile["ids"]["256"]["interval_count"], 100)
        self.assertTrue(profile["ids"]["256"]["supported"])
        self.assertEqual(profile["ids"]["257"]["interval_count"], 99)
        self.assertIsNone(profile["ids"]["257"]["median_interval_s"])
        self.assertFalse(profile["ids"]["257"]["supported"])

    def test_semantically_excluded_id_keeps_rows_but_never_scores(self):
        training = capture([
            (0.0, 0x100), (0.2, 0xFFF), (1.0, 0x100), (1.2, 0xFFF),
            (2.0, 0x100), (2.2, 0xFFF), (3.0, 0x100), (3.2, 0xFFF),
        ])
        profile = fit_profile(
            [training], minimum_intervals=2,
            excluded_ids={0xFFF: "source_obfuscation_filler"},
        )
        self.assertEqual(profile["excluded_ids"]["4095"], "source_obfuscation_filler")
        self.assertTrue(profile["ids"]["256"]["supported"])
        self.assertEqual(profile["ids"]["4095"]["interval_count"], 0)
        self.assertFalse(profile["ids"]["4095"]["supported"])

        test = capture([
            (0.0, 0x100), (0.1, 0xFFF), (0.25, 0x100),
            (0.3, 0xFFF), (0.5, 0x100), (0.55, 0xFFF),
        ])
        result = score_capture(test, profile, window_size=6, hop_size=6)
        frame_scores = result["frame_scores"]
        self.assertTrue(flag(frame_scores[1], FLAG_SEMANTICALLY_EXCLUDED_ID))
        self.assertFalse(flag(frame_scores[1], FLAG_ELIGIBLE))
        self.assertFalse(flag(frame_scores[1], FLAG_UNSUPPORTED_ID))
        window = result["windows"][0]
        self.assertAlmostEqual(window["score"], 0.75)
        self.assertEqual(window["semantically_excluded_id_count"], 3)
        self.assertEqual(window["identifiable_frame_count"], 3)
        self.assertFalse(window["fully_covered"])

    def test_exact_integer_ticks_remove_large_clock_subtraction_noise(self):
        scale = 1_000_000
        origin = 1_030_000_000_000_000
        train_ticks = np.array([origin, origin + 1000, origin + 2000, origin + 3000], dtype=np.int64)
        train = capture([(tick / scale, 0x100) for tick in train_ticks])
        profile = fit_profile([(train, train_ticks)], minimum_intervals=2, ticks_per_second=scale)
        self.assertEqual(profile["timestamp_representation"], "relative_integer_ticks")
        self.assertAlmostEqual(profile["ids"]["256"]["median_interval_s"], 0.001)

        test_ticks = np.array([origin, origin + 1000, origin + 1001, origin + 2001], dtype=np.int64)
        test = capture([(tick / scale, 0x100) for tick in test_ticks])
        result = score_capture(test, profile, window_size=4, hop_size=4,
                               timing_ticks=test_ticks, ticks_per_second=scale)
        self.assertAlmostEqual(result["frame_scores"]["interval_s"][2], 0.000001)
        self.assertAlmostEqual(result["frame_scores"]["score"][2], 0.999)
        with self.assertRaisesRegex(ValueError, "representation differs"):
            score_capture(test, profile)

    def test_first_observation_is_not_a_zero_interval_but_timestamp_ties_are(self):
        scored = score_capture(
            capture([(0.0, 0x100), (0.0, 0x100), (0.5, 0x100), (0.5, 0x100)]),
            profile_for({0x100: 1.0}), window_size=4, hop_size=4,
        )
        records = scored["frame_scores"]

        self.assertTrue(flag(records[0], FLAG_CAPTURE_START))
        self.assertTrue(flag(records[0], FLAG_FIRST_OBSERVATION))
        self.assertFalse(flag(records[0], FLAG_ELIGIBLE))
        self.assertTrue(np.isnan(records[0]["score"]))
        self.assertTrue(flag(records[1], FLAG_TIMESTAMP_TIE))
        self.assertTrue(flag(records[1], FLAG_ELIGIBLE))
        self.assertEqual(records[1]["interval_s"], 0.0)
        self.assertEqual(records[1]["score"], 1.0)
        self.assertEqual(records[2]["score"], 0.5)
        self.assertTrue(flag(records[3], FLAG_TIMESTAMP_TIE))
        self.assertEqual(scored["windows"][0]["eligible_arrival_count"], 3)
        self.assertEqual(scored["windows"][0]["timestamp_tie_count"], 2)
        self.assertEqual(scored["windows"][0]["max_ids"], [0x100])

    def test_interleaved_ids_keep_their_own_cadence(self):
        frames = capture([
            (0.0, 0x100), (0.125, 0x200), (0.5, 0x100), (0.625, 0x200),
            (1.0, 0x100), (1.125, 0x200), (1.5, 0x100), (1.625, 0x200),
        ])
        profile = profile_for({0x100: 0.5, 0x200: 0.5})

        scored = score_capture(frames, profile, window_size=8, hop_size=8)
        values = scored["frame_scores"]

        np.testing.assert_allclose(values["score"][2:], 0.0)
        self.assertEqual(scored["windows"][0]["eligible_arrival_count"], 6)
        self.assertEqual(scored["windows"][0]["max_ids"], [0x100, 0x200])
        self.assertFalse(scored["windows"][0]["crosses_source_gap"])

    def test_short_same_id_interval_scores_and_unknown_id_is_unavailable(self):
        short = score_capture(
            capture([(0.0, 0x100), (0.2, 0x100)]),
            profile_for({0x100: 1.0}), window_size=2, hop_size=2,
        )
        self.assertAlmostEqual(short["windows"][0]["score"], 0.8)

        unsupported = score_capture(
            capture([(0.0, 0x777), (0.1, 0x777)]),
            profile_for({0x100: 1.0}), window_size=2, hop_size=2,
        )
        records = unsupported["frame_scores"]
        self.assertTrue(flag(records[0], FLAG_UNSUPPORTED_ID))
        self.assertTrue(flag(records[0], FLAG_FIRST_OBSERVATION))
        self.assertTrue(flag(records[1], FLAG_UNSUPPORTED_ID))
        self.assertFalse(flag(records[1], FLAG_FIRST_OBSERVATION))
        self.assertAlmostEqual(records[1]["interval_s"], 0.1)
        self.assertTrue(np.isnan(records[1]["reference_interval_s"]))
        self.assertEqual(unsupported["windows"][0]["unsupported_id_count"], 2)
        self.assertIsNone(unsupported["windows"][0]["score"])
        self.assertEqual(unsupported["windows"][0]["max_ids"], [])

    def test_capture_and_strictly_greater_than_one_second_gap_reset_history(self):
        first_capture = capture([(0.0, 0x100)])
        second_capture = capture([(0.5, 0x100)])
        fitted = fit_profile([first_capture, second_capture], minimum_intervals=1)
        self.assertEqual(fitted["ids"]["256"]["interval_count"], 0)
        self.assertFalse(fitted["ids"]["256"]["supported"])

        scored = score_capture(
            capture([(0.0, 0x100), (1.0, 0x100), (2.01, 0x100), (2.02, 0x100)]),
            profile_for({0x100: 1.0}), window_size=4, hop_size=4,
        )
        records = scored["frame_scores"]
        self.assertTrue(flag(records[1], FLAG_ELIGIBLE))  # exactly 1.0 seconds is retained
        self.assertTrue(flag(records[2], FLAG_GAP_RESET_FIRST))
        self.assertTrue(flag(records[2], FLAG_FIRST_OBSERVATION))
        self.assertFalse(flag(records[2], FLAG_ELIGIBLE))
        self.assertAlmostEqual(records[3]["score"], 0.99)
        window = scored["windows"][0]
        self.assertTrue(window["crosses_source_gap"])
        self.assertEqual(window["gap_reset_first_count"], 1)
        self.assertEqual(window["eligible_arrival_count"], 2)
        self.assertFalse(window["fully_covered"])
        self.assertAlmostEqual(window["score"], 0.99)

    def test_tied_maximum_retains_every_id(self):
        scored = score_capture(
            capture([(0.0, 0x100), (0.0, 0x200), (0.0, 0x100), (0.0, 0x200)]),
            profile_for({0x100: 1.0, 0x200: 2.0}), window_size=4, hop_size=4,
        )
        window = scored["windows"][0]
        self.assertEqual(window["score"], 1.0)
        self.assertEqual(window["max_ids"], [0x100, 0x200])

    def test_overlapping_window_alignment_preserves_existing_hop_and_tail(self):
        frames = capture([(float(i) * 0.1, 0x100) for i in range(100)])
        scored = score_capture(frames, profile_for({0x100: 1.0}))
        windows = scored["windows"]
        self.assertEqual([(row["start_frame"], row["end_frame"]) for row in windows],
                         [(0, 64), (32, 96)])
        np.testing.assert_allclose(
            [(row["start_s"], row["end_s"]) for row in windows],
            [(0.0, 6.3), (3.2, 9.5)],
        )
        self.assertTrue(all(row["score"] is not None for row in windows))
        self.assertFalse(windows[0]["fully_covered"])
        self.assertTrue(windows[1]["fully_covered"])
        self.assertTrue(flag(scored["frame_scores"][32], FLAG_ELIGIBLE))

    def test_calibration_includes_partial_and_gap_windows_and_uses_strict_greater(self):
        rows = [
            {"score": 0.2, "fully_covered": False, "crosses_source_gap": False},
            {"score": 0.4, "fully_covered": False, "crosses_source_gap": True},
            {"score": 0.3, "fully_covered": True, "crosses_source_gap": False},
        ]
        calibrated = calibrate_threshold(rows)
        self.assertEqual(calibrated["calibration_window_count"], 3)
        self.assertEqual(calibrated["threshold"], 0.4)
        self.assertEqual(calibrated["method"], "higher")
        self.assertFalse(calibrated["saturated"])
        self.assertFalse(positive_decision(0.4, 0.4))
        self.assertTrue(positive_decision(0.400001, 0.4))
        self.assertIsNone(positive_decision(None, 0.4))

    def test_calibration_saturation_inadequate_support_and_unscorable(self):
        saturated = calibrate_threshold([1.0, 1.0])
        self.assertEqual(saturated["threshold"], 1.0)
        self.assertTrue(saturated["saturated"])
        self.assertTrue(saturated["all_off"])
        self.assertFalse(positive_decision(1.0, saturated["threshold"]))

        inadequate = calibrate_threshold([0.5], minimum_windows=2)
        self.assertEqual(inadequate["status"], "insufficient_calibration_support")
        self.assertIsNone(inadequate["threshold"])

        empty = calibrate_threshold([None, float("nan")])
        self.assertEqual(empty["status"], "unavailable_no_scorable_windows")
        self.assertEqual(empty["calibration_window_count"], 0)
        self.assertIsNone(empty["threshold"])
        self.assertIsNone(positive_decision(None, 0.0))


if __name__ == "__main__":
    unittest.main()
