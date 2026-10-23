"""Invented, report-only fixtures; no source captures or detector fitting."""
import json
import unittest

import numpy as np

from cavlab.can_mirgu_reporting import (
    condition_coverage,
    constant_control_metrics,
    crossing_evidence,
    interval_context,
)
from cavlab.can_timing_baseline import FLAG_ELIGIBLE, FRAME_SCORE_DTYPE


class ConditionCoverageTests(unittest.TestCase):
    def test_density_full_coverage_does_not_require_supported_ids(self):
        per_id_full = np.array([False, False, True, True, True])
        gap = np.array([False, False, False, True, False])
        scores = np.array([0.9, np.nan, 0.5, 0.4, np.nan])
        np.testing.assert_array_equal(
            condition_coverage("per_id_timing", per_id_full, gap, scores),
            [False, False, True, False, False],
        )
        np.testing.assert_array_equal(
            condition_coverage("whole_bus_density", per_id_full, gap, scores),
            [True, False, True, False, False],
        )

    def test_unknown_condition_and_misalignment_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown"):
            condition_coverage("novelty", [False], [False], [0.5])
        with self.assertRaisesRegex(ValueError, "aligned"):
            condition_coverage("per_id_timing", [False], [False, False], [0.5])

    def test_non_boolean_masks_and_non_vector_scores_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "booleans"):
            condition_coverage("whole_bus_density", [0], [False], [0.5])
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            condition_coverage("whole_bus_density", [False], [False], [[0.5]])

    def test_empty_condition_coverage_is_empty(self):
        mask = np.empty(0, dtype=bool)
        result = condition_coverage("whole_bus_density", mask, mask, np.empty(0))
        self.assertEqual(result.dtype, np.dtype(bool))
        self.assertEqual(len(result), 0)


class IntervalContextTests(unittest.TestCase):
    def test_interval_between_frame_times_overlaps_window_support(self):
        # No sampled frame need occur between ticks 9 and 11.
        events = [{"start_tick": 9, "end_tick": 11}]
        np.testing.assert_array_equal(
            interval_context([0, 20], [20, 30], events), [True, False]
        )

    def test_touching_endpoints_and_point_windows_count_as_overlap(self):
        events = [{"start_tick": 20, "end_tick": 20}]
        np.testing.assert_array_equal(
            interval_context([0, 20, 20, 21], [20, 30, 20, 30], events),
            [True, True, True, False],
        )

    def test_nested_unsorted_intervals_keep_longer_prior_end(self):
        events = [
            {"start_tick": 20, "end_tick": 21},
            {"start_tick": 3, "end_tick": 15},
            {"start_tick": 5, "end_tick": 6},
        ]
        np.testing.assert_array_equal(
            interval_context([12, 16, 21], [13, 19, 21], events),
            [True, False, True],
        )

    def test_no_events_or_no_windows_return_empty_or_false(self):
        np.testing.assert_array_equal(interval_context([0], [10], []), [False])
        empty = np.empty(0, dtype=np.int64)
        self.assertEqual(len(interval_context(empty, empty, [])), 0)

    def test_invalid_ticks_events_and_misalignment_are_rejected(self):
        cases = [
            ([0], [1, 2], []),
            ([2], [1], []),
            ([0.0], [1], []),
            ([0], [1], [{"start_tick": 2, "end_tick": 1}]),
            ([0], [1], [{"start_tick": 0.5, "end_tick": 1}]),
            ([0], [1], [{"start_tick": True, "end_tick": 1}]),
            ([0], [1], [{"start_tick": 0}]),
            ([0], [1], [{"start_tick": 0, "end_tick": 1 << 63}]),
        ]
        for starts, ends, events in cases:
            with self.subTest(starts=starts, ends=ends, events=events):
                with self.assertRaises(ValueError):
                    interval_context(starts, ends, events)


class ConstantControlTests(unittest.TestCase):
    def test_controls_decide_unavailable_positive_and_negative_windows(self):
        labels = np.array([0, 1, 1, 0], dtype=np.uint8)
        candidate_scores = np.array([0.8, np.nan, 0.2, np.nan])
        self.assertEqual(int(np.isfinite(candidate_scores).sum()), 2)
        negative = constant_control_metrics(labels, always_positive=False)
        positive = constant_control_metrics(labels, always_positive=True)
        self.assertEqual((negative["tp"], negative["fp"], negative["tn"], negative["fn"]),
                         (0, 0, 2, 2))
        self.assertEqual((positive["tp"], positive["fp"], positive["tn"], positive["fn"]),
                         (2, 2, 0, 0))
        for result in (negative, positive):
            self.assertEqual(result["finite_score_windows"], 4)
            self.assertEqual(result["unavailable_windows"], 0)
            self.assertEqual(result["availability"], "control_defined")
        self.assertEqual(negative["recall_unconditional"], 0.0)
        self.assertEqual(positive["recall_unconditional"], 1.0)
        self.assertEqual(positive["precision"], 0.5)
        self.assertEqual(positive["fpr"], 1.0)

    def test_benign_all_positive_control_has_zero_precision(self):
        result = constant_control_metrics([0, 0], always_positive=True)
        self.assertEqual(result["precision"], 0.0)
        self.assertEqual(result["fpr"], 1.0)
        self.assertIsNone(result["recall_unconditional"])

    def test_zero_denominators_are_null(self):
        empty = constant_control_metrics([], always_positive=True)
        for field in ("precision", "recall_unconditional", "fpr"):
            self.assertIsNone(empty[field])
        negative = constant_control_metrics([1], always_positive=False)
        self.assertIsNone(negative["precision"])
        self.assertIsNone(negative["fpr"])
        self.assertEqual(negative["recall_unconditional"], 0.0)

    def test_binary_labels_and_boolean_control_are_required(self):
        for labels in ([0, 2], [np.nan], ["0"], [[0]]):
            with self.subTest(labels=labels):
                with self.assertRaises(ValueError):
                    constant_control_metrics(labels, always_positive=True)
        with self.assertRaisesRegex(ValueError, "boolean"):
            constant_control_metrics([0], always_positive=1)


def attribution_fixture():
    records = np.zeros(9, dtype=FRAME_SCORE_DTYPE)
    records["frame_index"] = np.arange(9)
    records["can_id"] = [0x100, 0x200, 0x100, 0x200, 0x300, 0x300, 0x300, 0x400, 0x500]
    records["score"] = [0.8, 0.8, 0.8, 0.8, 0.5, 0.9, np.nan, 0.9, 0.9]
    records["flags"] = FLAG_ELIGIBLE
    records["flags"][5] = 0  # A finite score without eligibility is no crossing.
    labels = np.array([1, 0, 1, 0, 1, 1, 1, 0, 1], dtype=np.uint8)
    # Tiny report-only row slices exercise the same [start,end) indexing.
    starts = np.array([0, 1, 2, 4], dtype=np.int64)
    ends = np.array([1, 2, 4, 7], dtype=np.int64)
    return records, labels, starts, ends


class CrossingEvidenceTests(unittest.TestCase):
    def test_positive_background_mixed_and_no_crossing_windows(self):
        records, labels, starts, ends = attribution_fixture()
        result = crossing_evidence(records, labels, starts, ends, 0.5, "real")
        self.assertEqual(result["status"], "available")
        np.testing.assert_array_equal(result["positive_crossing_windows"],
                                      [True, False, True, False])
        np.testing.assert_array_equal(result["background_crossing_windows"],
                                      [False, True, True, False])
        self.assertEqual(result["positive_only_crossing_window_count"], 1)
        self.assertEqual(result["background_only_crossing_window_count"], 1)
        self.assertEqual(result["mixed_crossing_window_count"], 1)

    def test_equality_ineligible_and_nan_frames_do_not_cross(self):
        records, labels, starts, ends = attribution_fixture()
        result = crossing_evidence(records, labels, starts, ends, 0.5, "masquerade")
        self.assertEqual(result["crossing_frame_count"], 6)
        self.assertEqual(json.loads(result["crossing_frame_ids_json"]),
                         {"256": 2, "512": 2, "1024": 1, "1280": 1})
        self.assertNotIn("768", json.loads(result["crossing_frame_ids_json"]))

    def test_full_capture_ids_include_trailing_frames_but_window_evidence_does_not(self):
        records, labels, starts, ends = attribution_fixture()
        result = crossing_evidence(records, labels, starts, ends, 0.5, "benign")
        self.assertEqual(result["positive_crossing_frame_count"], 3)
        self.assertEqual(result["background_crossing_frame_count"], 3)
        self.assertEqual(json.loads(result["positive_crossing_frame_ids_json"]),
                         {"256": 2, "1280": 1})
        self.assertEqual(json.loads(result["background_crossing_frame_ids_json"]),
                         {"512": 2, "1024": 1})
        self.assertEqual(int(result["positive_crossing_windows"].sum()), 2)
        self.assertEqual(int(result["background_crossing_windows"].sum()), 2)

    def test_labels_change_attribution_without_changing_crossings_or_inputs(self):
        records, labels, starts, ends = attribution_fixture()
        saved_records, saved_labels = records.copy(), labels.copy()
        result = crossing_evidence(records, labels, starts, ends, 0.5, "real")
        changed = crossing_evidence(records, 1 - labels, starts, ends, 0.5, "real")
        self.assertEqual(result["crossing_frame_count"], changed["crossing_frame_count"])
        self.assertEqual(result["crossing_frame_ids_json"], changed["crossing_frame_ids_json"])
        np.testing.assert_array_equal(result["positive_crossing_windows"],
                                      changed["background_crossing_windows"])
        np.testing.assert_array_equal(result["background_crossing_windows"],
                                      changed["positive_crossing_windows"])
        self.assertEqual(records.tobytes(), saved_records.tobytes())
        np.testing.assert_array_equal(labels, saved_labels)

    def test_suspension_omits_every_label_based_attribution_field(self):
        records, labels, starts, ends = attribution_fixture()
        result = crossing_evidence(records, labels, starts, ends, 0.5, "suspension")
        self.assertEqual(result["status"], "not_applicable_suspension")
        self.assertEqual(result["crossing_frame_count"], 6)
        self.assertEqual(json.loads(result["crossing_frame_ids_json"])["256"], 2)
        for field, value in result.items():
            if field.startswith(("positive_", "background_", "mixed_")):
                with self.subTest(field=field):
                    self.assertIsNone(value)

    def test_overlapping_windows_and_row_boundaries_use_inclusive_start_exclusive_end(self):
        records, labels, _, _ = attribution_fixture()
        result = crossing_evidence(records, labels, [0, 1, 4], [1, 3, 5], 0.5, "real")
        np.testing.assert_array_equal(result["positive_crossing_windows"], [True, True, False])
        np.testing.assert_array_equal(result["background_crossing_windows"], [False, True, False])

    def test_alignment_binary_labels_and_interval_indexes_are_validated(self):
        records, labels, starts, ends = attribution_fixture()
        cases = [
            (labels[:-1], starts, ends),
            (np.full(len(labels), 2), starts, ends),
            (labels, starts[:-1], ends),
            (labels, [-1], [1]),
            (labels, [0], [0]),
            (labels, [0], [10]),
            (labels, [0.0], [1]),
        ]
        for labels_arg, starts_arg, ends_arg in cases:
            with self.subTest(starts=starts_arg, ends=ends_arg):
                with self.assertRaises(ValueError):
                    crossing_evidence(records, labels_arg, starts_arg, ends_arg, 0.5, "real")

    def test_finite_cutoff_population_and_frame_schema_are_validated(self):
        records, labels, starts, ends = attribution_fixture()
        for cutoff in (np.nan, np.inf, -np.inf, True):
            with self.subTest(cutoff=cutoff):
                with self.assertRaises(ValueError):
                    crossing_evidence(records, labels, starts, ends, cutoff, "real")
        with self.assertRaisesRegex(ValueError, "population"):
            crossing_evidence(records, labels, starts, ends, 0.5, "unknown")
        with self.assertRaisesRegex(ValueError, "requires"):
            crossing_evidence(np.zeros(9), labels, starts, ends, 0.5, "real")

    def test_empty_capture_and_no_windows_are_supported(self):
        records = np.empty(0, dtype=FRAME_SCORE_DTYPE)
        result = crossing_evidence(records, [], [], [], 0.5, "real")
        self.assertEqual(result["crossing_frame_count"], 0)
        self.assertEqual(result["crossing_frame_ids_json"], "{}")
        self.assertEqual(len(result["positive_crossing_windows"]), 0)
        self.assertEqual(result["positive_only_crossing_window_count"], 0)

    def test_no_crossings_export_empty_id_maps(self):
        records, labels, starts, ends = attribution_fixture()
        result = crossing_evidence(records, labels, starts, ends, 1.0, "real")
        self.assertEqual(result["crossing_frame_count"], 0)
        for key in ("crossing_frame_ids_json", "positive_crossing_frame_ids_json",
                    "background_crossing_frame_ids_json"):
            self.assertEqual(result[key], "{}")
        self.assertFalse(result["positive_crossing_windows"].any())
        self.assertFalse(result["background_crossing_windows"].any())


if __name__ == "__main__":
    unittest.main()