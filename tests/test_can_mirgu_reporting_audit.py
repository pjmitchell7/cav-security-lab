"""Invented fixtures for the saved-output reporting audit; no research data."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.audit_can_mirgu_reporting import (
    ARCHIVE_DTYPES, AuditError, HEADLINE_COUNTS, HEADLINE_RATES,
    assert_saved_metrics, background_context, constant_control, coverage_metrics,
    frame_crossing_counts, full_coverage_mask, headline_metrics,
    relative_interval_union, sha256, support_metrics, time_support_overlap,
    union_support, validate_archive, verify_checksums,
)


def archive_fixture():
    return {
        "per_id_scores": np.array([0.9, 0.7, 0.6, np.nan]),
        "whole_bus_scores": np.array([0.9, 0.7, 0.6, 0.8]),
        "labels": np.array([0, 0, 1, 1], dtype=np.uint8),
        "fully_covered": np.array([True, False, False, False]),
        "crosses_gap": np.array([False, False, True, False]),
        "start_tick": np.array([0, 1_000_000, 2_000_000, 4_000_000], dtype=np.int64),
        "end_tick": np.array([1_000_000, 2_000_000, 3_000_000, 5_000_000], dtype=np.int64),
        "in_attack_interval": np.array([False, False, True, False]),
    }


class ReportingAuditTests(unittest.TestCase):
    def test_whole_bus_coverage_does_not_inherit_per_id_eligibility(self):
        archive = archive_fixture()
        np.testing.assert_array_equal(full_coverage_mask("per_id_timing", archive), [True, False, False, False])
        whole_bus = full_coverage_mask("whole_bus_density", archive)
        np.testing.assert_array_equal(whole_bus, [True, True, False, True])
        metrics = coverage_metrics(archive["whole_bus_scores"], archive["labels"], 0.65, whole_bus)
        self.assertEqual(metrics["full_coverage_windows"], 3)
        self.assertEqual(metrics["full_coverage_positive_windows"], 1)
        self.assertEqual(metrics["full_coverage_negative_windows"], 2)
        self.assertEqual(metrics["full_coverage_tp"], 1)
        self.assertEqual(metrics["full_coverage_fp"], 2)
        self.assertEqual(metrics["full_coverage_fpr"], 1.0)

    def test_headline_metrics_preserve_partial_scores_and_strict_cutoff(self):
        scores = np.array([0.5, 0.6, np.nan, 0.7])
        labels = np.array([0, 0, 1, 1], dtype=np.uint8)
        metrics = headline_metrics(scores, labels, 0.5)
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["tn"], metrics["fn_scored"]), (1, 1, 1, 0))
        self.assertEqual(metrics["unavailable_positive_windows"], 1)
        self.assertEqual(metrics["recall_unconditional"], 0.5)
        self.assertEqual(metrics["recall_available"], 1.0)
        saved = {k: "" if v is None else str(v) for k, v in metrics.items()}
        assert_saved_metrics(saved, metrics, HEADLINE_COUNTS + HEADLINE_RATES, "fixture")
        saved["fp"] = "2"
        with self.assertRaisesRegex(AuditError, "saved count mismatch"):
            assert_saved_metrics(saved, metrics, HEADLINE_COUNTS, "fixture")

    def test_support_unions_merge_touching_windows_and_exclude_gaps(self):
        archive = archive_fixture()
        metrics = support_metrics(archive, np.ones(4, dtype=bool), observed_exposure_s=5.0)
        self.assertEqual(metrics["complete_non_gap_window_support_s"], 3.0)
        self.assertEqual(metrics["flagged_non_gap_window_support_s"], 3.0)
        self.assertEqual(metrics["false_alert_episodes"], 2)
        self.assertEqual(metrics["gap_crossing_flagged_windows"], 1)
        self.assertEqual(metrics["retrospective_occupancy"], 1.0)
        self.assertEqual(metrics["false_alert_episodes_per_recorded_hour"], 1440.0)
        negative = support_metrics(archive, np.zeros(4, dtype=bool), observed_exposure_s=5.0)
        self.assertEqual(negative["false_alert_episodes"], 0)
        self.assertEqual(negative["retrospective_occupancy"], 0.0)

    def test_union_handles_unsorted_nested_and_zero_duration_supports(self):
        duration, episodes = union_support(np.array([5, 0, 1, 20]), np.array([10, 7, 3, 20]), np.ones(4, dtype=bool))
        self.assertEqual((duration, episodes), (10, 2))
        self.assertEqual(union_support(np.array([1]), np.array([1]), np.array([False])), (0, 0))

    def test_calibration_always_positive_precision_is_zero(self):
        labels = np.zeros(5, dtype=np.uint8)
        positive = constant_control(labels, True)
        self.assertEqual((positive["tp"], positive["fp"], positive["precision"]), (0, 5, 0.0))
        self.assertEqual((positive["available_windows"], positive["unavailable_windows"]), (5, 0))
        self.assertEqual(positive["fpr"], 1.0)
        self.assertIsNone(positive["recall_unconditional"])
        self.assertIsNone(constant_control(labels, False)["precision"])

    def test_frame_crossings_distinguish_positive_and_background_same_id(self):
        metrics = frame_crossing_counts(json.dumps({"7": 10, "9": 3}), json.dumps({"7": 4}))
        self.assertEqual(metrics["flagged_frame_crossings"], 13)
        self.assertEqual(metrics["positive_labeled_frame_crossings"], 4)
        self.assertEqual(metrics["background_labeled_frame_crossings"], 9)
        self.assertIn("unavailable", metrics["window_trigger_attribution_status"])
        with self.assertRaisesRegex(AuditError, "exceed"):
            frame_crossing_counts('{"7": 2}', '{"7": 3}')

    def test_time_support_can_overlap_without_sampled_row_inside(self):
        starts = np.array([0, 10, 20], dtype=np.int64)
        ends = np.array([9, 19, 29], dtype=np.int64)
        overlap = time_support_overlap(starts, ends, [(4, 5), (20, 21)])
        sampled = np.array([False, False, True])
        metrics = background_context(np.array([0.9, 0.8, 0.7]), np.array([0, 0, 1], dtype=np.uint8), 0.5, sampled, overlap)
        self.assertEqual(metrics["background_disagreement_windows"], 1)
        self.assertEqual(metrics["background_disagreement_flagged_windows"], 1)
        self.assertEqual(metrics["background_overlapping_windows"], 1)
        self.assertEqual(metrics["background_outside_windows"], 1)
        self.assertEqual(metrics["background_overlapping_fp"], 1)
        self.assertEqual(metrics["background_outside_fp"], 1)

    def test_context_rejects_impossible_sampled_membership(self):
        with self.assertRaisesRegex(AuditError, "contradicts"):
            background_context(np.array([0.9]), np.array([0], dtype=np.uint8), 0.5, np.array([True]), np.array([False]))

    def test_interval_origin_and_tolerance_preserve_union_semantics(self):
        intervals = relative_interval_union([("interval", "100.000010", "100.000020"),
                                             ("interval", "100.000015", "100.000030")], 100_000_000)
        self.assertEqual(intervals, [(9, 31)])
        overlap = time_support_overlap(np.array([0, 31, 32]), np.array([9, 31, 40]), intervals)
        np.testing.assert_array_equal(overlap, [True, True, False])
        with self.assertRaisesRegex(AuditError, "representable"):
            relative_interval_union([("interval", "100.0000005", "100.000001")], 100_000_000)

    def test_archive_schema_rejects_changed_dtype_shape_and_labels(self):
        archive = archive_fixture()
        validate_archive(archive, 4)
        archive["labels"] = np.array([0, 0, 2, 1], dtype=np.uint8)
        with self.assertRaisesRegex(AuditError, "binary"):
            validate_archive(archive, 4)
        archive["labels"] = np.zeros(4, dtype=np.int64)
        with self.assertRaisesRegex(AuditError, "dtype"):
            validate_archive(archive, 4)
        self.assertEqual(set(archive_fixture()), set(ARCHIVE_DTYPES))

    def test_checksum_audit_rejects_mutation_and_unlisted_files(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            artifact = run / "saved.txt"
            artifact.write_text("saved", encoding="utf-8")
            (run / "checksums.sha256").write_text(sha256(artifact) + "  saved.txt\n", encoding="utf-8")
            self.assertEqual(len(verify_checksums(run)), 1)
            (run / "unlisted.txt").write_text("extra", encoding="utf-8")
            with self.assertRaisesRegex(AuditError, "exact run file set"):
                verify_checksums(run)
            (run / "unlisted.txt").unlink()
            artifact.write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(AuditError, "checksum mismatch"):
                verify_checksums(run)


if __name__ == "__main__":
    unittest.main()
