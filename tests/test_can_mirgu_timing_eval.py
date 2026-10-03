"""Synthetic importer, scoring boundary, and event/report acceptance cases."""

from decimal import Decimal
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cavlab.can_timing_baseline import FLAG_ELIGIBLE, fit_profile
from cavlab.capture_inventory import _parse_pinned_pair_json
from scripts import evaluate_can_mirgu_timing as ev


def frames_for(ticks, *, can_id=0x100, labels=None):
    frames = np.zeros(len(ticks), dtype=ev.FRAME_DTYPE)
    frames["timestamp"] = ticks
    frames["can_id"] = can_id
    if labels is not None:
        frames["label"] = labels
    return frames


def fitted_profile():
    frames = frames_for(np.arange(128, dtype=np.int64) * 1000)
    return fit_profile(
        [(frames[["timestamp", "can_id"]], frames["timestamp"])],
        minimum_intervals=100, ticks_per_second=ev.TICKS,
    )


class MirguImporterAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.root_patch = patch.object(ev, "ROOT", self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)
        self.addCleanup(self.temporary.cleanup)

    def source(self, *, positive_row=None, raw=None, expected_count=100, expected_hash=None):
        if raw is None:
            rows = []
            for index in range(100):
                # The first two timestamps tie. The source clock is offset.
                tick = 100 * ev.TICKS + max(0, index - 1) * 1000
                whole, fraction = divmod(tick, ev.TICKS)
                can_id = "1a" if index == 70 else "100"
                label = int(index == positive_row)
                rows.append(f"({whole}.{fraction:06d}) can0 {can_id}#00A1 {label}\n")
            raw = "".join(rows).encode("ascii")
        path = self.root / "fixture.log"
        path.write_bytes(raw)
        return {
            "capture_id": "fixture", "path": path.name, "bytes": len(raw),
            "frame_rows": expected_count,
            "sha256": expected_hash or hashlib.sha256(raw).hexdigest(),
        }

    def test_importer_preserves_hex_ids_ticks_ties_and_original_row_labels(self):
        for positive_row, expected in ((63, [True, True]), (64, [False, True]),
                                       (95, [False, True]), (96, [False, False])):
            with self.subTest(positive_row=positive_row):
                row = self.source(positive_row=positive_row)
                cache, info = ev.prepare_capture(row, self.root / str(positive_row), reuse=False)
                frames = np.load(cache, allow_pickle=False)
                self.assertEqual(frames.dtype, ev.FRAME_DTYPE)
                self.assertEqual(frames["can_id"][70], 0x1A)
                self.assertEqual(frames["timestamp"][0], 0)
                self.assertEqual(frames["timestamp"][1], 0)
                self.assertEqual(info["timestamp_origin_tick"], 100 * ev.TICKS)
                self.assertEqual(np.flatnonzero(frames["label"]).tolist(), [positive_row])
                scored = ev.score_pair(frames, fitted_profile(), {"status": "ok", "median_span_s": 0.063})
                self.assertEqual(scored["starts"].tolist(), [0, 32])
                self.assertEqual(scored["ends"].tolist(), [64, 96])
                prefix = np.r_[0, np.cumsum(frames["label"], dtype=np.int64)]
                actual = prefix[scored["ends"]] - prefix[scored["starts"]] > 0
                self.assertEqual(actual.tolist(), expected)
                self.assertEqual(len(frames) - scored["ends"][-1], 4)

    def test_rejected_hash_count_channel_and_backstep_preserve_the_original_error(self):
        cases = (
            ({"expected_hash": "0" * 64}, "SHA-256"),
            ({"expected_count": 101}, "frame count"),
            ({"raw": b"(100.000000) can1 100#00 0\n", "expected_count": 1}, "channel differs"),
            ({"raw": b"(100.001000) can0 100#00 0\n(100.000000) can0 100#00 0\n", "expected_count": 2}, "backstep"),
            ({"raw": b"(100.000000) can0 100#0 0\n", "expected_count": 1}, "payload length"),
        )
        for index, (arguments, message) in enumerate(cases):
            with self.subTest(message=message):
                row = self.source(**arguments)
                destination = self.root / f"invalid-{index}"
                with self.assertRaisesRegex(ValueError, message):
                    ev.prepare_capture(row, destination, reuse=False)
                self.assertFalse((destination / "fixture.npy").exists())

    def test_cache_reuse_rejects_changed_arrays_and_preserves_the_cache(self):
        row = self.source()
        cache, info = ev.prepare_capture(row, self.root / "cache", reuse=False)
        row.update(info)
        data = np.load(cache, allow_pickle=False)
        data["can_id"][4] = 0x777
        np.save(cache, data, allow_pickle=False)
        with self.assertRaisesRegex(ValueError, "hash/schema verification"):
            ev.prepare_capture(row, self.root / "cache", reuse=True)
        self.assertTrue(cache.exists())


class MirguScoringAcceptanceTests(unittest.TestCase):
    def test_label_changes_cannot_change_scores_masks_alignment_or_decisions(self):
        first = frames_for(np.arange(100, dtype=np.int64) * 1000)
        second = first.copy()
        second["label"][10:90] = 1
        first["timestamp"][40] = first["timestamp"][39]
        second["timestamp"] = first["timestamp"]
        rate = {"status": "ok", "median_span_s": 0.063}
        before = ev.score_pair(first, fitted_profile(), rate)
        after = ev.score_pair(second, fitted_profile(), rate)
        for name in ("starts", "ends", "perid_scores", "rate_scores", "cross_gap", "fully_covered", "spans"):
            np.testing.assert_array_equal(before[name], after[name])
        for field in before["perid"]["frame_scores"].dtype.names:
            np.testing.assert_array_equal(before["perid"]["frame_scores"][field],
                                          after["perid"]["frame_scores"][field])
        for name in ("perid_scores", "rate_scores"):
            np.testing.assert_array_equal(before[name] > 0.5, after[name] > 0.5)

    def test_gap_before_window_start_is_not_an_internal_window_gap(self):
        ticks = np.arange(100, dtype=np.int64) * 1000
        ticks[32:] += 1_000_001
        scored = ev.score_pair(frames_for(ticks), fitted_profile(), {"status": "ok", "median_span_s": 0.063})
        self.assertEqual(scored["cross_gap"].tolist(), [True, False])
        self.assertEqual([row["crosses_source_gap"] for row in scored["windows"]], [True, False])
        self.assertFalse(scored["perid"]["frame_scores"][32]["flags"] & FLAG_ELIGIBLE)
        self.assertTrue(scored["perid"]["frame_scores"][33]["flags"] & FLAG_ELIGIBLE)

    def test_exactly_one_second_bus_gap_does_not_reset(self):
        ticks = np.arange(100, dtype=np.int64) * 1000
        ticks[32:] += 999_000
        scored = ev.score_pair(frames_for(ticks), fitted_profile(), {"status": "ok", "median_span_s": 0.063})
        self.assertFalse(scored["cross_gap"].any())
        self.assertTrue(scored["perid"]["frame_scores"][32]["flags"] & FLAG_ELIGIBLE)

    def test_rate_fit_excludes_only_internal_gaps_and_requires_100_spans(self):
        ticks = np.arange(3232, dtype=np.int64) * 1000
        good = ev.rate_profile([frames_for(ticks)])
        self.assertEqual(good["window_count"], 100)
        self.assertEqual(good["status"], "ok")
        ticks[32:] += 1_000_001
        insufficient = ev.rate_profile([frames_for(ticks)])
        self.assertEqual(insufficient["window_count"], 99)
        self.assertEqual(insufficient["status"], "insufficient_fit_support")

    def test_cutoff_equality_and_unavailable_positives_use_correct_denominators(self):
        scores = np.array([0.5, 0.5001, np.nan, np.nan])
        labels = np.array([0, 1, 1, 0], dtype=np.uint8)
        metrics = ev.confusion(scores, labels, 0.5, full=np.array([True, True, False, False]),
                               gap=np.zeros(4, dtype=bool), interval_context=np.zeros(4, dtype=bool))
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["tn"], metrics["fn_scored"]), (1, 0, 1, 0))
        self.assertEqual(metrics["unavailable_positive_windows"], 1)
        self.assertEqual(metrics["recall_unconditional"], 0.5)
        self.assertEqual(metrics["recall_available"], 1.0)
        self.assertEqual(metrics["fpr"], 0.0)

    def test_failed_pre_run_gate_blocks_capture_access_and_output_creation(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            with patch.object(ev, "ROOT", root), patch("sys.argv", ["evaluate", "--out", "new-run"]), \
                    patch("scripts.check_can_mirgu_acceptance.run_acceptance_checks", return_value={"status": "failed"}), \
                    patch.object(ev, "source_records") as captures:
                with self.assertRaisesRegex(RuntimeError, "acceptance failed"):
                    ev.main()
                captures.assert_not_called()
                self.assertFalse((root / "new-run").exists())

    def test_changed_code_after_acceptance_blocks_input_verification(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "tested.py").write_text("changed = True\n", encoding="utf-8")
            receipt = {"status": "passed", "source_sha256": {"tested.py": "0" * 64}}
            with patch.object(ev, "ROOT", root), patch("sys.argv", ["evaluate", "--out", "new-run"]), \
                    patch("scripts.check_can_mirgu_acceptance.run_acceptance_checks", return_value=receipt), \
                    patch.object(ev, "source_records") as captures:
                with self.assertRaisesRegex(ValueError, "tested implementation changed"):
                    ev.main()
                captures.assert_not_called()
                self.assertFalse((root / "new-run").exists())


class MirguEventAcceptanceTests(unittest.TestCase):
    def event_case(self, *, event_end=5_000_001, onset=2_000_000, score=0.9, capture_id="real/fixture"):
        frames = frames_for(np.arange(100, dtype=np.int64) * 100_000)
        frames["label"][20] = 1
        scored = {"starts": np.array([0]), "ends": np.array([64]),
                  "perid_scores": np.array([score]), "rate_scores": np.array([score])}
        event = {"start_tick": onset - 1, "end_tick": event_end, "onset_tick": onset, "fields": ["interval"]}
        return ev.event_metrics(capture_id, "real", scored, frames, [event], 0.5, "per_id_timing", 0.99)[0]

    def test_positive_window_ending_after_event_is_overlap_with_null_delivery_delay(self):
        row = self.event_case()
        self.assertTrue(row["overlap_hit"])
        self.assertFalse(row["available_during_event"])
        self.assertIsNone(row["delay_s"])

    def test_during_event_delay_uses_window_end_and_misses_remain_null(self):
        row = self.event_case(event_end=7_000_001)
        self.assertTrue(row["available_during_event"])
        self.assertAlmostEqual(row["delay_s"], 4.3)
        for score in (0.5, np.nan):
            miss = self.event_case(event_end=7_000_001, score=score)
            self.assertFalse(miss["overlap_hit"])
            self.assertIsNone(miss["delay_s"])

    def test_one_tick_tolerance_clamps_only_the_within_tolerance_delay(self):
        frames = frames_for(np.zeros(64, dtype=np.int64))
        frames["label"][0] = 1
        scored = {"starts": np.array([0]), "ends": np.array([64]),
                  "perid_scores": np.array([1.0]), "rate_scores": np.array([1.0])}
        event = {"start_tick": 0, "end_tick": 2, "onset_tick": 1, "fields": ["interval"]}
        row = ev.event_metrics("real/fixture", "real", scored, frames, [event], 0.5, "per_id_timing", 0.99)[0]
        self.assertTrue(row["available_during_event"])
        self.assertEqual(row["delay_s"], 0.0)

    def test_ambiguous_capture_retains_capture_booleans_with_no_per_event_delay(self):
        row = self.event_case(event_end=7_000_001, capture_id="real/Multiple_attacks_2")
        self.assertEqual(row["event_index"], "capture_union")
        self.assertTrue(row["overlap_hit"])
        self.assertTrue(row["available_during_event"])
        self.assertIsNone(row["delay_s"])

    def test_duplicate_occurrences_survive_union_and_keep_original_onset(self):
        raw = b'{"fixture":{"injection_interval":[1.0,2.0],"injection_interval":[2.000002,3.0],},}'
        parsed = _parse_pinned_pair_json(raw, hashlib.sha256(raw).hexdigest(), 2, 1)
        with patch.object(ev, "parse_can_mirgu_metadata", return_value=parsed):
            records = ev.tick_intervals(raw)
        events = ev.union_events(records["fixture"], 0)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["onset_tick"], 1_000_000)
        self.assertEqual(events[0]["end_tick"], 3_000_001)
        self.assertEqual([item["occurrence_index"] for item in events[0]["interval_occurrences"]], [1, 2])
        self.assertEqual(events[0]["interval_occurrences"][1]["original_start_tick"], 2_000_002)

    def test_invalid_metadata_precision_and_reversed_bounds_are_rejected(self):
        for bounds in ((Decimal("1.0000001"), Decimal("2")),
                       (Decimal("1.000002"), Decimal("1.000001"))):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                ev.union_events({"intervals": [("interval", *bounds)]}, 0)


class MirguExposureAcceptanceTests(unittest.TestCase):
    def test_existing_score_archive_is_verified_without_rewriting(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "scores.npz"
            expected = np.array([0.5, np.nan])
            ev.atomic_savez(path, score=expected, labels=np.array([0, 1], dtype=np.uint8))
            original = path.read_bytes()
            ev.atomic_savez(path, score=expected, labels=np.array([0, 1], dtype=np.uint8))
            self.assertEqual(path.read_bytes(), original)
            with self.assertRaisesRegex(ValueError, "differs from recomputed evidence"):
                ev.atomic_savez(path, score=np.array([0.9, np.nan]), labels=np.array([0, 1], dtype=np.uint8))
            self.assertEqual(path.read_bytes(), original)
            with self.assertRaisesRegex(ValueError, "schema changed"):
                ev.atomic_savez(path, scores=expected)
            self.assertEqual(path.read_bytes(), original)

    def test_touching_supports_merge_and_finite_full_support_stay_distinct(self):
        ticks = np.arange(100, dtype=np.int64) * 100_000
        result = ev.capture_interval_metrics(
            np.array([True, True]), [], np.array([False, False]), ticks,
            np.array([True, True]), np.array([0, 32]), np.array([64, 96]),
            full_mask=np.array([False, True]),
        )
        self.assertEqual(result["false_alert_episodes"], 1)
        self.assertAlmostEqual(result["retrospective_occupancy"], 1.0)
        self.assertAlmostEqual(result["observed_exposure_s"], 9.9)
        self.assertAlmostEqual(result["complete_non_gap_window_support_s"], 9.5)
        self.assertAlmostEqual(result["finite_non_gap_window_support_s"], 9.5)
        self.assertAlmostEqual(result["fully_covered_window_support_s"], 6.3)
        self.assertAlmostEqual(result["exposure_without_complete_non_gap_support_s"], 0.4)

    def test_gap_crossing_flags_are_excluded_from_occupancy_but_counted(self):
        ticks = np.arange(100, dtype=np.int64) * 100_000
        result = ev.capture_interval_metrics(np.array([True, True]), [], np.array([True, False]), ticks,
            np.array([True, True]), np.array([0, 32]), np.array([64, 96]))
        self.assertEqual(result["gap_crossing_flagged_windows"], 1)
        self.assertAlmostEqual(result["flagged_non_gap_window_support_s"], 6.3)

    def test_zero_span_window_is_one_point_episode_with_zero_occupancy_denominator(self):
        result = ev.capture_interval_metrics(np.array([True]), [], np.array([False]),
            np.zeros(64, dtype=np.int64), np.array([True]), np.array([0]), np.array([64]))
        self.assertEqual(result["false_alert_episodes"], 1)
        self.assertEqual(result["zero_duration_non_gap_windows"], 1)
        self.assertEqual(result["flagged_non_gap_window_support_s"], 0.0)
        self.assertIsNone(result["retrospective_occupancy"])
        self.assertIsNone(result["false_alert_episodes_per_recorded_hour"])


if __name__ == "__main__":
    unittest.main()
