"""Invented-array fixtures for native timing replay; no capture data or fitting."""

from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import json
import unittest

import numpy as np

from cavlab import can_timing_baseline as baseline
from cavlab.can_timing_adapter import (
    FLAG_CAPTURE_START, FLAG_ELIGIBLE, FLAG_FIRST_OBSERVATION,
    FLAG_GAP_RESET_FIRST, FLAG_SEMANTICALLY_EXCLUDED_ID, FLAG_TIMESTAMP_TIE,
    FLAG_UNSUPPORTED_ID, NativeTimingAssembler, TimingObservedFrame,
    score_timing_window, serialize_window, validate_timing_window,
)
from cavlab.can_windowing import AssemblyResult, Frame, ObservedFrame


def profile(references=None, *, gap=1.0, excluded=(), minimum=2):
    references = {1: 0.1} if references is None else references
    return {
        "schema_version": 1,
        "minimum_intervals": minimum,
        "max_source_gap_s": gap,
        "timestamp_representation": "float_seconds",
        "ticks_per_second": None,
        "excluded_ids": {str(can_id): "fixture semantic exclusion" for can_id in excluded},
        "ids": {str(can_id): {
            "interval_count": minimum,
            "median_interval_s": median,
            "supported": median > 0 and can_id not in excluded,
        } for can_id, median in references.items()},
    }


def capture(rows, labels=None):
    result = np.zeros(len(rows), dtype=[("timestamp", "f8"), ("can_id", "u4"), ("label", "u1")])
    for index, (timestamp, can_id) in enumerate(rows):
        result[index] = timestamp, can_id, 0 if labels is None else labels[index]
    return result


def assemble(rows, fitted=None, *, max_id_history=4096):
    fitted = profile() if fitted is None else fitted
    assembler = NativeTimingAssembler(fitted, max_id_history)
    observations, opportunities = [], []
    for row, (timestamp, can_id) in enumerate(rows):
        result = assembler.ingest(Frame(timestamp, can_id, 2, bytes([0, 255])), row)
        observations.append(result.observed)
        if result.window is not None:
            opportunities.append(result)
    return assembler, observations, opportunities


def regular_rows(count=64, can_id=1):
    return [(index * 0.01, can_id) for index in range(count)]


class NativeTimingAssemblerTests(unittest.TestCase):
    def assert_parity(self, rows, fitted):
        assembler, observed, opportunities = assemble(rows, fitted)
        expected = baseline.score_capture(capture(rows), fitted)
        self.assertEqual([f.flags for f in observed], expected["frame_scores"]["flags"].tolist())
        expected_intervals = np.nan_to_num(expected["frame_scores"]["interval_s"], nan=0.0)
        np.testing.assert_array_equal([f.dt_id for f in observed], expected_intervals)
        self.assertEqual(len(opportunities), len(expected["windows"]))
        for actual, wanted in zip(opportunities, expected["windows"]):
            self.assertIsInstance(actual, AssemblyResult)
            self.assertEqual((actual.first_row, actual.after_last_row), (wanted["start_frame"], wanted["end_frame"]))
            comparison = {key: value for key, value in wanted.items()
                          if key not in {"start_frame", "end_frame", "start_s", "end_s"}}
            self.assertEqual(score_timing_window(actual.window, fitted), comparison)
            self.assertEqual(score_timing_window(serialize_window(actual.window), fitted), comparison)
        return assembler, observed, opportunities

    def test_observation_is_frozen_compatible_subclass(self):
        _, observed, _ = assemble(regular_rows(1))
        self.assertIsInstance(observed[0], ObservedFrame)
        self.assertIsInstance(observed[0], Frame)
        with self.assertRaises(FrozenInstanceError):
            observed[0].flags = 0

    def test_native_64_32_windows_are_anchored_to_row_zero(self):
        assembler, _, windows = self.assert_parity(regular_rows(159), profile())
        self.assertEqual([(w.first_row, w.after_last_row) for w in windows], [(0, 64), (32, 96), (64, 128)])
        self.assertEqual(len(assembler.window), 64)
        self.assertEqual(assembler.counts["accepted"], 159)

    def test_source_gap_retains_native_windows_and_bus_delta(self):
        rows = [(i * 0.01 + (4.0 if i >= 47 else 0.0), 1 if i % 2 else 2) for i in range(128)]
        assembler, observed, windows = self.assert_parity(rows, profile({1: 0.1, 2: 0.2}))
        self.assertEqual([(w.first_row, w.after_last_row) for w in windows], [(0, 64), (32, 96), (64, 128)])
        self.assertTrue(observed[47].gap_before)
        self.assertEqual(observed[47].dt_bus, rows[47][0] - rows[46][0])
        self.assertEqual(observed[47].dt_id, 0.0)
        self.assertTrue(observed[48].flags & FLAG_FIRST_OBSERVATION)
        self.assertFalse(observed[48].flags & FLAG_GAP_RESET_FIRST)
        self.assertEqual(assembler.epoch, 1)
        self.assertEqual(assembler.counts["gaps"], 1)

    def test_gap_on_scoring_row_still_emits_window(self):
        rows = [(i * 0.01 + (3.0 if i >= 63 else 0.0), 1) for i in range(64)]
        _, _, windows = self.assert_parity(rows, profile())
        self.assertTrue(windows[0].reset)
        self.assertEqual(windows[0].reason, "source_gap_reset")
        self.assertEqual(len(windows[0].window), 64)

    def test_gap_at_first_window_row_is_not_a_crossing(self):
        rows = [(i * 0.01 + (3.0 if i >= 32 else 0.0), 1) for i in range(96)]
        _, _, windows = self.assert_parity(rows, profile())
        scored = score_timing_window(windows[1].window, profile())
        self.assertEqual(scored["gap_reset_first_count"], 1)
        self.assertEqual(scored["source_gap_count"], 0)
        self.assertFalse(scored["crosses_source_gap"])
        self.assertFalse(scored["fully_covered"])

    def test_first_observation_and_measured_zero_tie_are_distinct(self):
        rows = [(0.0, 1), (0.0, 1)] + [(i * 0.01, 1) for i in range(2, 64)]
        _, observations, windows = self.assert_parity(rows, profile())
        self.assertEqual(observations[0].dt_id, observations[1].dt_id)
        self.assertTrue(observations[0].flags & FLAG_FIRST_OBSERVATION)
        self.assertFalse(observations[0].flags & FLAG_TIMESTAMP_TIE)
        self.assertFalse(observations[0].flags & FLAG_ELIGIBLE)
        self.assertTrue(observations[1].flags & FLAG_TIMESTAMP_TIE)
        self.assertTrue(observations[1].flags & FLAG_ELIGIBLE)
        self.assertEqual(score_timing_window(windows[0].window, profile())["score"], 1.0)

    def test_equal_source_time_different_ids_is_not_a_same_id_tie(self):
        rows = [(0.0, 1), (0.0, 2)] + [(i * 0.01, 1 if i % 2 else 2) for i in range(2, 64)]
        _, observations, _ = self.assert_parity(rows, profile({1: 0.1, 2: 0.1}))
        self.assertEqual(observations[1].dt_bus, 0.0)
        self.assertTrue(observations[1].flags & FLAG_FIRST_OBSERVATION)
        self.assertFalse(observations[1].flags & FLAG_TIMESTAMP_TIE)

    def test_unknown_unsupported_and_excluded_ids_keep_rows(self):
        fitted = profile({1: 0.1, 2: 0.0, 3: 0.2}, excluded=(3,))
        rows = [(i * 0.01, [1, 2, 3, 99][i % 4]) for i in range(64)]
        assembler, observed, windows = self.assert_parity(rows, fitted)
        scored = score_timing_window(windows[0].window, fitted)
        self.assertEqual(assembler.history_size, 4)
        self.assertEqual(scored["unsupported_id_count"], 32)
        self.assertEqual(scored["semantically_excluded_id_count"], 16)
        self.assertEqual(scored["identifiable_frame_count"], 48)
        self.assertEqual(scored["eligible_arrival_count"], 15)
        self.assertTrue(observed[2].flags & FLAG_SEMANTICALLY_EXCLUDED_ID)
        self.assertFalse(observed[2].flags & FLAG_UNSUPPORTED_ID)

    def test_all_unknown_window_returns_unavailable_score(self):
        _, _, windows = self.assert_parity(regular_rows(can_id=99), profile())
        scored = score_timing_window(windows[0].window, profile())
        self.assertIsNone(scored["score"])
        self.assertEqual(scored["max_ids"], [])
        self.assertEqual(scored["coverage_ratio"], 0.0)

    def test_all_first_observations_return_unavailable_score(self):
        fitted = profile({i: 0.1 for i in range(64)})
        _, _, windows = self.assert_parity([(i * 0.01, i) for i in range(64)], fitted)
        self.assertEqual(score_timing_window(windows[0].window, fitted)["first_observation_count"], 64)

    def test_all_excluded_window_has_zero_identifiable_frames(self):
        fitted = profile({1: 0.1}, excluded=(1,))
        _, _, windows = self.assert_parity(regular_rows(), fitted)
        scored = score_timing_window(windows[0].window, fitted)
        self.assertIsNone(scored["score"])
        self.assertEqual(scored["identifiable_frame_count"], 0)
        self.assertEqual(scored["unsupported_id_count"], 0)

    def test_predecessor_crosses_scoring_window_boundary(self):
        _, observations, windows = self.assert_parity(regular_rows(96), profile())
        first = windows[1].window[0]
        self.assertEqual(first, observations[32])
        self.assertFalse(first.flags & FLAG_FIRST_OBSERVATION)
        self.assertEqual(first.dt_id, observations[32].timestamp_s - observations[31].timestamp_s)
        self.assertTrue(score_timing_window(windows[1].window, profile())["fully_covered"])

    def test_long_id_interval_is_not_a_source_gap(self):
        rows = [(0.0, 2)] + [(i * 0.1, 1) for i in range(1, 70)] + [(7.0, 2)]
        _, observed, _ = self.assert_parity(rows, profile({1: 0.1, 2: 0.1}, gap=0.2))
        self.assertEqual(observed[-1].dt_id, 7.0)
        self.assertFalse(observed[-1].gap_before)
        self.assertTrue(observed[-1].flags & FLAG_ELIGIBLE)

    def test_label_attributes_are_never_read_or_serialized(self):
        class PoisonLabeledFrame(Frame):
            @property
            def label(self):
                raise AssertionError("label must never be read")
        assembler = NativeTimingAssembler(profile())
        for row, (timestamp, can_id) in enumerate(regular_rows()):
            result = assembler.ingest(PoisonLabeledFrame(timestamp, can_id, 0, ()), row)
        wire = serialize_window(result.window)
        self.assertTrue(all(len(row) == 8 for row in wire))
        baseline_a = baseline.score_capture(capture(regular_rows(), [0] * 64), profile())["windows"]
        baseline_b = baseline.score_capture(capture(regular_rows(), [1] * 64), profile())["windows"]
        self.assertEqual(baseline_a, baseline_b)

    def test_capacity_counts_all_ids_across_gaps_and_never_evicts(self):
        assembler = NativeTimingAssembler(profile(), max_id_history=2)
        assembler.ingest(Frame(0.0, 1, 0, ()), 0)
        assembler.ingest(Frame(2.0, 99, 0, ()), 1)
        with self.assertRaisesRegex(ValueError, "capacity_exhausted"):
            assembler.ingest(Frame(4.0, 100, 0, ()), 2)
        self.assertEqual(assembler.history_size, 2)
        self.assertEqual(assembler.epoch, 1)
        self.assertEqual(assembler.last_source, 2.0)
        self.assertEqual(len(assembler.window), 2)
        self.assertEqual(assembler.counts["history_exhaustions"], 1)
        self.assertEqual(assembler.counts["accepted"], 2)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            assembler.ingest(Frame(4.0, 1, 0, ()), 3)

    def test_invalid_capacity_is_rejected(self):
        for capacity in (True, 0, -1, 4097, 1.0):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                NativeTimingAssembler(profile(), capacity)

    def test_default_history_ceiling_is_4096_distinct_ids(self):
        assembler = NativeTimingAssembler(profile())
        for row in range(4096):
            assembler.ingest(Frame(row * 0.0001, row, 0, ()), row)
        self.assertEqual(assembler.history_size, 4096)
        with self.assertRaisesRegex(ValueError, "capacity_exhausted"):
            assembler.ingest(Frame(0.4096, 4096, 0, ()), 4096)
        self.assertEqual(assembler.history_size, 4096)
        self.assertEqual(assembler.counts["accepted"], 4096)

    def test_row_zero_and_contiguous_ordinals_are_required(self):
        assembler = NativeTimingAssembler(profile())
        for row in (1, True, -1, 0.0):
            with self.subTest(row=row), self.assertRaises(ValueError):
                assembler.ingest(Frame(0.0, 1, 0, ()), row)
        assembler.ingest(Frame(0.0, 1, 0, ()), 0)
        for row in (0, 2):
            with self.subTest(row=row), self.assertRaises(ValueError):
                assembler.ingest(Frame(0.1, 1, 0, ()), row)
        self.assertEqual(assembler.epoch, 0)
        self.assertEqual(len(assembler.window), 1)

    def test_malformed_frame_raises_and_does_not_rebaseline(self):
        invalid = [Frame(float("nan"), 1, 0, ()), Frame(float("inf"), 1, 0, ()),
                   Frame(True, 1, 0, ()), Frame(0.0, -1, 0, ()), Frame(0.0, 1, 9, ()),
                   Frame(0.0, 1, 1, ()), Frame(0.0, 1, 1, (256,)),
                   Frame(10 ** 1000, 1, 0, ()), {}]
        assembler = NativeTimingAssembler(profile())
        for frame in invalid:
            with self.subTest(frame=frame), self.assertRaises(ValueError):
                assembler.ingest(frame, 0)
        self.assertEqual(assembler.epoch, 0)
        self.assertEqual(assembler.counts["accepted"], 0)
        self.assertEqual(assembler.window, ())

    def test_timestamp_backstep_raises_without_clearing_history(self):
        assembler = NativeTimingAssembler(profile())
        assembler.ingest(Frame(1.0, 1, 0, ()), 0)
        with self.assertRaisesRegex(ValueError, "backward"):
            assembler.ingest(Frame(0.9, 1, 0, ()), 1)
        self.assertEqual(assembler.last_source, 1.0)
        self.assertEqual(assembler.epoch, 0)
        result = assembler.ingest(Frame(1.1, 1, 0, ()), 1)
        self.assertTrue(result.observed.flags & FLAG_ELIGIBLE)

    def test_bus_or_id_interval_overflow_raises(self):
        assembler = NativeTimingAssembler(profile(gap=1e308))
        assembler.ingest(Frame(-1e308, 1, 0, ()), 0)
        with self.assertRaisesRegex(ValueError, "overflow"):
            assembler.ingest(Frame(1e308, 1, 0, ()), 1)
        assembler.ingest(Frame(0.0, 2, 0, ()), 1)
        with self.assertRaisesRegex(ValueError, "overflow"):
            assembler.ingest(Frame(1e308, 1, 0, ()), 2)

    def test_new_capture_uses_a_new_first_observation(self):
        _, observed_a, _ = assemble(regular_rows(2))
        _, observed_b, _ = assemble(regular_rows(2))
        self.assertEqual(observed_a, observed_b)
        self.assertTrue(observed_b[0].flags & FLAG_CAPTURE_START)
        self.assertTrue(observed_b[0].flags & FLAG_FIRST_OBSERVATION)

    def test_score_restarts_or_skipped_windows_do_not_change_future_observations(self):
        rows = [(i * 0.01 + (3.0 if i >= 74 else 0.0), 1) for i in range(160)]
        _, observations, windows = self.assert_parity(rows, profile())
        expected = [score_timing_window(w.window, profile()) for w in windows]
        self.assertEqual(score_timing_window(windows[-1].window, profile()), expected[-1])
        self.assertEqual(score_timing_window(windows[0].window, profile()), expected[0])
        for actual, wanted in zip(windows[1:], expected[1:]):
            self.assertEqual(score_timing_window(json.loads(json.dumps(serialize_window(actual.window))), profile()), wanted)
        _, repeated, _ = assemble(rows)
        self.assertEqual(observations, repeated)

    def test_numpy_score_and_flags_exact_parity_for_irregular_epoch_seconds(self):
        rng = np.random.default_rng(27)
        timestamps = 1700000000.0 + np.cumsum(rng.choice([0.0, 0.001, 0.013, 0.031, 2.0], 257))
        ids = rng.choice([1, 2, 3, 77, 99], len(timestamps))
        fitted = profile({1: 0.017, 2: 0.049, 3: 0.0, 77: 0.5}, excluded=(77,))
        self.assert_parity([(float(t), int(i)) for t, i in zip(timestamps, ids)], fitted)

    def test_max_id_ties_are_unique_and_sorted(self):
        rows = [(0.0, 2), (0.0, 2), (0.0, 1), (0.0, 1)] + [(i * 0.01, 1) for i in range(4, 64)]
        fitted = profile({1: 0.1, 2: 0.1})
        _, _, windows = self.assert_parity(rows, fitted)
        self.assertEqual(score_timing_window(windows[0].window, fitted)["max_ids"], [1, 2])

    def test_source_gap_threshold_is_strict(self):
        rows = [(0.0, 1), (1.0, 1), (2.01, 1)]
        _, observed, _ = self.assert_parity(rows, profile(gap=1.0))
        self.assertFalse(observed[1].gap_before)
        self.assertTrue(observed[2].gap_before)


class TimingWindowValidationTests(unittest.TestCase):
    def setUp(self):
        self.fitted = profile()
        _, _, windows = assemble(regular_rows(), self.fitted)
        self.window = windows[0].window

    def test_wire_roundtrip_has_exact_bounded_schema(self):
        wire = serialize_window(self.window)
        self.assertEqual(validate_timing_window(wire, self.fitted), self.window)
        result = score_timing_window(wire, self.fitted)
        self.assertEqual(set(result), {
            "score", "max_ids", "eligible_arrival_count", "covered_frame_count",
            "first_observation_count", "unsupported_id_count", "semantically_excluded_id_count",
            "identifiable_frame_count", "gap_reset_first_count", "timestamp_tie_count",
            "source_gap_count", "crosses_source_gap", "fully_covered", "coverage_ratio",
        })
        for key, value in result.items():
            if key.endswith("count"):
                self.assertIs(type(value), int)
        self.assertIs(type(result["crosses_source_gap"]), bool)
        self.assertIs(type(result["fully_covered"]), bool)

    def test_shape_and_observation_type_are_rejected(self):
        for malformed in (self.window[:63], self.window + self.window[:1], None, {}, "x" * 64,
                          [ObservedFrame(0.0, 1, 0, (), 0.0, 0.0)] * 64):
            with self.subTest(malformed=type(malformed)), self.assertRaises(ValueError):
                validate_timing_window(malformed)
        wire = serialize_window(self.window)
        wire[0].append("label")
        with self.assertRaises(ValueError):
            validate_timing_window(wire)

    def test_invalid_wire_fields_and_masks_are_rejected(self):
        changes = [(0, float("nan")), (1, True), (2, 9), (3, [1]),
                   (4, -1.0), (5, float("inf")), (6, 128), (6, True), (7, 1)]
        for field, value in changes:
            wire = serialize_window(self.window)
            wire[0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                validate_timing_window(wire, self.fitted)

    def test_first_and_tie_mask_contradictions_are_rejected(self):
        mutations = [replace(self.window[0], dt_id=0.1),
                     replace(self.window[0], flags=self.window[0].flags | FLAG_ELIGIBLE),
                     replace(self.window[0], flags=self.window[0].flags | FLAG_TIMESTAMP_TIE)]
        for value in mutations:
            with self.subTest(flags=value.flags), self.assertRaises(ValueError):
                validate_timing_window((value,) + self.window[1:], self.fitted)
        wire = serialize_window(self.window)
        wire[1][6] |= FLAG_TIMESTAMP_TIE
        with self.assertRaises(ValueError):
            validate_timing_window(wire, self.fitted)

    def test_support_exclusion_and_eligibility_must_match_profile(self):
        replacements = [FLAG_UNSUPPORTED_ID, FLAG_SEMANTICALLY_EXCLUDED_ID, 0,
                        FLAG_UNSUPPORTED_ID | FLAG_SEMANTICALLY_EXCLUDED_ID]
        for flags in replacements:
            wire = serialize_window(self.window)
            wire[1][6] = flags
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                score_timing_window(wire, self.fitted)

    def test_gap_masks_and_profile_threshold_must_match(self):
        wire = serialize_window(self.window)
        wire[0][7] = True
        with self.assertRaises(ValueError):
            validate_timing_window(wire)
        wire[0][6] |= FLAG_GAP_RESET_FIRST
        wire[0][6] &= ~FLAG_CAPTURE_START
        with self.assertRaisesRegex(ValueError, "threshold"):
            validate_timing_window(wire, self.fitted)

    def test_local_bus_or_id_interval_tampering_is_rejected(self):
        for field in (4, 5):
            wire = serialize_window(self.window)
            wire[2][field] *= 2
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_timing_window(wire, self.fitted)

    def test_first_flag_cannot_hide_an_in_window_predecessor(self):
        wire = serialize_window(self.window)
        wire[1][5] = 0.0
        wire[1][6] = FLAG_FIRST_OBSERVATION
        with self.assertRaisesRegex(ValueError, "local predecessor"):
            validate_timing_window(wire, self.fitted)

    def test_capture_start_cannot_appear_inside_a_window(self):
        wire = serialize_window(self.window)
        wire[1][6] |= FLAG_CAPTURE_START
        with self.assertRaisesRegex(ValueError, "capture-start"):
            validate_timing_window(wire, self.fitted)

    def test_gap_clears_history_for_later_first_occurrences(self):
        rows = [(i * 0.01 + (3.0 if i >= 40 else 0.0), 1 if i % 2 else 2) for i in range(64)]
        fitted = profile({1: 0.1, 2: 0.1})
        _, _, windows = assemble(rows, fitted)
        wire = serialize_window(windows[0].window)
        wire[41][5] = 0.01
        wire[41][6] = FLAG_ELIGIBLE
        with self.assertRaisesRegex(ValueError, "missing predecessor"):
            validate_timing_window(wire, fitted)

    def test_short_interval_cannot_invent_a_hidden_local_predecessor(self):
        rows = [(i * 0.01, 1) for i in range(100)]
        rows[20] = (0.2, 2)
        rows[60] = (0.6, 2)
        fitted = profile({1: 0.1, 2: 0.1})
        _, _, windows = assemble(rows, fitted)
        wire = serialize_window(windows[1].window)
        wire[28][5] = 0.01
        with self.assertRaisesRegex(ValueError, "unreported predecessor"):
            validate_timing_window(wire, fitted)

    def test_integer_tick_profiles_are_explicitly_unsupported(self):
        fitted = deepcopy(self.fitted)
        fitted["timestamp_representation"] = "relative_integer_ticks"
        fitted["ticks_per_second"] = 1000000
        for operation in (lambda: NativeTimingAssembler(fitted),
                          lambda: score_timing_window(self.window, fitted)):
            with self.assertRaisesRegex(ValueError, "integer-tick"):
                operation()

    def test_profile_uses_baseline_canonical_validation(self):
        mutations = [("ids", {"01": self.fitted["ids"]["1"]}), ("ticks_per_second", 1000)]
        for key, value in mutations:
            fitted = deepcopy(self.fitted)
            fitted[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                NativeTimingAssembler(fitted)
        fitted = deepcopy(self.fitted)
        fitted["ids"]["1"]["supported"] = False
        with self.assertRaisesRegex(ValueError, "support flag"):
            score_timing_window(self.window, fitted)

    def test_assembler_keeps_validated_profile_independent_of_caller_mutation(self):
        fitted = profile()
        assembler = NativeTimingAssembler(fitted)
        fitted["ids"]["1"]["supported"] = False
        fitted["max_source_gap_s"] = 0.001
        assembler.ingest(Frame(0.0, 1, 0, ()), 0)
        result = assembler.ingest(Frame(0.01, 1, 0, ()), 1)
        self.assertTrue(result.observed.flags & FLAG_ELIGIBLE)
        self.assertFalse(result.observed.gap_before)


if __name__ == "__main__":
    unittest.main()
