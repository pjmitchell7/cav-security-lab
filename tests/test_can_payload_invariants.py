"""Invented fixtures only: no capture discovery, real outcomes, or training."""

import ast
import copy
import json
from pathlib import Path
import unittest
from unittest import mock

import numpy as np

from cavlab import can_payload_invariants as invariants
from cavlab.can_payload_invariants import (
    FLAG_ELIGIBLE, FLAG_EXCLUDED_ID, FLAG_UNKNOWN_ID, FLAG_UNSEEN_ID_DLC,
    FLAG_LOW_SUPPORT, FLAG_NO_ACTIVE_PAYLOAD, FLAG_NO_INVARIANTS,
    FRAME_SCORE_DTYPE, fit_payload_profile, score_payload_capture,
)


FRAME = np.dtype([
    ("timestamp", "f8"), ("can_id", "u4"), ("dlc", "u1"),
    ("payload", "u1", (8,)), ("label", "u1"),
    ("dt_bus", "f4"), ("dt_id", "f4"),
])


def capture(rows, *, labels=None):
    result = np.zeros(len(rows), dtype=FRAME)
    for index, (can_id, dlc, payload) in enumerate(rows):
        result["timestamp"][index] = index / 10
        result["can_id"][index] = can_id
        result["dlc"][index] = dlc
        result["payload"][index, :len(payload)] = payload
        result["label"][index] = 0 if labels is None else labels[index]
    return result


def constant(can_id=256, dlc=1, byte=0, count=100):
    return capture([(can_id, dlc, [byte] * dlc)] * count)


def has_flag(record, flag):
    return bool(int(record["flags"]) & flag)


class OpaqueExtraFields(np.ndarray):
    """Fail immediately if production code reads truth or derived timing."""

    def __getitem__(self, key):
        if isinstance(key, str) and key in {"label", "dt_bus", "dt_id"}:
            raise AssertionError(f"read forbidden field {key}")
        return super().__getitem__(key)


class PayloadInvariantTests(unittest.TestCase):
    def assertSameScores(self, left, right):
        self.assertEqual(left["windows"], right["windows"])
        for field in FRAME_SCORE_DTYPE.names:
            np.testing.assert_array_equal(left["frame_scores"][field], right["frame_scores"][field])

    def test_default_floor_and_exact_active_mask(self):
        fit = constant(count=99)
        ninety_nine = fit_payload_profile([fit])
        self.assertEqual(ninety_nine["minimum_frames"], 100)
        self.assertFalse(ninety_nine["groups"]["256:1"]["supported"])
        hundred = fit_payload_profile([constant(count=100)])
        row = hundred["groups"]["256:1"]
        self.assertEqual(row["fit_frame_count"], 100)
        self.assertEqual(row["capture_count"], 1)
        self.assertEqual(row["stable_mask"], [255, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(row["stable_value"], [0] * 8)
        self.assertEqual(row["stable_bit_count"], 8)
        self.assertTrue(row["supported"])

    def test_fit_uses_all_rows_and_ignores_labels(self):
        fit = capture([(256, 2, [0xAA, 0x55]), (256, 2, [0xAB, 0x55])], labels=[0, 1])
        changed = fit.copy()
        changed["label"] ^= 1
        changed["dt_bus"] = np.nan
        changed["dt_id"] = np.inf
        profile = fit_payload_profile([fit], minimum_frames=2)
        self.assertEqual(profile, fit_payload_profile([changed], minimum_frames=2))
        self.assertEqual(profile, fit_payload_profile([changed.view(OpaqueExtraFields)], minimum_frames=2))
        row = profile["groups"]["256:2"]
        self.assertEqual(row["stable_mask"], [0xFE, 0xFF, 0, 0, 0, 0, 0, 0])
        self.assertEqual(row["stable_value"], [0xAA, 0x55, 0, 0, 0, 0, 0, 0])
        self.assertEqual(row["stable_bit_count"], 15)

    def test_stable_bit_edits_have_exact_byte_and_bit_evidence(self):
        profile = fit_payload_profile([
            capture([(256, 2, [0xAA, 0x55]), (256, 2, [0xAB, 0x55])])
        ], minimum_frames=2)
        scored = score_payload_capture(capture([(256, 2, [0x2A, 0x51])]), profile)
        frame = scored["frame_scores"][0]
        self.assertTrue(has_flag(frame, FLAG_ELIGIBLE))
        self.assertEqual(int(frame["stable_bit_count"]), 15)
        self.assertEqual(int(frame["violating_bit_count"]), 2)
        self.assertAlmostEqual(float(frame["score"]), 2 / 15)
        np.testing.assert_array_equal(frame["violated_mask"], [0x80, 4, 0, 0, 0, 0, 0, 0])

    def test_variable_bit_edits_are_missed_by_design(self):
        profile = fit_payload_profile([
            capture([(256, 1, [0xAA]), (256, 1, [0xAB])])
        ], minimum_frames=2)
        frames = score_payload_capture(capture([(256, 1, [0xAB])]), profile)["frame_scores"]
        self.assertTrue(has_flag(frames[0], FLAG_ELIGIBLE))
        self.assertEqual(float(frames[0]["score"]), 0)
        self.assertEqual(int(frames[0]["violating_bit_count"]), 0)
        np.testing.assert_array_equal(frames[0]["violated_mask"], [0] * 8)

    def test_all_eight_bytes_and_64_bits_are_counted(self):
        profile = fit_payload_profile([constant(dlc=8, count=1)], minimum_frames=1)
        frame = score_payload_capture(constant(dlc=8, byte=255, count=1), profile)["frame_scores"][0]
        self.assertEqual(int(frame["stable_bit_count"]), 64)
        self.assertEqual(int(frame["violating_bit_count"]), 64)
        self.assertEqual(float(frame["score"]), 1)
        np.testing.assert_array_equal(frame["violated_mask"], [255] * 8)

    def test_padding_does_not_fit_or_score(self):
        fit = capture([(256, 1, [0x5A, 0]), (256, 1, [0x5A, 255])])
        profile = fit_payload_profile([fit], minimum_frames=2)
        self.assertEqual(profile["groups"]["256:1"]["stable_mask"], [255] + [0] * 7)
        first = score_payload_capture(capture([(256, 1, [0x5A] + [255] * 7)]), profile)
        second = score_payload_capture(capture([(256, 1, [0x5A] + [0] * 7)]), profile)
        self.assertSameScores(first, second)
        self.assertEqual(float(first["frame_scores"][0]["score"]), 0)

    def test_zero_dlc_and_no_invariants_are_explicitly_unavailable(self):
        profile = fit_payload_profile([
            capture([(256, 0, [255] * 8), (256, 0, [0] * 8),
                     (257, 1, [0]), (257, 1, [255])])
        ], minimum_frames=2)
        self.assertEqual(profile["groups"]["256:0"]["stable_mask"], [0] * 8)
        scored = score_payload_capture(capture([(256, 0, [88] * 8), (257, 1, [47])]), profile)
        frames = scored["frame_scores"]
        self.assertEqual(int(frames[0]["flags"]), FLAG_NO_ACTIVE_PAYLOAD)
        self.assertEqual(int(frames[1]["flags"]), FLAG_NO_INVARIANTS)
        self.assertTrue(np.isnan(frames["score"]).all())
        self.assertFalse(profile["groups"]["256:0"]["supported"])
        self.assertFalse(profile["groups"]["257:1"]["supported"])

    def test_low_support_preserves_mask_but_does_not_score(self):
        profile = fit_payload_profile([constant(count=2)], minimum_frames=3)
        frame = score_payload_capture(constant(byte=255, count=1), profile)["frame_scores"][0]
        self.assertEqual(int(frame["flags"]), FLAG_LOW_SUPPORT)
        self.assertEqual(int(frame["stable_bit_count"]), 8)
        self.assertEqual(int(frame["violating_bit_count"]), 0)
        self.assertTrue(np.isnan(frame["score"]))

    def test_groups_do_not_share_masks_and_first_frame_scores(self):
        profile = fit_payload_profile([
            capture([(256, 1, [0]), (256, 2, [255, 255])])
        ], minimum_frames=1)
        frames = score_payload_capture(capture([(256, 2, [255, 255]), (256, 1, [0])]), profile)["frame_scores"]
        np.testing.assert_array_equal(frames["flags"], [FLAG_ELIGIBLE] * 2)
        np.testing.assert_array_equal(frames["score"], [0, 0])
        np.testing.assert_array_equal(frames["stable_bit_count"], [16, 8])

    def test_unknown_id_and_unseen_dlc_never_inherit_mask(self):
        profile = fit_payload_profile([constant(count=1)], minimum_frames=1)
        frames = score_payload_capture(capture([(257, 1, [0]), (256, 2, [0, 0])]), profile)["frame_scores"]
        self.assertEqual(int(frames[0]["flags"]), FLAG_UNKNOWN_ID)
        self.assertEqual(int(frames[1]["flags"]), FLAG_UNSEEN_ID_DLC)
        self.assertTrue(np.isnan(frames["score"]).all())
        np.testing.assert_array_equal(frames["stable_bit_count"], [0, 0])
        np.testing.assert_array_equal(frames["violated_mask"], np.zeros((2, 8), dtype=np.uint8))

    def test_exclusion_is_explicit_and_source_specific(self):
        fit = constant(can_id=4095, count=2)
        excluded = fit_payload_profile([fit], minimum_frames=1, excluded_ids={4095: " source_filler "})
        included = fit_payload_profile([fit], minimum_frames=1)
        self.assertEqual(excluded["excluded_ids"], {"4095": "source_filler"})
        excluded_row = excluded["groups"]["4095:1"]
        self.assertEqual(excluded_row["fit_frame_count"], 2)
        self.assertEqual(excluded_row["capture_count"], 1)
        self.assertEqual(excluded_row["stable_mask"], [0] * 8)
        self.assertFalse(excluded_row["supported"])
        self.assertTrue(included["groups"]["4095:1"]["supported"])
        frames = score_payload_capture(capture([(4095, 1, [255]), (4095, 3, [1, 2, 3])]), excluded)["frame_scores"]
        np.testing.assert_array_equal(frames["flags"], [FLAG_EXCLUDED_ID] * 2)
        self.assertTrue(np.isnan(frames["score"]).all())

    def test_exclusion_can_precede_unobserved_id(self):
        profile = fit_payload_profile([constant(count=1)], minimum_frames=1,
                                      excluded_ids={4095: "source_filler"})
        frame = score_payload_capture(constant(can_id=4095, count=1), profile)["frame_scores"][0]
        self.assertEqual(int(frame["flags"]), FLAG_EXCLUDED_ID)

    def test_scoring_label_isolation_determinism_and_no_input_mutation(self):
        profile = fit_payload_profile([constant(count=2)], minimum_frames=2)
        frames = constant(byte=1, count=96)
        snapshot = frames.copy()
        frames.flags.writeable = False
        original = score_payload_capture(frames, profile)
        self.assertSameScores(original, score_payload_capture(frames, profile))
        np.testing.assert_array_equal(frames, snapshot)
        changed = snapshot.copy()
        changed["label"] = 1
        changed["dt_bus"] = np.nan
        changed["dt_id"] = np.inf
        self.assertSameScores(original, score_payload_capture(changed.view(OpaqueExtraFields), profile))
        self.assertEqual(original["frame_scores"].dtype, FRAME_SCORE_DTYPE)

    def test_chunks_and_capture_order_have_identical_fit_and_distinct_capture_count(self):
        first = capture([(256, 2, [0xAA, 0x55]), (257, 1, [0]), (256, 2, [0xAB, 0x55])])
        second = capture([(256, 2, [0xA8, 0x55]), (257, 1, [255])])
        expected = fit_payload_profile([first, second], minimum_frames=3, chunk_size=1)
        for chunk_size in [2, 3, 1000]:
            self.assertEqual(expected, fit_payload_profile(iter([first, second]),
                                                          minimum_frames=3, chunk_size=chunk_size))
        self.assertEqual(expected, fit_payload_profile([second, first], minimum_frames=3))
        row = expected["groups"]["256:2"]
        self.assertEqual(row["fit_frame_count"], 3)
        self.assertEqual(row["capture_count"], 2)
        self.assertEqual(row["stable_mask"][0], 0xFC)
        self.assertEqual(row["stable_value"][0], 0xA8)
        self.assertFalse(expected["groups"]["257:1"]["supported"])

    def test_windows_have_frozen_alignment_tied_ids_and_coverage(self):
        profile = fit_payload_profile([capture([(256, 1, [0]), (257, 1, [0])])], minimum_frames=1)
        scored_rows = [(256 if index % 2 else 257, 1, [1]) for index in range(96)]
        scored_rows[10] = (999, 1, [1])
        result = score_payload_capture(capture(scored_rows), profile)
        self.assertEqual(len(result["windows"]), 2)
        first, second = result["windows"]
        self.assertEqual((first["start_frame"], first["end_frame"]), (0, 64))
        self.assertEqual((second["start_frame"], second["end_frame"]), (32, 96))
        self.assertEqual((first["start_s"], first["end_s"]), (0.0, 6.3))
        self.assertEqual(first["score"], 1 / 8)
        self.assertEqual(first["max_ids"], [256, 257])
        self.assertEqual(first["eligible_arrival_count"], 63)
        self.assertEqual(first["unavailable_count"], 1)
        self.assertFalse(first["fully_covered"])
        self.assertEqual(first["reason_counts"]["unknown_id"], 1)
        self.assertEqual(second["eligible_arrival_count"], 64)
        self.assertTrue(second["fully_covered"])
        json.dumps(result["windows"], allow_nan=False)

    def test_all_unavailable_window_is_none_and_has_all_reason_counts(self):
        profile = fit_payload_profile([constant(count=1)], minimum_frames=1)
        scored = score_payload_capture(constant(can_id=999, count=64), profile)
        window = scored["windows"][0]
        self.assertIsNone(window["score"])
        self.assertEqual(window["max_ids"], [])
        self.assertEqual(window["eligible_arrival_count"], 0)
        self.assertEqual(window["unavailable_count"], 64)
        self.assertFalse(window["fully_covered"])
        self.assertEqual(window["reason_counts"], {
            "excluded_id": 0, "unknown_id": 64, "unseen_id_dlc": 0,
            "low_support": 0, "no_active_payload": 0, "no_invariants": 0,
        })

    def test_gap_window_retains_finite_maximum_but_is_not_fully_covered(self):
        fit = constant(count=1)
        profile = fit_payload_profile([fit], minimum_frames=1)
        self.assertEqual(profile["max_source_gap_s"], 1.0)
        frames = constant(byte=1, count=96)
        frames["timestamp"] = np.arange(96)
        frames["timestamp"][32:] += 1
        result = score_payload_capture(frames, profile)
        first, second = result["windows"]
        self.assertEqual(first["eligible_arrival_count"], 64)
        self.assertEqual(first["unavailable_count"], 0)
        self.assertEqual(first["source_gap_count"], 1)
        self.assertTrue(first["crosses_source_gap"])
        self.assertFalse(first["fully_covered"])
        self.assertEqual(first["score"], 1 / 8)
        self.assertEqual(second["source_gap_count"], 0)
        self.assertFalse(second["crosses_source_gap"])
        self.assertTrue(second["fully_covered"])
        self.assertEqual(second["score"], 1 / 8)
        np.testing.assert_array_equal(result["frame_scores"]["flags"], [FLAG_ELIGIBLE] * 96)
        np.testing.assert_array_equal(result["frame_scores"]["score"], [1 / 8] * 96)

    def test_integer_timestamp_gaps_remain_exact_near_uint64_limit(self):
        frames = np.zeros(64, dtype=[("timestamp", "u8"), ("can_id", "u4"),
                                     ("dlc", "u1"), ("payload", "u1", (8,))])
        frames["timestamp"] = np.uint64(2 ** 63) + np.arange(64, dtype=np.uint64)
        frames["can_id"] = 256
        frames["dlc"] = 1
        profile = fit_payload_profile([frames], minimum_frames=1)
        result = score_payload_capture(frames, profile)
        self.assertEqual(result["windows"][0]["source_gap_count"], 0)
        self.assertTrue(result["windows"][0]["fully_covered"])
        frames["timestamp"][32:] += np.uint64(1)
        result = score_payload_capture(frames, profile)
        self.assertEqual(result["windows"][0]["source_gap_count"], 1)
        self.assertFalse(result["windows"][0]["fully_covered"])
        self.assertEqual(result["windows"][0]["score"], 0)

    def test_empty_and_short_capture_no_partial_windows(self):
        profile = fit_payload_profile([])
        result = score_payload_capture(capture([]), profile)
        self.assertEqual(len(result["frame_scores"]), 0)
        self.assertEqual(result["windows"], [])
        self.assertEqual(profile["groups"], {})
        result = score_payload_capture(constant(count=63), fit_payload_profile([constant()]))
        self.assertEqual(result["windows"], [])

    def test_profile_json_roundtrip(self):
        profile = fit_payload_profile([constant()], excluded_ids={4095: "source_filler"})
        roundtrip = json.loads(json.dumps(profile, allow_nan=False))
        self.assertEqual(profile, roundtrip)
        self.assertSameScores(score_payload_capture(constant(byte=3, count=64), profile),
                              score_payload_capture(constant(byte=3, count=64), roundtrip))

    def test_malformed_profile_is_refused_before_scoring(self):
        good = fit_payload_profile([constant(count=1)], minimum_frames=1)
        variants = []
        for field, value in [("schema_version", True), ("schema_version", 2),
                             ("minimum_frames", False), ("minimum_frames", 0),
                             ("max_source_gap_s", True), ("max_source_gap_s", 0.5),
                             ("max_source_gap_s", float("nan")),
                             ("max_source_gap_s", 10 ** 1000),
                             ("groups", []), ("excluded_ids", []),
                             ("excluded_ids", {"0256": "bad"}),
                             ("excluded_ids", {"536870912": "bad"}),
                             ("excluded_ids", {"256": " "})]:
            variant = copy.deepcopy(good)
            variant[field] = value
            variants.append(variant)
        variant = copy.deepcopy(good)
        variant["extra"] = "unrecognized"
        variants.append(variant)
        for key in ["0256:1", "256:01", "256:9", "-1:1", "536870912:1", "256", "256:1:0", 256]:
            variant = copy.deepcopy(good)
            variant["groups"][key] = variant["groups"].pop("256:1")
            variants.append(variant)
        for field, value in [("fit_frame_count", 0), ("fit_frame_count", True),
                             ("capture_count", 0), ("capture_count", 2),
                             ("stable_mask", [255] * 7), ("stable_mask", [256] + [0] * 7),
                             ("stable_mask", [True] + [0] * 7),
                             ("stable_mask", [255, 1] + [0] * 6),
                             ("stable_value", [0, 1] + [0] * 6),
                             ("stable_bit_count", 7), ("stable_bit_count", 65),
                             ("supported", 1), ("supported", False)]:
            variant = copy.deepcopy(good)
            variant["groups"]["256:1"][field] = value
            variants.append(variant)
        variant = copy.deepcopy(good)
        variant["groups"]["256:1"]["extra"] = None
        variants.append(variant)
        variant = copy.deepcopy(good)
        variant["excluded_ids"] = {"256": "excluded"}
        variants.append(variant)
        variant = copy.deepcopy(good)
        variant["groups"]["256:1"]["stable_mask"][0] = 254
        variant["groups"]["256:1"]["stable_bit_count"] = 7
        variant["groups"]["256:1"]["stable_value"][0] = 1
        variants.append(variant)
        for index, variant in enumerate(variants):
            with self.subTest(index=index), self.assertRaises(ValueError):
                score_payload_capture(constant(count=1), variant)

    def test_malformed_capture_and_timestamp_chunk_boundary_refused(self):
        good = constant(count=3)
        variants = [np.zeros((1, 1), dtype=FRAME), np.zeros(1, dtype=[("timestamp", "f8")])]
        for field, value in [("timestamp", np.nan), ("timestamp", np.inf),
                             ("can_id", 0x20000000), ("dlc", 9)]:
            variant = good.copy()
            variant[field][1] = value
            variants.append(variant)
        variant = good.copy()
        variant["timestamp"][2] = 0
        variants.append(variant)
        for dtype in [
            [("timestamp", "f8"), ("can_id", "f8"), ("dlc", "u1"), ("payload", "u1", (8,))],
            [("timestamp", "f8"), ("can_id", "u4"), ("dlc", "?"), ("payload", "u1", (8,))],
            [("timestamp", "?"), ("can_id", "u4"), ("dlc", "u1"), ("payload", "u1", (8,))],
            [("timestamp", "f8"), ("can_id", "u4"), ("dlc", "u1"), ("payload", "i1", (8,))],
            [("timestamp", "f8"), ("can_id", "u4"), ("dlc", "u1"), ("payload", "u1", (7,))],
        ]:
            variants.append(np.zeros(1, dtype=dtype))
        signed = np.zeros(1, dtype=[("timestamp", "f8"), ("can_id", "i8"),
                                   ("dlc", "i8"), ("payload", "u1", (8,))])
        signed["can_id"] = -1
        variants.append(signed)
        signed_dlc = signed.copy()
        signed_dlc["can_id"] = 1
        signed_dlc["dlc"] = -1
        variants.append(signed_dlc)
        profile = fit_payload_profile([good], minimum_frames=1)
        for index, variant in enumerate(variants):
            with self.subTest(index=index):
                with self.assertRaises(ValueError):
                    fit_payload_profile([variant], minimum_frames=1, chunk_size=2)
                with self.assertRaises(ValueError):
                    score_payload_capture(variant, profile)

    def test_large_integer_timestamp_decrease_is_not_hidden_by_rounding(self):
        frames = np.zeros(2, dtype=[("timestamp", "u8"), ("can_id", "u4"),
                                    ("dlc", "u1"), ("payload", "u1", (8,))])
        frames["timestamp"] = [2 ** 63 + 1, 2 ** 63]
        with self.assertRaises(ValueError):
            fit_payload_profile([frames], minimum_frames=1, chunk_size=1)

    def test_uint32_frame_count_guard_and_settings(self):
        good = constant(count=3)
        profile = fit_payload_profile([good], minimum_frames=1)
        with mock.patch.object(invariants, "MAX_FRAME_COUNT", 2):
            with self.assertRaises(ValueError):
                fit_payload_profile([good])
            with self.assertRaises(ValueError):
                score_payload_capture(good, profile)
        for value in [0, -1, True, 1.5, "1"]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    fit_payload_profile([good], minimum_frames=value)
                with self.assertRaises(ValueError):
                    fit_payload_profile([good], chunk_size=value)
                with self.assertRaises(ValueError):
                    score_payload_capture(good, profile, window_size=value)
                with self.assertRaises(ValueError):
                    score_payload_capture(good, profile, hop_size=value)
        with self.assertRaises(ValueError):
            score_payload_capture(good, profile, window_size=1, hop_size=2)
        for exclusions in [[], {True: "bad"}, {"256": "bad"}, {-1: "bad"}, {256: ""}]:
            with self.subTest(exclusions=exclusions), self.assertRaises(ValueError):
                fit_payload_profile([good], excluded_ids=exclusions)

    def test_full_module_source_purity_and_no_runtime_file_access(self):
        source = Path(invariants.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module)
        self.assertLessEqual(imported, {"__future__", "collections.abc", "typing", "numpy"})
        self.assertNotIn("can_data", source)
        self.assertNotIn("np.load", source)
        self.assertNotIn("read_text", source)
        self.assertNotIn("write_text", source)
        frames = constant(count=64).view(OpaqueExtraFields)
        frames.flags.writeable = False
        with mock.patch("builtins.open", side_effect=AssertionError("file access forbidden")):
            profile = fit_payload_profile([frames], minimum_frames=1, chunk_size=2)
            result = score_payload_capture(frames, profile)
        self.assertEqual(result["windows"][0]["score"], 0)


if __name__ == "__main__":
    unittest.main()
