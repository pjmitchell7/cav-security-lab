"""Invented-fixture acceptance for the pure synthetic transform contract."""

from __future__ import annotations

import unittest

import numpy as np

from cavlab.can_synthetic_mechanisms import (
    insert_messages, mutate_payload, paired_bounds, plan_event, select_targets,
)


FRAME = np.dtype([
    ("timestamp", "f8"), ("can_id", "u4"), ("dlc", "u1"),
    ("payload", "u1", (8,)), ("label", "u1"),
    ("dt_bus", "f4"), ("dt_id", "f4"),
])


def fixture(times=None, ids=None, *, count=161, dtype=FRAME):
    times = np.arange(count, dtype=np.float64) * 0.05 if times is None else np.asarray(times)
    frames = np.zeros(len(times), dtype=dtype)
    frames["timestamp"] = times
    frames["can_id"] = 1 if ids is None else ids
    frames["dlc"] = 8
    frames["payload"] = np.arange(8, dtype=np.uint8)
    frames["label"] = np.arange(len(times), dtype=np.uint64) % 251
    frames["dt_bus"] = 17.25
    frames["dt_id"] = 93.5
    return frames


def event(onset, end):
    return {"status": "planned", "onset_s": onset, "end_s": end,
            "duration_s": end - onset}


def profile():
    return {"ids": {
        "12": {"supported": True, "median_interval_s": 0.010, "interval_count": 200},
        "2": {"supported": True, "median_interval_s": 0.005, "interval_count": 200},
        "3": {"supported": True, "median_interval_s": 0.004, "interval_count": 900},
        "4": {"supported": False, "median_interval_s": None, "interval_count": 50},
        "5": {"supported": False, "median_interval_s": 0.020, "interval_count": 300},
        "4095": {"supported": True, "median_interval_s": 0.020, "interval_count": 1000},
        "9": {"supported": True, "median_interval_s": 0.030, "interval_count": 100},
    }, "excluded_ids": {"4095": "source filler"}}


class SelectionAndPlanAcceptance(unittest.TestCase):
    def test_targets_use_support_exclusion_floor_count_and_numeric_ties(self):
        self.assertEqual(select_targets(profile()), [
            {"target_id": 2, "median_interval_s": 0.005, "interval_count": 200},
            {"target_id": 12, "median_interval_s": 0.010, "interval_count": 200},
        ])
        self.assertEqual([row["target_id"] for row in select_targets(profile(), count=20)], [2, 12, 9])
        self.assertEqual(select_targets(profile(), count=0), [])
        self.assertEqual(select_targets(profile(), minimum_median_s=1.0), [])

    def test_plan_uses_elapsed_span_and_duration_caps(self):
        frames = fixture(100.0 + np.arange(301) * 0.05)
        planned = plan_event(frames)
        self.assertEqual(planned["status"], "planned")
        self.assertEqual((planned["onset_s"], planned["end_s"], planned["duration_s"]), (5.0, 7.0, 2.0))
        shifted = frames.copy()
        shifted["timestamp"] += 500.0
        self.assertEqual(planned, plan_event(shifted))
        short = plan_event(fixture(np.arange(21) * 0.05))
        self.assertAlmostEqual(short["duration_s"], 0.2)
        self.assertAlmostEqual(short["onset_s"], 1 / 3)

    def test_gap_overlap_is_unavailable_without_replanning(self):
        frames = fixture([0.0, 0.2, 0.4, 1.6, 1.8, 2.0])
        planned = plan_event(frames)
        self.assertEqual(planned["status"], "unavailable")
        self.assertEqual(planned["reason"], "source_gap_overlaps_event")
        self.assertAlmostEqual(planned["onset_s"], 2 / 3)
        result = insert_messages(frames, 1, 0.2, 2.0, planned)
        self.assertEqual(result["metadata"]["status"], "unavailable")
        self.assertEqual(result["frames"].tobytes(), frames.tobytes())
        self.assertFalse(result["synthetic"].any())

    def test_empty_zero_span_and_out_of_clip_plans_are_unavailable(self):
        for frames in (fixture([]), fixture([3.0]), fixture([3.0, 3.0])):
            self.assertEqual(plan_event(frames)["reason"], "clip_has_no_positive_span")
        self.assertEqual(plan_event(fixture(), onset_fraction=0.9)["reason"], "event_exceeds_clip")

    def test_labels_do_not_affect_plan(self):
        source = fixture()
        altered = source.copy()
        altered["label"] = 255
        self.assertEqual(plan_event(source), plan_event(altered))

    def test_malformed_profiles_and_plan_parameters_are_rejected(self):
        for kwargs in ({"count": -1}, {"count": True}, {"count": 1.5},
                       {"minimum_median_s": 0}, {"minimum_median_s": float("nan")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                select_targets(profile(), **kwargs)
        for bad in ({}, {"ids": []}, {"ids": {"01": {}}},
                    {"ids": {"1": {"interval_count": True, "supported": True,
                                     "median_interval_s": 0.1}}},
                    {"ids": {"1": {"interval_count": 100, "supported": "true",
                                     "median_interval_s": 0.1}}}):
            with self.subTest(profile=bad), self.assertRaises(ValueError):
                select_targets(bad)
        for kwargs in ({"onset_fraction": -0.1}, {"onset_fraction": 1},
                       {"duration_s": 0}, {"max_duration_fraction": 2}, {"gap_s": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                plan_event(fixture(), **kwargs)


class InsertionAcceptance(unittest.TestCase):
    def test_schedule_is_deterministic_and_independent_of_target_arrivals(self):
        frames = fixture(100.0 + np.arange(21) * 0.05)
        source_bytes = frames.tobytes()
        planned = event(0.2, 0.8)
        first = insert_messages(frames, 1, 0.2, 2.0, planned)
        second = insert_messages(frames, 1, 0.2, 2.0, planned)
        self.assertEqual(frames.tobytes(), source_bytes)
        self.assertEqual(first["metadata"], second["metadata"])
        for key in ("frames", "origins", "synthetic", "predecessor_injected"):
            self.assertEqual(first[key].tobytes(), second[key].tobytes())
        expected = 100.0 + 0.2 + (np.arange(6) + 0.5) * 0.1
        np.testing.assert_allclose(first["frames"]["timestamp"][first["synthetic"]], expected, rtol=0, atol=2e-14)
        sparse_target = frames.copy()
        sparse_target["can_id"][1::2] = 2
        sparse = insert_messages(sparse_target, 1, 0.2, 2.0, planned)
        np.testing.assert_array_equal(first["frames"]["timestamp"][first["synthetic"]],
                                      sparse["frames"]["timestamp"][sparse["synthetic"]])
        self.assertEqual(first["metadata"]["nominal_rate_hz"], 10.0)
        self.assertEqual(first["metadata"]["added_count"], 6)
        self.assertAlmostEqual(first["metadata"]["realized_rate_hz"], 10.0)

    def test_removing_additions_exactly_reconstructs_original_and_template(self):
        frames = fixture(np.arange(21) * 0.05, ids=np.where(np.arange(21) % 3, 1, 2))
        frames["dlc"][1] = 3
        frames["payload"][1] = [19, 29, 39, 49, 59, 69, 79, 89]
        result = insert_messages(frames, 1, 0.2, 2.0, event(0.2, 0.8))
        original = result["origins"] >= 0
        self.assertEqual(result["origins"].dtype, np.dtype("int64"))
        self.assertEqual(result["synthetic"].dtype, np.dtype("bool"))
        np.testing.assert_array_equal(result["origins"][original], np.arange(len(frames)))
        self.assertEqual(result["frames"][original].tobytes(), frames.tobytes())
        added = result["frames"][~original]
        self.assertTrue(np.all(added["can_id"] == 1))
        self.assertTrue(np.all(added["dlc"] == frames["dlc"][1]))
        np.testing.assert_array_equal(added["payload"], np.repeat(frames["payload"][1:2], len(added), axis=0))
        self.assertTrue(np.all(added["label"] == 0))
        self.assertTrue(np.all(added["dt_bus"] == 0))
        self.assertTrue(np.all(added["dt_id"] == 0))

    def test_originals_precede_additions_at_duplicate_timestamp_ties(self):
        frames = fixture([0.0, 0.25, 0.25, 0.5, 0.75, 1.0], ids=[1, 2, 1, 1, 1, 1])
        result = insert_messages(frames, 1, 0.5, 1.0, event(0.0, 1.0))
        np.testing.assert_array_equal(result["origins"], [0, 1, 2, -1, 3, 4, -1, 5])
        np.testing.assert_array_equal(result["predecessor_injected"], [False, False, False, False,
                                                                        True, False, False, True])
        self.assertEqual(result["metadata"]["timestamp_ties_with_original"], 2)
        self.assertFalse(result["predecessor_injected"][result["synthetic"]].any())

    def test_predecessor_history_resets_for_whole_bus_gap_strictly_above_one_second(self):
        for gap_end, expected in ((1.4, True), (1.5, False)):
            frames = fixture([0.0, 0.2, 0.4, gap_end, 1.7], ids=[1, 1, 2, 2, 1])
            result = insert_messages(frames, 1, 0.2, 1.0, event(0.0, 0.4))
            successor = np.flatnonzero(result["origins"] == 4)[0]
            self.assertEqual(bool(result["predecessor_injected"][successor]), expected)
            self.assertFalse(result["predecessor_injected"][result["frames"]["can_id"] != 1].any())

    def test_manual_event_cannot_bridge_source_gap(self):
        frames = fixture([0.0, 0.2, 0.4, 1.6, 1.8, 2.0])
        for planned in (event(0.3, 1.0), event(0.6, 1.0), event(0.3, 1.7)):
            result = insert_messages(frames, 1, 0.2, 4.0, planned)
            self.assertEqual(result["metadata"]["reason"], "source_gap_overlaps_event")
            self.assertEqual(result["frames"].tobytes(), frames.tobytes())
        for planned in (event(0.0, 0.4), event(1.6, 2.0)):
            self.assertEqual(insert_messages(frames, 1, 0.2, 1.0, planned)["metadata"]["status"], "applied")

    def test_absent_target_is_unavailable_without_replacement(self):
        frames = fixture()
        result = insert_messages(frames, 99, 0.02, 4.0, plan_event(frames))
        self.assertEqual(result["metadata"]["reason"], "target_absent")
        self.assertEqual(result["metadata"]["target_id"], 99)
        self.assertEqual(result["frames"].tobytes(), frames.tobytes())
        np.testing.assert_array_equal(result["origins"], np.arange(len(frames)))

    def test_zero_added_schedule_is_a_valid_unchanged_case(self):
        frames = fixture()
        result = insert_messages(frames, 1, 100.0, 1.0, event(0.0, 0.2))
        self.assertEqual(result["metadata"]["status"], "applied")
        self.assertEqual(result["metadata"]["added_count"], 0)
        self.assertEqual(result["frames"].tobytes(), frames.tobytes())

    def test_label_changes_leave_generation_and_attribution_equal(self):
        frames = fixture()
        relabeled = frames.copy()
        relabeled["label"] = 255
        first = insert_messages(frames, 1, 0.1, 4.0, plan_event(frames))
        second = insert_messages(relabeled, 1, 0.1, 4.0, plan_event(relabeled))
        self.assertEqual(first["metadata"], second["metadata"])
        for key in ("origins", "synthetic", "predecessor_injected"):
            np.testing.assert_array_equal(first[key], second[key])
        for name in frames.dtype.names:
            if name != "label":
                np.testing.assert_array_equal(first["frames"][name], second["frames"][name])
        np.testing.assert_array_equal(first["frames"]["label"][~first["synthetic"]], frames["label"])
        np.testing.assert_array_equal(second["frames"]["label"][~second["synthetic"]], relabeled["label"])


class PayloadAndAnchorAcceptance(unittest.TestCase):
    def test_payload_changes_only_first_real_byte_in_half_open_event(self):
        frames = fixture([100.0, 100.25, 100.5, 100.75, 101.0], ids=[1, 1, 1, 1, 2])
        frames["dlc"][2] = 0
        source_bytes = frames.tobytes()
        result = mutate_payload(frames, 1, event(0.25, 0.75))
        np.testing.assert_array_equal(result["synthetic"], [False, True, False, False, False])
        expected = frames.copy()
        expected["payload"][1, 0] ^= 0x80
        self.assertEqual(result["frames"].tobytes(), expected.tobytes())
        self.assertEqual(frames.tobytes(), source_bytes)
        np.testing.assert_array_equal(result["origins"], np.arange(5))
        self.assertFalse(result["predecessor_injected"].any())
        self.assertEqual(result["metadata"]["changed_count"], 1)
        for name in frames.dtype.names:
            if name != "payload":
                self.assertEqual(result["frames"][name].tobytes(), frames[name].tobytes())

    def test_payload_absent_target_and_zero_dlc_are_explicit(self):
        frames = fixture()
        absent = mutate_payload(frames, 2, plan_event(frames))
        self.assertEqual(absent["metadata"]["reason"], "target_absent")
        frames["dlc"] = 0
        empty = mutate_payload(frames, 1, plan_event(frames))
        self.assertEqual(empty["metadata"]["status"], "applied")
        self.assertEqual(empty["metadata"]["changed_count"], 0)
        self.assertEqual(empty["frames"].tobytes(), frames.tobytes())

    def test_payload_labels_do_not_change_mutation_membership(self):
        frames = fixture()
        relabeled = frames.copy()
        relabeled["label"] = 255
        first = mutate_payload(frames, 1, plan_event(frames))
        second = mutate_payload(relabeled, 1, plan_event(relabeled))
        np.testing.assert_array_equal(first["synthetic"], second["synthetic"])
        np.testing.assert_array_equal(first["frames"]["payload"], second["frames"]["payload"])
        np.testing.assert_array_equal(first["frames"]["label"], frames["label"])
        np.testing.assert_array_equal(second["frames"]["label"], relabeled["label"])

    def test_payload_has_exact_detector_invariance_including_unavailable_values(self):
        from cavlab.can_timing_baseline import fit_profile, positive_decision, score_capture

        frames = fixture(np.arange(161) * 0.05, ids=np.where(np.arange(161) % 7, 1, 2))
        frames["timestamp"][80:] += 1.2
        invented_profile = fit_profile([frames], minimum_intervals=2)
        planned = event(0.5, 1.5)
        mutated = mutate_payload(frames, 1, planned)
        self.assertGreater(mutated["metadata"]["changed_count"], 0)
        clean = score_capture(frames, invented_profile)
        changed = score_capture(mutated["frames"], invented_profile)
        self.assertEqual(clean["frame_scores"].tobytes(), changed["frame_scores"].tobytes())
        self.assertEqual(clean["windows"], changed["windows"])
        for cutoff in (0.0, 0.5, 1.0):
            self.assertEqual([positive_decision(row["score"], cutoff) for row in clean["windows"]],
                             [positive_decision(row["score"], cutoff) for row in changed["windows"]])

    def test_paired_bounds_include_only_additions_between_original_anchors(self):
        origins = np.array([-1, 0, -1, 1, -1, 2, -1, 3, 4, -1], dtype=np.int64)
        bounds = paired_bounds(origins, window_size=3, hop_size=2)
        np.testing.assert_array_equal(bounds, [[0, 3, 1, 6], [2, 5, 5, 9]])
        self.assertEqual(bounds.dtype, np.dtype("int64"))
        np.testing.assert_array_equal(origins[bounds[0, 2]:bounds[0, 3]], [0, -1, 1, -1, 2])
        self.assertEqual(paired_bounds(np.array([], dtype=np.int64)).shape, (0, 4))
        self.assertEqual(paired_bounds(np.array([-1, -1], dtype=np.int64)).shape, (0, 4))
        self.assertEqual(paired_bounds(np.arange(63, dtype=np.int64)).shape, (0, 4))
        np.testing.assert_array_equal(paired_bounds(np.arange(96, dtype=np.int64)),
                                      [[0, 64, 0, 64], [32, 96, 32, 96]])

    def test_anchor_rejects_duplicate_missing_reversed_and_invalid_origins(self):
        for origins in ([0, 0, 1], [0, 2], [1, 0], [-2, 0], [0.0, 1.0], [True, False], [[0, 1]]):
            with self.subTest(origins=origins), self.assertRaises(ValueError):
                paired_bounds(np.asarray(origins))
        for kwargs in ({"window_size": 0}, {"hop_size": 0}, {"window_size": True}, {"hop_size": 1.2}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                paired_bounds(np.arange(100), **kwargs)


class MalformedFrameAcceptance(unittest.TestCase):
    def test_finite_nondecreasing_source_order_is_required(self):
        for times in ([0.0, float("nan")], [0.0, float("inf")], [0.2, 0.1]):
            frames = fixture(times)
            for function in (lambda: plan_event(frames),
                             lambda: insert_messages(frames, 1, 0.1, 1, event(0, 0.1)),
                             lambda: mutate_payload(frames, 1, event(0, 0.1))):
                with self.subTest(times=times), self.assertRaises(ValueError):
                    function()

    def test_missing_or_malformed_payload_fields_are_rejected(self):
        for missing in ("dlc", "payload", "label", "dt_bus", "dt_id"):
            dtype = np.dtype([entry for entry in FRAME.descr if entry[0] != missing])
            frames = np.zeros(2, dtype=dtype)
            frames["timestamp"] = [0.0, 1.0]
            frames["can_id"] = 1
            for function in (insert_messages, mutate_payload):
                with self.subTest(missing=missing, function=function.__name__), self.assertRaises(ValueError):
                    if function is insert_messages:
                        function(frames, 1, 0.1, 1.0, event(0.0, 0.5))
                    else:
                        function(frames, 1, event(0.0, 0.5))
        malformed = fixture([0.0, 1.0])
        malformed["dlc"][0] = 9
        with self.assertRaises(ValueError):
            mutate_payload(malformed, 1, event(0.0, 0.5))
        bad_payload = np.dtype([entry if entry[0] != "payload" else ("payload", "u1", (7,))
                                for entry in FRAME.descr])
        frames = np.zeros(2, dtype=bad_payload)
        frames["timestamp"] = [0.0, 1.0]
        with self.assertRaises(ValueError):
            mutate_payload(frames, 1, event(0.0, 0.5))

    def test_malformed_ids_event_rates_and_frame_shapes_are_rejected(self):
        for target in (-1, True, 0x20000000, 1.0):
            with self.subTest(target=target), self.assertRaises(ValueError):
                mutate_payload(fixture(), target, event(0, 1))
        for args in ((0, 1), (0.1, 0), (float("nan"), 1), (0.1, float("inf")), (0.1, True)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                insert_messages(fixture(), 1, *args, event(0, 1))
        for planned in ({}, {"status": "planned", "onset_s": 2, "end_s": 1, "duration_s": -1},
                        {"status": "planned", "onset_s": 0, "end_s": 1, "duration_s": 2},
                        {"status": "planned", "onset_s": 0, "end_s": 100, "duration_s": 100},
                        {"status": "planned", "onset_s": 0, "end_s": float("nan"), "duration_s": 1}):
            with self.subTest(event=planned), self.assertRaises(ValueError):
                mutate_payload(fixture(), 1, planned)
        for frames in (np.zeros(3), fixture().reshape(1, -1), []):
            with self.subTest(shape=getattr(frames, "shape", None)), self.assertRaises(ValueError):
                plan_event(frames)


if __name__ == "__main__":
    unittest.main()
