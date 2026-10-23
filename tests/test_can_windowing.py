"""Continuity, immutable features, and synchronous compatibility contracts."""

from dataclasses import FrozenInstanceError
import unittest

from cavlab.can_monitor import CANMonitor, Frame, MonitorConfig, ObservedFrame
from cavlab.can_windowing import Frame as AssemblyFrame, WindowAssembler


def config(**overrides):
    values = dict(threshold=0.5, max_gap_s=1.0, stale_after_s=2.0,
                  max_score_latency_s=0.05, window_size=4, hop_size=2,
                  max_id_history=8)
    values.update(overrides)
    return MonitorConfig(**values)


def frame(timestamp, can_id=0x100, payload=b"\x01"):
    return Frame(timestamp, can_id, len(payload), payload)


class WindowAssemblerTests(unittest.TestCase):
    def test_public_imports_still_refer_to_same_frame_classes(self):
        self.assertIs(Frame, AssemblyFrame)
        self.assertTrue(issubclass(ObservedFrame, Frame))

    def test_window_support_and_features_survive_overlap(self):
        assembler = WindowAssembler(config())
        frames = [frame(0.0, 0x100), frame(0.125, 0x101), frame(0.25, 0x100),
                  frame(0.375, 0x101), frame(0.5, 0x100), frame(0.625, 0x101)]
        results = [assembler.ingest(value, 100 + row) for row, value in enumerate(frames)]
        windows = [result for result in results if result.window is not None]
        self.assertEqual([(value.first_row, value.after_last_row) for value in windows],
                         [(100, 104), (102, 106)])
        self.assertEqual(windows[0].window[0].dt_bus, 0.0)
        self.assertEqual(windows[1].window[0].dt_bus, 0.125)
        self.assertEqual(windows[1].window[0].dt_id, 0.25)
        self.assertEqual(windows[0].window[2], windows[1].window[0])

    def test_equal_timestamps_have_different_original_row_identity(self):
        assembler = WindowAssembler(config(window_size=2, hop_size=1))
        assembler.ingest(frame(10.0), 40)
        first = assembler.ingest(frame(10.0), 41)
        second = assembler.ingest(frame(10.0), 42)
        self.assertEqual((first.first_row, first.after_last_row), (40, 42))
        self.assertEqual((second.first_row, second.after_last_row), (41, 43))
        self.assertEqual([value.dt_bus for value in second.window], [0.0, 0.0])

    def test_mutable_payload_and_counter_snapshot_are_copied(self):
        assembler = WindowAssembler(config(window_size=1, hop_size=1))
        payload = bytearray([1])
        result = assembler.ingest(frame(0.0, payload=payload), 0)
        payload[0] = 9
        counters = assembler.counts
        counters["accepted"] = 999
        self.assertEqual(result.window[0].payload, (1,))
        self.assertEqual(assembler.counts["accepted"], 1)
        with self.assertRaises(FrozenInstanceError):
            result.observed.dt_id = 7

    def test_rejected_frame_breaks_row_support_and_rebuilds_features(self):
        assembler = WindowAssembler(config(window_size=2, hop_size=1))
        assembler.ingest(frame(0.0), 0)
        rejected = assembler.ingest(Frame(0.1, 0x100, 1, b""), 1)
        self.assertFalse(rejected.accepted)
        self.assertTrue(rejected.reset)
        self.assertEqual(rejected.epoch, 1)
        self.assertIsNone(rejected.window)
        self.assertEqual(assembler.window, ())
        recovered = assembler.ingest(frame(0.2), 2)
        eligible = assembler.ingest(frame(0.3), 3)
        self.assertEqual(recovered.observed.dt_bus, 0.0)
        self.assertEqual(recovered.observed.dt_id, 0.0)
        self.assertEqual((eligible.first_row, eligible.after_last_row), (2, 4))
        self.assertEqual(assembler.counts["ingress"], 4)
        self.assertEqual(assembler.counts["accepted"], 3)
        self.assertEqual(assembler.counts["invalid"], 1)

    def test_gap_is_strictly_greater_than_configured_boundary(self):
        assembler = WindowAssembler(config(window_size=2, hop_size=1))
        assembler.ingest(frame(1.0), 0)
        equality = assembler.ingest(frame(2.0), 1)
        self.assertFalse(equality.reset)
        self.assertIsNotNone(equality.window)
        gap = assembler.ingest(frame(3.01), 2)
        self.assertTrue(gap.reset)
        self.assertTrue(gap.accepted)
        self.assertEqual(gap.reason, "source_gap_reset")
        self.assertEqual(gap.observed.dt_bus, 0.0)
        self.assertIsNone(gap.window)
        self.assertEqual(assembler.counts["gaps"], 1)

    def test_backward_timestamp_rejects_and_next_row_becomes_baseline(self):
        assembler = WindowAssembler(config(window_size=2, hop_size=1))
        assembler.ingest(frame(1.0), 0)
        rejected = assembler.ingest(frame(0.9), 1)
        self.assertEqual(rejected.reason, "backward_source_timestamp")
        self.assertFalse(rejected.accepted)
        self.assertEqual(assembler.ingest(frame(1.1), 2).observed.dt_id, 0.0)

    def test_missing_source_row_resets_but_nonincreasing_row_is_rejected(self):
        assembler = WindowAssembler(config(window_size=2, hop_size=1))
        assembler.ingest(frame(0.0), 7)
        gap = assembler.ingest(frame(0.1), 9)
        self.assertEqual(gap.reason, "source_ordinal_gap_reset")
        self.assertTrue(gap.accepted)
        self.assertEqual(gap.observed.dt_bus, 0.0)
        complete = assembler.ingest(frame(0.2), 10)
        self.assertEqual((complete.first_row, complete.after_last_row), (9, 11))
        self.assertEqual(assembler.counts["ordinal_discontinuities"], 1)
        rejected = assembler.ingest(frame(0.3), 10)
        self.assertFalse(rejected.accepted)
        self.assertEqual(rejected.reason, "nonincreasing_source_row")
        self.assertEqual(rejected.epoch, 2)

    def test_history_capacity_preserves_existing_id_and_resets_new_id(self):
        assembler = WindowAssembler(config(window_size=2, hop_size=1, max_id_history=2))
        assembler.ingest(frame(0.0, 1), 0)
        assembler.ingest(frame(0.1, 2), 1)
        repeated = assembler.ingest(frame(0.2, 1), 2)
        self.assertFalse(repeated.reset)
        boundary = assembler.ingest(frame(0.3, 3), 3)
        self.assertTrue(boundary.reset)
        self.assertEqual(boundary.reason, "timing_history_capacity_reset")
        self.assertEqual(boundary.observed.dt_id, 0.0)
        self.assertEqual(assembler.history_size, 1)
        self.assertEqual(assembler.counts["history_exhaustions"], 1)

    def test_explicit_reset_and_one_frame_boundary_do_not_emit_window(self):
        assembler = WindowAssembler(config(window_size=1, hop_size=1))
        self.assertIsNotNone(assembler.ingest(frame(0.0), 0).window)
        boundary = assembler.ingest(frame(2.0), 1)
        self.assertIsNone(boundary.window)
        self.assertIsNotNone(assembler.ingest(frame(2.1), 2).window)
        assembler.reset("declared_source_discontinuity")
        self.assertEqual(assembler.epoch, 2)
        self.assertEqual(assembler.window, ())
        self.assertIsNone(assembler.last_source)

    def test_recorded_pause_has_no_clock_or_source_continuity_effect(self):
        uninterrupted = WindowAssembler(config())
        paused = WindowAssembler(config())
        frames = [frame(row / 16, row % 2) for row in range(10)]
        expected = [uninterrupted.ingest(value, row) for row, value in enumerate(frames)]
        actual = []
        for row, value in enumerate(frames):
            if row == 4:
                # Reading the snapshot while the cursor is paused has no effect.
                for _ in range(10):
                    self.assertEqual(paused.counts["accepted"], 4)
                    self.assertEqual(paused.last_source, 3 / 16)
            actual.append(paused.ingest(value, row))
        self.assertEqual(actual, expected)

    def test_synchronous_monitor_consumes_identical_immutable_windows(self):
        frames = [frame(row / 16, row % 3) for row in range(12)]
        assembled = WindowAssembler(config())
        expected = [result.window for row, value in enumerate(frames)
                    if (result := assembled.ingest(value, row)).window is not None]
        scored = []
        monitor = CANMonitor(lambda window: scored.append(window) or 0.5, config(), lambda: 0.0)
        events = [monitor.ingest(value) for value in frames]
        self.assertEqual(scored, expected)
        self.assertEqual(events[-1].counters["scored"], len(expected))
        self.assertFalse(events[-1].model_alarm)
        self.assertNotIn("ordinal_discontinuities", events[-1].counters)

    def test_bad_original_row_cannot_enter_window(self):
        for row in (-1, True, 1.0, "1"):
            with self.subTest(row=row):
                assembler = WindowAssembler(config())
                result = assembler.ingest(frame(0.0), row)
                self.assertFalse(result.accepted)
                self.assertEqual(result.reason, "invalid_source_row")
                self.assertEqual(assembler.counts["accepted"], 0)


if __name__ == "__main__":
    unittest.main()
