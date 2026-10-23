"""Contract tests for the passive, recorded-frame CAN monitor."""

import unittest

from cavlab.can_monitor import CANMonitor, Frame, MonitorConfig


class ManualClock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


def make_config(**overrides):
    values = dict(
        threshold=0.5,
        max_gap_s=1.0,
        stale_after_s=2.0,
        max_score_latency_s=0.05,
        window_size=2,
        hop_size=1,
        max_id_history=3,
        known_ids=frozenset({0x100}),
    )
    values.update(overrides)
    return MonitorConfig(**values)


def frame(timestamp, can_id=0x100, payload=b"\x01"):
    return Frame(timestamp, can_id, len(payload), payload)


class CANMonitorTests(unittest.TestCase):
    def test_invalid_input_clears_window_and_recovery_rebuilds_timing(self):
        scored_windows = []

        def scorer(window):
            scored_windows.append(window)
            return 0.5

        clock = ManualClock()
        monitor = CANMonitor(scorer, make_config(), clock)
        self.assertEqual(monitor.ingest(frame(10.0)).status, "warmup")

        invalid = monitor.ingest(Frame(10.1, 0x100, 1, b""))
        self.assertEqual(invalid.status, "degraded")
        self.assertEqual(invalid.reason, "payload_length_does_not_match_dlc")
        self.assertEqual(invalid.window_count, 0)
        self.assertEqual(invalid.counters["accepted"], 1)
        self.assertEqual(invalid.counters["invalid"], 1)
        self.assertEqual(invalid.counters["resets"], 1)

        self.assertEqual(monitor.ingest(frame(10.2)).reason, "collecting_window")
        recovered = monitor.ingest(frame(10.3))
        self.assertEqual(recovered.status, "no_alert")
        self.assertEqual(recovered.reason, "score_at_or_below_threshold")
        self.assertFalse(recovered.model_alarm)
        self.assertEqual(recovered.window_count, 2)
        self.assertEqual(scored_windows[-1][0].dt_bus, 0.0)
        self.assertEqual(scored_windows[-1][0].dt_id, 0.0)
        self.assertEqual(recovered.counters["scored"], 1)

    def test_backward_source_timestamp_resets_and_requires_a_fresh_window(self):
        monitor = CANMonitor(lambda _window: 0.1, make_config(), ManualClock())
        monitor.ingest(frame(1.0))
        monitor.ingest(frame(1.1))

        backwards = monitor.ingest(frame(1.05))
        self.assertEqual(backwards.status, "degraded")
        self.assertEqual(backwards.reason, "backward_source_timestamp")
        self.assertEqual(backwards.window_count, 0)
        self.assertEqual(backwards.counters["invalid"], 1)
        self.assertEqual(backwards.counters["resets"], 1)
        self.assertEqual(monitor.ingest(frame(1.2)).status, "warmup")
        self.assertEqual(monitor.ingest(frame(1.3)).status, "no_alert")

    def test_source_gap_resets_timing_and_accepts_arrival_as_new_baseline(self):
        observed = []

        def scorer(window):
            observed.extend(window)
            return 0.1

        monitor = CANMonitor(scorer, make_config(), ManualClock())
        monitor.ingest(frame(1.0))
        gap = monitor.ingest(frame(2.01))
        self.assertEqual(gap.status, "degraded")
        self.assertEqual(gap.reason, "source_gap_reset")
        self.assertEqual(gap.window_count, 1)
        self.assertEqual(gap.counters["gaps"], 1)
        self.assertEqual(gap.counters["resets"], 1)
        self.assertEqual(monitor.ingest(frame(2.02)).status, "no_alert")
        self.assertEqual(observed[-2].dt_bus, 0.0)
        self.assertEqual(observed[-2].dt_id, 0.0)

    def test_id_history_capacity_resets_instead_of_silently_evicting(self):
        observed = []

        def scorer(window):
            observed.extend(window)
            return 0.1

        monitor = CANMonitor(scorer, make_config(max_id_history=2), ManualClock())
        monitor.ingest(frame(1.0, can_id=0x100))
        monitor.ingest(frame(1.1, can_id=0x101))

        boundary = monitor.ingest(frame(1.2, can_id=0x102))
        self.assertEqual(boundary.status, "degraded")
        self.assertEqual(boundary.reason, "timing_history_capacity_reset")
        self.assertEqual(boundary.window_count, 1)
        self.assertEqual(boundary.counters["history_exhaustions"], 1)
        self.assertEqual(boundary.counters["resets"], 1)
        recovered = monitor.ingest(frame(1.3, can_id=0x102))
        self.assertEqual(recovered.status, "degraded")
        self.assertEqual(recovered.reason, "unknown_id_coverage")
        self.assertFalse(recovered.model_alarm)
        self.assertEqual(recovered.counters["scored"], 2)
        self.assertEqual(observed[-2].dt_bus, 0.0)
        self.assertEqual(observed[-2].dt_id, 0.0)

    def test_stale_poll_counts_one_episode_and_resumed_input_recovers(self):
        clock = ManualClock()
        monitor = CANMonitor(lambda _window: 0.1, make_config(), clock)
        monitor.ingest(frame(1.0))

        clock.advance(2.01)
        stale = monitor.poll_health()
        self.assertEqual(stale.status, "stale")
        self.assertEqual(stale.reason, "ingress_silence")
        self.assertEqual(stale.window_count, 0)
        self.assertEqual(stale.counters["stale_episodes"], 1)
        self.assertEqual(stale.counters["resets"], 1)

        clock.advance(0.1)
        repeated = monitor.poll_health()
        self.assertEqual(repeated.status, "stale")
        self.assertEqual(repeated.counters["stale_episodes"], 1)
        self.assertEqual(monitor.ingest(frame(1.1)).reason, "ingress_silence_reset")
        self.assertEqual(monitor.ingest(frame(1.2)).status, "no_alert")
        self.assertEqual(monitor.poll_health().status, "no_alert")
        self.assertEqual(monitor.poll_health().counters["stale_episodes"], 1)

    def test_scorer_exception_is_fault_without_alarm_then_recovers(self):
        calls = []

        def scorer(_window):
            calls.append(True)
            if len(calls) == 1:
                raise RuntimeError("private callback detail")
            return 0.1

        monitor = CANMonitor(scorer, make_config(), ManualClock())
        monitor.ingest(frame(1.0))
        fault = monitor.ingest(frame(1.1))
        self.assertEqual(fault.status, "fault")
        self.assertEqual(fault.reason, "scorer_error:RuntimeError")
        self.assertIsNone(fault.score)
        self.assertIsNone(fault.model_alarm)
        self.assertEqual(fault.counters["scoring_errors"], 1)
        self.assertNotIn("private callback detail", fault.reason)

        recovered = monitor.ingest(frame(1.2))
        self.assertEqual(recovered.status, "no_alert")
        self.assertEqual(recovered.counters["scoring_errors"], 1)
        self.assertEqual(recovered.counters["scored"], 1)

    def test_invalid_scorer_values_are_faults_without_alarm_then_recover(self):
        for invalid_score in (float("nan"), float("inf"), -0.1, True, "0.1"):
            with self.subTest(invalid_score=invalid_score):
                scores = iter((invalid_score, 0.1))
                monitor = CANMonitor(lambda _window: next(scores), make_config(), ManualClock())
                monitor.ingest(frame(1.0))
                fault = monitor.ingest(frame(1.1))
                self.assertEqual(fault.status, "fault")
                self.assertEqual(fault.reason, "scorer_error:ValueError")
                self.assertIsNone(fault.score)
                self.assertIsNone(fault.model_alarm)
                self.assertEqual(fault.counters["scoring_errors"], 1)

                recovered = monitor.ingest(frame(1.2))
                self.assertEqual(recovered.status, "no_alert")
                self.assertEqual(recovered.score, 0.1)
                self.assertEqual(recovered.counters["scoring_errors"], 1)

    def test_late_score_is_degraded_with_model_result_retained_then_recovers(self):
        clock = ManualClock()
        calls = []

        def scorer(_window):
            calls.append(True)
            if len(calls) == 1:
                clock.advance(0.06)
                return 0.8
            return 0.1

        monitor = CANMonitor(scorer, make_config(), clock)
        monitor.ingest(frame(1.0))
        late = monitor.ingest(frame(1.1))
        self.assertEqual(late.status, "degraded")
        self.assertEqual(late.reason, "score_deadline_exceeded")
        self.assertEqual(late.score, 0.8)
        self.assertTrue(late.model_alarm)
        self.assertEqual(late.counters["deadline_misses"], 1)
        self.assertEqual(late.counters["scored"], 1)

        recovered = monitor.ingest(frame(1.2))
        self.assertEqual(recovered.status, "no_alert")
        self.assertFalse(recovered.model_alarm)
        self.assertEqual(recovered.counters["deadline_misses"], 1)

    def test_unknown_id_coverage_remains_separate_from_model_alarm(self):
        monitor = CANMonitor(lambda _window: 0.5, make_config(), ManualClock())
        monitor.ingest(frame(1.0, can_id=0x100))
        result = monitor.ingest(frame(1.1, can_id=0x101))
        self.assertEqual(result.status, "degraded")
        self.assertEqual(result.reason, "unknown_id_coverage")
        self.assertFalse(result.model_alarm)
        self.assertEqual(result.coverage, "unknown_ids")
        self.assertEqual(result.unknown_id_frames, 1)

        alert_monitor = CANMonitor(lambda _window: 0.6, make_config(), ManualClock())
        alert_monitor.ingest(frame(1.0, can_id=0x101))
        alert = alert_monitor.ingest(frame(1.1, can_id=0x100))
        self.assertEqual(alert.status, "alert")
        self.assertTrue(alert.model_alarm)
        self.assertEqual(alert.coverage, "unknown_ids")
        self.assertEqual(alert.unknown_id_frames, 1)


if __name__ == "__main__":
    unittest.main()
