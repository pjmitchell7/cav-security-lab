"""Actual spawned-process replay, coverage, and evidence-failure acceptance."""

import json
from pathlib import Path
import tempfile
import unittest

from cavlab.can_supervised_replay import ReplaySupervisor, SyntheticCapture
from cavlab.can_supervision import SupervisorConfig
from cavlab.can_windowing import Frame


def bench_config(**overrides):
    settings = dict(threshold=0.5, startup_timeout_s=3.0, graceful_stop_s=0.05,
                    terminate_reap_s=0.15, writer_timeout_s=0.3,
                    hard_timeout_s=0.08, queued_max_age_s=3.0, soft_age_s=0.01,
                    max_source_per_turn=128)
    settings.update(overrides)
    return SupervisorConfig(**settings)


def synthetic(rows, *, positive=False, timestamps=None, name="fixture"):
    frames = tuple(Frame(row * 0.00001 if timestamps is None else timestamps[row],
                         0x100 + row % 2, 1, (row % 5,)) for row in range(rows))
    return SyntheticCapture(name, frames, [positive] * rows)


class SupervisedReplayTests(unittest.TestCase):
    def run_replay(self, source, scorer=None, config=None, writer=None):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        output = Path(temporary.name) / "fresh-run"
        captures = source if isinstance(source, list) else [source]
        supervisor = ReplaySupervisor(captures, output,
                                      scorer or dict(kind="constant", score=0.75, threshold=0.5),
                                      config or bench_config(), writer)
        result = supervisor.run()
        self.assertTrue(supervisor.scorer.closed)
        self.assertTrue(supervisor.writer.closed)
        self.assertIsNotNone(supervisor.scorer.exit_code)
        self.assertIsNotNone(supervisor.writer.exit_code)
        events = []
        event_file = output / "events.jsonl"
        if event_file.exists():
            data = event_file.read_bytes()
            self.assertTrue(not data or data.endswith(b"\n"))
            events = [json.loads(line) for line in data.splitlines()]
        return result, output, events

    def assert_reconciled(self, result):
        summary = result["summary"]
        counts = summary["counts"]
        self.assertEqual(counts["generated"], counts["terminal"])
        self.assertEqual(counts["pending"], 0)
        self.assertEqual(counts["active"], 0)
        record = summary["captures"][0]
        self.assertEqual(record["selected_rows"], record["consumed_rows"] + record["unread_rows"])
        self.assertEqual(record["consumed_rows"], record["accepted_rows"] + record["rejected_rows"])
        self.assertEqual(record["generated_windows"], sum(record["outcomes"].values()))
        self.assertLessEqual(record["unique_acknowledged_finite_frames"], record["unique_finite_frames"])
        for histogram in summary["parent_clock_ages"].values():
            self.assertEqual(histogram["count"], sum(histogram["bins"]))
        return record

    def test_actual_spawned_finite_prefixes_and_complete_evidence(self):
        for rows in (64, 128, 256):
            with self.subTest(rows=rows):
                result, output, events = self.run_replay(synthetic(rows, positive=True))
                self.assertTrue(result["operational_success"], result)
                record = self.assert_reconciled(result)
                expected_windows = (rows - 64) // 32 + 1
                self.assertEqual(record["generated_windows"], expected_windows)
                self.assertEqual(record["unique_finite_frames"], rows)
                self.assertEqual(record["unique_acknowledged_finite_frames"], rows)
                self.assertEqual(record["unconditional_attack_window_recall"], 1.0)
                self.assertEqual(record["consumed_rows"], rows)
                self.assertEqual(record["source_resets"], {})
                completion = json.loads((output / "completion.json").read_text())
                self.assertEqual(completion["event_count"], len(events))
                self.assertEqual(result["summary"]["evidence"]["undelivered"], 0)

    def test_default_prefix_scores_match_direct_immutable_window_sum(self):
        source = synthetic(256)
        scorer = dict(kind="payload_sum", threshold=125.0)
        result, _, events = self.run_replay(source, scorer, bench_config(threshold=125.0))
        self.assertTrue(result["operational_success"], result)
        outcomes = [event for event in events if event["type"] == "window_outcome"]
        expected = [(first, first + 64,
                     float(sum(sum(frame.payload) for frame in source.frames[first:first + 64])))
                    for first in range(0, 256 - 64 + 1, 32)]
        self.assertEqual([(event["first_row"], event["after_last_row"], event["score"])
                          for event in outcomes], expected)
        self.assertEqual([event["model_alarm"] for event in outcomes],
                         [score > 125.0 for _, _, score in expected])

    def test_hanging_first_scorer_recovers_without_retrying_lost_window(self):
        result, _, events = self.run_replay(
            synthetic(256, positive=True), dict(kind="hang", threshold=0.5, score=0.75),
            bench_config(pending_capacity=1))
        self.assertTrue(result["operational_success"], result)
        record = self.assert_reconciled(result)
        self.assertEqual(result["summary"]["scorer_restarts"], 1)
        self.assertEqual(record["outcomes"].get("unavailable"), 1)
        self.assertGreater(record["unique_finite_frames"], 0)
        self.assertGreater(record["positive_windows_without_finite_result"], 0)
        self.assertLess(record["unconditional_attack_window_recall"], 1.0)
        outcomes = [event for event in events if event["type"] == "window_outcome"]
        self.assertEqual(len({event["window_id"] for event in outcomes}), len(outcomes))
        for event in outcomes:
            if event["category"] in ("unavailable", "discarded"):
                self.assertIsNone(event["score"])
                self.assertIsNone(event["model_alarm"])

    def test_all_generations_hang_ends_with_exhausted_budget_and_unread_rows(self):
        result, _, _ = self.run_replay(
            synthetic(512, positive=True),
            dict(kind="hang", threshold=0.5, all_generations=True),
            bench_config(pending_capacity=1))
        self.assertFalse(result["operational_success"])
        record = self.assert_reconciled(result)
        self.assertEqual(result["failure"], "scorer_restart_budget_exhausted")
        self.assertEqual(result["summary"]["scorer_restarts"], 1)
        self.assertEqual(record["outcomes"].get("unavailable"), 2)
        self.assertGreater(record["unread_rows"], 0)
        self.assertEqual(record["unconditional_attack_window_recall"], 0.0)

    def test_blocked_writer_cannot_produce_operational_success(self):
        result, output, _ = self.run_replay(synthetic(256), writer=dict(kind="hang"))
        self.assertFalse(result["operational_success"])
        self.assertIn("writer", result["failure"])
        self.assertFalse((output / "completion.json").exists())
        record = self.assert_reconciled(result)
        self.assertEqual(record["unique_acknowledged_finite_frames"], 0)
        self.assertGreater(result["summary"]["evidence"]["undelivered"], 0)

    def test_committed_artifacts_then_writer_hang_is_operational_failure(self):
        result, output, _ = self.run_replay(synthetic(128), writer=dict(kind="commit_then_hang"))
        self.assertFalse(result["operational_success"])
        self.assertTrue((output / "completion.json").exists())
        self.assertTrue(result["artifact_commit_acknowledged"])
        self.assertNotEqual(result["writer_exit_code"], 0)
        self.assert_reconciled(result)

    def test_malformed_or_incomplete_scorer_reply_is_terminal_protocol_failure(self):
        for kind in ("malformed", "midframe_disconnect"):
            with self.subTest(kind=kind):
                result, _, _ = self.run_replay(synthetic(256), dict(kind=kind, threshold=0.5))
                self.assertFalse(result["operational_success"])
                self.assertEqual(result["summary"]["scorer_restarts"], 0)
                self.assertEqual(result["failure"], "scorer_protocol_or_transport_failure")
                self.assert_reconciled(result)

    def test_paced_overload_retains_discarded_opportunities_and_positive_denominator(self):
        source = synthetic(512, positive=True, timestamps=[0.0] * 512)
        result, _, events = self.run_replay(source,
            dict(kind="sleep", threshold=0.5, score=0.75, sleep_s=0.02),
            bench_config(mode="paced_stress", pending_capacity=1, hard_timeout_s=0.5))
        self.assertTrue(result["operational_success"], result)
        record = self.assert_reconciled(result)
        self.assertEqual(record["generated_windows"], 15)
        self.assertEqual(record["generated_positive_windows"], 15)
        self.assertGreater(record["reasons"].get("queue_full", 0), 0)
        self.assertLess(record["unconditional_attack_window_recall"], 1.0)
        outcomes = [event for event in events if event["type"] == "window_outcome"]
        self.assertEqual(len(outcomes), 15)
        self.assertEqual(record["source_resets"], {})

    def test_labels_join_original_rows_after_outcomes(self):
        frames = synthetic(128).frames
        source = SyntheticCapture("fixture", frames, tuple(row == 100 for row in range(128)))
        result, _, events = self.run_replay(source)
        self.assertTrue(result["operational_success"], result)
        outcomes = [event for event in events if event["type"] == "window_outcome"]
        self.assertEqual([event["post_score_attack_label"] for event in outcomes],
                         [False, False, True])
        record = self.assert_reconciled(result)
        self.assertEqual(record["finite_model_confusion"], dict(tp=1, fp=2, tn=0, fn=0))

    def test_empty_prefix_and_incomplete_tails_remain_visible(self):
        for rows in (0, 63, 65, 95):
            with self.subTest(rows=rows):
                result, _, _ = self.run_replay(synthetic(rows))
                self.assertTrue(result["operational_success"], result)
                record = self.assert_reconciled(result)
                self.assertEqual(record["consumed_rows"], rows)
                self.assertEqual(record["unread_rows"], 0)
                covered = 0 if rows < 64 else 64
                self.assertEqual(record["unique_finite_frames"], covered)
                self.assertEqual(record["accepted_frames_outside_generated_windows"], rows - covered)

    def test_duplicate_writer_ack_is_safe_but_invalid_ack_is_terminal(self):
        result, _, _ = self.run_replay(synthetic(128), writer=dict(kind="ack_duplicate"))
        self.assertTrue(result["operational_success"], result)
        self.assert_reconciled(result)
        for kind in ("ack_regress", "ack_excess", "ack_wrong_generation"):
            with self.subTest(kind=kind):
                result, _, _ = self.run_replay(synthetic(256), writer=dict(kind=kind))
                self.assertFalse(result["operational_success"])
                self.assertIn("writer", result["failure"])
                self.assert_reconciled(result)

    def test_lifetime_output_budget_exhaustion_ends_instead_of_pausing_forever(self):
        config = bench_config(output_budget_bytes=32768, final_reserve_bytes=24576,
                              final_artifact_reserve_bytes=16384,
                              terminal_record_bytes=2048, lifecycle_record_bytes=1024)
        result, _, _ = self.run_replay(synthetic(4096, positive=True), config=config)
        self.assertFalse(result["operational_success"])
        self.assertEqual(result["failure"], "output_budget_exhausted")
        record = self.assert_reconciled(result)
        self.assertGreater(record["unread_rows"], 0)

    def test_all_64_captures_stream_reports_through_bounded_lifecycle_credits(self):
        captures = [synthetic(64, positive=bool(index % 2), name=f"fixture_{index:02d}")
                    for index in range(64)]
        result, output, events = self.run_replay(captures)
        self.assertTrue(result["operational_success"], result)
        self.assertEqual(result["summary"]["counts"]["generated"], 64)
        self.assertEqual(len(result["summary"]["captures"]), 64)
        reports = [event for event in events if event["type"] == "capture_summary"]
        self.assertEqual(len(reports), 64)
        self.assertEqual({event["capture_id"] for event in reports}, {source.name for source in captures})
        saved = json.loads((output / "summary.json").read_text())
        self.assertEqual(saved["captures"], result["summary"]["captures"])
        for record in saved["captures"]:
            self.assertEqual(record["generated_windows"], 1)
            self.assertEqual(record["unique_acknowledged_finite_frames"], 64)
            self.assertEqual(record["consumed_rows"], 64)
        self.assertEqual(saved["evidence"]["undelivered"], 0)
        self.assertEqual(saved["evidence"]["lifecycle_records_not_emitted"], 0)

    def test_source_gap_and_invalid_row_preserve_original_labels_during_pauses(self):
        frames = [Frame(row * 0.0001, 0x100, 1, (1,)) for row in range(64)]
        frames.extend(Frame(2.0 + (row - 64) * 0.0001, 0x100, 1, (1,))
                      for row in range(64, 128))
        frames.append(Frame(2.0064, 0x100, 1, ()))
        frames.extend(Frame(2.0065 + (row - 129) * 0.0001, 0x100, 1, (1,))
                      for row in range(129, 193))
        labels = tuple(row in (10, 128, 150) for row in range(193))
        source = SyntheticCapture("fixture", frames, labels)
        result, _, events = self.run_replay(source,
            dict(kind="sleep", threshold=0.5, score=0.75, sleep_s=0.3),
            bench_config(pending_capacity=1, hard_timeout_s=0.5))
        self.assertTrue(result["operational_success"], result)
        record = self.assert_reconciled(result)
        outcomes = [event for event in events if event["type"] == "window_outcome"]
        self.assertEqual([(event["first_row"], event["after_last_row"], event["epoch"])
                         for event in outcomes], [(0, 64, 0), (64, 128, 1), (129, 193, 2)])
        self.assertEqual([event["post_score_attack_label"] for event in outcomes], [True, False, True])
        resets = [event for event in events if event["type"] == "source_reset"]
        self.assertEqual([(event["source_row"], event["reason"]) for event in resets],
                         [(64, "source_gap_reset"), (128, "payload_length_does_not_match_dlc")])
        self.assertEqual(record["accepted_rows"], 192)
        self.assertEqual(record["rejected_rows"], 1)
        self.assertEqual(record["unique_acknowledged_finite_frames"], 192)
        self.assertGreater(result["summary"]["replay_pauses"]["total_s"], 0.25)
        self.assertNotIn("ingress_silence_reset", record["source_resets"])


if __name__ == "__main__":
    unittest.main()
