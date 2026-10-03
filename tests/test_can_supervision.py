"""Identity, timing and evidence conservation without child processes or labels."""

from dataclasses import FrozenInstanceError, replace
import math
import unittest

from cavlab.can_monitor import ObservedFrame
from cavlab.can_supervision import (
    CapacityError, EvidenceCredits, OutcomeLedger, ProtocolError,
    SupervisorConfig, WindowJob,
)


def job(window_id=1, ready_at=0.0, **overrides):
    first = (window_id - 1) * 32
    values = dict(window_id=window_id, capture_id="capture-1", source_sha256="a" * 64,
                  epoch=0, first_row=first, after_last_row=first + 64,
                  frames=tuple(ObservedFrame(float(i), 0x100, 1, (i % 256,), 0.01, 0.01)
                               for i in range(64)), ready_at=ready_at)
    values.update(overrides)
    return WindowJob(**values)


def small_config(**overrides):
    values = dict(pending_capacity=1, window_credits=3, threshold=0.5)
    values.update(overrides)
    return SupervisorConfig(**values)


class OutcomeContractTests(unittest.TestCase):
    def active(self, config=None):
        ledger = OutcomeLedger(config or small_config(), "run-1")
        self.assertIsNone(ledger.generate(job()))
        request = ledger.dispatch(0.0, 1)
        return ledger, request

    def reply(self, ledger, request, score, now, **overrides):
        values = dict(run_id="run-1", generation=request.generation,
                      window_id=request.job.window_id, request_id=request.request_id,
                      score=score, now=now)
        values.update(overrides)
        return ledger.receive(**values)

    def test_deadline_equality_is_inclusive_and_alarm_comparison_is_strict(self):
        ledger, request = self.active()
        result = self.reply(ledger, request, 0.5, 0.05)
        self.assertEqual(result.category, "timely_finite")
        self.assertIs(result.model_alarm, False)
        self.assertEqual(ledger.snapshot()["terminal"], 1)
        ledger, request = self.active()
        self.assertIsNone(ledger.timeout(0.5))
        result = self.reply(ledger, request, 0.6, 0.5)
        self.assertEqual(result.category, "delayed_finite")
        self.assertIs(result.model_alarm, True)

    def test_valid_but_post_deadline_score_is_unavailable_not_negative(self):
        ledger, request = self.active()
        result = self.reply(ledger, request, 0.0, math.nextafter(0.5, math.inf))
        self.assertEqual((result.category, result.reason), ("unavailable", "hard_timeout"))
        self.assertIsNone(result.score)
        self.assertIsNone(result.model_alarm)
        self.assertIsNone(result.as_dict()["result_age_s"])
        self.assertIsNone(result.as_dict()["received_at"])
        self.assertEqual(result.as_dict()["terminal_at"], result.received_at)

    def test_timeout_is_irrevocable_and_stale_reply_cannot_reclassify_it(self):
        ledger, request = self.active()
        self.assertEqual(ledger.timeout(0.6).category, "unavailable")
        before = ledger.snapshot()
        with self.assertRaises(ProtocolError):
            self.reply(ledger, request, 1.0, 0.7)
        self.assertEqual(ledger.snapshot(), before)

    def test_wrong_identity_does_not_consume_active_request(self):
        for field, value in (("run_id", "other-run"), ("generation", 2),
                             ("window_id", 2), ("request_id", 2),
                             ("generation", True), ("request_id", True)):
            ledger, request = self.active()
            with self.subTest(field=field, value=value), self.assertRaises(ProtocolError):
                self.reply(ledger, request, 1.0, 0.01, **{field: value})
            self.assertIs(ledger.active, request)
            self.assertEqual(self.reply(ledger, request, 0.0, 0.02).category, "timely_finite")

    def test_duplicate_result_never_adds_an_inference(self):
        ledger, request = self.active()
        self.reply(ledger, request, 1.0, 0.01)
        with self.assertRaises(ProtocolError):
            self.reply(ledger, request, 1.0, 0.02)
        self.assertEqual(ledger.snapshot()["terminal"], 1)

    def test_invalid_scores_have_null_alarm(self):
        for score in (float("nan"), float("inf"), -0.01, True, "0.1", None):
            ledger, request = self.active()
            with self.subTest(score=score):
                result = self.reply(ledger, request, score, 0.01)
                self.assertEqual(result.category, "unavailable")
                self.assertEqual(result.reason, "invalid_score")
                self.assertIsNone(result.model_alarm)

    def test_queue_expiry_is_strict_and_cannot_be_dispatched(self):
        ledger = OutcomeLedger(small_config(), "run-1")
        ledger.generate(job())
        self.assertEqual(ledger.expire_pending(0.25), ())
        with self.assertRaises(CapacityError):
            ledger.dispatch(0.250001, 1)
        result, = ledger.expire_pending(0.250001)
        self.assertEqual((result.category, result.reason), ("discarded", "queue_expired"))
        self.assertEqual(ledger.snapshot()["generated"], ledger.snapshot()["terminal"])

    def test_overflow_is_a_generated_terminal_opportunity(self):
        ledger = OutcomeLedger(small_config(), "run-1")
        ledger.generate(job())
        result = ledger.generate(job(2, 0.01))
        self.assertEqual((result.category, result.reason), ("discarded", "queue_full"))
        self.assertEqual(ledger.snapshot()["generated"], 2)
        self.assertEqual(ledger.snapshot()["pending"], 1)
        self.assertEqual(ledger.snapshot()["terminal"], 1)

    def test_fault_cancels_active_and_pending_without_losing_denominators(self):
        ledger, _ = self.active()
        ledger.generate(job(2, 0.01))
        failed = ledger.fail_active("worker_exit", 0.02)
        discarded, = ledger.discard_pending("worker_restart", 0.02)
        self.assertEqual(failed.category, "unavailable")
        self.assertEqual(discarded.category, "discarded")
        self.assertIsNone(failed.model_alarm)
        self.assertIsNone(discarded.model_alarm)
        self.assertEqual(ledger.snapshot(), dict(generated=2, terminal=2, pending=0, active=0,
                         timely_finite=0, delayed_finite=0, discarded=1, unavailable=1))
        ledger.generate(job(3, 0.03))
        self.assertEqual(ledger.dispatch(0.03, 2).request_id, 2)

    def test_delayed_outcome_retains_original_support_and_timing(self):
        original = job()
        ledger = OutcomeLedger(small_config(), "run-1")
        ledger.generate(original)
        request = ledger.dispatch(0.02, 1)
        ledger.generate(job(2, 0.03))
        event = self.reply(ledger, request, 0.6, 0.1).as_dict()
        self.assertEqual(event["first_row"], 0)
        self.assertEqual(event["after_last_row"], 64)
        self.assertEqual(event["epoch"], 0)
        self.assertEqual(event["category"], "delayed_finite")
        self.assertEqual(event["queue_wait_s"], 0.02)
        self.assertAlmostEqual(event["worker_round_trip_s"], 0.08)
        self.assertEqual(event["result_age_s"], 0.1)

    def test_monotonic_window_identity_and_capture_hash_are_enforced(self):
        ledger = OutcomeLedger(small_config(), "run-1")
        ledger.generate(job())
        with self.assertRaises(ProtocolError):
            ledger.generate(job())
        with self.assertRaises(ProtocolError):
            ledger.generate(job(2, source_sha256="b" * 64))
        self.assertEqual(ledger.snapshot()["generated"], 1)

    def test_caller_cannot_mutate_window_identity_or_payload(self):
        original = job()
        with self.assertRaises(FrozenInstanceError):
            original.window_id = 9
        with self.assertRaises(ValueError):
            replace(original, frames=list(original.frames))
        mutable = replace(original.frames[0], payload=[1])
        with self.assertRaises(ValueError):
            replace(original, frames=(mutable,) + original.frames[1:])
        with self.assertRaises(ValueError):
            replace(original, after_last_row=65)

    def test_parent_clock_reversal_fails_before_terminal_result(self):
        ledger, request = self.active()
        ledger.generate(job(2, 0.03))
        with self.assertRaises(ValueError):
            self.reply(ledger, request, 1.0, 0.02)
        self.assertEqual(ledger.snapshot()["terminal"], 0)


class EvidenceContractTests(unittest.TestCase):
    def credits(self, **overrides):
        return EvidenceCredits(small_config(**overrides))

    def produce(self, credits, size=100, lifecycle=False):
        reservation = credits.reserve(lifecycle=lifecycle)
        self.assertIsNotNone(reservation)
        return credits.produce(reservation, size)

    def test_reservations_include_unsent_and_sent_unacknowledged_records(self):
        credits = self.credits()
        first = self.produce(credits)
        second = self.produce(credits)
        unused = credits.reserve()
        self.assertIsNone(credits.reserve())
        credits.mark_sent(first)
        self.assertIsNone(credits.reserve())
        self.assertEqual(credits.acknowledge(first, 1), (1,))
        self.assertIsNotNone(credits.reserve())
        self.assertEqual(credits.snapshot()["retained_records"], 3)
        self.assertEqual(credits.snapshot()["undelivered"], 1)
        self.assertEqual(second, 2)
        self.assertIsNotNone(unused)

    def test_partial_transmission_cannot_be_acknowledged(self):
        credits = self.credits()
        sequence = self.produce(credits)
        with self.assertRaises(ProtocolError):
            credits.acknowledge(sequence, 1)
        self.assertEqual(credits.snapshot()["acknowledged"], 0)
        credits.mark_sent(sequence)
        self.assertEqual(credits.acknowledge(sequence, 1), (sequence,))

    def test_cumulative_ack_duplicate_releases_nothing_and_bad_ack_is_atomic(self):
        credits = self.credits()
        for _ in range(3):
            sequence = self.produce(credits)
            credits.mark_sent(sequence)
        self.assertEqual(credits.acknowledge(2, 1), (1, 2))
        self.assertEqual(credits.acknowledge(2, 1), ())
        state = credits.snapshot()
        for sequence, generation in ((1, 1), (4, 1), (3, 2), (True, 1)):
            with self.subTest(sequence=sequence, generation=generation), self.assertRaises(ProtocolError):
                credits.acknowledge(sequence, generation)
            self.assertEqual(credits.snapshot(), state)
        self.assertEqual(credits.acknowledge(3, 1), (3,))
        self.assertEqual(credits.snapshot()["retained_records"], 0)
        self.assertEqual(credits.snapshot()["window_records_produced"], 3)
        self.assertEqual(credits.snapshot()["window_records_acknowledged"], 3)

    def test_fully_sent_sequence_cannot_skip_queued_or_duplicate_evidence(self):
        credits = self.credits()
        self.produce(credits)
        self.produce(credits)
        with self.assertRaises(ProtocolError):
            credits.mark_sent(2)
        credits.mark_sent(1)
        with self.assertRaises(ProtocolError):
            credits.mark_sent(1)
        credits.mark_sent(2)

    def test_cancel_returns_unused_credit_and_cannot_erase_produced_evidence(self):
        credits = self.credits()
        reservation = credits.reserve()
        credits.cancel(reservation)
        self.assertEqual(credits.snapshot()["retained_records"], 0)
        with self.assertRaises(CapacityError):
            credits.cancel(reservation)
        reservation = credits.reserve()
        credits.produce(reservation, 100)
        with self.assertRaises(CapacityError):
            credits.cancel(reservation)
        with self.assertRaises(CapacityError):
            credits.produce(reservation, 100)

    def test_reserving_worst_case_bytes_before_work_prevents_output_overcommit(self):
        credits = self.credits(output_budget_bytes=8192, final_reserve_bytes=4096,
                               terminal_record_bytes=1024, lifecycle_record_bytes=1024,
                               final_artifact_reserve_bytes=1024)
        for _ in range(4):
            sequence = self.produce(credits, size=1024)
            credits.mark_sent(sequence)
            credits.acknowledge(sequence, 1)
        self.assertEqual(credits.snapshot()["persisted_bytes"], 4096)
        self.assertIsNone(credits.reserve())
        self.assertEqual(credits.reservation_block_reason(), "output_budget_exhausted")
        self.assertIsNotNone(credits.reserve(lifecycle=True))

    def test_lifecycle_output_cannot_spend_final_artifact_headroom(self):
        credits = self.credits(output_budget_bytes=8192, final_reserve_bytes=4096,
                               terminal_record_bytes=1024, lifecycle_record_bytes=1024,
                               final_artifact_reserve_bytes=1024)
        for _ in range(3):
            sequence = self.produce(credits, size=1024, lifecycle=True)
            credits.mark_sent(sequence)
            credits.acknowledge(sequence, 1)
        self.assertIsNone(credits.reserve(lifecycle=True))
        self.assertEqual(credits.snapshot()["lifecycle_output_bytes"], 3072)

    def test_full_capture_finalization_has_reserved_disk_capacity_after_lifecycle_output(self):
        config = SupervisorConfig()
        report_budget = config.max_captures * config.terminal_record_bytes
        core_config_and_indexes_budget = 64 * 1024
        self.assertGreaterEqual(config.final_artifact_reserve_bytes,
                                report_budget + core_config_and_indexes_budget)
        with self.assertRaises(ValueError):
            SupervisorConfig(final_artifact_reserve_bytes=config.final_reserve_bytes)
        boundary = SupervisorConfig(final_artifact_reserve_bytes=
                                    config.final_reserve_bytes - config.lifecycle_record_bytes)
        credits = EvidenceCredits(boundary)
        reservation = credits.reserve(lifecycle=True)
        self.assertIsNotNone(reservation)
        sequence = credits.produce(reservation, reservation.max_bytes)
        credits.mark_sent(sequence)
        credits.acknowledge(sequence, 1)
        self.assertEqual(credits.reservation_block_reason(lifecycle=True), "output_budget_exhausted")

    def test_reserved_budget_pressure_is_temporary_until_smaller_records_are_produced(self):
        credits = self.credits(output_budget_bytes=8192, final_reserve_bytes=4096,
                               terminal_record_bytes=2048, lifecycle_record_bytes=1024,
                               final_artifact_reserve_bytes=1024)
        reservations = (credits.reserve(), credits.reserve())
        self.assertEqual(credits.reservation_block_reason(), "reserved_output_capacity")
        self.assertIsNone(credits.reserve())
        for reservation in reservations:
            credits.produce(reservation, 100)
        self.assertIsNone(credits.reservation_block_reason())
        self.assertIsNotNone(credits.reserve())
        self.assertEqual(credits.reservation_block_reason(), "retained_credit_capacity")

    def test_encoded_record_cannot_exceed_reservation(self):
        credits = self.credits()
        reservation = credits.reserve()
        before = credits.snapshot()
        with self.assertRaises(ValueError):
            credits.produce(reservation, reservation.max_bytes + 1)
        self.assertEqual(credits.snapshot(), before)

    def test_configuration_rejects_hidden_unbounded_capacity(self):
        for overrides in (dict(window_credits=33, pending_capacity=32),
                          dict(pending_capacity=255), dict(max_restarts=2),
                          dict(max_rows_per_capture=2_000_001), dict(replay_speed=1001),
                          dict(writer_timeout_s=float("inf")), dict(hard_timeout_s=True)):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                SupervisorConfig(**overrides)


if __name__ == "__main__":
    unittest.main()
