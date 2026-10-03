"""Isolated timing reconciliation fixtures on valid saved replay artifacts.

Mutation checks bypass only the generic checksum/ledger verifier. They exercise
the added timing obligations directly; they do not establish full artifact
acceptance when the generic gate is bypassed.
"""

import copy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests import test_can_timing_supervised as fixtures
from cavlab.can_supervision import EvidenceCredits, ProtocolError, SupervisorConfig
from cavlab.can_supervised_replay import RowSet
from cavlab.can_timing_adapter import NativeTimingAssembler
from cavlab.can_timing_replay_verify import verify_timing_artifacts
from cavlab.can_timing_supervised import TimingReplaySupervisor
from cavlab.can_windowing import Frame


class IsolatedTimingReconciliationTests(unittest.TestCase):
    def fixture(self, **kwargs):
        # The shared helper registers TemporaryDirectory cleanup on this case.
        _, result, root, events = fixtures.TimingSupervisorTests.run_fixture(self, **kwargs)
        self.assertTrue(result['operational_success'], result)
        return root/'run', events

    @staticmethod
    def save_events(directory, events):
        (directory/'events.jsonl').write_text(
            ''.join(json.dumps(event, allow_nan=False) + '\n' for event in events),
            encoding='utf-8')

    def isolated_rejection(self, directory, events, reason):
        self.save_events(directory, events)
        with patch('cavlab.can_timing_replay_verify.verify_artifacts', return_value={}):
            with self.assertRaisesRegex(ValueError, reason):
                verify_timing_artifacts(directory)

    def test_valid_artifacts_pass_both_generic_and_timing_reconciliation(self):
        directory, _ = self.fixture()
        result = verify_timing_artifacts(directory)
        self.assertIs(result['artifact_consistent'], True)
        self.assertIs(result['timing_evidence_consistent'], True)
        self.assertEqual(result['verified_timing_windows'], 7)

    def test_boolean_interval_and_reference_are_not_numeric_proof(self):
        selected_profile = dict(schema_version=1, minimum_intervals=1, max_source_gap_s=1.,
            ids={'256': dict(interval_count=100, median_interval_s=1., supported=True)},
            excluded_ids={})
        directory, original = self.fixture(ids=[256]*128, stamps=[0.]*128,
                                           profile_override=selected_profile)
        for index, field, boolean in ((1, 5, False), (0, 6, True)):
            with self.subTest(field='interval' if field == 5 else 'reference'):
                events = copy.deepcopy(original)
                outcome = next(event for event in events if event['type'] == 'window_outcome')
                # False == 0.0 and True == 1.0: equality alone cannot reject these.
                self.assertEqual(outcome['timing_evidence'][index][field], boolean)
                outcome['timing_evidence'][index][field] = boolean
                self.isolated_rejection(directory, events, 'timing_arrival_proof_shape')

    def test_boolean_coverage_count_is_not_an_integer_count(self):
        directory, events = self.fixture()
        outcome = next(event for event in events if event['type'] == 'window_outcome')
        self.assertEqual(outcome['timing_coverage']['unsupported_id_count'], 0)
        outcome['timing_coverage']['unsupported_id_count'] = False
        self.isolated_rejection(directory, events, 'timing_coverage_or_epoch_reconciliation')

    def test_response_clock_and_acceptance_contradictions_are_rejected(self):
        directory, original = self.fixture()
        mutations = {
            'receipt_before_dispatch': lambda event: event['timing_response'].update(
                response_received_at=event['dispatch_at'] - .001),
            'incorrect_response_age': lambda event: event['timing_response'].update(
                response_age_s=event['timing_response']['response_age_s'] + .001),
            'contradictory_deadline_acceptance': lambda event: event['timing_response'].update(
                accepted_before_deadline=False),
            'boolean_deadline_acceptance': lambda event: event['timing_response'].update(
                accepted_before_deadline=1),
            'terminal_clock_differs_from_response': lambda event: event.update(
                terminal_at=event['terminal_at'] + .001),
            'finite_clock_differs_from_response': lambda event: event.update(
                received_at=event['received_at'] + .001),
        }
        for name, mutate in mutations.items():
            with self.subTest(contradiction=name):
                events = copy.deepcopy(original)
                outcome = next(event for event in events if event.get('category') in
                               ('timely_finite', 'delayed_finite'))
                mutate(outcome)
                self.isolated_rejection(directory, events, 'timing_response_reconciliation')

    def test_response_compute_contradictions_are_rejected(self):
        directory, original = self.fixture()
        for changed in ('mismatched_elapsed', 'boolean_elapsed', 'negative_elapsed'):
            with self.subTest(contradiction=changed):
                events = copy.deepcopy(original)
                outcome = next(event for event in events if event.get('category') in
                               ('timely_finite', 'delayed_finite'))
                response = outcome['timing_response']
                response['compute_s'] = {
                    'mismatched_elapsed': outcome['worker_elapsed_s'] + .001,
                    'boolean_elapsed': False, 'negative_elapsed': -.001,
                }[changed]
                self.isolated_rejection(directory, events, 'timing_response_reconciliation')

    def test_source_reset_reason_and_acceptance_are_reconciled(self):
        stamps = [i*.01 + (3 if i >= 70 else 0) for i in range(256)]
        directory, original = self.fixture(stamps=stamps)
        for field, value in (('reason', 'window_ready'), ('accepted', False), ('epoch', True)):
            with self.subTest(field=field):
                events = copy.deepcopy(original)
                reset = next(event for event in events if event['type'] == 'source_reset')
                reset[field] = value
                self.isolated_rejection(directory, events, 'timing_source_gap_reset_reconciliation')

    def test_source_reset_report_count_is_reconciled(self):
        stamps = [i*.01 + (3 if i >= 70 else 0) for i in range(256)]
        directory, events = self.fixture(stamps=stamps)
        path = directory/'summary.json'
        summary = json.loads(path.read_bytes())
        self.assertEqual(summary['captures'][0]['source_resets'], {'source_gap_reset': 1})
        summary['captures'][0]['source_resets'] = {'source_gap_reset': 2}
        path.write_text(json.dumps(summary), encoding='utf-8')
        self.isolated_rejection(directory, events, 'timing_source_gap_reset_reconciliation')

    def test_omitted_source_reset_record_is_reconciled(self):
        stamps = [i*.01 + (3 if i >= 70 else 0) for i in range(256)]
        directory, events = self.fixture(stamps=stamps)
        events = [event for event in events if event['type'] != 'source_reset']
        self.isolated_rejection(directory, events, 'timing_source_gap_reset_reconciliation')

    def test_omitted_native_span_remains_required_even_when_other_spans_cover_its_rows(self):
        directory, events = self.fixture()
        omitted = next(event for event in events if event['type'] == 'window_outcome'
                       and event['first_row'] == 64)
        events.remove(omitted)
        remaining_rows = {item[0] for event in events if event['type'] == 'window_outcome'
                          for item in event['timing_evidence']}
        self.assertTrue(set(range(64, 128)).issubset(remaining_rows))
        self.isolated_rejection(directory, events, 'missing_or_duplicate_native_timing_opportunity')

    def test_duplicate_native_span_cannot_replace_a_missing_opportunity(self):
        directory, events = self.fixture()
        first = next(event for event in events if event['type'] == 'window_outcome')
        missing = next(event for event in events if event['type'] == 'window_outcome'
                       and event['first_row'] == 64)
        events.remove(missing)
        events.append(copy.deepcopy(first))
        self.isolated_rejection(directory, events, 'missing_or_duplicate_native_timing_opportunity')


class TimingAcknowledgementRejectionTests(unittest.TestCase):
    def test_excess_ack_cannot_mark_eligible_arrivals_before_credit_validation(self):
        selected_profile = dict(schema_version=1, minimum_intervals=1, max_source_gap_s=1.,
            ids={'256': dict(interval_count=100, median_interval_s=.01, supported=True)},
            excluded_ids={})
        assembler = NativeTimingAssembler(selected_profile)
        for row in range(64):
            observed = assembler.ingest(Frame(row*.01, 256, 1, (row,)), row)
        job = SimpleNamespace(capture_id='fixture', first_row=0, frames=observed.window)
        record = SimpleNamespace(eligible_acknowledged=RowSet(64))
        supervisor = TimingReplaySupervisor.__new__(TimingReplaySupervisor)
        supervisor.config = SupervisorConfig(threshold=.5)
        supervisor.credits = EvidenceCredits(supervisor.config)
        reservation = supervisor.credits.reserve()
        supervisor.credits.produce(reservation, 100)
        supervisor.credits.mark_sent(1)
        supervisor.writer = SimpleNamespace(generation=1)
        supervisor.unacked = {1: (job, False)}
        supervisor.delivery = {1: {'finite': True, 'alarm': False}}
        supervisor.by_name = {'fixture': record}
        self.assertEqual(sum(bool(frame.flags & 1) for frame in observed.window), 63)
        with self.assertRaisesRegex(ProtocolError, 'ACK regressed or exceeds'):
            supervisor.acknowledge(2, 1.)
        self.assertEqual(record.eligible_acknowledged.count, 0)
        self.assertEqual(supervisor.credits.acknowledged, 0)
        self.assertEqual(set(supervisor.unacked), {1})


if __name__ == '__main__':
    unittest.main()
