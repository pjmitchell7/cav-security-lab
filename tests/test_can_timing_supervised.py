"""Focused integration and saved-evidence checks on invented arrivals."""
import json
from pathlib import Path
import tempfile
import unittest

from cavlab.can_windowing import Frame
from cavlab.can_supervised_replay import SyntheticCapture, digest
from cavlab.can_supervision import SupervisorConfig
from cavlab.can_timing_supervised import TimingReplaySupervisor
from cavlab.can_timing_replay_verify import verify_timing_artifacts


class TimingSupervisorTests(unittest.TestCase):
    def run_fixture(self, ids=None, stamps=None, labels=None, scorer=None, writer=None, profile_override=None, **overrides):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        profile = {'schema_version': 1, 'minimum_intervals': 1, 'max_source_gap_s': 1.0,
                   'ids': {'256': {'interval_count': 100, 'median_interval_s': 0.01, 'supported': True},
                           '511': {'interval_count': 100, 'median_interval_s': 0.01, 'supported': False}},
                   'excluded_ids': {'511': 'invented fixture exclusion'}}
        if profile_override is not None:
            profile = profile_override
        (root/'profile.json').write_text(json.dumps(profile))
        cal = dict(schema_version=1, kind='timing_replay_calibration', threshold=0.5,
                   profile_sha256=digest(root/'profile.json'), historical_reference='invented fixture')
        (root/'calibration.json').write_text(json.dumps(cal))
        ids = [256]*256 if ids is None else ids
        stamps = [i*0.01 for i in range(len(ids))] if stamps is None else stamps
        source = SyntheticCapture('fixture', [Frame(t, cid, 1, (i%256,))
                                  for i,(t,cid) in enumerate(zip(stamps,ids))], labels)
        settings = dict(threshold=0.5, terminal_record_bytes=16384, startup_timeout_s=10,
                        hard_timeout_s=0.5, queued_max_age_s=5, writer_timeout_s=2,
                        graceful_stop_s=0.05, terminate_reap_s=0.2, pending_capacity=1)
        settings.update(overrides)
        supervisor = TimingReplaySupervisor([source], root/'run', root/'profile.json',
                    root/'calibration.json', SupervisorConfig(**settings), fixture=scorer, writer_spec=writer)
        result = supervisor.run()
        events = []
        if (root/'run/events.jsonl').exists():
            events = [json.loads(line) for line in (root/'run/events.jsonl').read_bytes().splitlines()]
        if result['operational_success']:
            verify_timing_artifacts(root/'run')
        return supervisor, result, root, events

    def test_finite_native_windows_and_separate_eligible_union(self):
        _, result, _, events = self.run_fixture()
        self.assertTrue(result['operational_success'], result)
        record = result['summary']['captures'][0]
        self.assertEqual(record['generated_windows'], 7)
        self.assertEqual(record['unique_finite_frames'], 256)
        self.assertEqual(record['unique_eligible_finite_arrivals'], 255)
        self.assertEqual(record['unique_eligible_acknowledged_arrivals'], 255)
        self.assertEqual(record['healthy_ineligible_windows'], 0)
        outcomes = [e for e in events if e['type']=='window_outcome']
        self.assertEqual([(e['first_row'],e['after_last_row']) for e in outcomes],
                         [(i,i+64) for i in range(0,193,32)])

    def test_healthy_all_ineligible_has_no_negative_or_restart(self):
        _, result, _, events = self.run_fixture(ids=[512]*128)
        self.assertTrue(result['operational_success'], result)
        self.assertEqual(result['summary']['scorer_restarts'], 0)
        self.assertEqual(result['summary']['captures'][0]['healthy_ineligible_windows'], 3)
        for event in events:
            if event['type']=='window_outcome':
                self.assertEqual(event['reason'], 'no_eligible_arrivals')
                self.assertEqual(event['scorer_health'], 'healthy')
                self.assertIsNone(event['score'])
                self.assertIsNone(event['model_alarm'])
                self.assertIsNone(event['received_at'])
                self.assertIsNotNone(event['timing_response']['response_received_at'])

    def test_gap_keeps_alignment_and_marks_crossing_coverage(self):
        stamps = [i*0.01 + (3 if i>=70 else 0) for i in range(256)]
        _, result, _, events = self.run_fixture(stamps=stamps)
        self.assertTrue(result['operational_success'], result)
        outcomes = [e for e in events if e['type']=='window_outcome']
        self.assertEqual(len(outcomes), 7)
        self.assertEqual(sum(e['timing_coverage']['crosses_source_gap'] for e in outcomes), 2)
        self.assertEqual(result['summary']['captures'][0]['source_resets'], {'source_gap_reset':1})

    def test_gap_on_window_boundary_is_named_and_retains_window(self):
        stamps = [i*0.01 + (3 if i>=63 else 0) for i in range(128)]
        _, result, _, events = self.run_fixture(stamps=stamps, ids=[256]*128)
        self.assertTrue(result['operational_success'], result)
        self.assertEqual(result['summary']['captures'][0]['source_resets'], {'source_gap_reset':1})
        self.assertEqual(len([e for e in events if e['type']=='window_outcome']),3)

    def test_terminal_evidence_budget_and_transport_extrema(self):
        from cavlab.can_timing_worker import encode_timing_message
        message = dict(type='TIMING_SCORE', version=1, run_id='b'*32,
                       generation=1, window_id=128000000, request_id=128000000,
                       frames=[[1.7976931348623157e308, 0x1fffffff, 8, [255]*8,
                                0.0, 0.0, 5, False] for _ in range(64)])
        self.assertLessEqual(len(encode_timing_message(message)),65540)
        _, result, _, events = self.run_fixture(ids=[0x1fffffff]*128,
                                              stamps=[1.7976931348623157e308]*128)
        self.assertTrue(result['operational_success'], result)
        for event in events:
            if event['type']=='window_outcome':
                self.assertLessEqual(len(json.dumps(event, separators=(',',':')).encode()),16384)

    def test_tie_is_eligible_but_first_observation_is_not(self):
        stamps = [0,0]+[i*0.01 for i in range(2,128)]
        _, result, _, events = self.run_fixture(stamps=stamps, ids=[256]*128)
        self.assertTrue(result['operational_success'], result)
        first = next(e for e in events if e['type']=='window_outcome' and e['first_row']==0)
        self.assertEqual(first['score'], 1.0)
        self.assertEqual(first['timing_evidence'][0][3], 18)
        self.assertEqual(first['timing_evidence'][1][3], 5)

    def test_hung_scorer_recovery_preserves_source_history_and_losses(self):
        _, result, _, events = self.run_fixture(scorer={'fixture':'hang_first'}, hard_timeout_s=0.06)
        self.assertTrue(result['operational_success'], result)
        self.assertEqual(result['summary']['scorer_restarts'], 1)
        outcomes = [e for e in events if e['type']=='window_outcome']
        self.assertEqual(len(outcomes), 7)
        self.assertEqual(len({e['window_id'] for e in outcomes}), 7)
        self.assertTrue(any(e['reason']=='hard_timeout' for e in outcomes))

    def test_paced_queue_losses_remain_original_opportunities(self):
        _, result, _, events = self.run_fixture(stamps=[0]*512, ids=[256]*512,
                scorer={'fixture':'sleep','sleep_s':0.02}, mode='paced_stress')
        self.assertTrue(result['operational_success'], result)
        self.assertEqual(result['summary']['counts']['generated'], 15)
        self.assertGreater(result['summary']['counts']['discarded'],0)
        self.assertEqual(len([e for e in events if e['type']=='window_outcome']),15)

    def test_writer_failure_cannot_be_operational_completion(self):
        _, result, root, _ = self.run_fixture(writer={'kind':'hang'}, writer_timeout_s=0.2)
        self.assertFalse(result['operational_success'])
        self.assertFalse((root/'run/completion.json').exists())

    def test_malformed_reply_is_terminal_protocol_fault(self):
        _, result, _, _ = self.run_fixture(scorer={'fixture':'malformed'})
        self.assertFalse(result['operational_success'])
        self.assertEqual(result['summary']['scorer_restarts'], 0)

    def test_original_labels_are_joined_after_scoring(self):
        _, result, _, events = self.run_fixture(labels=[i==100 for i in range(256)])
        self.assertTrue(result['operational_success'], result)
        for event in events:
            if event['type']=='window_outcome':
                self.assertEqual(event['post_score_attack_label'], event['first_row'] <=100<event['after_last_row'])

    def test_small_evidence_budget_refused(self):
        with self.assertRaisesRegex(ValueError, 'budget'):
            self.run_fixture(terminal_record_bytes=4096)

    def test_large_profile_uses_file_bounds_not_transport_map_bounds(self):
        profile = dict(schema_version=1, minimum_intervals=1, max_source_gap_s=1.,
            excluded_ids={}, ids={str(i): dict(interval_count=100,
                   median_interval_s=.01,supported=True) for i in range(257)})
        _, result, _, _ = self.run_fixture(profile_override=profile, ids=[256]*128)
        self.assertTrue(result['operational_success'], result)

    def test_timing_verifier_requires_every_native_opportunity(self):
        from unittest.mock import patch
        _, result, root, _ = self.run_fixture()
        self.assertTrue(result['operational_success'], result)
        # Isolate the additional timing obligation from the generic ledger gate.
        (root/'run/events.jsonl').write_text('')
        with patch('cavlab.can_timing_replay_verify.verify_artifacts', return_value={}):
            with self.assertRaisesRegex(ValueError,'missing_or_duplicate_native'):
                verify_timing_artifacts(root/'run')

    def test_zero_median_unsupported_profile_is_visible_and_verifiable(self):
        profile = dict(schema_version=1, minimum_intervals=1, max_source_gap_s=1.,
            excluded_ids={}, ids={'256': dict(interval_count=100,
                    median_interval_s=0.,supported=False)})
        _, result, _, _ = self.run_fixture(profile_override=profile, ids=[256]*128)
        self.assertTrue(result['operational_success'], result)
        self.assertEqual(result['summary']['captures'][0]['healthy_ineligible_windows'],3)


if __name__ == '__main__':
    unittest.main()
