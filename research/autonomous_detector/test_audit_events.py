"""Tiny independent event-auditor fixtures; no worker or full result execution."""
import json
import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
import audit_events as audit


def frames(n=192):
    f = np.zeros(n, dtype=[('timestamp', 'f8'), ('label', 'u1')])
    f['timestamp'] = np.arange(n)/64
    return f


class EventAuditTests(unittest.TestCase):
    def test_optional_benign_intervals_and_explicit_attack_timebase(self):
        rows = [dict(capture='clean', role='benign', family='benign', split='cal'),
                dict(capture='attack', role='attack', family='f', split='test')]
        entries = [dict(id=r['capture'], role=r['role'], family=r['family'], split=r['split']) for r in rows]
        entries[1].update(interval_timebase='capture_elapsed', attack_intervals=[[1, 2]])
        document = dict(captures=entries)
        self.assertEqual(audit.qualified_intervals(rows, document), {'clean': [], 'attack': [[1, 2]]})
        for timebase in (None, 'absolute', ''):
            changed = copy.deepcopy(document); changed['captures'][1]['interval_timebase'] = timebase
            with self.subTest(timebase=timebase), self.assertRaises(ValueError): audit.qualified_intervals(rows, changed)
        for intervals in (None, [], [[0, True]], [[0, float('inf')]], [[2, 1]], [[-1, 1]], [[1, 2, 3]], '1,2'):
            changed = copy.deepcopy(document); changed['captures'][1]['attack_intervals'] = intervals
            with self.subTest(intervals=intervals), self.assertRaises(ValueError): audit.qualified_intervals(rows, changed)
        missing = copy.deepcopy(document); del missing['captures'][1]['attack_intervals']
        with self.assertRaises(ValueError): audit.qualified_intervals(rows, missing)

    def test_published_identity_and_benign_event_contradictions(self):
        rows = [dict(capture='clean', role='benign', family='benign', split='test')]
        valid = dict(captures=[dict(id='clean', role='benign', family='benign', split='test')])
        for key, value in (('role', 'attack'), ('family', 'other'), ('split', 'cal'), ('attack_intervals', [[0, 1]])):
            changed = copy.deepcopy(valid); changed['captures'][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): audit.qualified_intervals(rows, changed)
        duplicate = copy.deepcopy(valid); duplicate['captures'].append(duplicate['captures'][0])
        with self.assertRaises(ValueError): audit.qualified_intervals(rows, duplicate)
        with self.assertRaises(ValueError): audit.qualified_intervals(rows, dict(captures=[]))

    def test_target_crossings_are_distinct_from_collateral_window_hits(self):
        f = frames(); f['label'][[64, 96, 128]] = 1
        w = audit.source_windows(f); flags = np.ones(len(w['start']), bool)
        error = np.zeros(len(f)); error[96] = 2
        unavailable = np.zeros(len(f), bool); unavailable[128] = True
        row = dict(capture='example', family='family')
        value = audit.event_record(row, f, w, flags, error, np.zeros(len(f), bool), unavailable, 1., [1., 2.], 0)
        self.assertEqual(value['status'], 'hit')
        self.assertEqual(value['delay_s'], 31/64)  # first eligible window ends row95
        self.assertEqual(value['positive_frames'], 3)
        self.assertEqual(value['positive_frame_crossings'], 2)
        self.assertEqual(value['positive_frame_delay_s'], .5)
        self.assertEqual(value['positive_frames_after_first_second'], 1)
        self.assertEqual(value['crossings_after_first_second'], 1)
        self.assertEqual(value['unsupported_positive_frames'], 1)
        self.assertEqual(value['novel_positive_frames'], 0)

    def test_strict_cutoff_novelty_and_after_first_positive_origin(self):
        f = frames(); f['label'][[96, 160]] = 1; w = audit.source_windows(f)
        error = np.zeros(len(f)); error[96] = 1
        novelty = np.zeros(len(f), bool); novelty[160] = True
        value = audit.event_record(dict(capture='x_masquerade', family='f'), f, w, np.zeros(len(w['start']), bool),
                                   error, novelty, np.zeros(len(f), bool), 1., [1., 2.5], 0)
        self.assertEqual(value['status'], 'miss'); self.assertTrue(value['derived'])
        self.assertEqual(value['positive_frame_crossings'], 1)
        self.assertEqual(value['positive_frame_delay_s'], 1.)
        self.assertEqual(value['positive_frames_after_first_second'], 1)
        self.assertEqual(value['crossings_after_first_second'], 1)

    def test_no_positive_and_gap_unscorable_are_explicit(self):
        f = frames(); w = audit.source_windows(f)
        row = dict(capture='x', family='f'); flag = np.ones(len(w['start']), bool)
        value = audit.event_record(row, f, w, flag, np.zeros(len(f)), np.zeros(len(f), bool), np.zeros(len(f), bool), 1., [1., 2.], 0)
        self.assertEqual(value['status'], 'unscorable'); self.assertIsNone(value['delay_s'])
        self.assertEqual(value['positive_frames'], 0); self.assertIsNone(value['positive_frame_delay_s'])
        f['label'][64] = 1; f['timestamp'][64:] += 2
        w = audit.source_windows(f)
        # windows containing row64 cross the gap except one beginning row64;
        # explicitly invalidate that final source window to test no eligible hit.
        w['valid'][:] = False
        value = audit.event_record(row, f, w, flag, np.ones(len(f))*2, np.zeros(len(f), bool), np.zeros(len(f), bool), 1., [3., 4.], 0)
        self.assertEqual(value['status'], 'unscorable')
        self.assertEqual(value['positive_frame_crossings'], 1)

    def test_summaries_interpolate_delays_and_keep_derived_separate(self):
        base = dict(positive_frames=2, positive_frame_crossings=1, positive_frames_after_first_second=1, crossings_after_first_second=0)
        events = [dict(base, status='hit', delay_s=1., derived=False), dict(base, status='hit', delay_s=3., derived=False),
                  dict(base, status='miss', delay_s=None, derived=False), dict(base, status='unscorable', delay_s=None, derived=True)]
        summary = audit.summarize_events(events)
        self.assertEqual(summary['hit'], 2); self.assertEqual(summary['miss'], 1)
        self.assertEqual(summary['unscorable'], 1); self.assertEqual(summary['median_delay_s'], 2.)
        self.assertAlmostEqual(summary['p95_delay_s'], 2.9)
        cohorts = audit.cohort_events(events)
        self.assertEqual(cohorts['original']['positive_frames'], 6)
        self.assertIsNone(cohorts['derived']['p95_delay_s'])
        self.assertEqual(cohorts['derived']['unscorable'], 1)

    def test_parameter_formula_includes_padding_embedding_and_all_biases(self):
        config = dict(architecture='IDembedding16_MLP128ReLU64ReLU', input_dim=10, slots=8, vocab_size=2)
        self.assertEqual(audit.model_parameters(config), 48+3456+8256+520)
        config['architecture'] = 'other'
        with self.assertRaises(ValueError): audit.model_parameters(config)

    def test_descriptive_seed_variation(self):
        stats = audit.statistics([1., 2., 3.])
        self.assertEqual(stats['mean'], 2.); self.assertAlmostEqual(stats['population_std'], (2/3)**.5)
        metrics = {}
        for config in audit.CONFIGS:
            for index, seed in enumerate(audit.SEEDS):
                metrics[config+'_'+str(seed)] = dict(primary=dict(precision=.1+index*.1, recall=.2, f1=.3, fpr=.4),
                    full=dict(precision=.2, recall=.3, f1=.4, fpr=.5), original_macro_recall=.6,
                    clean={'clean': dict(fpr=.1, episodes=1+index, episodes_per_hour=2., occupied_fraction=.2)})
        supplement = audit.seed_supplement(metrics)
        self.assertEqual(supplement['decoded_context']['cohorts']['primary']['precision']['values'], [.1, .2, .30000000000000004])
        self.assertEqual(supplement['raw_context']['clean']['clean']['episodes']['mean'], 2.)
        with self.assertRaises(ValueError): audit.statistics([None, 1., 2.])

    def test_window_flags_reconstructed_from_saved_frames(self):
        f = frames(96); f['label'][70] = 1; w = audit.source_windows(f)
        error = np.zeros((96, 9), np.float32); novel = np.zeros(96, bool)
        unavailable = np.zeros((96, 3), bool); unavailable[40, 1] = True; error[40, 3:6] = np.nan
        score = np.zeros((2, 9), np.float32); unsupported = np.zeros((2, 9), bool); unsupported[:, 3:6] = True
        saved = dict(w, score=score, novelty=np.zeros(2, bool), unsupported=unsupported,
                     residual_alert=np.zeros((2, 9), bool), flag=unsupported.copy())
        _, flags = audit.recompute_flags(f, error, novel, unavailable, np.ones(9), saved)
        self.assertTrue(flags[:, 3:6].all())
        saved['flag'][:] = False
        with self.assertRaisesRegex(ValueError, 'composite'):
            audit.recompute_flags(f, error, novel, unavailable, np.ones(9), saved)

    def test_burden_union_and_compare_terminal_guard(self):
        f = frames(96); w = audit.source_windows(f)
        stats = audit.burden(f['timestamp'], w, np.ones(2, bool))
        self.assertEqual(stats['episodes'], 1)
        self.assertEqual(stats['occupied_fraction'], 1.)
        self.assertEqual(stats['valid_seconds'], 95/64)
        with tempfile.TemporaryDirectory() as path:
            Path(path, 'status.json').write_text(json.dumps(dict(status='scoring')))
            with self.assertRaisesRegex(ValueError, 'terminal'): audit.audit(path)
        with self.assertRaises(ValueError): audit.equal({'a': 2}, {'a': 1}, 'countercheck')


if __name__ == '__main__':
    unittest.main()
