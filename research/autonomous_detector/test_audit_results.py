"""Tiny independent-audit fixtures; never launches training or full scoring."""
import tempfile
import unittest
from pathlib import Path
import json
import copy
import numpy as np
import audit_results as audit


def frames(n=96):
    dtype = [('timestamp', 'f8'), ('can_id', 'u4'), ('dlc', 'u1'), ('payload', 'u1', (8,)), ('label', 'u1')]
    f = np.zeros(n, dtype=dtype); f['timestamp'] = np.arange(n)*.01
    f['can_id'] = 1; f['dlc'] = 1
    return f


class IndependentAuditTests(unittest.TestCase):
    def test_benign_optional_interval_metadata_and_attack_fail_closed(self):
        rows = [dict(capture='clean', role='benign', family='benign', split='cal'),
                dict(capture='attack', role='attack', family='f', split='test')]
        entries = [dict(id=r['capture'], role=r['role'], family=r['family'], split=r['split']) for r in rows]
        entries[1].update(interval_timebase='capture_elapsed', attack_intervals=[[0., 1.]])
        document = dict(captures=entries)
        audit.validate_interval_metadata(rows, document)  # missing benign intervals is intentional
        for intervals in (None, [], [[True, 1]], [[0, float('nan')]], [[2, 1]], [[-1, 1]], [[0]], '0,1'):
            altered = copy.deepcopy(document); altered['captures'][1]['attack_intervals'] = intervals
            with self.subTest(intervals=intervals), self.assertRaises(ValueError):
                audit.validate_interval_metadata(rows, altered)
        missing = copy.deepcopy(document); del missing['captures'][1]['attack_intervals']
        with self.assertRaises(ValueError): audit.validate_interval_metadata(rows, missing)

    def test_interval_manifest_identity_and_role_contract(self):
        rows = [dict(capture='clean', role='benign', family='benign', split='test')]
        valid = dict(captures=[dict(id='clean', role='benign', family='benign', split='test')])
        for key, value in (('role', 'attack'), ('family', 'other'), ('split', 'cal'), ('attack_intervals', [[0, 1]])):
            changed = copy.deepcopy(valid); changed['captures'][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): audit.validate_interval_metadata(rows, changed)
        changed = copy.deepcopy(valid); changed['captures'].append(changed['captures'][0])
        with self.assertRaises(ValueError): audit.validate_interval_metadata(rows, changed)
        with self.assertRaises(ValueError): audit.validate_interval_metadata(rows, dict(captures=[]))

    def test_exact_lattice_max_and_immutable_positive(self):
        f = frames(); f['label'][70] = 1
        error = np.repeat(np.arange(96, dtype=np.float32)[:, None], 9, axis=1)
        w = audit.reconstruct(f, error, np.zeros(96, bool), np.zeros((96, 3), bool))
        np.testing.assert_array_equal(w['start'], [0, 32])
        np.testing.assert_array_equal(w['end'], [63, 95])
        np.testing.assert_array_equal(w['score'][:, 0], [63, 95])
        np.testing.assert_array_equal(w['label'], [False, True])
        self.assertTrue(w['valid'].all())

    def test_gap_nonfinite_reverse_and_ties(self):
        for kind in ('gap', 'nan', 'reverse'):
            f = frames()
            if kind == 'gap': f['timestamp'][40:] += 2
            if kind == 'nan': f['timestamp'][40] = np.nan
            if kind == 'reverse': f['timestamp'][40] = .1
            w = audit.reconstruct(f, np.zeros((96, 9), np.float32), np.zeros(96, bool), np.zeros((96, 3), bool))
            self.assertFalse(w['valid'].any(), kind)
        f = frames(); f['timestamp'][20] = f['timestamp'][19]
        w = audit.reconstruct(f, np.zeros((96, 9), np.float32), np.zeros(96, bool), np.zeros((96, 3), bool))
        self.assertTrue(w['valid'].all())

    def test_mixed_unsupported_is_not_healthy(self):
        f = frames(); error = np.zeros((96, 9), np.float32)
        error[40, 3:6] = np.nan
        explicit = np.zeros((96, 3), bool); explicit[40, 1] = True
        w = audit.reconstruct(f, error, np.zeros(96, bool), explicit)
        self.assertTrue(w['unsupported'][:, 3:6].all())
        self.assertFalse(w['unsupported'][:, :3].any())
        self.assertTrue(np.isfinite(w['score']).all())
        flags = (w['score'] > 1) | w['unsupported'] | w['novelty'][:, None]
        self.assertTrue(flags[:, 3:6].all())
        with self.assertRaisesRegex(ValueError, 'availability'):
            audit.reconstruct(f, error, np.zeros(96, bool), np.zeros((96, 3), bool))

    def test_novel_nan_channel_and_all_missing(self):
        f = frames(64); error = np.full((64, 9), np.nan, np.float32)
        w = audit.reconstruct(f, error, np.ones(64, bool), np.zeros((64, 3), bool))
        self.assertTrue(np.isnan(w['score']).all()); self.assertTrue(w['novelty'].all())
        self.assertFalse(w['unsupported'].any())

    def test_tail_unknown_and_negative_residual_validation(self):
        novel = np.zeros(65, bool); novel[-1] = True
        unavailable = np.zeros((65, 3), bool)
        error = np.zeros((65, 9), np.float32); error[-1] = np.nan
        audit.check_frame_residuals(error, novel, unavailable)
        error[-1] = 0
        with self.assertRaisesRegex(ValueError, 'support'):
            audit.check_frame_residuals(error, novel, unavailable)
        error[-1] = np.nan; error[0, 0] = -1
        with self.assertRaisesRegex(ValueError, 'negative'):
            audit.check_frame_residuals(error, novel, unavailable)

    def test_active_fields_respect_every_required_byte(self):
        f = frames(4); f['can_id'] = [1, 1, 2, 99]; f['dlc'] = [0, 1, 1, 8]
        raw = {'specs': [dict(kind='byte', can_id=i, byte=0, mask=255) for i in (1, 2)]}
        decoded = {'specs': [dict(kind='signal', can_id=1, positions=[7, 8]), dict(kind='byte', can_id=2, byte=0, mask=1)]}
        novelty, unavailable = audit.unavailable_frames(f, np.array([1, 2]), raw, decoded)
        np.testing.assert_array_equal(novelty, [False, False, False, True])
        np.testing.assert_array_equal(unavailable[:, 0], [True, False, False, False])
        np.testing.assert_array_equal(unavailable[:, 1], [True, True, False, False])
        np.testing.assert_array_equal(unavailable[:, 1], unavailable[:, 2])

    def test_grouped_tie_ap_and_exceptional_rank(self):
        y = np.array([True, False, True, False])
        self.assertEqual(audit.average_precision(y, np.ones(4), np.zeros(4, bool)), .5)
        self.assertAlmostEqual(audit.average_precision(y, np.array([2., 1., 1., 0.]), np.zeros(4, bool)), 5/6)
        # Both explicit channels tie above finite scores; no NaN-as-negative.
        self.assertAlmostEqual(audit.average_precision(y, np.array([np.nan, np.nan, 1., 0.]), np.array([True, True, False, False])), 7/12)
        with self.assertRaises(ValueError):
            audit.average_precision(y, np.array([np.nan, 1., 1., 0.]), np.zeros(4, bool))
        self.assertIsNone(audit.average_precision(np.zeros(4, bool), np.ones(4), np.zeros(4, bool)))

    def test_clean_occupancy_and_episode_gap(self):
        record = dict(times=np.array([0., 1., 2., 3., 4.]), flags=np.array([[True], [True], [False], [True]]),
                      w=dict(start=np.array([0, 1, 2, 3]), end=np.array([1, 2, 3, 4]),
                             valid=np.ones(4, bool), continuity=np.zeros(4, int)))
        value = audit.clean_metrics(record, 0)
        self.assertEqual(value['valid_seconds'], 4.)
        self.assertEqual(value['occupied_seconds'], 3.)
        self.assertEqual(value['episodes'], 2)
        self.assertEqual(value['fpr'], .75)

    def test_terminal_guard_and_subset_comparator(self):
        with tempfile.TemporaryDirectory() as path:
            Path(path, 'status.json').write_text(json.dumps({'status': 'scoring'}))
            with self.assertRaisesRegex(ValueError, 'terminal'):
                audit.audit(path)
        audit.compare({'a': [{'b': .2, 'extra': 1}]}, {'a': [{'b': .2}]}, 'subset')
        with self.assertRaises(ValueError):
            audit.compare({'a': [{'b': .21}]}, {'a': [{'b': .2}]}, 'mismatch')

    def test_simultaneous_strict_gate_includes_full_derived_pool(self):
        def record(name, role, family, positive, detected):
            n = len(positive)
            score = np.zeros((n, 1), np.float32)
            flags = np.asarray(detected, bool)[:, None]
            return dict(row=dict(capture=name, role=role, family=family), times=np.arange(n+1, dtype=float),
                        w=dict(label=np.asarray(positive, bool), valid=np.ones(n, bool), score=score,
                               novelty=np.zeros(n, bool), unsupported=np.zeros((n, 1), bool),
                               start=np.arange(n), end=np.arange(n)+1, continuity=np.zeros(n, int)),
                        flags=flags, residual=flags)
        records = [record('attack'+str(i), 'attack', str(i), [True]*10, [True]*7+[False]*3) for i in range(6)]
        records.append(record('clean', 'benign', 'benign', [False]*10, [False]*10))
        at_boundary = audit.summarize(records, 0)
        self.assertAlmostEqual(at_boundary['original_macro_recall'], .7)
        self.assertFalse(at_boundary['development_metric_gate'])
        for r in records[:-1]: r['flags'][:] = True; r['residual'][:] = True
        self.assertTrue(audit.summarize(records, 0)['development_metric_gate'])
        records.append(record('attack_masquerade', 'attack', '0', [True]*100, [False]*100))
        summary = audit.summarize(records, 0)
        self.assertEqual(summary['primary']['recall'], 1.)
        self.assertLess(summary['full']['recall'], .7)
        self.assertFalse(summary['development_metric_gate'])
        self.assertFalse(summary['goal_complete'])


if __name__ == '__main__':
    unittest.main()
