"""Tiny fixtures only; no actual preparation data, lease or output acceptance."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import audit_preparation_002 as audit


def source():
    f = np.zeros(8, dtype=[('timestamp', 'f8'), ('can_id', 'u4'), ('dlc', 'u1'), ('payload', 'u1', (8,)), ('label', 'u1')])
    f['timestamp'] = [0, .1, .1, .2, 2, 2.1, 2.2, 2.3]
    f['can_id'] = [1, 2, 1, 2, 1, 2, 1, 2]; f['dlc'] = [1, 1, 2, 0, 1, 2, 1, 1]
    f['payload'] = np.arange(64, dtype=np.uint8).reshape(8, 8)
    return f


def snapshots(f, selected, vocab):
    output = {key: np.zeros((len(selected),)+shape, dtype=dtype) for key, (dtype, shape) in audit.schema(len(vocab)).items()}
    output['history_ref'][:] = -1; output['lag_ref'][:] = -1
    for i, row in enumerate(selected):
        output['source_row'][i] = row
        for key in ('timestamp', 'can_id', 'dlc', 'payload'): output[key][i] = f[key][row]
        output['id_code'][i] = next((j+1 for j, ident in enumerate(vocab) if ident == f['can_id'][row]), 0)
        begin = 0
        for edge in range(1, row+1):
            if f['timestamp'][edge]-f['timestamp'][edge-1] > 1: begin = edge
        for column, ident in enumerate(vocab):
            past = [j for j in range(begin, row) if f['can_id'][j] == ident]
            if past:
                previous = past[-1]; output['history_ref'][i, column] = previous
                for key in ('timestamp', 'dlc', 'payload'): output['history_'+key][i, column] = f[key][previous]
            if f['can_id'][row] == ident:
                for lag, previous in enumerate(past[::-1][:2]):
                    output['lag_ref'][i, lag] = previous
                    for key in ('timestamp', 'dlc', 'payload'): output['lag_'+key][i, lag] = f[key][previous]
    return output


class PreparationAuditFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls): audit.load_numpy()

    def setUp(self):
        self.raw = source(); self.selected = np.array([0, 2, 4, 7], np.int64); self.vocab = np.array([1, 2])
        self.packed = snapshots(self.raw, self.selected, self.vocab)

    def test_every_content_and_sample_latest_across_ties_and_gap(self):
        boundaries, present = audit.validate_cache(self.raw, self.packed, self.selected, self.vocab)
        np.testing.assert_array_equal(boundaries, [0, 4]); self.assertGreater(present, 0)
        samples = audit.check_sample_latest(self.raw, self.packed, self.selected, self.vocab, boundaries)
        self.assertEqual([sample['selected_index'] for sample in samples], [0, 2, 3])

    def test_corrupt_reference_payload_and_current_content_reject(self):
        self.packed['history_payload'][-1, 0, 0] ^= 1
        with self.assertRaisesRegex(ValueError, 'payload'): audit.validate_cache(self.raw, self.packed, self.selected, self.vocab)
        self.packed = snapshots(self.raw, self.selected, self.vocab); self.packed['can_id'][1] = 99
        with self.assertRaisesRegex(ValueError, 'Current source'): audit.validate_cache(self.raw, self.packed, self.selected, self.vocab)

    def test_future_cross_run_and_absent_content_reject(self):
        for kind in ('future', 'cross_run', 'absent'):
            p = snapshots(self.raw, self.selected, self.vocab)
            if kind == 'future': p['history_ref'][1, 0] = 2
            if kind == 'cross_run':
                p['history_ref'][2, 0] = 2
                p['history_payload'][2, 0] = self.raw['payload'][2]; p['history_timestamp'][2, 0] = self.raw['timestamp'][2]; p['history_dlc'][2, 0] = self.raw['dlc'][2]
            if kind == 'absent': p['history_payload'][0, 0, 0] = 1
            with self.subTest(kind=kind), self.assertRaises(ValueError): audit.validate_cache(self.raw, p, self.selected, self.vocab)

    def test_sample_latest_catches_valid_but_stale_content(self):
        p = snapshots(self.raw, self.selected, self.vocab)
        # Last row's ID1 predecessor6 exists. Substitute older4 with real source
        # content: content/past validation alone is insufficient for latestness.
        p['history_ref'][-1, 0] = 4
        for key in ('payload', 'timestamp', 'dlc'): p['history_'+key][-1, 0] = self.raw[key][4]
        boundaries, _ = audit.validate_cache(self.raw, p, self.selected, self.vocab)
        with self.assertRaisesRegex(ValueError, 'latest'): audit.check_sample_latest(self.raw, p, self.selected, self.vocab, boundaries)

    def test_unknown_zero_own_history_and_source_timing(self):
        f = self.raw.copy(); f['can_id'][2] = 99; packed = snapshots(f, self.selected, self.vocab)
        audit.validate_cache(f, packed, self.selected, self.vocab)
        self.assertEqual(packed['id_code'][1], 0)
        f['timestamp'][3] = -.1
        with self.assertRaisesRegex(ValueError, 'reversal'): audit.time_boundaries(f)

    def test_selected_task_signed_dense_bits_and_activation(self):
        fields = [dict(global_index=0, can_id=1, positions_lsb=[0, 3], width=2, signed=False, native_cardinality=4, task_dlcs=[1]),
                  dict(global_index=1, can_id=1, positions_lsb=[3, 0], width=2, signed=True, native_cardinality=4, task_dlcs=[1, 2])]
        values = audit.selected_task_counts(fields, self.packed)
        # ID1 selected payload byte0 values0,16,32; first field ignores DLC2 row2.
        self.assertEqual(values['0'], [[0, 2]])
        self.assertEqual(values['1'], [[0, 3]])
        packed = {key: value.copy() for key, value in self.packed.items()}; packed['payload'][0, 0] = 1
        self.assertIn([-2, 1], audit.selected_task_counts(fields, packed)['1'])

    def test_qualification_thresholds_modal_tie_and_empty(self):
        specs = [dict(global_index=0, native_minimum=0, native_maximum=3), dict(global_index=1, native_minimum=0, native_maximum=1)]
        counts = {'first': {'0': [[0, 32], [1, 32]]}, 'second': {'0': [[0, 32], [1, 32]]}}
        result = audit.qualification(specs, counts)
        self.assertTrue(result['0']['qualified']); self.assertEqual(result['0']['modal_native_value'], 0)
        self.assertEqual(result['0']['selected_observations'], 128); self.assertEqual(result['0']['nonmodal_observations'], 64)
        self.assertFalse(result['1']['qualified']); self.assertIsNone(result['1']['modal_native_value'])
        bad = copy.deepcopy(counts); bad['first']['0'] = [[0, 1], [0, 2]]
        with self.assertRaises(ValueError): audit.qualification(specs, bad)

    def test_count_table_invariants_and_terminal_owner(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); arrays = {key: np.zeros((3, 64), np.int64) for key in ('a_observed', 'a_changed', 'b_observed', 'b_ones')}
            np.savez(root/'counts.npz', **arrays); audit.count_tables(root/'counts.npz', 2)
            arrays['a_changed'][1, 0] = 1; np.savez(root/'bad.npz', **arrays)
            with self.assertRaises(ValueError): audit.count_tables(root/'bad.npz', 2)
            (root/'PROGRESS.json').write_text(json.dumps(dict(phase='complete', complete=True, pid=100)))
            (root/'PREPARATION.json').write_text(json.dumps(dict(schema='packed-causal-features-002-v1', complete=True)))
            audit.terminal(root, lambda pid: False)
            with self.assertRaisesRegex(ValueError, 'live'): audit.terminal(root, lambda pid: True)


if __name__ == '__main__': unittest.main()
