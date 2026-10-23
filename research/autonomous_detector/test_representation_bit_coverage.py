"""Invented analytic combinations only; no corpus, model or scoring access."""
import unittest
import argparse
import contextlib
import pathlib
import tempfile
from unittest import mock
import numpy as np
import audit_representation_bit_coverage as audit_module
from decoder import Signal
from features import Layout
from audit_representation_bit_coverage import combination_coverage, id_dlc_histogram, normalization_support


class StructuralBitCoverageTests(unittest.TestCase):
    def test_raw_covers_every_present_bit_for_all_lengths(self):
        layout = Layout({7: [Signal('span', 8, 16, True, False)]}, np.array([7]), 'raw')
        for dlc in range(9):
            result = combination_coverage(layout, 7, dlc)
            self.assertEqual(result['missing_present_bit_positions'], [])
            self.assertEqual(result['represented_present_bits'], dlc*8)

    def test_partial_span_gap_while_residual_byte_is_active(self):
        layout = Layout({7: [Signal('span', 8, 16, True, False)]}, np.array([7]), 'decoded')
        result = combination_coverage(layout, 7, 2)
        self.assertEqual(result['missing_present_bit_positions'], list(range(8, 16)))
        self.assertTrue(result['partial_gap_while_other_fields_active'])
        self.assertEqual(result['active_fields'], 1)  # byte0 residual remains
        self.assertFalse(result['zero_active'])
        self.assertEqual(combination_coverage(layout, 7, 3)['missing_present_bit_positions'], [])

    def test_big_endian_gap_can_have_zero_active_fields(self):
        layout = Layout({7: [Signal('span', 7, 16, False, True)]}, np.array([7]), 'decoded')
        result = combination_coverage(layout, 7, 1)
        self.assertTrue(result['zero_active'])
        self.assertEqual(result['missing_present_bit_positions'], list(range(8)))
        self.assertEqual(result['category'], 'known_zero_active_present_bits_unrepresented')

    def test_active_overlapping_field_can_recover_short_prefix(self):
        messages = {7: [Signal('wide', 8, 16, True, False), Signal('prefix', 8, 8, True, False)]}
        layout = Layout(messages, np.array([7]), 'decoded')
        result = combination_coverage(layout, 7, 2)
        self.assertEqual(result['missing_present_bit_positions'], [])
        self.assertEqual(result['represented_present_bits'], 16)

    def test_unknown_and_zero_payload_remain_distinct(self):
        layout = Layout({}, np.array([7]), 'decoded')
        unknown = combination_coverage(layout, 8, 1)
        self.assertEqual(unknown['category'], 'unknown_id_separate_novelty')
        self.assertFalse(unknown['known_payload_coverage_gap'])
        zero = combination_coverage(layout, 7, 0)
        self.assertEqual(zero['category'], 'zero_payload_no_active_field')
        self.assertFalse(zero['coverage_gap'])

    def test_histogram_counts_without_label_or_payload_inputs(self):
        counts = id_dlc_histogram(np.array([7, 7, 8, 7]), np.array([2, 3, 8, 2]))
        self.assertEqual(counts, {(7, 2): 2, (7, 3): 1, (8, 8): 1})
        with self.assertRaises(ValueError):
            id_dlc_histogram(np.array([7]), np.array([9]))

    def test_zero_fitting_count_is_separate_from_scale_one(self):
        coverage = combination_coverage(Layout({}, np.array([7]), 'raw'), 7, 2)
        norm = {'7': {'count': [0, 5, 0, 0, 0, 0, 0, 0], 'scale': [1]*8}}
        support = normalization_support(coverage, norm)
        self.assertEqual(support['active_untrained_field_slots'], [0])
        self.assertEqual(support['fitting_counts_for_active_fields'], [0, 5])
        self.assertFalse(coverage['coverage_gap'])


class AuditOutputOwnershipTests(unittest.TestCase):
    @staticmethod
    @contextlib.contextmanager
    def lease(*args, **kwargs):
        yield

    def args(self, path):
        return argparse.Namespace(out=str(path), evaluation_frozen=str(path.parent/'fake-evaluation/FROZEN.json'))

    def test_preexisting_directory_is_never_modified_on_rejection(self):
        with tempfile.TemporaryDirectory() as temp:
            out = pathlib.Path(temp)/'prior'; out.mkdir()
            sentinel = out/'sentinel'; sentinel.write_bytes(b'preserve')
            with mock.patch.object(audit_module, 'numerical_lease', self.lease):
                with self.assertRaises(FileExistsError):
                    audit_module.audit(self.args(out))
            self.assertEqual([p.name for p in out.iterdir()], ['sentinel'])
            self.assertEqual(sentinel.read_bytes(), b'preserve')

    def test_blocked_owner_creates_no_output_or_failure_receipt(self):
        @contextlib.contextmanager
        def blocked(*args, **kwargs):
            raise RuntimeError('Foreign numerical owner')
            yield
        with tempfile.TemporaryDirectory() as temp:
            out = pathlib.Path(temp)/'new'
            with mock.patch.object(audit_module, 'numerical_lease', blocked):
                with self.assertRaises(RuntimeError):
                    audit_module.audit(self.args(out))
            self.assertEqual(list(pathlib.Path(temp).iterdir()), [])

    def test_preflight_failure_preserves_separate_receipt_without_output(self):
        with tempfile.TemporaryDirectory() as temp:
            out = pathlib.Path(temp)/'new'
            with mock.patch.object(audit_module, 'numerical_lease', self.lease), \
                 mock.patch.object(audit_module, '_corpus_audit', side_effect=ValueError('Invented preflight failure')):
                with self.assertRaises(ValueError):
                    audit_module.audit(self.args(out))
            self.assertFalse(out.exists())
            self.assertEqual(len(list(out.parent.glob('new.preflight-failure-*.json'))), 1)

    def test_only_newly_created_owned_output_receives_failure_status(self):
        with tempfile.TemporaryDirectory() as temp:
            out = pathlib.Path(temp)/'new'
            def failed(args, creation):
                out.mkdir(); creation['owned_output'] = True
                raise ValueError('Invented setup failure')
            with mock.patch.object(audit_module, 'numerical_lease', self.lease), \
                 mock.patch.object(audit_module, '_corpus_audit', side_effect=failed):
                with self.assertRaises(ValueError):
                    audit_module.audit(self.args(out))
            self.assertTrue((out/'STATUS.json').is_file())


if __name__ == '__main__':
    unittest.main()
