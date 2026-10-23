"""Analytic training-weight and identity checks; no captured data or GPU."""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'
import unittest
import numpy as np
import torch
from training_002 import metadata_modes, grouped_field_loss, query_pairs


class Training002Tests(unittest.TestCase):
    def test_real_feature_network_objective_integration_and_gradients(self):
        from types import SimpleNamespace
        from features_002 import CausalSnapshots, stack_snapshots
        from network_002 import ChangeNetwork, ConditionNetwork
        from training_002 import a_training_loss, b_training_loss
        snapshots = CausalSnapshots(np.array([10, 20]), 'invented')
        selected = []
        for i, ident in enumerate([10, 20, 10, 20, 10, 20, 10, 20]):
            payload = np.array([i % 2, i * 7, 0, 0, 0, 0, 0, 0], np.uint8)
            snap = snapshots.observe(i * .01, ident, 8, payload, i, emit=True)
            if i >= 4:
                selected.append(snap)
        packed = stack_snapshots(selected, 2)
        packed['global_row'] = np.array([0, 2, 3, 5], dtype=np.int64)
        counts = torch.full((3, 64), 100, dtype=torch.int64)
        counts[0] = 0
        base = torch.zeros(3, 64)
        layout = SimpleNamespace(width=2, groups={10: [0], 20: [1]}, specs=[
            dict(global_index=0, can_id=10, positions_lsb=[0], task_dlcs=list(range(1, 9))),
            dict(global_index=1, can_id=20, positions_lsb=[8, 9], task_dlcs=list(range(2, 9)))])
        qualification = {str(i): dict(qualified=True) for i in range(2)}
        models = [ChangeNetwork(base, counts), ConditionNetwork(base, counts, 2)]
        results = [a_training_loss(models[0], packed, counts.numpy()),
                   b_training_loss(models[1], packed, layout, qualification, 0)]
        self.assertEqual(results[1]['qualified_queries'], 4)
        self.assertEqual(results[1]['metadata_fields'], 2)
        self.assertEqual(results[1]['full_fields'], 2)
        for model, result in zip(models, results):
            self.assertEqual(result['available_rows'], 4)
            self.assertTrue(torch.isfinite(result['loss']).item())
            result['loss'].backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(all(torch.isfinite(g).all().item() for g in grads))
            self.assertTrue(any(g.abs().sum().item() > 0 for g in grads))

    def test_row_weighting_not_field_or_bit_weighting(self):
        # Row0 has two field losses1,3; row1 has one loss10. Equal-row mean6.
        losses = torch.tensor([1., 3., 10., float('nan')], requires_grad=True)
        result = grouped_field_loss(losses, torch.tensor([0, 0, 1, 2]),
                                    torch.tensor([True, True, True, False]), 3)
        self.assertEqual(result['loss'].item(), 6.)
        self.assertEqual(result['available_rows'], 2)
        result['loss'].backward()
        torch.testing.assert_close(losses.grad, torch.tensor([.25, .25, .5, 0.]))

    def test_unavailable_fields_do_not_become_zero_loss_examples(self):
        result = grouped_field_loss(torch.tensor([float('nan')]), torch.tensor([0]),
                                    torch.tensor([False]), 1)
        self.assertIsNone(result['loss'])
        self.assertEqual(result['available_rows'], 0)
        with self.assertRaises(ValueError):
            grouped_field_loss(torch.tensor([float('nan')]), torch.tensor([0]),
                               torch.tensor([True]), 1)

    def test_twenty_epoch_modality_balance_and_batch_invariance(self):
        rows = np.array([0, 1, 174601, 1000], np.int64)
        fields = np.array([1, 22, 1386, 99], np.int64)
        assignments = np.array([metadata_modes(rows, fields, epoch) for epoch in range(20)])
        np.testing.assert_array_equal(assignments.sum(0), np.full(4, 10))
        order = np.array([2, 0, 3, 1])
        for epoch in range(20):
            np.testing.assert_array_equal(metadata_modes(rows[order], fields[order], epoch), assignments[epoch, order])
        with self.assertRaises(ValueError):
            metadata_modes(rows.astype(float), fields, 0)

    def test_queries_include_all_qualified_current_tasks_in_stable_order(self):
        from types import SimpleNamespace
        layout = SimpleNamespace(groups={10: [0, 1, 2], 20: [3]}, specs=[
            {'global_index': 0, 'task_dlcs': [1, 2]},
            {'global_index': 1, 'task_dlcs': [2]},
            {'global_index': 2, 'task_dlcs': [1, 2]},
            {'global_index': 3, 'task_dlcs': [1]}])
        qualification = {str(i): {'qualified': i != 2} for i in range(4)}
        packed = {'can_id': np.array([10, 20, 999, 10]), 'dlc': np.array([2, 1, 8, 1])}
        rows, fields = query_pairs(packed, layout, qualification)
        np.testing.assert_array_equal(rows, [0, 0, 1, 3])
        np.testing.assert_array_equal(fields, [1, 2, 4, 1])
        del qualification['1']
        with self.assertRaises(ValueError):
            query_pairs(packed, layout, qualification)


if __name__ == '__main__':
    unittest.main()
