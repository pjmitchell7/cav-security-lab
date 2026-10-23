"""Synthetic provenance/recovery boundaries; no real data or model loading."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import train_002_runner_v2 as runner


class Runner002Tests(unittest.TestCase):
    def test_checkpoint_sync_and_atomic_publication_on_this_host(self):
        import torch
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary)
            (folder/'config.json').write_text('{}')
            model=torch.nn.Linear(2,1)
            optimizer=torch.optim.Adam(model.parameters())
            config=dict(channel='A',seed=42,source_hashes={},cache_manifest_sha256='synthetic')
            with patch.object(runner,'check_budget',return_value={}):
                runner.checkpoint(folder/'checkpoint.pt',model,optimizer,1,[dict(epoch=1)],config,torch)
            restored=torch.load(folder/'checkpoint.pt',weights_only=False)
            self.assertEqual(restored['epoch'],1)
            torch.testing.assert_close(restored['model']['weight'],model.weight)
            self.assertEqual(list(folder.glob('*.tmp-*')),[])

    def test_completed_last_checkpoint_can_finalize_without_new_training(self):
        history = [dict(epoch=i) for i in range(1, 21)]
        start = runner.validate_resume_history(20, history)
        self.assertEqual(list(range(start, runner.EPOCHS)), [])
        for epoch, rows in [(21, history), (20, history[:-1]), (19, history), (True, [])]:
            with self.assertRaises(ValueError):
                runner.validate_resume_history(epoch, rows)

    def test_dimension_only_foreign_cache_cannot_pass_release_binding(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache = root/'foreign.json'
            cache.write_text(json.dumps(dict(complete=True, selected_rows=174602, vocabulary=list(range(106)))))
            with patch.object(runner, 'ROOT', root):
                with self.assertRaisesRegex(ValueError, 'exact accepted preparation'):
                    runner.verify_cache_binding(cache, dict(input_hashes={str(cache): runner.sha(cache)}))

    def test_unbound_passed_pilot_decision_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'PILOT_DECISION.json').write_text('{"passed": true}')
            with self.assertRaisesRegex(ValueError, 'bind the independently accepted'):
                runner.verify_pilot_decision(root, root/'cache.json', {})

    def test_cache_lineage_changes_are_rejected_even_with_new_manifest_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            method = root/'method.json'
            selected = root/'selected.npz'
            selected.write_bytes(b'invented fixed identities')
            original = runner.sha(selected)
            method.write_text(json.dumps(dict(references=dict(selected_fit_rows='selected.npz', selected_fit_rows_sha256=original))))
            manifest = root/'experiments/002-change-and-conditional-evidence/preparation/PREPARATION.json'
            manifest.parent.mkdir(parents=True)
            source_hashes = {str(selected.resolve()): original}
            manifest.write_text(json.dumps(dict(complete=True, source_hashes=source_hashes)))
            (manifest.parent/'FROZEN.json').write_text(json.dumps(dict(schema='packed-preparation-inputs-002-v1', hashes=source_hashes)))
            release = dict(input_hashes={str(manifest.resolve()): runner.sha(manifest)})
            with patch.object(runner, 'ROOT', root), patch.object(runner, 'METHOD', method):
                runner.verify_cache_binding(manifest, release)
                selected.write_bytes(b'different equally shaped identities')
                with self.assertRaisesRegex(ValueError, 'input/source changed'):
                    runner.verify_cache_binding(manifest, release)


if __name__ == '__main__':
    unittest.main()
