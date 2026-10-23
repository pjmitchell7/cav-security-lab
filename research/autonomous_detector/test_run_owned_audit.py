"""Tiny mocked auditor/ledger fixtures; never imports real audit modules."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import run_owned_audit as wrapper


class OwnedAuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.root=Path(self.temporary.name);self.evaluation=self.root/'evaluation-v5';self.evaluation.mkdir()
        self.out=self.root/'audit.json';self.ledger=self.root/'EXPERIMENT_LEDGER.json';self.lock=self.root/'COORDINATOR.lock'
        self.ledger.write_text(json.dumps(dict(owned_numerical_job=None,untouched='keep')))
        for name,value in [('status.json',dict(status='complete',pid=999999)),('FROZEN.json',dict(schema='causal-evaluation-v5')),('RESULTS.json',dict(schema='causal-evaluation-v5'))]:
            (self.evaluation/name).write_text(json.dumps(value))
        self.args=SimpleNamespace(kind='core',evaluation=str(self.evaluation),out=str(self.out))
        self.receipt=dict(schema='independent-test',passed=True,unchanged=dict(values=[1,2,3]))
        self.resources=patch.object(wrapper,'resources',return_value=dict(free_ram_bytes=2*1024**3,free_disk_bytes=9*1024**3));self.resources.start()
        self.live=patch.object(wrapper,'process_live',return_value=False);self.live.start()
    def tearDown(self):
        self.resources.stop();self.live.stop();self.temporary.cleanup()
    def execute(self,audit):
        with patch.object(wrapper.importlib,'import_module',return_value=SimpleNamespace(audit=audit)) as imported:
            result=wrapper.run(self.args,self.root)
        return result,imported
    def test_success_uses_actual_same_pid_and_preserves_exact_receipt(self):
        def audit(evaluation):
            owner=json.loads(self.ledger.read_text())['owned_numerical_job']
            self.assertEqual(owner['pid'],os.getpid());self.assertEqual(owner['kind'],'independent-core-audit')
            self.assertEqual(json.loads(self.lock.read_text()),owner);return self.receipt
        result,imported=self.execute(audit)
        self.assertEqual(json.loads(self.out.read_text()),self.receipt)
        self.assertEqual(result['pid'],os.getpid());imported.assert_called_once_with('audit_results')
        self.assertIsNone(json.loads(self.ledger.read_text())['owned_numerical_job']);self.assertFalse(self.lock.exists())
        self.assertEqual(json.loads(self.ledger.read_text())['untouched'],'keep')
    def test_owner_and_lock_block_without_output_or_import(self):
        foreign=dict(pid=123,kind='foreign');self.ledger.write_text(json.dumps(dict(owned_numerical_job=foreign)))
        with patch.object(wrapper.importlib,'import_module') as imported:
            with self.assertRaises(ValueError):wrapper.run(self.args,self.root)
            imported.assert_not_called()
        self.assertFalse(self.out.exists());self.assertEqual(json.loads(self.ledger.read_text())['owned_numerical_job'],foreign)
        self.ledger.write_text(json.dumps(dict(owned_numerical_job=None)));self.lock.write_text(json.dumps(foreign))
        with self.assertRaises(FileExistsError):wrapper.run(self.args,self.root)
        self.assertFalse(self.out.exists());self.assertEqual(json.loads(self.lock.read_text()),foreign)
    def test_failed_preflight_and_existing_output_never_import(self):
        (self.evaluation/'FAILURE.json').write_text('{}')
        with patch.object(wrapper.importlib,'import_module') as imported:
            with self.assertRaises(ValueError):wrapper.run(self.args,self.root)
            imported.assert_not_called()
        self.assertFalse(self.out.exists());self.assertFalse(self.lock.exists())
        self.out.write_text('preserve')
        with self.assertRaises(ValueError):wrapper.run(self.args,self.root)
        self.assertEqual(self.out.read_text(),'preserve')
    def test_foreign_owner_installed_during_audit_is_never_cleared(self):
        foreign=dict(pid=333,kind='foreign')
        def audit(evaluation):
            self.ledger.write_text(json.dumps(dict(owned_numerical_job=foreign)))
            return self.receipt
        self.execute(audit)
        self.assertEqual(json.loads(self.ledger.read_text())['owned_numerical_job'],foreign);self.assertFalse(self.lock.exists())
    def test_auditor_failure_cleans_own_lease_and_writes_no_receipt(self):
        def audit(evaluation):raise RuntimeError('injected audit failure')
        with self.assertRaisesRegex(RuntimeError,'injected audit'):self.execute(audit)
        self.assertFalse(self.out.exists());self.assertFalse(self.lock.exists());self.assertIsNone(json.loads(self.ledger.read_text())['owned_numerical_job'])
    def test_claim_persistence_uncertainty_retains_lock(self):
        with patch.object(wrapper,'persist',side_effect=OSError('injected persistence uncertainty')),patch.object(wrapper.importlib,'import_module') as imported:
            with self.assertRaises(OSError):wrapper.run(self.args,self.root)
            imported.assert_not_called()
        self.assertTrue(self.lock.exists());self.assertFalse(self.out.exists())
    def test_cleanup_persistence_uncertainty_retains_owned_lock(self):
        original=wrapper.persist;calls=[]
        def persist(path,value):
            calls.append(value)
            if len(calls)==2:raise OSError('injected release failure')
            return original(path,value)
        with patch.object(wrapper,'persist',persist):
            with self.assertRaisesRegex(RuntimeError,'cleanup uncertain'):self.execute(lambda evaluation:self.receipt)
        self.assertTrue(self.lock.exists());self.assertIsNotNone(json.loads(self.ledger.read_text())['owned_numerical_job'])
        self.assertEqual(json.loads(self.out.read_text()),self.receipt) # Passed audit remains genuine; ownership unresolved.
    def test_events_dispatch_and_resource_failure_write_no_false_receipt(self):
        self.args.kind='events'
        _,imported=self.execute(lambda evaluation:self.receipt);imported.assert_called_once_with('audit_events')
        self.out.unlink()
        with patch.object(wrapper,'resources',side_effect=ValueError('resource floor')),patch.object(wrapper.importlib,'import_module') as imported:
            with self.assertRaises(ValueError):wrapper.run(self.args,self.root)
            imported.assert_not_called()
        self.assertFalse(self.out.exists());self.assertFalse(self.lock.exists())
    def test_shared_structural_audit_lease_is_stdlib_and_same_pid(self):
        with wrapper.numerical_lease(self.root,'coverage-corpus-audit',out=self.out) as identity:
            self.assertEqual(identity['pid'],os.getpid());self.assertEqual(identity['kind'],'coverage-corpus-audit')
            self.assertNotIn('evaluation',identity)
            self.assertEqual(json.loads(self.ledger.read_text())['owned_numerical_job'],identity)
        self.assertIsNone(json.loads(self.ledger.read_text())['owned_numerical_job']);self.assertFalse(self.lock.exists());self.assertFalse(self.out.exists())


if __name__=='__main__':unittest.main()
