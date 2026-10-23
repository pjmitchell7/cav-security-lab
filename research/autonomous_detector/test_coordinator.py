"""Ownership and output isolation checks; never launch workers."""
import os
import json
import tempfile
import unittest
from unittest.mock import patch, Mock
from pathlib import Path
import coordinator
from coordinator import EXP, evaluation_destination, failure_ownership, process_live, launch_worker, reconcile_spawned_owner, record_failure


class CoordinatorTests(unittest.TestCase):
    def test_foreign_preparation_owner_is_preserved_on_timeout(self):
        owner=dict(pid=111,kind='preparation')
        self.assertIs(failure_ownership(owner,222,True),owner)
        self.assertIs(failure_ownership(owner,222,False),owner)

    def test_actual_live_worker_requires_reconciliation(self):
        owner=dict(pid=222,child_pid=333)
        result=failure_ownership(owner,222,True)
        self.assertEqual(result['status'],'needs-process-reconciliation')
        self.assertEqual(result['child_pid'],333)
        self.assertNotIn('status',owner)
        self.assertIsNone(failure_ownership(owner,222,False))
        self.assertIsNone(failure_ownership(None,222,False))

    def test_output_must_be_isolated_inside_experiment(self):
        self.assertEqual(evaluation_destination('evaluation-v4'),(EXP/'evaluation-v4').resolve())
        for bad in ('.','..',str(EXP.parent)):
            with self.assertRaises(ValueError):evaluation_destination(bad)

    def test_current_process_is_live_and_missing_handle_is_not(self):
        self.assertTrue(process_live(os.getpid()))
        self.assertFalse(process_live(None))
        self.assertFalse(process_live(99999999))

    def test_spawn_is_retained_when_ownership_persistence_fails(self):
        for phase in ('training','calibration_and_full_evaluation'):
            child=Mock(pid=333);child.poll.return_value=None
            with patch.object(coordinator,'SPAWNED',[]),patch.object(coordinator.subprocess,'Popen',return_value=child),patch.object(coordinator,'update',side_effect=OSError('injected persistence failure')):
                with self.assertRaises(OSError):launch_worker(['not-executed'],None,EXP/'uncreated-fixture',phase)
                self.assertIs(coordinator.SPAWNED[0]['child'],child)
                owner,unresolved=reconcile_spawned_owner(None,222)
                self.assertEqual(owner['status'],'needs-process-reconciliation')
                self.assertEqual(owner['child_pid'],333)
                self.assertEqual(len(unresolved),1)

    def test_foreign_owner_is_not_clobbered_by_local_spawn_reconciliation(self):
        child=Mock(pid=333);child.poll.return_value=None
        foreign=dict(pid=111,kind='preparation')
        with patch.object(coordinator,'SPAWNED',[dict(child=child,run_directory=str(EXP/'uncreated-fixture'),settled=False)]):
            owner,unresolved=reconcile_spawned_owner(foreign,222)
            self.assertIs(owner,foreign)
            self.assertEqual(unresolved[0]['child_pid'],333)

    def test_malformed_status_and_failed_receipt_do_not_lose_recovery(self):
        child=Mock(pid=333);child.poll.return_value=None
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory);(run/'status.json').write_text('{malformed')
            captured=[]
            def read_fixture(path):
                if path==coordinator.LEDGER:return dict(owned_numerical_job=None)
                return json.loads(Path(path).read_text())
            def write_fixture(path,value):
                if path!=coordinator.LEDGER:raise OSError('injected receipt failure')
                captured.append(value)
            with patch.object(coordinator,'SPAWNED',[dict(child=child,run_directory=str(run),settled=False)]),patch.object(coordinator,'read',side_effect=read_fixture),patch.object(coordinator,'write',side_effect=write_fixture),patch('builtins.print'):
                result=record_failure('original error')
            self.assertTrue(result['ledger_persisted'])
            self.assertFalse(result['receipt_persisted'])
            self.assertTrue(result['retain_lease'])
            self.assertEqual(captured[0]['owned_numerical_job']['child_pid'],333)
            self.assertTrue(captured[0]['unreconciled_spawned_children'][0]['status_uncertain'])

    def test_failed_ledger_persistence_requires_retained_lease(self):
        with patch.object(coordinator,'SPAWNED',[]),patch.object(coordinator,'read',return_value=dict(owned_numerical_job=None)),patch.object(coordinator,'write',side_effect=OSError('disk write unavailable')),patch('builtins.print'):
            result=record_failure('original error')
        self.assertFalse(result['ledger_persisted'])
        self.assertTrue(result['retain_lease'])


if __name__=='__main__':unittest.main()
