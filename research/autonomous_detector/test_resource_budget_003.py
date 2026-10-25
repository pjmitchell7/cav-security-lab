"""Small synthetic filesystem fixtures only; never scans the actual experiment."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import resource_budget_003 as budget


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name).resolve()/'experiment'
        expected=patch.object(budget,'EXPECTED_EXPERIMENT_ROOT',self.root);expected.start();self.addCleanup(expected.stop)

    def file(self,name,size):
        path=self.root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'x'*size);return path

    def test_sibling_sum_and_preserved_failures(self):
        self.file('pilots/attempt-0001/model.pt',11)
        self.file('models/A/seed-42/model.pt',13)
        self.file('references/failed-attempt/raw.npy',17)
        self.file('evaluations/failed-attempt/partial.npy',19)
        receipt=budget.check_budget(self.root)
        self.assertEqual(receipt['additional_output_bytes'],60)
        self.assertEqual(receipt['packed_cache_bytes'],0)
        with patch.object(budget,'ADDITIONAL_LIMIT_BYTES',59):
            with self.assertRaises(budget.BudgetExceeded) as error:budget.check_budget(self.root)
            self.assertEqual(error.exception.receipt['additional_output_bytes'],60)
            self.assertFalse(error.exception.receipt['passed'])

    def test_preparation_metadata_not_exempt_cache_failed_attempts_count(self):
        self.file('preparation/captures/cap/attempt-0001/payload.npy',7)
        self.file('preparation/captures/cap/failed-attempt/lag_ref.npy',11)
        self.file('preparation/captures/cap/failed-attempt/FAILURE.json',13)
        self.file('preparation/final/BASE_COUNTS.npz',17)
        self.file('preparation/final/other.npy',19)
        self.file('preparation/captures/cap/attempt-0001/not_a_cache.npy',23)
        receipt=budget.check_budget(self.root)
        self.assertEqual(receipt['packed_cache_bytes'],18)
        self.assertEqual(receipt['additional_output_bytes'],72)
        with patch.object(budget,'CACHE_LIMIT_BYTES',17):
            with self.assertRaises(budget.BudgetExceeded):budget.check_budget(self.root)

    def test_preallocation_reservations_and_measured_growth(self):
        receipt=budget.check_budget(self.root,planned_extra_bytes=13,planned_cache_extra_bytes=17)
        self.assertEqual(receipt['total_file_bytes'],0)
        self.assertEqual(receipt['projected_additional_output_bytes'],13)
        self.file('models/model.pt',13)
        measured=budget.check_budget(self.root)
        self.assertEqual(measured['additional_output_bytes'],13)
        with patch.object(budget,'ADDITIONAL_LIMIT_BYTES',20):
            with self.assertRaises(budget.BudgetExceeded):budget.check_budget(self.root,8)

    def test_invalid_paths_and_reservations(self):
        with self.assertRaises(ValueError):budget.check_budget(Path('relative'))
        with self.assertRaises(ValueError):budget.check_budget(Path(self.temporary.name).resolve())
        with self.assertRaises(ValueError):budget.check_budget(self.root/'..'/'experiment')
        for value in (-1,True,1.2,'3'):
            with self.assertRaises(ValueError):budget.check_budget(self.root,value)
            with self.assertRaises(ValueError):budget.check_budget(self.root,0,value)
        self.root.write_text('not a directory')
        with self.assertRaises(ValueError):budget.check_budget(self.root)

    def test_link_escape_and_internal_cycle_rejected(self):
        outside=Path(self.temporary.name).resolve()/'outside';outside.mkdir()
        self.root.mkdir();link=self.root/'escape'
        try:link.symlink_to(outside,target_is_directory=True)
        except (OSError,NotImplementedError):self.skipTest('Symlink creation unavailable on this host')
        with self.assertRaises(ValueError):budget.check_budget(self.root)
        link.unlink();link.symlink_to(self.root,target_is_directory=True)
        with self.assertRaises(ValueError):budget.check_budget(self.root)

    def test_reparse_attribute_rejected_without_link_privileges(self):
        from types import SimpleNamespace
        import stat
        with self.assertRaises(ValueError):budget._reject_link(self.root,SimpleNamespace(st_mode=stat.S_IFDIR,st_file_attributes=0x400))


if __name__=='__main__':unittest.main()
