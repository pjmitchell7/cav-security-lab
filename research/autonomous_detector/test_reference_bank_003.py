"""Invented exact full-population median/MAD fixtures, no actual bank reads."""
import types
import unittest
import reference_bank_003 as reference


class ReferenceFixtures(unittest.TestCase):
    def loaded(self):
        import numpy as np
        from bank_003 import index_dtype,SEEDS
        index=np.zeros(5,dtype=index_dtype());index['global_row']=np.arange(5);index['field_code']=[1,1,1,1,2];index['available']=[True,True,True,True,False]
        raw=np.array([[0.,2.,4.,6.,np.nan],[3.,3.,3.,3.,np.nan]],np.float64)
        return [dict(index=index,raw={seed:raw.copy() for seed in SEEDS})]

    def test_exact_all_population_even_median_MAD_zero_and_absent(self):
        tables,absent,counts=reference.field_normalizers(self.loaded(),[1,2,3],types.SimpleNamespace(check=lambda:None))
        for seed in ('42','43','44'):
            full=tables[seed]['full']['1'];meta=tables[seed]['metadata']['1']
            self.assertEqual(full['center'],3.);self.assertEqual(full['mad'],2.);self.assertAlmostEqual(full['scale'],2.9652)
            self.assertEqual(full['count'],4);self.assertEqual(meta['scale'],.1);self.assertTrue(meta['zero_mad'])
            self.assertEqual(absent[seed]['full'],[2,3]);self.assertEqual(counts[seed]['full']['available_queries'],4)
            self.assertNotEqual(full['center'],1.) # first-two-row sample median

    def test_available_NaN_and_undeclared_field_fail(self):
        loaded=self.loaded();loaded[0]['raw'][42][0,0]=float('nan')
        with self.assertRaisesRegex(ValueError,'nonfinite'):reference.field_normalizers(loaded,[1,2,3],types.SimpleNamespace(check=lambda:None))
        with self.assertRaisesRegex(ValueError,'undeclared'):reference.field_normalizers(self.loaded(),[1],types.SimpleNamespace(check=lambda:None))
        loaded=self.loaded();loaded[0]['raw'][42][0,0]=-1
        with self.assertRaisesRegex(ValueError,'negative'):reference.field_normalizers(loaded,[1,2,3],types.SimpleNamespace(check=lambda:None))

    def test_empty_qualified_tasks_retained_not_healthy_zero(self):
        tables,absent,counts=reference.field_normalizers([], [1,2],types.SimpleNamespace(check=lambda:None))
        self.assertEqual(tables['42']['full'],{});self.assertEqual(absent['42']['full'],[1,2])
        self.assertEqual(counts['42']['full']['available_queries'],0)


if __name__=='__main__':unittest.main()
