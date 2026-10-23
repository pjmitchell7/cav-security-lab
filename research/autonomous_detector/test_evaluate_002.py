"""Synthetic accounting and release-contract regressions; no actual data/model I/O."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import reference_002 as reference
from evaluate_002 import aggregate_windows,decision_windows,json_safe,find_complete


class Evaluation002Tests(unittest.TestCase):
    def test_cumulative_reservation_prevents_atomic_overlap_write(self):
        import resource_budget_002 as shared
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary).resolve()/'experiment';out=root/'evaluations/run';out.mkdir(parents=True)
            sibling=root/'references/failed-attempt/raw.npy';sibling.parent.mkdir(parents=True);sibling.write_bytes(b'x'*60)
            target=out/'receipt.json';target.write_bytes(b'x'*80)
            with patch.object(reference,'DEFAULT',root),patch.object(shared,'EXPECTED_EXPERIMENT_ROOT',root),patch.object(shared,'ADDITIONAL_LIMIT_BYTES',150),patch.object(reference,'resources',return_value={'free':True}):
                with self.assertRaises(shared.BudgetExceeded):reference.write(target,{'new':'x'*20})
                self.assertEqual(target.stat().st_size,80)
                self.assertFalse(target.with_suffix('.json.tmp').exists())
                with self.assertRaises(shared.BudgetExceeded):reference.Budget(out).check(planned_extra_bytes=11)
                self.assertEqual(reference.Budget(out).check(planned_extra_bytes=10)['cumulative_storage']['projected_additional_output_bytes'],150)

    def test_output_paths_and_reference_preallocation(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary).resolve()/'experiment'
            with patch.object(reference,'DEFAULT',root):
                self.assertEqual(reference.validate_locations(root,root/'references/seed-42'),(root,root/'references/seed-42'))
                for out in (root,root.parent/'outside',root/'..'/'outside'):
                    with self.assertRaises(ValueError):reference.validate_locations(root,out)
                with self.assertRaises(ValueError):reference.validate_locations(root.parent,root/'refs')
        fake=SimpleNamespace(rows=10,vocab=[1,2],qualified_field_codes=[1],qualification={'0':dict(qualified=True,selected_observations=8)})
        self.assertGreater(reference.reference_write_plan(fake),10*(64*5+64)+2*8*96)

    def test_capture_plan_checked_before_mmap_allocation(self):
        import evaluate_002 as evaluator
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);source=root/'synthetic.npy';np.save(source,np.zeros(128,dtype=[('timestamp','f8'),('label','i1')]))
            out=root/'attempt';out.mkdir();guard=SimpleNamespace(check=lambda **kwargs: (_ for _ in ()).throw(ValueError('Synthetic budget exhaustion before allocation')))
            with patch.object(evaluator,'DATA',root):
                with self.assertRaisesRegex(ValueError,'before allocation'):evaluator.score_capture({'file':'synthetic.npy'},out,None,None,None,guard)
            self.assertEqual(list(out.iterdir()),[])

    def test_npz_bound_covers_synthetic_compressed_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'synthetic.npz';values=dict(a=np.arange(1000,dtype=np.float64),b=np.ones((20,30),bool))
            np.savez_compressed(path,**values)
            self.assertGreaterEqual(reference.npz_write_bound(values),path.stat().st_size)

    def test_full_window_lattice_warning_and_B_triage(self):
        frame=np.zeros((128,9),np.float32);warning=np.zeros((128,3),bool);warning[0,0]=True
        no_evidence=np.ones((128,6),bool);ts=np.arange(128)*.01;ts[32:]+=2
        label=np.zeros(128,bool);label[64]=1
        w=aggregate_windows(frame,warning,no_evidence,ts,label)
        self.assertEqual(w['start'].tolist(),[0,32,64]);self.assertEqual(w['valid'].tolist(),[False,True,True])
        self.assertEqual(w['core_warning'][:,0].tolist(),[True,False,False]);self.assertTrue(w['B_no_evidence'].all())
        self.assertEqual(w['label'].tolist(),[False,True,True])

    def test_paired_controls_share_warning_not_other_seed(self):
        w=dict(score=np.zeros((2,9)),core_warning=np.array([[1,0,0],[0,0,0]],bool))
        cuts={str(seed):[.5,.5,.5] for seed in (42,43,44)}
        d=decision_windows(w,cuts)
        self.assertEqual(d['flag'][0].tolist(),[True,True,True,False,False,False,False,False,False])
        self.assertFalse(d['statistical'].any())
        w['score'][1,1]=.5
        self.assertFalse(decision_windows(w,cuts)['flag'][1,0])
        w['score'][1,1]=.6
        self.assertEqual(decision_windows(w,cuts)['flag'][1,:3].tolist(),[True,False,False])

    def test_nonfinite_receipt_encoding_is_explicit(self):
        data=json_safe(dict(cut=np.array([np.inf,np.nan,-np.inf]),passed=False))
        self.assertEqual(data['cut'],['positive_infinity','unavailable','negative_infinity'])
        json.dumps(data,allow_nan=False)

    def test_phase_release_hashes_and_method_chain(self):
        with tempfile.TemporaryDirectory() as temporary:
            import hashlib
            root=Path(temporary);helper=root/'helper.py';helper.write_text('pass')
            starting=root/'start.json';starting.write_text('{}');amend=root/'amend.json';amend.write_text('{}')
            method=root/'EXPERIMENT_BRIEF_002_EFFECTIVE.json'
            method.write_text(json.dumps(dict(references=dict(starting_brief='start.json',starting_sha256=reference.sha(starting),independent_amendment='amend.json',amendment_sha256=reference.sha(amend)))))
            receipt=root/'independent.json';receipt.write_text('{"passed":true}')
            release=root/'release.json';release.write_text(json.dumps(dict(passed=True,method_sha256=reference.sha(method),source_hashes={str(helper):reference.sha(helper)},review_receipts={str(receipt):reference.sha(receipt)},approved_phases=['reference'])))
            with patch.object(reference,'ROOT',root):
                reference.check_review(release,[helper],'reference')
                with self.assertRaises(ValueError):reference.check_review(release,[helper],'evaluate')
                helper.write_text('changed')
                with self.assertRaises(ValueError):reference.check_review(release,[helper],'reference')

    def test_completed_capture_reuse_requires_bound_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent=Path(temporary);attempt=parent/'attempt-0001';attempt.mkdir()
            artifact=attempt/'WINDOWS.npz';artifact.write_bytes(b'synthetic')
            from evaluate_002 import DATA
            row=dict(capture='synthetic',file='synthetic.npy');source={str(DATA/row['file']):'fixed-source-hash'}
            import hashlib
            receipt=dict(complete=True,capture='synthetic',source_sha256='fixed-source-hash',input_binding_sha256=hashlib.sha256(json.dumps(source,sort_keys=True).encode()).hexdigest(),files={'WINDOWS.npz':reference.sha(artifact)})
            (attempt/'COMPLETE.json').write_text(json.dumps(receipt))
            self.assertEqual(find_complete(parent,row,source),attempt)
            artifact.write_bytes(b'changed')
            with self.assertRaises(ValueError):find_complete(parent,row,source)


if __name__=='__main__':unittest.main()
