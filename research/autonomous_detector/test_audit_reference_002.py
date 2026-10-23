"""Invented-array fixtures only; no real references, models or source captures."""
import copy
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import audit_reference_002 as audit


def inputs():
    packed=dict(can_id=np.array([1,1,2],np.uint32),dlc=np.ones(3,np.uint8),
        source_row=np.array([0,10,20],np.int64),id_code=np.array([1,1,2],np.uint16),
        capture_code=np.zeros(3,np.uint8),timestamp=np.array([0.,.1,.2]),
        lag_ref=np.array([[-1,-1],[0,-1],[-1,-1]],np.int64),lag_dlc=np.array([[0,0],[1,0],[0,0]],np.uint8),
        history_ref=np.array([[-1,-1],[0,5],[10,-1]],np.int64),
        history_timestamp=np.array([[0.,0.],[0.,.05],[.1,0.]]),history_dlc=np.array([[0,0],[1,1],[1,0]],np.uint8))
    layout=SimpleNamespace(groups={1:[0],2:[1]},specs=[
        dict(positions_lsb=list(range(8)),task_dlcs=[1]),dict(positions_lsb=[0],task_dlcs=[1])])
    qualification={'0':dict(qualified=True),'1':dict(qualified=True)}
    return packed,layout,qualification


def saved_query(packed,expected,indices):
    rows,codes,width,diagnostics=expected;available=diagnostics['relational_available'];n=len(rows)
    prior=.05*np.exp2(-width.astype(float));cm=np.log(.95*.2+prior).astype(np.float32);mm=np.log(.95*.8+prior).astype(np.float32)
    saved=dict(query_row=rows.copy(),field_code=codes.copy(),width=width.copy(),global_row=indices[rows],
        source_row=packed['source_row'][rows],capture_code=packed['capture_code'][rows],id_code=packed['id_code'][rows],available=available.copy(),
        log_conditional_mixture=cm,log_marginal_mixture=mm,signed_log_ratio=mm-cm,score=np.maximum(0,mm-cm))
    for prefix,mix in (('conditional',cm),('marginal',mm)):
        responsibility=(prior/np.exp(mix.astype(float))).astype(np.float32)
        saved[prefix+'_prior_responsibility']=responsibility
        saved[prefix+'_learned_responsibility']=(1-responsibility).astype(np.float32)
    for key in audit.FLOAT_FIELDS:saved[key]=np.where(available,saved[key],np.nan).astype(np.float32)
    saved['both_prior_dominated']=np.zeros(n,bool)
    saved.update({'diagnostic_'+k:v.copy() for k,v in diagnostics.items()})
    return saved


class ReferenceAuditFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):audit.load_numpy()

    def test_independent_ordinary_median_mad_floor_and_empty(self):
        result=audit.reconstruct_normalizers(np.array([1.,2.,3.,4.,9.,9.,np.nan]),
            np.array([1,1,1,1,2,2,3]),np.array([1,1,1,1,1,1,0],bool))
        self.assertEqual(result['1'],dict(center=2.5,mad=1.,scale=1.4826,count=4,zero_mad=False))
        self.assertEqual(result['2']['scale'],.1);self.assertNotIn('3',result)
        self.assertEqual(audit.reconstruct_normalizers(np.array([],float),np.array([],int),np.array([],bool)),{})

    def test_wrong_normalizer_counts_and_values_rejected(self):
        expected={'1':dict(center=2.,mad=0.,scale=.1,count=2,zero_mad=True)}
        audit.compare_normalizers(copy.deepcopy(expected),expected)
        for key,value in (('count',3),('center',2.1),('scale',1.),('zero_mad',False)):
            bad=copy.deepcopy(expected);bad['1'][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):audit.compare_normalizers(bad,expected)
        with self.assertRaises(ValueError):audit.compare_normalizers({},expected)

    def test_a_support_and_unavailable_values_not_filtered(self):
        packed,_,_=inputs();counts=np.ones((3,64),np.int64);counts[0]=0
        available,warnings=audit.expected_a(packed,counts)
        self.assertEqual(available.sum(),8);self.assertEqual(warnings['core_unavailable'].tolist(),[True,False,True])
        raw=np.where(available,1.,np.nan).astype(np.float32);audit.check_a(raw,available,available)
        bad=available.copy();bad[0,0]=True
        with self.assertRaises(ValueError):audit.check_a(raw,bad,available)
        raw[1,0]=np.nan
        with self.assertRaises(ValueError):audit.check_a(raw,available,available)

    def test_exact_query_support_and_both_modalities_same_population(self):
        packed,layout,qualified=inputs();expected=audit.expected_b(packed,layout,qualified)
        rows,codes,width,diagnostic=expected
        self.assertEqual(rows.tolist(),[0,1,2]);self.assertEqual(codes.tolist(),[1,1,2]);self.assertEqual(width.tolist(),[8,8,1])
        self.assertEqual(diagnostic['relational_available'].tolist(),[False,True,True])
        indices=np.arange(3,dtype=np.int64);saved=saved_query(packed,expected,indices)
        for mode in ('Bfull','Bmetadata'):
            self.assertEqual(audit.check_b(saved,indices,packed,expected),dict(all=3,available=2,prior_dominated=0))

    def test_missing_duplicate_and_wrong_query_lineage_rejected(self):
        packed,layout,qualified=inputs();expected=audit.expected_b(packed,layout,qualified);indices=np.arange(3,dtype=np.int64)
        good=saved_query(packed,expected,indices)
        missing={k:v[:-1].copy() for k,v in good.items()}
        with self.assertRaises(ValueError):audit.check_b(missing,indices,packed,expected)
        for key in ('query_row','field_code','global_row','source_row','capture_code','id_code'):
            bad=copy.deepcopy(good);bad[key][-1]=bad[key][0] if key!='capture_code' else 1
            with self.subTest(key=key),self.assertRaises(ValueError):audit.check_b(bad,indices,packed,expected)

    def test_available_diagnostic_mass_and_width_division_tampering(self):
        packed,layout,qualified=inputs();expected=audit.expected_b(packed,layout,qualified);indices=np.arange(3,dtype=np.int64)
        good=saved_query(packed,expected,indices)
        for key in ('available','diagnostic_context_available','both_prior_dominated'):
            bad=copy.deepcopy(good);bad[key][1]=~bad[key][1]
            with self.subTest(key=key),self.assertRaises(ValueError):audit.check_b(bad,indices,packed,expected)
        bad=copy.deepcopy(good);bad['score'][1]/=8
        with self.assertRaises(ValueError):audit.check_b(bad,indices,packed,expected)
        bad=copy.deepcopy(good);bad['conditional_prior_responsibility'][1]=.5
        with self.assertRaises(ValueError):audit.check_b(bad,indices,packed,expected)
        bad=copy.deepcopy(good);bad['score'][1]=np.nan
        with self.assertRaises(ValueError):audit.check_b(bad,indices,packed,expected)

    def test_query_eligibility_never_uses_score_and_requires_fresh_other(self):
        packed,layout,qualified=inputs();packed['history_timestamp'][1,1]=-2
        expected=audit.expected_b(packed,layout,qualified)
        self.assertFalse(expected[3]['relational_available'][1])
        qualified['0']['qualified']=False
        self.assertEqual(audit.expected_b(packed,layout,qualified)[0].tolist(),[2])

    def test_inventory_tampered_missing_extra_and_escape_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary);artifact=directory/'A-raw.npy';artifact.write_bytes(b'invented')
            files={artifact.name:hashlib.sha256(b'invented').hexdigest()};audit.verify_inventory(directory,files)
            artifact.write_bytes(b'changed')
            with self.assertRaises(ValueError):audit.verify_inventory(directory,files)
            artifact.write_bytes(b'invented');(directory/'extra').write_bytes(b'x')
            with self.assertRaises(ValueError):audit.verify_inventory(directory,files)
            with self.assertRaises(ValueError):audit.verify_inventory(directory,{'../outside':'x'})

    def test_preexisting_output_refused_before_release_or_lease(self):
        with tempfile.TemporaryDirectory() as temporary:
            experiment=Path(temporary);out=experiment/'reference-audit-seed-42-attempt-1';out.mkdir();(out/'sentinel').write_text('keep')
            args=SimpleNamespace(seed=42,out=str(out),review='must-not-read')
            with patch.object(audit,'EXPERIMENT',experiment):
                with self.assertRaisesRegex(ValueError,'Fresh'):audit.execute(args)
            self.assertEqual((out/'sentinel').read_text(),'keep')


if __name__=='__main__':unittest.main()
