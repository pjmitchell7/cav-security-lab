"""Invented arrays/spies only; no data/model loading or numerical jobs."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import score_test_003 as candidate
import numpy as np
import evaluate_calibration_003 as calibration

class CandidateFixtures(unittest.TestCase):
    def setup_inputs(self,n=4):
        packed=dict(id_code=np.resize(np.array([1,0,1,2],np.uint16),n),history_ref=np.full((n,2),-1,np.int64),target_mask=np.ones((n,64),bool))
        dataset=SimpleNamespace(vocab=np.array([1,2]),layout=SimpleNamespace(width=2),qualification={'0':dict(qualified=True)},driver_model_resident_bytes=0)
        models={seed:{kind:SimpleNamespace(seed=seed,kind=kind) for kind in ('A','P1')} for seed in candidate.SEEDS};norm={seed:{} for seed in candidate.SEEDS}
        return packed,dataset,models,norm
    def infer_a(self,model,packed):
        n=len(packed['id_code']);return dict(raw=np.arange(n,dtype=np.float64),available=np.ones(n,bool),id_codes=packed['id_code'],warnings=dict(core_unavailable=packed['id_code']==0))
    def a_scores(self,raw,available,id_codes,normalizers,warning):return dict(score=raw.astype(np.float32),core_warning=warning)
    def dual(self,model,packed,layout,qualification,metadata_only=False,guard=lambda:None,with_s0=False):
        n=len(packed['id_code']);rows=np.array([0,0,1,3],np.int64);fields=np.array([2,1,1,2],np.int64);available=np.array([True,True,False,True]);bits=np.zeros((4,64),bool);bits[0,7]=True;bits[1,0]=True;bits[3,3]=True
        values=np.full((4,64),np.nan,np.float64);values[0,7]=(0.5 if metadata_only else 1.)+1e-8;values[1,0]=0.5 if metadata_only else 1.;values[3,3]=0.
        keep=rows<n;rows=rows[keep];fields=fields[keep];available=available[keep];bits=bits[keep];values=values[keep]
        result=dict(query_row=rows,field_code=fields,query_available=available,S1=dict(bit_available=bits,bit_score=values),timings=dict(history_encodes=1,query_forward_calls=1,S0_seconds=.25,S1_seconds=.5,shared_forward=True))
        if with_s0:result['S0']=dict(score=np.where(available,0.,np.nan))
        return result
    def patches(self):return [patch('scoring_002.query_indices',return_value=(np.arange(4),np.arange(4))),patch('scoring_002.infer_a',side_effect=self.infer_a),patch('scoring_002.a_row_scores',side_effect=self.a_scores)]
    def test_exact_accepted_calibration_projection(self):
        p,d,m,a=self.setup_inputs();cal_models={s:{**v,'P0':SimpleNamespace(seed=s,kind='P0')} for s,v in m.items()};bn={str(s):{mode:{1:dict(center=0.,scale=1.,count=1),2:dict(center=0.,scale=1.,count=1)} for mode in ('full','metadata')} for s in candidate.SEEDS}
        from contextlib import ExitStack
        with ExitStack() as stack:
            for spy in self.patches():stack.enter_context(spy)
            stack.enter_context(patch('inference_003.infer_b_dual',side_effect=lambda *args,**kw:self.dual(*args,**kw,with_s0=True)))
            old=calibration.score_batch(p,d,cal_models,a,bn)
        calls=[]
        def dual(*args,**kwargs):calls.append((args[0],args[4]));self.assertIs(args[1],p);self.assertIs(args[1]['target_mask'],p['target_mask']);self.assertIs(args[1]['history_ref'],p['history_ref']);return self.dual(*args,**kwargs)
        with ExitStack() as stack:
            for spy in self.patches():stack.enter_context(spy)
            stack.enter_context(patch('inference_003.infer_b_dual',side_effect=dual));stack.enter_context(patch('scoring_002.normalize',side_effect=AssertionError('Normalized S0 forbidden')))
            new=candidate.score_batch(p,d,m,a)
        self.assertEqual(new['score'].dtype,np.float32);self.assertEqual(new['B_no_evidence'].shape,(4,6));self.assertEqual(new['core_warning'].shape,(4,3))
        for name,projection in (('score',candidate.CAL_COLUMNS),('B_no_evidence',candidate.CAL_B_PATHS)):
            expected=old[name][:,projection];self.assertEqual(new[name].dtype,expected.dtype);self.assertEqual(new[name].tobytes(),expected.tobytes())
        self.assertEqual(new['core_warning'].tobytes(),old['core_warning'].tobytes());self.assertEqual(new['peaks'],[tuple(p[i] for i in candidate.CAL_B_PATHS) for p in old['peaks']])
        self.assertEqual(len(calls),6)
        for si,s in enumerate(candidate.SEEDS):self.assertIs(calls[si*2][0],m[s]['P1']);self.assertIs(calls[si*2+1][0],m[s]['P1']);self.assertEqual([calls[si*2][1],calls[si*2+1][1]],[False,True])
        self.assertTrue(all('S0' not in key for value in new['timings'].values() for key in value));self.assertEqual(new['peaks'][0][0],(1.,1,0))
    def test_unknown_nohistory_absence_and_supported_zero_preserved(self):
        p,d,m,a=self.setup_inputs();from contextlib import ExitStack
        with ExitStack() as stack:
            for spy in self.patches():stack.enter_context(spy)
            stack.enter_context(patch('inference_003.infer_b_dual',side_effect=self.dual));r=candidate.score_batch(p,d,m,a)
        self.assertTrue(r['core_warning'][1].all());self.assertTrue(r['B_no_evidence'][1:3].all());self.assertTrue((r['score'][1:3, [1,2,4,5,7,8]]==0).all());self.assertTrue(all(x is None for row in r['peaks'][1:3] for x in row))
        self.assertFalse(r['B_no_evidence'][3].any());self.assertTrue(all(x==(0.,2,3) for x in r['peaks'][3]));self.assertTrue(all(len(row)==6 for row in r['peaks']))
    def test_exact_model_set_and_explicit_memory_accounting(self):
        p,d,m,a=self.setup_inputs()
        for mutation in ('P0','missing_P1','seed','missing_memory','negative_memory','bool_memory','large_memory'):
            models={s:dict(x) for s,x in m.items()};dataset=SimpleNamespace(**vars(d))
            if mutation=='P0':models[42]['P0']=object()
            if mutation=='missing_P1':del models[42]['P1']
            if mutation=='seed':del models[44]
            if mutation=='missing_memory':del dataset.driver_model_resident_bytes
            if mutation=='negative_memory':dataset.driver_model_resident_bytes=-1
            if mutation=='bool_memory':dataset.driver_model_resident_bytes=True
            if mutation=='large_memory':dataset.driver_model_resident_bytes=2*1024**3
            with self.subTest(mutation=mutation),patch('scoring_002.query_indices',return_value=(np.arange(4),np.arange(4))),patch('inference_003.infer_b_dual',side_effect=AssertionError('Must reject before forward')):
                with self.assertRaises(ValueError):candidate.score_batch(p,dataset,models,a)
        for n in (0,513):
            with self.assertRaises(ValueError):candidate.score_batch(dict(id_code=np.zeros(n,np.uint16)),d,m,a)
    def test_guard_calls_and_no_io_or_permission_surface(self):
        p,d,m,a=self.setup_inputs();guards=[];from contextlib import ExitStack
        with ExitStack() as stack:
            for spy in self.patches():stack.enter_context(spy)
            stack.enter_context(patch('inference_003.infer_b_dual',side_effect=self.dual));r=candidate.score_batch(p,d,m,a,lambda:guards.append(True))
        self.assertEqual(len(guards),9);self.assertEqual(set(r),{'score','core_warning','B_no_evidence','peaks','triage','timings'})
        tree=ast.parse(Path(candidate.__file__).read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.Call):self.assertNotIn(ast.unparse(node.func),('open','np.load','numpy.load','torch.load','subprocess.Popen'))
    def test_one_and_full512_row_geometry(self):
        from contextlib import ExitStack
        for n in (1,512):
            p,d,m,a=self.setup_inputs(n)
            with ExitStack() as stack:
                for spy in self.patches():stack.enter_context(spy)
                stack.enter_context(patch('inference_003.infer_b_dual',side_effect=self.dual));result=candidate.score_batch(p,d,m,a)
            self.assertEqual(result['score'].shape,(n,9));self.assertEqual(result['core_warning'].shape,(n,3));self.assertEqual(result['B_no_evidence'].shape,(n,6));self.assertEqual(len(result['peaks']),n)
            if n==512:self.assertTrue(result['B_no_evidence'][4:].all())

if __name__=='__main__':unittest.main()
