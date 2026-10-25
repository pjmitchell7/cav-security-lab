"""Fast invented arithmetic/identity/provenance fixtures; no real bank access."""
import ast
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import screen_learning_003 as s

class LearningFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):s.load_numpy()
    def records(self,tasks=(1,)):
        np=s.np;captures=[];fields=[];outcomes=[]
        for capture in ('fit0','fit1'):
            for task in tasks:
                for outcome in (False,True):captures.append(capture);fields.append(task);outcomes.append(outcome)
        n=len(fields);y=np.asarray(outcomes,bool);signed=np.where(y,4.,-4.).astype(np.float32)
        return dict(captures=captures,global_rows=np.arange(n,dtype=np.int64),raw_rows=np.arange(n,dtype=np.int64)*3,fields=np.asarray(fields,np.int64),outcomes=y,available=np.ones(n,bool),logits={seed:np.stack((signed,np.zeros(n,np.float32),signed,np.zeros(n,np.float32))) for seed in s.SEEDS})
    def screen(self,tasks=(1,)):
        return s.LearningScreen(list(tasks),[f'fit{i}' for i in range(7)])
    def test_full_cartesian_pass_is_necessary_only(self):
        a=self.screen();data=self.records();a.add(**data);r=a.finish()
        self.assertEqual(len(r['strata']),84);self.assertEqual(r['declared_strata'],84);self.assertEqual(r['arms']['P1']['common_tasks'],[1])
        self.assertFalse(r['candidate_accepted']);self.assertFalse(r['test_permission']);self.assertTrue(r['early_failure_requires_independent_actual_review'])
        absent=[x for x in r['strata'] if x['capture']=='fit6'];self.assertEqual(len(absent),12);self.assertTrue(all(x['contexts']==0 and x['full_mean_nll'] is None and not x['competent'] for x in absent))
        good=[x for x in r['strata'] if x['capture']=='fit0'];self.assertTrue(all(x['competent'] and x['common_available_contexts']==1 for x in good))
    def test_all_common_contexts_not_selected_favorable_mean(self):
        a=self.screen();data=self.records();a.add(**data)
        bad=self.records();bad['captures']=['fit1']*4;bad['global_rows']+=100;bad['raw_rows']+=100
        for z in bad['logits'].values():z[2]=s.np.where(bad['outcomes'],-100.,100.)
        a.add(**bad);r=a.finish();self.assertFalse(r['P1_necessary_condition_passed']);self.assertTrue(r['arms']['P0']['necessary_condition_passed'])
        row=next(x for x in r['strata'] if x['arm']=='P1' and x['seed']==42 and x['capture']=='fit1' and x['outcome']==0)
        self.assertEqual(row['common_available_contexts'],3);self.assertGreater(row['full_mean_nll'],60)
    def test_seed_intersection_and_no_control_promotion(self):
        a=self.screen((1,2));data=self.records((1,2))
        for seed,z in data['logits'].items():
            enabled=data['fields']==(2 if seed==44 else 1);z[2,~enabled]=0
        a.add(**data);r=a.finish();self.assertTrue(all(r['arms']['P1']['tasks_by_seed'][str(seed)] for seed in s.SEEDS));self.assertEqual(r['arms']['P1']['common_tasks'],[])
        self.assertTrue(r['arms']['P0']['necessary_condition_passed']);self.assertFalse(r['P1_necessary_condition_passed'])
    def test_missing_outcome_one_capture_and_support(self):
        for change in ('outcome','capture','support'):
            a=self.screen();d=self.records()
            if change=='outcome':d['outcomes'][:]=False
            if change=='capture':d['captures']=['fit0']*4
            if change=='support':d['available'][2:]=False
            a.add(**d);r=a.finish();self.assertFalse(r['P1_necessary_condition_passed']);self.assertEqual(len(r['strata']),84)
            if change=='support':
                row=next(x for x in r['strata'] if x['arm']=='P1' and x['seed']==42 and x['capture']=='fit1' and x['outcome']==0)
                self.assertEqual((row['contexts'],row['common_available_contexts'],row['unavailable_contexts']),(1,0,1));self.assertIn('no_common_available_context',row['reasons'])
    def test_saved_float32_precision_and_proper_nll(self):
        np=s.np;y=np.array([False,True,False,True],bool);z=np.array([-1e30,1e30,0,0],np.float32);nll=s.proper_nll(z,y)
        self.assertEqual(nll.dtype,np.float64);self.assertTrue(np.isfinite(nll).all());self.assertAlmostEqual(nll[-1],__import__('math').log(2))
        with self.assertRaises(ValueError):s.proper_nll(z.astype(np.float64),y)
        for mutation in ('float64','nan','missing_seed'):
            a=self.screen();d=self.records()
            if mutation=='float64':d['logits'][42]=d['logits'][42].astype(np.float64)
            if mutation=='nan':d['logits'][42][2,0]=np.nan
            if mutation=='missing_seed':del d['logits'][44]
            with self.assertRaises(ValueError):a.add(**d)
    def test_duplicate_unknown_and_missing_declared_capture(self):
        with self.assertRaises(ValueError):s.LearningScreen([1],['fit0']*7)
        a=self.screen();d=self.records();a.add(**d)
        with self.assertRaises(ValueError):a.add(**d)
        for key,value in [('captures',['not_fit']*4),('fields',s.np.array([99]*4,s.np.int64))]:
            b=self.screen();bad=self.records();bad[key]=value
            with self.assertRaises(ValueError):b.add(**bad)
    def audit_fixture(self):
        hashes={};a=dict(schema='independent-bank-artifact-003-audit-v1',passed=True,complete=True,method_sha256=s.METHOD_SHA,format_sha256=s.FORMAT_SHA,cache_manifest_sha256=s.CACHE_SHA,bank_directory=str(s.BANK),source_rows=s.ROWS,total_queries=s.QUERIES,total_target_bits=s.BITS,final_model_provenance=[])
        for key,name in (('bank_sha256','BANK.json'),('bank_freeze_sha256','FROZEN.json'),('reference_sha256','REFERENCE.json'),('normalizers_sha256','NORMALIZERS.json')):a[key]='a'*64;hashes[str(s.BANK/name)]='a'*64
        for seed in s.SEEDS:
            for kind in ('P0','P1'):
                folder=s.OLD/'models/B'/f'seed-{seed}' if kind=='P0' else s.EXPERIMENT/'models/P1'/f'seed{seed}';r=dict(seed=seed,kind=kind,epoch=20)
                for role,name in (('checkpoint','model.pt' if kind=='P0' else 'checkpoint.pt'),('config','config.json'),('status','status.json')):r[role+'_path']=str(folder/name);r[role+'_sha256']='b'*64;hashes[str(folder/name)]='b'*64
                a['final_model_provenance'].append(r)
        return a,dict(source_hashes={},input_hashes=hashes,review_receipts={})
    def test_forged_or_incomplete_actual_bank_audit_rejected(self):
        a,r=self.audit_fixture();s.verify_audit(a,r)
        for key,value in [('schema','source-only-review'),('passed',False),('complete',False),('total_queries',s.QUERIES-1),('cache_manifest_sha256','0'*64)]:
            with self.assertRaises(ValueError):s.verify_audit(dict(a,**{key:value}),r)
        for mutation in ('model','reference'):
            bad=copy.deepcopy(r)
            if mutation=='model':bad['input_hashes'].pop(a['final_model_provenance'][0]['checkpoint_path'])
            else:bad['input_hashes'][str(s.BANK/'REFERENCE.json')]='c'*64
            with self.assertRaises(ValueError):s.verify_audit(a,bad)
    def test_conflicting_maps_and_guard_limits(self):
        with tempfile.TemporaryDirectory() as td:
            p=str(Path(td)/'x')
            with self.assertRaises(ValueError):s.maps(dict(source_hashes={p:'a'*64},input_hashes={p:'b'*64},review_receipts={}))
            clock=[0.]
            with patch.object(s.time,'monotonic',side_effect=lambda:clock[0]):
                g=s.Guard(Path(td),lambda _:None,lambda *args,**kwargs:None);g.check()
                with self.assertRaises(ValueError):g.check(s.LIMIT+1)
                clock[0]=7201
                with self.assertRaises(ValueError):g.check()
    def test_initial_own_freeze_mutation_cannot_be_resealed(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);p=root/'FROZEN.json';p.write_text('{"original":"frozen"}');initial=s.sha(p);s.immutable_freeze(p,initial)
            # Still valid JSON and a perfectly valid NEW digest, but never the
            # initial freeze to which the owned computation was committed.
            p.write_text('{"original":"changed-during-phase"}')
            with self.assertRaisesRegex(ValueError,'Initial own FROZEN changed'):s.immutable_freeze(p,initial)
            self.assertNotEqual(s.sha(p),initial);self.assertFalse((root/'SCREEN.json').exists());self.assertFalse((root/'COMPLETE.json').exists())
    def test_original_phase_cache_and_device_are_mandatory(self):
        phase=dict(input_hashes={str(s.CACHE):s.CACHE_SHA},device='cuda:0')
        s.phase_context(phase,'cuda:0')
        for scope in ('original-bank-audit','original-reference'):
            for bad in (dict(phase,input_hashes={}),dict(phase,input_hashes={str(s.CACHE):'0'*64}),dict(phase,device='cpu'),dict(input_hashes=phase['input_hashes'])):
                with self.subTest(scope=scope,bad=bad),self.assertRaises(ValueError):s.phase_context(bad,'cuda:0')
    def test_original_reference_profile_binding_device_and_review(self):
        for mutation in ('none','missing_profile','profile_device','population','failed_review','format'):
            with tempfile.TemporaryDirectory() as td:
                root=Path(td);experiment=root/'experiment';experiment.mkdir();p=experiment/'PROFILE.json';r=root/'PROFILE_REVIEW.json';f=root/'PROFILE_FORMAT_SOURCE_BINDING_003.json'
                profile=dict(complete=True,planning_passed=True,device='cuda:0',method_sha256=s.METHOD_SHA,cache_manifest_sha256=s.CACHE_SHA,format_sha256=s.FORMAT_SHA,total_selected_rows=s.ROWS,total_qualified_active_queries=s.QUERIES,total_target_bit_observations=s.BITS)
                if mutation=='profile_device':profile['device']='cpu'
                if mutation=='population':profile['total_qualified_active_queries']-=1
                p.write_text(json.dumps(profile));review=dict(passed=mutation!='failed_review',method_sha256=s.METHOD_SHA,cache_manifest_sha256=s.CACHE_SHA,device='cuda:0',profile_path=str(p),profile_sha256=s.sha(p));r.write_text(json.dumps(review));f.write_text(json.dumps(dict(passed=True,format_sha256='bad' if mutation=='format' else s.FORMAT_SHA)))
                phase=dict(profile_receipt=str(p),profile_review_receipt=str(r),input_hashes={str(p):s.sha(p)},review_receipts={str(r):s.sha(r),str(f):s.sha(f)})
                if mutation=='missing_profile':phase['input_hashes']={}
                rootmap={str(x):s.sha(x) for x in (p,r,f)}
                with patch.object(s,'ROOT',root),patch.object(s,'EXPERIMENT',experiment):
                    if mutation=='none':s.profile_context(phase,rootmap,'cuda:0',lambda:None)
                    else:
                        with self.assertRaises(ValueError):s.profile_context(phase,rootmap,'cuda:0',lambda:None)
    def test_empty_and_chunked_identity_conservation(self):
        a=self.screen();r=a.finish();self.assertFalse(r['P1_necessary_condition_passed']);self.assertEqual(len(r['strata']),84)
        one=self.screen();two=self.screen();d=self.records();one.add(**d)
        for lo,hi in ((0,1),(1,3),(3,4)):
            part={k:v[lo:hi] for k,v in d.items() if k!='logits'};part['logits']={seed:z[:,lo:hi] for seed,z in d['logits'].items()};two.add(**part)
        self.assertEqual(one.finish(),two.finish())
    def test_exact_core_mean_order_and_strict_margin_neighbors(self):
        import witness_gate_003 as core
        np=s.np
        decisions=[]
        for step in (-8,8):
            d=self.records();z=np.float32(2e-6)
            for _ in range(abs(step)):z=np.nextafter(z,np.float32(0 if step<0 else 1))
            for values in d['logits'].values():values[2]=np.where(d['outcomes'],z,-z)
            a=self.screen();a.add(**d);r=a.finish();decisions.append(r['P1_necessary_condition_passed'])
            full=core.proper_binary_nll(d['logits'][42][2],d['outcomes'],d['available']);meta=core.proper_binary_nll(d['logits'][42][3],d['outcomes'],d['available'])
            for row in r['strata']:
                if row['arm']!='P1' or row['seed']!=42 or not row['contexts']:continue
                use=(np.asarray(d['captures'])==row['capture'])&(d['outcomes']==row['outcome']);adv=core._stable_mean(meta[use])-core._stable_mean(full[use])
                self.assertEqual(row['advantage'],adv);self.assertEqual(row['competent'],adv>core.MARGIN)
        self.assertEqual(decisions,[False,True])
        # A varying-length complete stratum spanning chunk boundaries uses
        # exactly the accepted max-scaled NumPy mean, not chunk-sum/fSum.
        a=self.screen();d=self.records();n=101;expanded={}
        for k,v in d.items():
            if k=='logits':expanded[k]={seed:np.repeat(z,n,axis=1) for seed,z in v.items()}
            elif k=='captures':expanded[k]=[x for x in v for _ in range(n)]
            else:expanded[k]=np.repeat(v,n)
        expanded['global_rows']=np.arange(4*n,dtype=np.int64);expanded['raw_rows']=expanded['global_rows']*2
        for seed,z in expanded['logits'].items():z[2]=np.linspace(-80,80,4*n,dtype=np.float32)
        for lo,hi in ((0,17),(17,203),(203,404)):
            part={k:v[lo:hi] for k,v in expanded.items() if k!='logits'};part['logits']={seed:z[:,lo:hi] for seed,z in expanded['logits'].items()};a.add(**part)
        row=next(x for x in a.finish()['strata'] if x['arm']=='P1' and x['seed']==42 and x['capture']=='fit0' and x['outcome']==0)
        losses=core.proper_binary_nll(expanded['logits'][42][2,:101],expanded['outcomes'][:101],np.ones(101,bool));self.assertEqual(row['full_mean_nll'],core._stable_mean(losses))
    def test_import_is_stdlib_and_no_model_or_raw_parser(self):
        t=ast.parse(Path(s.__file__).read_text())
        for node in t.body:
            if isinstance(node,ast.Import):self.assertFalse(any(n.name in ('numpy','torch') for n in node.names))
            if isinstance(node,ast.ImportFrom):self.assertNotIn(node.module,('torch','numpy'))
        self.assertNotIn('torch.load',Path(s.__file__).read_text());self.assertNotIn('base_counts',Path(s.__file__).read_text())

if __name__=='__main__':unittest.main()
