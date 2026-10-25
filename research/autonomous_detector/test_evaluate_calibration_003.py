"""Tiny invented tensors/files only. No real corpus/model/job use."""
import ast
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import evaluate_calibration_003 as driver

class DriverFixtures(unittest.TestCase):
    def metadata(self):return dict(segments=[dict(capture='cal_a',split='cal',role='benign',rows=100000,file='a.npy'),dict(capture='cal_b',split='cal',role='benign',rows=90000,file='b.npy'),dict(capture='never_test',split='test',role='attack',rows=500000,file='test.npy')])
    def test_global512_grid_and_explicit_positive_storage_amendment(self):
        plan=driver.storage_plan(self.metadata());self.assertEqual(driver.MAX_ROWS,181*512);self.assertEqual(plan['chunks'],3);self.assertGreater(plan['explicit_extra_overhead_vs_profile'],0)
        self.assertEqual(plan['frame_payload_bytes'],190000*105);self.assertEqual(plan['window_payload_bytes'],sum(max(0,(r['rows']-64)//32+1) for r in self.metadata()['segments'][:2])*347)
        self.assertEqual(driver.chunk_bounds(self.metadata()['segments'][0],1),(92672,100000))
        for value in (-1,True,1.):
            with self.assertRaises(ValueError):driver.chunk_bounds(self.metadata()['segments'][0],value)
        row=dict(rows=500000);count=0
        for chunk in range((row['rows']+driver.MAX_ROWS-1)//driver.MAX_ROWS):
            lo,hi=driver.chunk_bounds(row,chunk);count+=driver.window_geometry(lo,hi)[1]
        self.assertEqual(count,(500000-64)//32+1)
    def test_primitive_field_bit_ties_are_chosen_after_float32_persistence(self):
        available=np.array([True,True,False]);bits=np.zeros((3,64),bool);bits[0,:2]=True;bits[1,3]=True;scores=np.full((3,64),np.nan)
        scores[0,0]=1.;scores[0,1]=1.+1e-8;scores[1,3]=1.
        value=dict(query_row=np.array([0,0,1]),field_code=np.array([1,2,3]),query_available=available,S1=dict(bit_available=bits,bit_score=scores))
        result,none,peaks,missing=driver.query_peaks(value,2,True)
        self.assertEqual(peaks,[(1.,1,0),None]);self.assertEqual(none.tolist(),[False,True]);self.assertEqual(result.tolist(),[1.,0.]);self.assertEqual(missing,0)
        value['S0']=dict(score=np.array([0.,0.,np.nan]));result,none,peaks,missing=driver.query_peaks(value,2,False,{})
        self.assertTrue(none.all());self.assertEqual(missing,2)
    def test_private_bytes_checked_before_write_and_guard_every_callback(self):
        with tempfile.TemporaryDirectory() as temporary:
            attempt=Path(temporary);(attempt/'prior').write_bytes(b'x'*10)
            driver.check_private_reservation(attempt/'next',5,attempt,15)
            with self.assertRaises(ValueError):driver.check_private_reservation(attempt/'next',6,attempt,15)
        clock=[0.];calls=[]
        with patch.object(driver.time,'monotonic',side_effect=lambda:clock[0]):
            guard=driver.Guard(lambda p:calls.append('resources'),lambda p,**kw:calls.append(kw['planned_extra_bytes']))
            guard.check();clock[0]=1;guard.check();guard.check(25);guard.check(force=True)
            self.assertEqual(calls.count('resources'),4);self.assertEqual([v for v in calls if type(v) is int],[0,25,0])
            clock[0]=7201
            with self.assertRaises(ValueError):guard.check()
    def boundary_fixture(self,n=64):
        from features_002 import CausalSnapshots
        from chunked_state_003 import bridge_windows,empty_tail,export_boundary
        vocab=np.arange(1,107,dtype=np.int64);builder=CausalSnapshots(vocab,'invented',fit_counts=False)
        before=export_boundary(builder,'cal',empty_tail('cal'),None)
        for row in range(n):builder.observe(row*.001,1,1,np.zeros(8,np.uint8),row,emit=False)
        score=np.zeros((n,21),np.float32);warn=np.zeros((n,3),bool);none=np.ones((n,18),bool);peaks=[tuple([None]*18) for _ in range(n)]
        w,tail,trace=bridge_windows(score,warn,none,np.arange(n,dtype=np.float64)*.001,np.zeros(n,bool),0,peaks,'cal')
        return vocab,before,export_boundary(builder,'cal',tail,trace),w,score,warn,none
    def test_actual_tiny_uncompressed_NPZ_json_headers_fit128KiB(self):
        vocab,before,after,w,score,warn,none=self.boundary_fixture()
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary)
            for role,(meta,values) in [('BEFORE',before),('AFTER',after)]:
                memory=io.BytesIO();np.savez(memory,**values);self.assertLessEqual(len(memory.getvalue()),driver.npz_bound(values));(folder/(role+'.npz')).write_bytes(memory.getvalue());(folder/(role+'.json')).write_text(json.dumps(meta))
            np.savez(folder/'WINDOWS.npz',**w)
            for name,value in [('FRAME_SCORES',score),('A_WARNING',warn),('B_NO_EVIDENCE',none)]:np.save(folder/(name+'.npy'),value,allow_pickle=False)
            for name in ('THROUGHPUT.json','PROGRESS.json'):(folder/name).write_bytes(b' '*16384)
            (folder/'COMPLETE.json').write_bytes(b' '*4096)
            overhead=sum(p.stat().st_size for p in folder.iterdir())-64*105-sum(v.nbytes for v in w.values())
            self.assertLessEqual(overhead,driver.OVERHEAD);driver.validate_windows(w,np.array([0],np.int64))
            bad={k:v.copy() for k,v in w.items()};bad['trace_field_code'][0,0]=0
            with self.assertRaises(ValueError):driver.validate_windows(bad,np.array([0],np.int64))
    def test_21channels_share12_B_forwards_and_preserve_missing_reference_triage(self):
        import torch
        from features_002 import CausalSnapshots,stack_snapshots
        from network_002 import ChangeNetwork,ConditionNetwork
        from network_003 import UnboundedConditionNetwork
        import inference_003
        state=CausalSnapshots(np.array([1,2]),'invented');snapshots=[]
        for row,ident in enumerate((1,2,1,2)):
            payload=np.zeros(8,np.uint8);snapshots.append(state.observe(row*.01,ident,1,payload,row,True))
        packed=stack_snapshots(snapshots,2)
        layout=SimpleNamespace(width=2,groups={1:[0],2:[1]},specs=[dict(global_index=0,can_id=1,positions_lsb=[0],task_dlcs=[1]),dict(global_index=1,can_id=2,positions_lsb=[0],task_dlcs=[1])])
        dataset=SimpleNamespace(vocab=np.array([1,2]),layout=layout,qualification={'0':dict(qualified=True),'1':dict(qualified=True)})
        count=torch.ones(3,64,dtype=torch.int64);count[0]=0;base=torch.zeros(3,64);models={};A_norm={};B_norm={}
        norm=dict(count=10,center=0.,scale=1.)
        for seed in driver.SEEDS:
            torch.manual_seed(seed);models[seed]=dict(A=ChangeNetwork(base,count),P0=ConditionNetwork(base,count,2),P1=UnboundedConditionNetwork(base,count,2))
            A_norm[seed]={str(code*64+bit):dict(norm) for code in (1,2) for bit in range(8)};B_norm[str(seed)]={'full':{},'metadata':{'1':dict(norm),'2':dict(norm)}}
        with patch.object(inference_003,'infer_b_dual',wraps=inference_003.infer_b_dual) as dual:
            result=driver.score_batch(packed,dataset,models,A_norm,B_norm);self.assertEqual(dual.call_count,12)
        self.assertEqual(result['score'].shape,(4,21));self.assertEqual(result['B_no_evidence'].shape,(4,18));self.assertTrue(np.isfinite(result['score']).all())
        for si in range(3):
            self.assertTrue(result['B_no_evidence'][:,si*6+2].all());self.assertFalse(result['B_no_evidence'][:,si*6+4].any());self.assertTrue(result['core_warning'][0,si])
        self.assertTrue(any(v>0 for k,v in result['triage'].items() if k.endswith('missing_reference_queries')))
    def test_tiny_owned_driver_two_chunks_hashchain_reuse_and_no_foreign_overwrite(self):
        import run_owned_audit
        import resource_budget_003
        with tempfile.TemporaryDirectory() as temporary,contextlib.ExitStack() as stack:
            root=Path(temporary);exp=root/'003';old=root/'002';data=root/'raw';bank=exp/'bank-v1';exp.mkdir();data.mkdir();bank.mkdir();cache=old/'preparation/PREPARATION.json';cache.parent.mkdir(parents=True)
            method=root/'METHOD.json';method.write_text('{}');metadata=data/'metadata.json';allocation=root/'allocation.json';pretest=root/'pretest.json';pretest.write_text('{"passed":false}')
            rows=[]
            for capture,n in [('cal_a',700),('cal_b',64)]:
                frames=np.zeros(n,dtype=[('timestamp','f8'),('can_id','u4'),('dlc','u1'),('payload','u1',(8,)),('label','?')]);frames['timestamp']=np.arange(n)*.001;frames['can_id']=1;frames['dlc']=1;np.save(data/(capture+'.npy'),frames,allow_pickle=False)
                rows.append(dict(capture=capture,split='cal',role='benign',rows=n,file=capture+'.npy'))
            metadata.write_text(json.dumps(dict(segments=rows)));cache.write_text(json.dumps(dict(source_hashes={str(metadata):driver.sha(metadata)})))
            inputs={str(metadata):driver.sha(metadata),str(cache):driver.sha(cache),str(pretest):driver.sha(pretest),str(method):driver.sha(method)}
            for row in rows:inputs[str(data/row['file'])]=driver.sha(data/row['file'])
            allocation.write_text(json.dumps(dict(hashes={str(metadata):driver.sha(metadata),**{str(data/r['file']):driver.sha(data/r['file']) for r in rows}})));inputs[str(allocation)]=driver.sha(allocation)
            for name in ('FROZEN.json','BANK.json','REFERENCE.json','NORMALIZERS.json'):(bank/name).write_text('{}');inputs[str(bank/name)]=driver.sha(bank/name)
            for seed in driver.SEEDS:
                folder=old/'references'/f'seed-{seed}';folder.mkdir(parents=True)
                for name in ('NORMALIZERS.json','REFERENCE.json'):(folder/name).write_text('{}');inputs[str(folder/name)]=driver.sha(folder/name)
            ledger=root/'EXPERIMENT_LEDGER.json';ledger.write_text('{"owned_serial_queue":null}')
            source=root/'invented.py';source.write_text('source only');sources={str(source):driver.sha(source)}
            acceptance=root/'CALIBRATION_DRIVER_SOURCE_ACCEPTANCE_003.json';acceptance.write_text(json.dumps(dict(passed=True,source_hashes=sources)))
            out=exp/'calibration-v1';release_path=root/'release.json'
            for key,value in dict(ROOT=root,EXPERIMENT=exp,OLD=old,CACHE=cache,CACHE_SHA=driver.sha(cache),METHOD=method,METHOD_SHA=driver.sha(method),METADATA=metadata,ALLOCATION=allocation,ALLOCATION_SHA=driver.sha(allocation),A_PRETEST=pretest,BANK=bank,OUT=out,MAX_ROWS=512).items():stack.enter_context(patch.object(driver,key,value))
            release=dict(passed=True,approved_phases=['003-calibration-chunk'],method_sha256=driver.METHOD_SHA,format_sha256=driver.FORMAT_SHA,device='cpu',source_hashes=sources,input_hashes=inputs,review_receipts={str(acceptance):driver.sha(acceptance)},chunk_rows=512,calibration_storage_plan_sha256=driver.digest(driver.storage_plan(dict(segments=rows))))
            release_path.write_text(json.dumps(release));stack.enter_context(patch.object(driver,'required_sources',return_value=set(sources)));stack.enter_context(patch.object(driver,'mandatory_models',return_value=[]));stack.enter_context(patch.object(driver,'require_parity',return_value=None))
            dataset=SimpleNamespace(vocab=np.arange(1,107,dtype=np.int64));stack.enter_context(patch.object(driver,'context',return_value=(dataset,None,None,None)))
            def fake_score(packed,*args,**kwargs):
                n=len(packed['id_code']);return dict(score=np.zeros((n,21),np.float32),core_warning=np.zeros((n,3),bool),B_no_evidence=np.ones((n,18),bool),peaks=[tuple([None]*18) for _ in range(n)],triage={},timings={})
            stack.enter_context(patch.object(driver,'score_batch',side_effect=fake_score))
            @contextlib.contextmanager
            def lease(*args,**kwargs):yield {}
            stack.enter_context(patch.object(run_owned_audit,'numerical_lease',lease));stack.enter_context(patch.object(run_owned_audit,'resources',return_value={}));stack.enter_context(patch.object(run_owned_audit,'process_live',return_value=False));stack.enter_context(patch.object(resource_budget_003,'check_budget',return_value={'passed':True}))
            first=driver.execute(SimpleNamespace(out=str(out),review=str(release_path),attempt=1,capture='cal_a',chunk=0));self.assertTrue(first['complete'])
            second=driver.execute(SimpleNamespace(out=str(out),review=str(release_path),attempt=1,capture='cal_a',chunk=1));self.assertTrue(second['complete'])
            before=json.loads((out/'captures/cal_a/chunk-0001/attempt-1/BEFORE.json').read_text());self.assertEqual(before['next_row'],512)
            result=driver.execute(SimpleNamespace(out=str(out),review=str(release_path),attempt=2,capture='cal_a',chunk=1));self.assertIn('reused_complete',result)
            record=json.loads(Path(second['completion']).read_text());self.assertEqual(record['previous_complete_sha256'],first['sha256']);self.assertEqual(record['frame_payload_bytes'],188*105)
            original=(out/'OWNER.json').read_bytes();(out/'OWNER.json').write_text('{"foreign":true}')
            with self.assertRaisesRegex(ValueError,'Foreign'):driver.execute(SimpleNamespace(out=str(out),review=str(release_path),attempt=2,capture='cal_b',chunk=0))
            self.assertEqual((out/'OWNER.json').read_text(),'{"foreign":true}');(out/'OWNER.json').write_bytes(original)
            (out/'captures/cal_a/chunk-0001/attempt-1/AFTER.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'artifact changed'):driver.execute(SimpleNamespace(out=str(out),review=str(release_path),attempt=2,capture='cal_a',chunk=1))
    def test_root_metadata_combined_bound_is_checked_before_publishing(self):
        plan=driver.storage_plan(self.metadata())
        self.assertLess(driver.root_metadata_bound({'owner':True},{'hashes':{}},plan),1024**2)
        with self.assertRaisesRegex(ValueError,'Combined OWNER/FROZEN'):driver.root_metadata_bound({'padding':'x'*(600*1024)},{'padding':'y'*(600*1024)},plan)
        tree=ast.parse(Path(driver.__file__).read_text());execute=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='execute')
        checks=[n.lineno for n in ast.walk(execute) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='root_metadata_bound']
        writes=[n.lineno for n in ast.walk(execute) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='mkdir']
        self.assertTrue(checks and min(checks)<min(writes))
    def test_actual_parity_gate_rejects_sourceonly_review_or_mismatched_identity(self):
        import copy
        with tempfile.TemporaryDirectory() as temporary,contextlib.ExitStack() as stack:
            root=Path(temporary);exp=root/'003';out=exp/'calibration-parity-attempt-1';out.mkdir(parents=True);old=root/'002';bank=exp/'bank-v1';cache=old/'preparation/PREPARATION.json';audit=str(exp/'bank-audit-attempt-1/AUDIT.json')
            for key,value in dict(ROOT=root,EXPERIMENT=exp,OLD=old,BANK=bank,CACHE=cache,A_PRETEST=old/'pretest.json').items():stack.enter_context(patch.object(driver,key,value))
            source=root/'invented-source.py';source.write_text('source only');sources={str(source):driver.sha(source)}
            models=[exp/f'model-{i}.pt' for i in range(9)]
            stack.enter_context(patch.object(driver,'required_sources',return_value=set(sources)));stack.enter_context(patch.object(driver,'parity_sources',return_value=set(sources)));stack.enter_context(patch.object(driver,'mandatory_models',return_value=models))
            def write(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2))
            source_reviews={}
            for name in ('CALIBRATION_PARITY_SOURCE_ACCEPTANCE_003.json','CALIBRATION_DRIVER_SOURCE_ACCEPTANCE_003.json'):
                path=root/name;write(path,dict(passed=True,scope='SOURCE_ONLY',source_hashes=sources));source_reviews[str(path)]=driver.sha(path)
            refs=[cache,driver.A_PRETEST,bank/'FROZEN.json',bank/'BANK.json',bank/'REFERENCE.json',bank/'NORMALIZERS.json']+[old/'references'/f'seed-{seed}'/name for seed in driver.SEEDS for name in ('NORMALIZERS.json','REFERENCE.json')]
            inputs={str(p):'a'*64 for p in refs+models};inputs[audit]='b'*64
            qualification=dict(passed=True,approved_phases=['003-calibration-parity'],method_sha256=driver.METHOD_SHA,format_sha256=driver.FORMAT_SHA,cache_manifest_sha256=driver.CACHE_SHA,device='cpu',chunk_rows=driver.MAX_ROWS,source_hashes=sources,input_hashes=inputs,review_receipts=source_reviews)
            qp=root/'qualification-release.json';write(qp,qualification);qh=driver.sha(qp);merged={**sources,**inputs,**source_reviews};binding=driver.digest(dict(release=qh,bindings=merged,rows=4096,split=1536,batch=512));owner=dict(release=str(qp),release_sha256=qh,binding=binding)
            captures=[dict(capture=f'fit_{i}',frames=4096,windows=127,all_exact=True) for i in range(7)];stages=('whole','head','tail','compare');receipts={};identities={}
            for index,name in enumerate(stages):
                folder=out/name;folder.mkdir();write(folder/'FROZEN.json',dict(owner=owner,stage=name,bindings=merged,predecessors={n:receipts[str(out/n/'COMPLETE.json')] for n in stages[:index]}))
                if name=='compare':write(folder/'COMPARISON.json',dict(captures=captures,all_exact=True));summaries=captures
                else:
                    lo,hi=(0,4096) if name=='whole' else (0,1536) if name=='head' else (1536,4096)
                    summaries=[dict(capture=v['capture'],start=lo,stop=hi,frames=hi-lo) for v in captures]
                    for cap in captures:
                        for suffix in ('-FRAME.npz','-WINDOW.npz','-STATE.npz','-STATE.json'):(folder/(cap['capture']+suffix)).write_bytes(b'fictional hash-only gate fixture')
                complete=dict(complete=True,stage=name,pid=900+index,binding=binding,files={p.name:driver.sha(p) for p in folder.iterdir()},captures=summaries)
                write(folder/'COMPLETE.json',complete);receipts[str(folder/'COMPLETE.json')]=driver.sha(folder/'COMPLETE.json');identities[name]={k:complete[k] for k in ('stage','pid','binding')}
            common=dict(method_sha256=driver.METHOD_SHA,format_sha256=driver.FORMAT_SHA,cache_manifest_sha256=driver.CACHE_SHA,device='cpu',chunk_rows=driver.MAX_ROWS,protocol=dict(fitting_only=True,batch_rows=512,source_rows=4096,split_rows=1536,captures=7),source_hashes=sources,model_hashes={str(p):inputs[str(p)] for p in models},reference_hashes={str(p):inputs[str(p)] for p in refs}|{audit:inputs[audit]},input_hashes=inputs,qualification_release_path=str(qp),qualification_release_sha256=qh,binding=binding,stage_receipts=receipts,actual_stage_identities=identities,captures=captures,**{k:True for k in driver.PARITY_FLAGS})
            release=dict(device='cpu',source_hashes=sources,input_hashes={**inputs,str(qp):qh},review_receipts=dict(source_reviews),bank_audit_receipt=audit)
            result_path=out/'PARITY_RESULT.json';review_path=root/'independent-actual-review.json';gate_path=root/'CALIBRATION_PARITY_ACTUAL_ACCEPTANCE_003.json'
            def publish(identity,unrelated=False):
                result=dict(identity,schema='calibration003-fitting-parity-result-v1',scope='ACTUAL_FITTING_ONLY_PARITY',passed=True,independent_actual_acceptance=False,actual_acceptance_still_required=True);write(result_path,result);rh=driver.sha(result_path)
                review=dict(identity,schema='calibration003-fitting-parity-actual-review-v1',scope='ACTUAL_FITTING_ONLY_PARITY',passed=True,result_path=str(result_path),result_sha256=rh)
                if unrelated:review=dict(passed=True,scope='SOURCE_ONLY',method_sha256='WRONG')
                write(review_path,review);receipt_hashes={str(result_path):rh,str(review_path):driver.sha(review_path),**identity['stage_receipts']}
                gate=dict(identity,schema='calibration003-fitting-parity-actual-acceptance-v1',scope='ACTUAL_FITTING_ONLY_PARITY',passed=True,result_path=str(result_path),result_sha256=rh,independent_review_receipt=str(review_path),receipt_hashes=receipt_hashes);write(gate_path,gate)
                release['review_receipts']={**source_reviews,**receipt_hashes,str(gate_path):driver.sha(gate_path)}
            publish(common);driver.require_parity(release,lambda:None)
            publish(common,unrelated=True)
            with self.assertRaisesRegex(ValueError,'exact ACTUAL'):driver.require_parity(release,lambda:None)
            for field in ('source_hashes','model_hashes','reference_hashes','input_hashes'):
                changed=copy.deepcopy(common);key=next(iter(changed[field]));changed[field][key]='f'*64;publish(changed)
                with self.assertRaises(ValueError):driver.require_parity(release,lambda:None)
            publish(common);gate=json.loads(gate_path.read_text());gate['result_sha256']='0'*64;write(gate_path,gate);release['review_receipts'][str(gate_path)]=driver.sha(gate_path)
            with self.assertRaisesRegex(ValueError,'result/review root hash'):driver.require_parity(release,lambda:None)
            publish(common);wrong=copy.deepcopy(common);wrong['stage_receipts'][str(out/'compare/COMPLETE.json')]='0'*64;publish(wrong)
            with self.assertRaises(ValueError):driver.require_parity(release,lambda:None)
    def test_no_numerical_import_or_test_threshold_stage_at_import(self):
        tree=ast.parse(Path(driver.__file__).read_text())
        self.assertFalse(any(isinstance(n,ast.Import) and any(v.name in ('numpy','torch') for v in n.names) for n in tree.body))
        text=Path(driver.__file__).read_text();self.assertNotIn('test-chunk',text);self.assertNotIn('np.quantile',text);self.assertNotIn('fit_normalizers(',text);self.assertNotIn('np.savez_compressed',text)
        self.assertIn('require_parity(release,guard.check)',text)
    def test_foreign_output_rejected_before_release_read(self):
        with self.assertRaises(ValueError):driver.execute(SimpleNamespace(out='relative',review='relative',attempt=1))

if __name__=='__main__':unittest.main()
