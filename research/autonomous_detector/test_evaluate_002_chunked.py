"""Bounded synthetic execution parity; no actual ROAD data or trained models."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import evaluate_002_chunked as chunked


class ChunkedExecutionTests(unittest.TestCase):
    def test_bounds_and_full_capture_reservation(self):
        row=dict(rows=chunked.MAX_ROWS+3)
        self.assertEqual(chunked.chunk_bounds(row,0),(0,chunked.MAX_ROWS))
        self.assertEqual(chunked.chunk_bounds(row,1),(chunked.MAX_ROWS,chunked.MAX_ROWS+3))
        with self.assertRaises(ValueError):chunked.chunk_bounds(row,2)
        self.assertGreater(chunked.chunk_plan(100),4500)

    def test_foreign_output_rejected_without_mutation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);out=root/'evaluation-chunked-v1';out.mkdir()
            (out/'status.json').write_bytes(b'foreign status')
            (out/'sentinel').write_bytes(b'untouched')
            review=root/'release.json';review.write_text('{}')
            before={p.name:p.read_bytes() for p in out.iterdir()}
            with self.assertRaises(ValueError):chunked.output_preflight(root,out,review,'calibration-chunk')
            self.assertEqual(before,{p.name:p.read_bytes() for p in out.iterdir()})
            with self.assertRaises(ValueError):chunked.output_preflight(root,root/'models',review,'calibration-chunk')
            self.assertFalse((root/'models').exists())

    def test_failed_postscore_conservation_has_no_complete_and_retry_fresh(self):
        import json
        def local_write(path,value):Path(path).write_text(json.dumps(value))
        def fake_score(row,index,path,*args):
            for name in ('STATE_BEFORE.npz','STATE_AFTER.npz','TAIL_BEFORE.npz','TAIL_AFTER.npz','FRAME_SCORES.npy','CORE_WARNING.npy','B_NO_EVIDENCE.npy','WINDOWS.npz','CONTRIBUTIONS.json','THROUGHPUT.json'):(path/name).write_bytes(b'fixture')
        def fail():raise RuntimeError('injected conservation failure')
        with tempfile.TemporaryDirectory() as temporary,patch.object(chunked,'write',local_write),patch.object(chunked,'score_chunk',fake_score):
            out=Path(temporary);row=dict(capture='fixture',rows=10);budget=SimpleNamespace(check=lambda **kw:None)
            with self.assertRaises(RuntimeError):chunked.run_chunk(out,'test',row,0,None,None,None,{},budget,fail)
            first=chunked.chunk_parent(out,'test',row,0)/'attempt-0001'
            self.assertTrue((first/'FAILURE.json').exists());self.assertFalse((first/'COMPLETE.json').exists())
            retry=chunked.run_chunk(out,'test',row,0,None,None,None,{},budget,lambda:None)
            self.assertEqual(retry.name,'attempt-0002');self.assertTrue((first/'FAILURE.json').exists())

    def test_same_count_foreign_allocation_rejected_before_source_parse(self):
        import evaluate_002 as old
        root=Path('/fixture').resolve();cache=root/'preparation/PREPARATION.json';metadata=old.DATA/'metadata.json'
        manifest={'source_hashes':{str(metadata):'original'}}
        calls=[]
        def fake_sha(path,guard=None):
            calls.append(str(path));return chunked.PREPARATION_SHA if Path(path)==cache else 'changed'
        with patch.object(chunked,'sha',fake_sha),patch.object(chunked,'read',return_value=manifest):
            with self.assertRaisesRegex(ValueError,'allocation metadata changed'):chunked.accepted_allocation(root,{'input_hashes':{str(cache):chunked.PREPARATION_SHA}},SimpleNamespace(check=lambda:None))
        self.assertEqual(calls,[str(cache),str(metadata)])

    def test_hash_guard_stops_inside_stream(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'bytes';path.write_bytes(b'x'*32)
            calls=[]
            def guard():
                calls.append(1)
                if len(calls)==2:raise RuntimeError('deadline')
            with self.assertRaisesRegex(RuntimeError,'deadline'):chunked.sha(path,guard)
            self.assertEqual(len(calls),2)

    def test_actual_parity_gate_is_mandatory_before_data(self):
        with patch.object(chunked,'sha',return_value='digest'):
            with self.assertRaisesRegex(ValueError,'release-bound'):chunked.require_actual_parity(Path('/fixture'),{},SimpleNamespace(check=lambda:None))

    def test_device_reports_reject_stale_model_source_method_and_flags(self):
        import copy
        experiment=Path('/fixture').resolve();cpu=experiment/'cpu.json';cuda=experiment/'cuda.json';independent=experiment/'independent.json'
        required=[Path(chunked.__file__).resolve(),Path(chunked.__file__).with_name('chunked_state_002.py').resolve(),Path(chunked.__file__).with_name('qualify_chunked_parity_002.py').resolve()]
        models={str(experiment/'models'/channel/f'seed-{seed}'/'model.pt'):'digest' for channel in ('A','B') for seed in chunked.SEEDS}
        gate=dict(schema='can-chunked-parity-actual-acceptance-002-v1',passed=True,method_sha256='digest',cache_manifest_sha256=chunked.PREPARATION_SHA,source_hashes={str(path):'digest' for path in required},model_hashes=models,device_receipts={'cpu':str(cpu),'cuda':str(cuda)},receipt_hashes={str(cpu):'digest',str(cuda):'digest',str(independent):'digest'},independent_review_receipt=str(independent))
        protocol=dict(source_rows=1024,split_rows=257,fitting_only=True,score_atol=1e-6,score_rtol=1e-6,fixed_cutoff=.5)
        report=dict(passed=True,method_sha256='digest',cache_manifest_sha256=chunked.PREPARATION_SHA,source_hashes=gate['source_hashes'],model_hashes=models,protocol=protocol,frame_flags_exact=True,window_flags_exact=True,support_masks_exact=True,window_identities_exact=True)
        release={'review_receipts':{str(chunked.PARITY_GATE):'digest',str(cpu):'digest',str(cuda):'digest'}}
        def check(change=None):
            reports={str(cpu):dict(copy.deepcopy(report),device='cpu'),str(cuda):dict(copy.deepcopy(report),device='cuda')}
            if change:change(reports[str(cpu)])
            def fake_read(path):
                if Path(path)==chunked.PARITY_GATE:return gate
                if Path(path)==independent:return {'passed':True}
                return reports[str(path)]
            with patch.object(chunked,'sha',return_value='digest'),patch.object(chunked,'read',side_effect=fake_read):
                chunked.require_actual_parity(experiment,release,SimpleNamespace(check=lambda:None))
        check()
        changes=[lambda r:r.update(method_sha256='old'),lambda r:r.update(cache_manifest_sha256='old'),lambda r:r['model_hashes'].update({next(iter(models)):'old'}),lambda r:r['source_hashes'].update({str(required[0]):'old'}),lambda r:r['source_hashes'].update({str(experiment/'extra.py'):'old'}),lambda r:r.update(frame_flags_exact=False)]
        for change in changes:
            with self.subTest(change=change),self.assertRaises(ValueError):check(change)

    def test_context_hash_callbacks_and_all_globals_restore_on_failure(self):
        import evaluate_002 as old
        import features_002 as features
        import reference_002 as reference
        originals=(old.sha,features.file_sha,reference.sha);guards=[];seen=[]
        budget=SimpleNamespace(check=lambda:guards.append(1))
        def fake_sha(path,guard=None):
            self.assertIsNotNone(guard);guard();seen.append(path);return 'digest'
        def fail_context(*args):
            for function in (old.sha,features.file_sha,reference.sha):self.assertEqual(function('synthetic'),'digest')
            raise RuntimeError('injected context failure')
        with patch.object(chunked,'sha',side_effect=fake_sha),patch.object(old,'context',side_effect=fail_context):
            with self.assertRaisesRegex(RuntimeError,'context failure'):chunked.guarded_context(old,features,None,None,None,budget)
        self.assertEqual((old.sha,features.file_sha,reference.sha),originals)
        self.assertEqual(len(guards),3);self.assertEqual(len(seen),3)

    def test_split_resume_all_rows_windows_and_event_parity(self):
        import evaluate_002 as old
        import reference_002 as reference
        import resource_budget_002 as resource
        import scoring_002 as scoring
        from features_002 import a_batch,b_query_batch
        from evaluate_runner import event_evidence
        from chunked_state_002 import restore_state
        with tempfile.TemporaryDirectory() as temporary,ExitStack() as stack:
            root=Path(temporary).resolve()/'experiment';source=root/'inputs';source.mkdir(parents=True)
            for module,name,value in ((reference,'DEFAULT',root),(resource,'EXPECTED_EXPERIMENT_ROOT',root),(old,'DATA',source),(chunked,'MAX_ROWS',97)):
                stack.enter_context(patch.object(module,name,value))
            stack.enter_context(patch.object(reference,'resources',return_value={'free':True}))
            n=320;frames=np.zeros(n,dtype=[('timestamp','f8'),('can_id','u4'),('dlc','u1'),('payload','u1',(8,)),('label','i1')])
            frames['timestamp']=np.arange(n)*.01;frames['timestamp'][128:]+=2
            frames['can_id']=1+np.arange(n)%2;frames['can_id'][::37]=999
            frames['dlc']=1;frames['dlc'][::41]=0;frames['payload'][:,0]=np.arange(n)%256;frames['label'][::17]=1
            np.save(source/'synthetic.npy',frames)
            specs=[dict(global_index=0,can_id=1,positions_lsb=[0],task_dlcs=[1]),dict(global_index=1,can_id=2,positions_lsb=[0],task_dlcs=[1])]
            layout=SimpleNamespace(specs=specs,width=2,groups={1:[0],2:[1]});qualification={str(i):dict(qualified=True) for i in range(2)}
            dataset=SimpleNamespace(vocab=np.array([1,2],np.int64),layout=layout,qualification=qualification)
            models={seed:{channel:SimpleNamespace(base_logits=SimpleNamespace(device='synthetic')) for channel in ('A','B')} for seed in chunked.SEEDS}
            normA={code*64+bit:dict(center=0,scale=1,count=1) for code in (1,2) for bit in range(64)}
            normB={code:dict(center=0,scale=1,count=1) for code in (1,2)}
            normalizers={seed:dict(A=normA,Bfull=normB,Bmetadata=normB) for seed in chunked.SEEDS}
            def infer_a(model,packed,measure_forward=False):
                counts=np.ones((3,64),np.int64);counts[0]=0;inputs,target,available,warnings=a_batch(packed,counts)
                return dict(raw=np.where(available,target+.25,np.nan).astype(np.float32),available=available,warnings=warnings,id_codes=inputs['id_codes'],forward_seconds=.001)
            def infer_b(model,packed,layout,qualification,metadata_only=False,measure_forward=False):
                rows,codes=scoring.query_indices(packed,layout,qualification);_,diagnostics=b_query_batch(packed,rows,codes,qualification,layout)
                available=diagnostics['relational_available'];raw=(packed['payload'][rows,0]%7).astype(np.float32)/10+(.1 if metadata_only else 0)
                return dict(score=np.where(available,raw,np.nan),available=available,query_row=rows,field_code=codes,both_prior_dominated=np.zeros(len(rows),bool),diagnostics=diagnostics,forward_seconds=.001)
            stack.enter_context(patch.object(scoring,'infer_a',infer_a));stack.enter_context(patch.object(scoring,'infer_b',infer_b))
            row=dict(capture='synthetic',file='synthetic.npy',rows=n,role='attack',family='synthetic',split='test')
            full=root/'full';full.mkdir();budget=reference.Budget(full)
            actual=old.score_capture(row,full,dataset,models,normalizers,budget)
            expected_score=np.array(actual[1]);expected_warning=np.array(actual[2]);expected_none=np.array(actual[3]);expected_windows=actual[4];del actual
            out=root/'chunked';out.mkdir();hashes={'synthetic-source':'hash'}
            # A failed prefix is retained; scoring restarts in a fresh attempt.
            failed=chunked.chunk_parent(out,'test',row,0)/'attempt-0001';failed.mkdir(parents=True);(failed/'partial.txt').write_text('preserve')
            paths=[]
            for index in range(4):paths.append(chunked.run_chunk(out,'test',row,index,dataset,models,normalizers,hashes,budget))
            self.assertEqual(paths[0].name,'attempt-0002');self.assertTrue((failed/'partial.txt').exists())
            before=chunked.sha(paths[-1]/'COMPLETE.json')
            self.assertEqual(chunked.run_chunk(out,'test',row,3,dataset,models,normalizers,hashes,budget),paths[-1])
            self.assertEqual(chunked.sha(paths[-1]/'COMPLETE.json'),before)
            for name,expected in (('FRAME_SCORES.npy',expected_score),('CORE_WARNING.npy',expected_warning),('B_NO_EVIDENCE.npy',expected_none)):
                parts=[np.load(path/name,allow_pickle=False) for path in paths]
                np.testing.assert_array_equal(np.concatenate(parts),expected)
            windows,verified=chunked.capture_windows(out,'test',row,hashes)
            for key,value in expected_windows.items():np.testing.assert_array_equal(windows[key],value)
            aggregation_cuts={str(seed):[.5,.5,.5] for seed in chunked.SEEDS}
            aggregate=chunked.aggregate_capture(out,'test',row,hashes,budget,[[.2,5.1]],aggregation_cuts)
            aggregate_receipt=chunked.sha(aggregate/'COMPLETE.json')
            with patch.object(chunked,'capture_windows',side_effect=RuntimeError('must reuse cursor')):
                self.assertEqual(chunked.aggregate_capture(out,'test',row,hashes,budget,[[.2,5.1]],aggregation_cuts),aggregate)
            self.assertEqual(chunked.sha(aggregate/'COMPLETE.json'),aggregate_receipt)
            with (aggregate/'WINDOWS.npz').open('ab') as stream:stream.write(b'tampered')
            with self.assertRaisesRegex(ValueError,'cursor artifact changed'):chunked.aggregate_capture(out,'test',row,hashes,budget,[[.2,5.1]],aggregation_cuts)
            state=chunked.read_npz(paths[-1]/'STATE_AFTER.npz');restored=restore_state(state,dataset.vocab,row['capture']);self.assertEqual(restored.next_row,n)
            cuts={str(seed):[.5,.5,.5] for seed in chunked.SEEDS};d=old.decision_windows(windows,cuts)
            intervals=[[.2,5.1]];events=chunked.streamed_events(dict(row,_intervals=intervals),frames,windows,d,paths,cuts)
            frame_decision=old.decision_windows(dict(score=expected_score,core_warning=expected_warning),cuts)
            for column,name in enumerate(d['names']):
                expected=event_evidence(row,frames,windows,d['flag'][:,column],frame_decision['margin'][:,column],frame_decision['forced'][:,column],0.,intervals)
                for key,value in expected[0].items():
                    if key!='interpretation':self.assertEqual(events[name][0][key],value)
            with (paths[-1]/'TAIL_AFTER.npz').open('ab') as stream:stream.write(b'tampered')
            with self.assertRaises(ValueError):chunked.capture_windows(out,'test',row,hashes)


if __name__=='__main__':unittest.main()
