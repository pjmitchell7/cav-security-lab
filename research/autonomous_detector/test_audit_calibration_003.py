"""Tiny invented calibration artifacts only. No actual corpus/model I/O."""
import ast
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import audit_calibration_003 as a

class AuditCalibrationFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):a.load_numpy()
    def frame_data(self,n=128):
        np=a.np;score=np.zeros((n,21),np.float32);warning=np.zeros((n,3),bool);none=np.zeros((n,18),bool)
        score[:,a.B_COLS]=(np.arange(n)%5)[:,None]/4;none[np.arange(n)%17==0]=True;score[:,a.B_COLS]=np.where(none,0,score[:,a.B_COLS]);warning[0]=True
        times=np.arange(n,dtype=np.float64)*.01
        if n>65:times[64]=times[63];times[65:]+=2
        return score,warning,none,times,np.zeros(n,bool)
    def windows(self,frame):
        from chunked_state_003 import bridge_windows
        np=a.np;score,w,none,t,l=frame;peaks=[]
        for row in range(len(t)):
            peaks.append(tuple(None if none[row,path] else (float(score[row,col]),1,-1 if col%7 in (3,4) else 0) for path,col in enumerate(a.B_COLS)))
        return bridge_windows(score,w,none,t,l,0,peaks,'cal')[0]
    def test_independent_lattice_gap_label_support_and_trace(self):
        np=a.np;frame=self.frame_data();w=self.windows(frame);expected=a.oracle_windows(*frame,w['start'])
        for key,value in expected.items():a.equal(w[key],value,key)
        self.assertFalse(bool(w['valid'][-1]));self.assertTrue(w['B_partial_no_evidence'].all())
        spec=[dict(global_index=0,can_id=1,positions_lsb=[0],task_dlcs=[1])];qual={'0':dict(qualified=True)}
        a.check_traces(w,frame[0],frame[2],np.ones(128,np.uint32),np.ones(128,np.uint8),spec,qual)
        bad={k:v.copy() for k,v in w.items()};bad['trace_source_row'][0,0]+=1
        with self.assertRaises(ValueError):a.check_traces(bad,frame[0],frame[2],np.ones(128,np.uint32),np.ones(128,np.uint8),spec,qual)
        bad={k:v.copy() for k,v in w.items()};bad['trace_physical_bit'][0,0]=7
        with self.assertRaises(ValueError):a.check_traces(bad,frame[0],frame[2],np.ones(128,np.uint32),np.ones(128,np.uint8),spec,qual)
    def test_supported_zero_beats_absence_and_canonical_sentinels(self):
        np=a.np;f=list(self.frame_data(64));f[0][:]=0;f[2][:]=True;f[2][3,:]=False;w=self.windows(f)
        self.assertTrue((w['trace_source_row']==3).all());self.assertFalse(w['B_no_evidence'].any())
        spec=[dict(global_index=0,can_id=1,positions_lsb=[0],task_dlcs=[1])]
        a.check_traces(w,f[0],f[2],np.ones(64,np.uint32),np.ones(64,np.uint8),spec,{'0':dict(qualified=True)})
        f[2][:]=True;w=self.windows(f);self.assertTrue((w['trace_source_row']==-1).all())
        w['trace_field_code'][0,0]=1
        with self.assertRaises(ValueError):a.check_traces(w,f[0],f[2],np.ones(64,np.uint32),np.ones(64,np.uint8),spec,{'0':dict(qualified=True)})
    def test_full_population_quantile_strict_ties_counts(self):
        np=a.np;n=201;score=np.zeros((n,21),np.float32);score[-1,1:]=10;warning=np.zeros((n,3),bool);warning[0]=True;none=np.ones((n,18),bool);none[-1]=False;partial=none.copy()
        cuts={str(s):1. for s in a.SEEDS};r=a.cut_summary(score,warning,none,partial,cuts);self.assertEqual(a.exact_cut(np.arange(201,dtype=np.float32)),199.)
        self.assertEqual(r['42']['channels']['P0S1full']['cutoff'],0.);self.assertEqual(r['42']['arms']['P0S1full']['union'],2);self.assertEqual(r['42']['arms']['P0S1full']['forced'],1)
        contract=a.finalizer_contract(r);self.assertEqual(contract['quantile']['rank_zero_based'],199);self.assertEqual(contract['counts']['44']['P1S1_metadata']['B_no_evidence'],200)
        bad=copy.deepcopy(contract);bad['cutoffs']['42']['P0S1_full']=float(a.np.nextafter(a.np.float64(0),a.np.float64(1)))
        with self.assertRaises(ValueError):a.same(bad,contract)
    def fixture_pipeline(self,root,unknown=False):
        np=a.np
        from features_002 import CausalSnapshots
        from chunked_state_003 import empty_tail,export_boundary,bridge_windows
        score,warning,none,t,labels=self.frame_data();raw=np.zeros(128,dtype=[('timestamp','<f8'),('can_id','<u4'),('dlc','u1'),('payload','u1',(8,)),('label','?')]);raw['timestamp']=t;raw['can_id']=1;raw['dlc']=1
        raw['payload'][:,0]=np.arange(128,dtype=np.uint8)
        if unknown:raw['can_id'][17]=999;none[17]=True;score[17,a.B_COLS]=0;warning[17]=True
        source=root/'invented.cal.npy';np.save(source,raw,allow_pickle=False);row=dict(capture='invented',rows=128);builder=CausalSnapshots(np.array([1],np.int64),'invented');tail=empty_tail('cal');trace=None;previous=None
        for chunk in range(2):
            lo=chunk*64;hi=lo+64;directory=root/'captures/invented'/f'chunk-{chunk:04d}'/'attempt-1';directory.mkdir(parents=True)
            def state_write(role):
                meta,values=export_boundary(builder,'cal',tail,trace);(directory/(role+'.json')).write_text(json.dumps(meta));np.savez(directory/(role+'.npz'),**values)
            state_write('BEFORE');peaks=[]
            for ordinal in range(lo,hi):
                builder.observe(float(t[ordinal]),int(raw['can_id'][ordinal]),1,raw['payload'][ordinal],ordinal)
                peaks.append(tuple(None if none[ordinal,p] else (float(score[ordinal,col]),1,-1 if col%7 in (3,4) else 0) for p,col in enumerate(a.B_COLS)))
            w,tail,trace=bridge_windows(score[lo:hi],warning[lo:hi],none[lo:hi],t[lo:hi],labels[lo:hi],lo,peaks,'cal',tail,trace)
            for name,value in [('FRAME_SCORES.npy',score[lo:hi]),('A_WARNING.npy',warning[lo:hi]),('B_NO_EVIDENCE.npy',none[lo:hi])]:np.save(directory/name,value,allow_pickle=False)
            np.savez(directory/'WINDOWS.npz',**w);state_write('AFTER')
            for name in ('PROGRESS.json','THROUGHPUT.json'):(directory/name).write_text('{}')
            files={p.name:a.sha(p) for p in directory.iterdir()};r=dict(schema='can003-calibration-chunk-v1',complete=True,capture='invented',chunk=chunk,start_row=lo,stop_row=hi,input_binding_sha256='binding',previous_complete_sha256=previous,files=files,frame_payload_bytes=64*105,window_payload_bytes=len(w['start'])*347,actual_bytes=0)
            for _ in range(8):r['actual_bytes']=sum(p.stat().st_size for p in directory.iterdir())+len((json.dumps(r,indent=2)+'\n').encode())
            (directory/'COMPLETE.json').write_bytes((json.dumps(r,indent=2)+'\n').encode());previous=a.sha(directory/'COMPLETE.json')
        return row,source,raw
    def reseal(self,root):
        previous=None
        for p in sorted((root/'captures').glob('*/chunk-*/attempt-*/COMPLETE.json')):
            r=a.read(p);r['previous_complete_sha256']=previous;r['files']={v.name:a.sha(v) for v in p.parent.iterdir() if v.name!='COMPLETE.json'};r['actual_bytes']=0
            for _ in range(8):r['actual_bytes']=sum(v.stat().st_size for v in p.parent.iterdir() if v.name!='COMPLETE.json')+len((json.dumps(r,indent=2)+'\n').encode())
            p.write_bytes((json.dumps(r,indent=2)+'\n').encode());previous=a.sha(p)
    def test_complete_invented_pipeline_and_corruption(self):
        np=a.np
        with tempfile.TemporaryDirectory() as temporary,patch.object(a,'CHUNK',64):
            root=Path(temporary);row,source,raw=self.fixture_pipeline(root);spec=[dict(global_index=0,can_id=1,positions_lsb=[0],task_dlcs=[1])];qual={'0':dict(qualified=True)}
            w,s=a.audit_capture(root,row,'binding',source,spec,qual,lambda:None,np.array([1],np.int64));self.assertEqual(s['geometric_windows'],3)
            with self.assertRaises(ValueError):a.committed_chunks(root,row,'wrong',lambda:None)
            path=root/'captures/invented/chunk-0000/attempt-1/FRAME_SCORES.npy'
            with path.open('ab') as f:f.write(b'tamper')
            with self.assertRaises(ValueError):a.audit_capture(root,row,'binding',source,spec,qual,lambda:None)
    def test_duplicate_commit_and_changed_benign_label_rejected(self):
        np=a.np
        with tempfile.TemporaryDirectory() as temporary,patch.object(a,'CHUNK',64):
            root=Path(temporary);row,source,raw=self.fixture_pipeline(root);spec=[dict(global_index=0,can_id=1,positions_lsb=[0],task_dlcs=[1])]
            raw['label'][0]=True;np.save(source,raw,allow_pickle=False)
            with self.assertRaises(ValueError):a.audit_capture(root,row,'binding',source,spec,{'0':dict(qualified=True)},lambda:None)
            extra=root/'captures/invented/foreign';extra.mkdir();(extra/'COMPLETE.json').write_text('{}')
            with self.assertRaises(ValueError):a.committed_chunks(root,row,'binding',lambda:None)
    def test_codec_precision_and_no_writer_reuse(self):
        np=a.np
        with tempfile.TemporaryDirectory() as temporary:
            p=Path(temporary)/'f.npy';np.save(p,np.zeros((2,21),np.float32),allow_pickle=False)
            self.assertEqual(a.npy(p,'<f4',(2,21)).shape,(2,21))
            with self.assertRaises(ValueError):a.npy(p,'<f8',(2,21))
        with self.assertRaises(ValueError):a.equal(np.array([0.],np.float32),np.array([-0.],np.float32),'bytes')
        tree=ast.parse(Path(a.__file__).read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom):self.assertNotIn(node.module,('evaluate_calibration_003','finalize_calibration_003','scoring_003','torch'))
            if isinstance(node,ast.Import):self.assertFalse(any(x.name in ('torch','finalize_calibration_003','evaluate_calibration_003') for x in node.names))
    def test_output_budget_and_deadline(self):
        clock=[0.]
        with tempfile.TemporaryDirectory() as temporary,patch.object(a.time,'monotonic',side_effect=lambda:clock[0]):
            g=a.Guard(Path(temporary),lambda p:None,lambda p,**kw:None);g.check()
            with self.assertRaises(ValueError):g.check(a.LIMIT+1)
            clock[0]=7201
            with self.assertRaises(ValueError):g.check()
    def test_exact_inherited_acceptance_and_root_preserved_inventory(self):
        good=dict(schema='independent-calibration-pretest-actual-acceptance-002-v1',passed=True,complete=True,scientific_pretest_passed=False,pretest_sha256=a.A_SHA);a.inherited_acceptance(good)
        for key,value in [('schema','unrelated-source-review'),('complete',False),('pretest_sha256','bad')]:
            with self.assertRaises(ValueError):a.inherited_acceptance(dict(good,**{key:value}))
        with self.assertRaises(ValueError):a.inherited_acceptance(dict(passed=True,scientific_pretest_passed=False))
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'captures').mkdir()
            for name in ('OWNER.json','FROZEN.json'):(root/name).write_text('{}')
            r=dict(input_hashes={},preserved_partial_hashes={});a.root_inventory(root,r,lambda:None)
            extra=root/'FAILURE.json';extra.write_text('{}')
            with self.assertRaises(ValueError):a.root_inventory(root,r,lambda:None)
            r['input_hashes'][str(extra)]=r['preserved_partial_hashes'][str(extra)]=a.sha(extra);a.root_inventory(root,r,lambda:None)
            (root/'foreign-empty').mkdir()
            with self.assertRaises(ValueError):a.root_inventory(root,r,lambda:None)
    def test_rehashed_linked_boundary_dtype_and_raw_semantic_forgery(self):
        np=a.np
        for mutation in ('dtype','semantic'):
            with tempfile.TemporaryDirectory() as temporary,patch.object(a,'CHUNK',64):
                root=Path(temporary);row,source,raw=self.fixture_pipeline(root,unknown=True);spec=[dict(global_index=0,can_id=1,positions_lsb=[0],task_dlcs=[1])];qual={'0':dict(qualified=True)}
                a.audit_capture(root,row,'binding',source,spec,qual,lambda:None,np.array([1],np.int64))
                for chunk,role in ((0,'AFTER'),(1,'BEFORE')):
                    p=root/'captures/invented'/f'chunk-{chunk:04d}'/'attempt-1'/(role+'.npz');state=a.pack(p)
                    if mutation=='dtype':state['causal_payload']=state['causal_payload'].astype(np.float64)
                    else:state['causal_payload'][1,0,0]^=1
                    np.savez(p,**state)
                self.reseal(root)
                with self.assertRaisesRegex(ValueError,'dtype/shape|Raw original causal'):a.audit_capture(root,row,'binding',source,spec,qual,lambda:None,np.array([1],np.int64))
    def test_finalizer_source_and_transitive_closure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);cal=root/'cal';cal.mkdir();phase=root/'cal-release.json';phase.write_text(json.dumps(dict(device='cpu')))
            first=root/'finalize.py';second=root/'test_finalize.py';first.write_text('invented source');second.write_text('invented tests');source_map={str(p):a.sha(p) for p in (first,second)}
            accepted=root/'CALIBRATION_FINALIZER_SOURCE_ACCEPTANCE_003.json';accepted.write_text(json.dumps(dict(schema='can-calibration-finalizer-source-acceptance-003-v1',passed=True,source_hashes=source_map)))
            for n in ('OWNER.json','FROZEN.json'):(cal/n).write_text('{}')
            inherited=root/'CALIBRATION_PRETEST_ACTUAL_ACCEPTANCE_002.json';inherited.write_text('{}')
            terminal=root/'terminal.json';terminal.write_text(json.dumps(dict(schema='calibration003-root-terminal-v1',complete=True,verified_dead=True,calibration_directory=str(cal),calibration_release_path=str(phase),calibration_release_sha256=a.sha(phase),worker_pids=[23])))
            inputs={str(p):a.sha(p) for p in (phase,terminal,cal/'OWNER.json',cal/'FROZEN.json',inherited)}
            fr=dict(passed=True,approved_phases=['003-calibration-finalize'],method_sha256=a.METHOD_SHA,format_sha256=a.FORMAT_SHA,cache_manifest_sha256=a.CACHE_SHA,device='cpu',source_hashes=source_map,input_hashes=inputs,review_receipts={str(accepted):a.sha(accepted)},calibration_terminal_receipt=str(terminal))
            release=copy.deepcopy(fr);release.update(calibration_release=str(phase),terminal_workers=[23]);ff=dict(bindings=a.merged_maps(fr))
            with patch.object(a,'ROOT',root),patch.object(a,'CAL',cal),patch.object(a,'finalizer_sources',return_value=set(source_map)):
                self.assertEqual(a.finalizer_provenance(ff,fr,release,lambda:None),a.merged_maps(fr))
                missing=copy.deepcopy(fr);missing['review_receipts']={}
                with self.assertRaises(ValueError):a.finalizer_provenance(dict(bindings=a.merged_maps(missing)),missing,release,lambda:None)
                wrong=copy.deepcopy(fr);wrong['source_hashes'][str(first)]='0'*64
                with self.assertRaises(ValueError):a.finalizer_provenance(dict(bindings=a.merged_maps(wrong)),wrong,release,lambda:None)
                omitted=copy.deepcopy(release);omitted['input_hashes'].pop(str(terminal))
                with self.assertRaises(ValueError):a.finalizer_provenance(ff,fr,omitted,lambda:None)
                terminal.write_text('{"transitive_changed":true}')
                with self.assertRaises(ValueError):a.finalizer_provenance(ff,fr,release,lambda:None)

if __name__=='__main__':unittest.main()
