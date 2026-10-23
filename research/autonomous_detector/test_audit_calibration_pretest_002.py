"""Invented fixtures only: no ROAD captures, calibration artifacts or checkpoints."""
import ast
import copy
import math
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import audit_calibration_pretest_002 as audit


def toy_frames(n):
    frames=np.zeros(n,dtype=[('timestamp','f8'),('can_id','u4'),('dlc','u1'),('payload','u1',(8,)),('label','?')])
    frames['timestamp']=np.arange(n)*.01;frames['can_id']=1;frames['dlc']=1
    return frames


def toy_norms():
    norm=dict(center=0.,mad=0.,scale=.1,count=128,zero_mad=True)
    return {seed:dict(A={str(64+i):dict(norm) for i in range(8)},Bfull={'1':dict(norm)},Bmetadata={'1':dict(norm)}) for seed in audit.SEEDS}


class ArithmeticFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):audit.load_numpy()
    def test_q995_exact_higher_rank_all_valid_and_ties(self):
        scores=np.repeat(np.arange(201,dtype=float)[:,None],3,axis=1)
        report=audit.calibration_report(scores,np.zeros(201,bool),np.zeros((201,2),bool))
        self.assertEqual(report['cutoffs'],[199.,199.,199.]);self.assertEqual(report['counts']['cutoff_ties'],[1,1,1])
        self.assertEqual(report['counts']['full']['union'],1)
        scores[:]=2
        self.assertEqual(audit.calibration_report(scores,np.zeros(201,bool),np.zeros((201,2),bool))['counts']['full']['union'],0)
    def test_forced_infinity_not_removed_and_failed_gate_valid_artifact(self):
        scores=np.zeros((1000,3));warn=np.zeros(1000,bool);warn[-6:]=True
        report=audit.calibration_report(scores,warn,np.ones((1000,2),bool))
        self.assertFalse(report['passed']);self.assertEqual(report['cutoffs'][0],math.inf)
        self.assertEqual(report['counts']['windows'],1000);self.assertEqual(report['counts']['forced'],6)
        audit.same(audit.safe(report),report)
    def test_union_burden_strict_crossing_and_overlap(self):
        scores=np.zeros((1000,3));warn=np.zeros(1000,bool);warn[0]=True;scores[0,1:]=9
        report=audit.calibration_report(scores,warn,np.zeros((1000,2),bool))
        self.assertTrue(report['passed']);self.assertEqual(report['cutoffs'],[0.,0.,0.])
        self.assertEqual(report['counts']['full'],dict(statistical=1,forced=1,union=1,overlap=1,empirical_union_fraction=.001,empirical_union_at_most_one_percent=True))
    def test_nonfinite_unforced_scores_and_wrong_count_rejected(self):
        scores=np.zeros((2,3));scores[0,2]=np.nan
        with self.assertRaises(ValueError):audit.calibration_report(scores,np.zeros(2,bool),np.zeros((2,2),bool))
        with self.assertRaises(ValueError):audit.same({'count':3},{'count':2})
        with self.assertRaisesRegex(ValueError,'Exact'):audit.exact_cutoffs([1.+1e-12,2.,3.],[1.,2.,3.])
    def test_binary_mixed_unmixed_both_outcomes_and_source_max(self):
        p=.9;logit=math.log(p/(1-p));norm=dict(center=0.,scale=.1,count=128)
        diagnostic=audit.binary_diagnostic(logit,norm,16.)
        self.assertEqual([v['native_bit_value'] for v in diagnostic['outcomes']],[0,1])
        for bit,probability in ((0,.1),(1,.9)):
            value=diagnostic['outcomes'][bit];conditional=probability/(probability+(1-probability)*math.exp(4))
            self.assertAlmostEqual(value['fitted_observed_probability'],probability)
            self.assertAlmostEqual(value['unmixed_raw_cap'],math.log(probability/conditional))
            self.assertAlmostEqual(value['mixed_raw_cap'],math.log((.95*probability+.025)/(.95*conditional+.025)))
        self.assertTrue(diagnostic['source_max_of_two_can_cross']);self.assertFalse(diagnostic['both_outcomes_can_cross'])
        table=audit.field_table(np.array([logit]),[0],norm,16.)
        for bit in (0,1):self.assertAlmostEqual(table['single_bit_scenarios'][0]['outcomes'][bit]['raw_cap'],diagnostic['outcomes'][bit]['mixed_raw_cap'])
        self.assertEqual(table['binary_can_cross_strict_cutoff'],diagnostic['source_max_of_two_can_cross'])
    def test_native_multibit_exact_uniform_case_and_a_caps(self):
        norm=dict(center=0.,scale=1.,count=128)
        table=audit.field_table(np.zeros(3),[0,1,2],norm,0.)
        pc=(1/(1+math.exp(4)))*.5*.5
        expected=math.log((.95*.125+.05/8)/(.95*pc+.05/8))
        self.assertEqual(table['width'],3);self.assertIsNone(table['exact_binary_excess_max'])
        for entry in table['single_bit_scenarios']:
            for outcome in entry['outcomes']:self.assertAlmostEqual(outcome['raw_cap'],expected)
        a=audit.a_table(np.zeros((2,64)),{'64':norm})[0]
        self.assertAlmostEqual(a['loose_raw_cap'],math.log1p(math.exp(4)))
        toy=audit.admissible_positive_toy();self.assertTrue(toy['strictly_within_four']);self.assertGreater(toy['mixed_raw_nats'],0)


class GeometryAndSupportFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):audit.load_numpy()
    def test_cross_chunk_geometry_gap_labels_tail_and_strict_support(self):
        frames=toy_frames(150);frames['timestamp'][75:]+=2;frames['label'][80]=True
        score=np.repeat(np.arange(150,dtype=np.float32)[:,None],9,axis=1);warning=np.zeros((150,3),bool);warning[70,0]=True;none=np.zeros((150,6),bool)
        parts=[];tail=audit.empty_tail()
        for lo,hi in ((0,71),(71,110),(110,150)):
            w,tail=audit.windows_from_chunk(score[lo:hi],warning[lo:hi],none[lo:hi],frames['timestamp'][lo:hi],frames['label'][lo:hi],lo,tail);parts.append(w)
        w={key:np.concatenate([p[key] for p in parts]) for key in parts[0]}
        self.assertEqual(w['start'].tolist(),[0,32,64]);self.assertEqual(w['end'].tolist(),[63,95,127])
        self.assertEqual(w['valid'].tolist(),[True,False,False]);self.assertEqual(w['label'].tolist(),[False,True,True])
        self.assertEqual(w['score'][:,0].tolist(),[63.,95.,127.]);self.assertEqual(w['core_warning'][:,0].tolist(),[False,True,True])
        self.assertEqual(tail['source_row'].tolist(),list(range(87,150)))
        bad=copy.deepcopy(w);bad['start'][1]=0
        with self.assertRaises(ValueError):audit.exact_arrays(bad,w,'duplicated')
    def test_absent_zero_and_corrupt_state_tail_values_rejected(self):
        frames=toy_frames(65);score=np.ones((65,9),np.float32);warn=np.zeros((65,3),bool);none=np.zeros((65,6),bool);none[0,0]=True
        with self.assertRaisesRegex(ValueError,'identity zero'):audit.windows_from_chunk(score,warn,none,frames['timestamp'],frames['label'],0,audit.empty_tail())
        state=audit.empty_state(np.array([1]),'invented');bad=copy.deepcopy(state);bad['next_row']=np.asarray(1,np.int64)
        with self.assertRaises(ValueError):audit.exact_arrays(bad,state,'state')
    def test_state_support_replay_unknown_gaps_and_restart(self):
        frames=toy_frames(5);frames['can_id'][2]=999;frames['timestamp'][3:]+=2
        specs=[dict(global_index=0,can_id=1,positions_lsb=[0],task_dlcs=[1])];qualified={'0':dict(qualified=True)};counts=np.ones((2,64),np.int64)
        norms=toy_norms();state=audit.empty_state(np.array([1]),'invented')
        full,warn,none=audit.replay_state_and_support(frames,0,state,specs,qualified,counts,norms)
        self.assertEqual(warn[:,0].tolist(),[True,False,True,True,False]);self.assertEqual(none[:,0].tolist(),[False,False,True,False,False])
        partial,_,_=audit.replay_state_and_support(frames[:2],0,state,specs,qualified,counts,norms)
        resumed,_,_=audit.replay_state_and_support(frames[2:],2,partial,specs,qualified,counts,norms)
        audit.exact_arrays(full,resumed,'restart');self.assertEqual(int(full['unknown_frames']),1);self.assertEqual(full['ref'][1].tolist(),[4,3])
        norms[43]['A'].pop('64');_,warn,_=audit.replay_state_and_support(frames[:2],0,state,specs,qualified,counts,norms)
        self.assertTrue(warn[1,1]);self.assertFalse(warn[1,0])


class ProvenanceFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):audit.load_numpy()
    def test_cpu_checkpoint_only_extraction_and_fit_counts_binding(self):
        class Tensor:
            def __init__(self,value):self.value=value
            def detach(self):return self
            def cpu(self):return self
            def numpy(self):return self.value
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary);source=str(folder/'invented_source.py');cfg=dict(channel='B',seed=42,epochs=20,pilot_steps=0,method_sha256='digest',cache_manifest_sha256='digest',source_hashes={source:'digest'})
            status=dict(status='complete',epoch=20,formal_model=True,checkpoint_sha256='digest',config_sha256='digest')
            counts=dict(b_observed=np.ones((2,64),np.int64),b_ones=np.zeros((2,64),np.int64))
            base=np.full((2,64),math.log(.5)-math.log(1.5),np.float32)
            saved=dict(channel='B',seed=42,epoch=20,config_sha256='digest',source_hashes={source:'digest'},cache_manifest_sha256='digest',
                history=[dict(epoch=i,mean_row_loss=.5) for i in range(1,21)],model=dict(base_logits=Tensor(base),fitting_counts=Tensor(counts['b_observed'])))
            loaded=[]
            def load(path,**kwargs):loaded.append((path,kwargs));return saved
            fake=SimpleNamespace(set_num_threads=lambda n:None,load=load)
            hashes={str(folder/'model.pt'):'digest',str(folder/'config.json'):'digest',source:'digest'}
            with patch.dict(sys.modules,{'torch':fake}),patch.object(audit,'sha',return_value='digest'),\
                patch.object(audit,'read',side_effect=lambda p:cfg if Path(p).name=='config.json' else status):
                result=audit.checkpoint_base(folder,'B',42,hashes,counts,lambda **kwargs:None)
                self.assertEqual(loaded,[(folder/'model.pt',dict(map_location='cpu',weights_only=False))])
                np.testing.assert_array_equal(result,base)
                saved['model']['fitting_counts']=Tensor(np.zeros((2,64),np.int64))
                with self.assertRaisesRegex(ValueError,'fitting counts'):audit.checkpoint_base(folder,'B',42,hashes,counts,lambda **kwargs:None)

    def test_full_saved_synthetic_five_chunk_failed_pretest_is_auditable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);experiment=root/'experiment';evaluation=experiment/'evaluation-chunked-v1';data=root/'raw'
            evaluation.mkdir(parents=True);data.mkdir();prep=experiment/'preparation';prep.mkdir();queue=experiment/'calibration-queue-v1';queue.mkdir()
            def write(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(audit.json.dumps(audit.safe(value)))
            specs=[dict(global_index=0,can_id=1,positions_lsb=[0],task_dlcs=[1])];qualified={'0':dict(qualified=True)};norms=toy_norms()
            descriptor=prep/'layout.json';qualification=prep/'qualification.json';basecounts=prep/'counts.npz'
            write(descriptor,dict(specs=specs));write(qualification,qualified);counts=np.ones((2,64),np.int64);np.savez(basecounts,a_observed=counts)
            manifest=dict(vocabulary=[1],shards=[],native_layout=dict(path=str(descriptor),sha256='digest'),qualification=dict(path=str(qualification),sha256='digest'),base_counts=dict(path=str(basecounts),sha256='digest'))
            write(prep/'PREPARATION.json',manifest)
            rows=[dict(capture='first',file='first.npy',split='cal',role='benign',rows=120),dict(capture='second',file='second.npy',split='cal',role='benign',rows=80)]
            write(data/'metadata.json',dict(segments=rows));hashes={str(prep/'PREPARATION.json'):'digest',str(data/'metadata.json'):'digest'}
            for seed in audit.SEEDS:
                folder=experiment/'references'/f'seed-{seed}'
                write(folder/'NORMALIZERS.json',norms[seed]);write(folder/'REFERENCE.json',dict(missing_A_reference_tasks=[]))
                for name in ('NORMALIZERS.json','REFERENCE.json'):hashes[str(folder/name)]='digest'
            for row in rows:hashes[str(data/row['file'])]='digest'
            frozen=dict(schema='can-evaluation-002-v1',hashes=dict(hashes));write(evaluation/'FROZEN.json',frozen)
            hashes.update({str(descriptor):'digest',str(qualification):'digest',str(basecounts):'digest'})
            all_windows=[];completed=[];capture_counts=[]
            with patch.object(audit,'sha',return_value='digest'):
                for row in rows:
                    frames=toy_frames(row['rows']);np.save(data/row['file'],frames);state=audit.empty_state(np.array([1]),row['capture']);tail=audit.empty_tail();parts=[];previous=None;chain=[]
                    for chunk,lo in enumerate(range(0,len(frames),40)):
                        hi=min(lo+40,len(frames));path=evaluation/'calibration'/row['capture']/f'chunk-{chunk:05d}'/'attempt-0001';path.mkdir(parents=True)
                        np.savez(path/'STATE_BEFORE.npz',**state);np.savez(path/'TAIL_BEFORE.npz',**tail)
                        state,warn,none=audit.replay_state_and_support(frames[lo:hi],lo,state,specs,qualified,counts,norms)
                        score=np.zeros((hi-lo,9),np.float32);w,tail=audit.windows_from_chunk(score,warn,none,frames['timestamp'][lo:hi],frames['label'][lo:hi],lo,tail)
                        for name,value in (('FRAME_SCORES.npy',score),('CORE_WARNING.npy',warn),('B_NO_EVIDENCE.npy',none)):np.save(path/name,value)
                        for name,value in (('STATE_AFTER.npz',state),('TAIL_AFTER.npz',tail),('WINDOWS.npz',w)):np.savez(path/name,**value)
                        write(path/'CONTRIBUTIONS.json',{});write(path/'THROUGHPUT.json',[])
                        files={p.name:'digest' for p in path.iterdir()};receipt=dict(schema='can-evaluation-chunk-002-v1',complete=True,capture=row['capture'],chunk=chunk,start_row=lo,stop_row=hi,input_binding_sha256=audit.binding(hashes),previous_complete_sha256=previous,files=files,
                            **{role+'_sha256':'digest' for role in ('state_before','state_after','tail_before','tail_after')})
                        write(path/'COMPLETE.json',receipt);completed.append(dict(complete_path=str(path/'COMPLETE.json'),sha256='digest'));parts.append(w);chain.append('digest');previous='digest'
                    w={k:np.concatenate([p[k] for p in parts]) for k in parts[0]};all_windows.append(w)
                    parent=evaluation/'aggregation/calibration'/row['capture']/'attempt-0001';parent.mkdir(parents=True);np.savez(parent/'WINDOWS.npz',**w);write(parent/'DETAILS.json',{})
                    identity=dict(schema='can-capture-aggregation-002-v1',capture=row['capture'],phase='calibration',input_binding_sha256=audit.binding(hashes),cutoffs=None,intervals=None,chunk_receipts=chain)
                    write(parent/'COMPLETE.json',dict(complete=True,identity=identity,files={'WINDOWS.npz':'digest','DETAILS.json':'digest'}))
                    capture_counts.append(dict(capture=row['capture'],full_windows=len(w['valid']),valid_windows=int(w['valid'].sum()),invalid_windows=int((~w['valid']).sum())))
                reports={str(seed):audit.calibration_report(np.concatenate([w['score'][:,si*3:si*3+3] for w in all_windows]),np.concatenate([w['core_warning'][:,si] for w in all_windows]),np.concatenate([w['B_no_evidence'][:,si*2:si*2+2] for w in all_windows])) for si,seed in enumerate(audit.SEEDS)}
                self.assertTrue(all(not r['passed'] for r in reports.values()))
                write(evaluation/'PRETEST_FEASIBILITY.json',dict(schema='can-pretest-feasibility-002-v1',hashes=hashes,capture_counts=capture_counts,calibration=reports,caps={},passed=False,synthetic_relational_positive_raw_nats=math.log((.95*.9+.025)/(.95*.1+.025))))
                write(queue/'STATE.json',dict(completed=completed))
                with patch.object(audit,'ROOT',root),patch.object(audit,'EXPERIMENT',experiment),patch.object(audit,'EVALUATION',evaluation),patch.object(audit,'DATA',data),patch.object(audit,'MAX_ROWS',40),\
                    patch.object(audit,'checkpoint_base',return_value=np.zeros((2,64),np.float32)):
                    result=audit.audit(lambda **kwargs:None)
                self.assertTrue(result['passed']);self.assertTrue(result['complete']);self.assertFalse(result['scientific_pretest_passed']);self.assertEqual(len(result['chunk_receipt_hashes']),5)
    def test_completed_missing_duplicate_and_tampered_artifact_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent=Path(temporary)
            with self.assertRaises(ValueError):audit.completed(parent,dict(complete=True),lambda:None)
            path=parent/'attempt-0001';path.mkdir();artifact=path/'invented';artifact.write_bytes(b'one')
            receipt=dict(complete=True,files={'invented':audit.sha(artifact)})
            (path/'COMPLETE.json').write_text(audit.json.dumps(receipt))
            self.assertEqual(audit.completed(parent,dict(complete=True),lambda:None)[0],path)
            artifact.write_bytes(b'two')
            with self.assertRaises(ValueError):audit.completed(parent,dict(complete=True),lambda:None)
            artifact.write_bytes(b'one');second=parent/'attempt-0002';second.mkdir();(second/'invented').write_bytes(b'one');(second/'COMPLETE.json').write_text(audit.json.dumps(receipt))
            with self.assertRaisesRegex(ValueError,'ambiguous'):audit.completed(parent,dict(complete=True),lambda:None)
    def test_expanded_frozen_hashes_preserve_and_detect_conflict(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary);(directory/'COMPLETE.json').write_text('{"files":{"payload.npy":"payload"}}')
            manifest=dict(shards=[dict(directory=str(directory),completion_sha256='receipt')],**{k:dict(path=str(directory/k),sha256=k) for k in ('qualification','base_counts','native_layout')})
            hashes=audit.expanded_hashes(dict(hashes={'source':'fixed'}),manifest)
            self.assertEqual(hashes[str(directory/'payload.npy')],'payload');self.assertEqual(hashes['source'],'fixed')
            with self.assertRaises(ValueError):audit.expanded_hashes(dict(hashes={str(directory/'payload.npy'):'wrong'}),manifest)
    def test_foreign_output_rejected_before_lease_or_release(self):
        with tempfile.TemporaryDirectory() as temporary:
            experiment=Path(temporary);out=experiment/'calibration-pretest-audit-attempt-1';out.mkdir();(out/'keep').write_text('preserve')
            with patch.object(audit,'EXPERIMENT',experiment),self.assertRaisesRegex(ValueError,'Fresh fixed'):
                audit.execute(SimpleNamespace(out=str(out),review='never-read'))
            self.assertEqual((out/'keep').read_text(),'preserve')
    def test_auditor_never_calls_scoring_or_model_inference(self):
        tree=ast.parse(Path(audit.__file__).read_text())
        imports=[n for n in ast.walk(tree) if isinstance(n,(ast.Import,ast.ImportFrom))]
        self.assertFalse(any(isinstance(n,ast.ImportFrom) and n.module in ('scoring_002','evaluate_002','evaluate_002_chunked','chunked_state_002') for n in imports))
        checkpoint=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='checkpoint_base')
        self.assertTrue(any(isinstance(n,ast.Import) and any(v.name=='torch' for v in n.names) for n in ast.walk(checkpoint)))
        self.assertFalse(any(isinstance(n,ast.Import) and any(v.name=='torch' for v in n.names) for n in tree.body))


if __name__=='__main__':unittest.main()
