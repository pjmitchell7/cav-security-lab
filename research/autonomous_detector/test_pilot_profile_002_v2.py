"""Tiny invented/stdlib-only profile guards; never opens real arrays/checkpoints."""
import contextlib
import copy
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import pilot_profile_002_v2 as p


class ProfileFixtures(unittest.TestCase):
    def test_integer_geometry_unique_and_endpoints(self):
        rows=p.sample_indices(174602)
        self.assertEqual(len(rows),8192);self.assertEqual(rows[0],0);self.assertEqual(rows[-1],174601)
        self.assertEqual(len(set(rows)),8192)
        self.assertTrue(all(b>a for a,b in zip(rows,rows[1:])))
        for total,count in ((1,2),(5,6),(5,1)):
            with self.assertRaises(ValueError):p.sample_indices(total,count)

    def test_pilot_identity_requires_complete_not_formal_and_source_binding(self):
        sources={'/invented/network.py':'abc'}
        config=dict(schema='can-two-channel-training-v1',channel='A',seed=42,epochs=0,
            pilot_steps=100,batch_rows=256,vocab_size=106,cache_manifest_sha256='cache',
            method_sha256='method',pilot_weights_are_not_formal=True,source_hashes=sources)
        status=dict(status='complete',phase='pilot',channel='A',seed=42,formal_model=False,
            pilot_updates=100,cache_manifest_sha256='cache',config_sha256='cfg')
        checkpoint=dict(channel='A',seed=42,epoch=1,cache_manifest_sha256='cache',config_sha256='cfg',
            source_hashes=sources,history=[dict(epoch=1,updates_this_phase=100,batches=100)])
        def verify(c=config,s=status,k=checkpoint,src=sources):
            return p.validate_pilot(c,s,k,'A','cache','method',src,'cfg')
        verify()
        for key,value in (('epochs',20),('pilot_steps',99),('pilot_weights_are_not_formal',False)):
            changed=copy.deepcopy(config);changed[key]=value
            with self.assertRaises(ValueError):verify(c=changed)
        for key,value in (('formal_model',True),('pilot_updates',99),('status','running')):
            changed=copy.deepcopy(status);changed[key]=value
            with self.assertRaises(ValueError):verify(s=changed)
        changed=copy.deepcopy(checkpoint);changed['source_hashes']={}
        with self.assertRaises(ValueError):verify(k=changed)
        with self.assertRaises(ValueError):verify(src={})

    def test_storage_uses_all_populations_not_sampled_compression(self):
        metadata={'segments':[dict(split='cal',rows=64) for _ in range(2)]+[dict(split='test',rows=96) for _ in range(32)]}
        storage=p.evaluation_storage(metadata)
        self.assertEqual(storage['frames'],3200);self.assertEqual(storage['geometric_windows'],66)
        projected=p.storage_projection(174602,1000000,10000,100,storage)
        self.assertEqual(projected['uncompressed_observed_bytes_per_query'],100)
        self.assertEqual(projected['A_raw_available_bytes_all_seeds'],174602*320*3)
        self.assertGreater(projected['B_query_planning_bytes_all_seeds'],1000000*100*6)
        with self.assertRaises(ValueError):p.storage_projection(174602,1,0,0,storage)
        with self.assertRaises(ValueError):p.evaluation_storage({'segments':[]})

    def test_preexisting_and_blocked_lease_do_not_touch_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment=Path(directory).resolve();out=experiment/'pilot-v2/profile-seed-42';out.mkdir(parents=True)
            sentinel=out/'sentinel';sentinel.write_text('retained')
            args=types.SimpleNamespace(experiment=str(experiment),cache='unused',review='unused',metadata='unused')
            with patch.object(p,'DEFAULT',experiment),patch.object(p,'numerical_lease',return_value=contextlib.nullcontext()),patch.object(p.Guard,'check',return_value={}):
                with self.assertRaisesRegex(ValueError,'Fresh profile'):p.profile(args)
            self.assertEqual(sorted(x.name for x in out.iterdir()),['sentinel'])
            self.assertEqual(sentinel.read_text(),'retained')
            @contextlib.contextmanager
            def blocked(*args,**kwargs):
                raise RuntimeError('foreign owner')
                yield
            with patch.object(p,'DEFAULT',experiment),patch.object(p,'numerical_lease',blocked):
                with self.assertRaisesRegex(RuntimeError,'foreign owner'):p.profile(args)
            self.assertEqual(sorted(x.name for x in out.iterdir()),['sentinel'])

    def test_preflight_failure_leaves_requested_output_absent(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment=Path(directory).resolve()
            args=types.SimpleNamespace(experiment=str(experiment),cache='unused',review='unused',metadata='unused')
            with patch.object(p,'DEFAULT',experiment),patch.object(p,'numerical_lease',return_value=contextlib.nullcontext()),patch.object(p.Guard,'check',side_effect=RuntimeError('budget')):
                with self.assertRaisesRegex(RuntimeError,'budget'):p.profile(args)
            self.assertFalse((experiment/'pilot-v2/profile-seed-42').exists())

    def test_raw_prefix_geometry_only_original_benign_fitting_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            parent=Path(directory).resolve();metadata_path=parent/'metadata.json'
            rows=[dict(capture='fit'+str(i),split='train',role='benign',rows=5000,file='fit'+str(i)+'.npy') for i in range(7)]
            hashes={str(parent/r['file']):'invented'+str(i) for i,r in enumerate(rows)}
            plan=p.raw_prefix_plan({'segments':rows},metadata_path,hashes)
            self.assertEqual(plan['total_profiled_rows'],28672)
            self.assertTrue(all(r['prefix_start']==0 and r['prefix_end_exclusive']==4096 for r in plan['captures']))
            with self.assertRaises(ValueError):p.raw_prefix_plan({'segments':rows},metadata_path,{})
            changed=copy.deepcopy(rows);changed[0]['role']='attack'
            with self.assertRaises(ValueError):p.raw_prefix_plan({'segments':changed},metadata_path,hashes)
            changed=copy.deepcopy(rows);changed[0]['rows']=4095
            with self.assertRaises(ValueError):p.raw_prefix_plan({'segments':changed},metadata_path,hashes)

    def test_raw_projection_all_seeds_slowest_prefix_and_phase_failure(self):
        metadata={'segments':[dict(capture=str(i),split='cal' if i<2 else 'test',rows=100000) for i in range(34)]}
        measurements=[dict(frames=4096,wall_seconds=4.096*(i+1)) for i in range(7)]
        projected=p.raw_scoring_projection(measurements,metadata)
        self.assertAlmostEqual(projected['captures'][0]['projected_all3seeds_seconds'],3150.)
        self.assertTrue(projected['maximum_capture_fits_phase'])
        metadata['segments'][0]['rows']=1000000
        self.assertFalse(p.raw_scoring_projection(measurements,metadata)['maximum_capture_fits_phase'])
        with self.assertRaises(ValueError):p.raw_scoring_projection(measurements[:-1],metadata)

    def test_raw_stage_synthetic_stream_uses_all_frames_modes_and_no_fit_counts(self):
        import numpy as np
        import features_002 as features
        frames=np.zeros(4,dtype=[('timestamp','f8'),('can_id','u4'),('dlc','u1'),('payload','u1',(8,))])
        frames['timestamp']=np.arange(4)*.01;frames['can_id']=1;frames['dlc']=8
        dataset=types.SimpleNamespace(vocab=np.array([1,2,3]),layout=None,qualification=None)
        calls=[];builders=[]
        def infer_a(model,packed):
            calls.append(('A',len(packed['source_row'])))
            return dict(warnings={'core_unavailable':np.zeros(len(packed['source_row']),bool)},available=np.ones((len(packed['source_row']),64),bool))
        def infer_b(model,packed,layout,qualification,mode):
            calls.append(('metadata' if mode else 'full',len(packed['source_row'])))
            return dict(score=np.zeros(len(packed['source_row'])),available=np.ones(len(packed['source_row']),bool))
        scoring=types.SimpleNamespace(infer_a=infer_a,infer_b=infer_b)
        plan={'captures':[dict(capture=str(i),path='synthetic',original_rows=4) for i in range(7)]}
        real_builder=features.CausalSnapshots
        def make_builder(*args,**kwargs):
            self.assertFalse(kwargs['fit_counts']);result=real_builder(*args,**kwargs);builders.append(result);return result
        writes=[]
        with tempfile.TemporaryDirectory() as directory,patch.object(np,'load',return_value=frames),patch.object(features,'CausalSnapshots',side_effect=make_builder),patch.object(p,'RAW_PREFIX_ROWS',4),patch.object(p,'BATCH_ROWS',2),patch.object(p,'process_memory',return_value={}),patch.object(p,'write',side_effect=lambda path,value:writes.append(path.name)):
            results=p.profile_raw_prefixes(plan,dataset,{'A':None,'B':None},scoring,np,lambda:None,types.SimpleNamespace(check=lambda:None),Path(directory))
        self.assertEqual(len(results),7);self.assertEqual(len(calls),7*2*3)
        self.assertEqual(writes[0],'RAW_PREFIX_PLAN.json')
        self.assertTrue(all(b.next_row==4 and all(not c.any() for c in b.counts.values()) for b in builders))
        self.assertTrue(all(r['support_counts']['Bfull_queries']==4 and r['support_counts']['Bmetadata_queries']==4 for r in results))


if __name__=='__main__':unittest.main()
