"""Invented metadata/resource fixtures; no real source arrays or models."""
import ast
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import pilot_profile_003 as profile

class ProfileFixtures(unittest.TestCase):
    def metadata(self):
        rows=[]
        for split,count in [('train',7),('cal',2),('test',32)]:
            for i in range(count):rows.append(dict(capture=f'{split}_{i}',split=split,role='benign' if split!='test' else 'attack',rows=10000+i,file=f'{split}_{i}.npy'))
        return dict(segments=rows)
    def population(self):
        metadata=self.metadata();sources={str((profile.METADATA.parent/r['file']).resolve()):'digest' for r in metadata['segments'] if r['split']=='train'}
        return profile.population_plan(metadata,dict(source_hashes=sources))
    def test_exact_frame_and_bank_formats_and_metadata_population(self):
        f=profile.format_contract();self.assertEqual(f['test']['bytes_per_frame'],45);self.assertEqual(f['calibration']['bytes_per_frame'],105)
        self.assertEqual(f['test']['window_bytes'],143);self.assertEqual(f['calibration']['window_bytes'],347)
        self.assertEqual(f['bank']['query_index_bytes'],25);self.assertEqual(f['bank']['target_logit_bytes_per_bit_all_seeds'],48)
        self.assertEqual(f['window_peak_trace']['bytes_per_B_path_per_window'],11)
        self.assertEqual(f['test']['window_bytes'],77+6*11);self.assertEqual(f['calibration']['window_bytes'],149+18*11)
        self.assertEqual(f['window_peak_trace']['field_code_limit'],65534)
        self.assertIn('Earliest available',f['window_peak_trace']['ties'])
        self.assertEqual(f['state_tail_receipt_bytes_per_evaluation_chunk'],98304)
        p=self.population();self.assertEqual(p['test_frames'],sum(10000+i for i in range(32)));self.assertEqual(p['cal_frames'],20001)
        self.assertEqual(len(p['fitting_prefixes']),7);self.assertTrue(all(x['prefix_rows']==4096 for x in p['fitting_prefixes']))
        self.assertNotEqual(p['test_frames'],sum(x['rows'] for x in self.metadata()['segments']))
    def test_projection_counts_all_arms_seeds_unavailable_and_no_compression(self):
        p=self.population();r=profile.projection(p,174602,100000,2000000,100,1024**2,524288)
        self.assertEqual(r['components']['bank'],100000*73+2000000*48+((174602+511)//512)*(7*256+4096))
        self.assertEqual(r['components']['test'],p['test_frames']*45+p['test_windows']*143)
        self.assertEqual(r['components']['calibration'],p['cal_frames']*105+p['cal_windows']*347)
        self.assertEqual(r['future_additional_bytes'],sum(r['components'].values()))
        self.assertGreater(profile.projection(p,174602,100000000,2000000000,100,1024**2,32)['future_additional_bytes'],2*1024**3)
        with self.assertRaises(ValueError):profile.projection(p,1,-1,1,1,1,32)
        with self.assertRaises(ValueError):profile.projection(p,1,1,1,65535,1,32)
    def test_sample_geometry_no_outcome_selection(self):
        rows=profile.sample_indices(174602);self.assertEqual(len(rows),8192);self.assertEqual(rows[0],0);self.assertEqual(rows[-1],174601);self.assertEqual(len(set(rows)),8192)
        with self.assertRaises(ValueError):profile.sample_indices(10,11)
    def test_bad_capture_roles_and_missing_fit_lineage_rejected(self):
        metadata=self.metadata();sources={str((profile.METADATA.parent/r['file']).resolve()):'h' for r in metadata['segments'] if r['split']=='train'}
        for mode in ('role','lineage','duplicate'):
            m=copy.deepcopy(metadata);s=dict(sources)
            if mode=='role':m['segments'][0]['role']='attack'
            if mode=='lineage':s.pop(next(iter(s)))
            if mode=='duplicate':m['segments'][-1]['capture']=m['segments'][0]['capture']
            with self.assertRaises(ValueError):profile.population_plan(m,dict(source_hashes=s))
    def test_layout_query_bound_includes_unobserved_DLC_not_just_sample_pairs(self):
        layout=SimpleNamespace(groups={1:[0,1,2]},specs=[dict(task_dlcs=[1]),dict(task_dlcs=[8]),dict(task_dlcs=[8])])
        self.assertEqual(profile.maximum_layout_queries(layout,{'0':dict(qualified=True),'1':dict(qualified=True),'2':dict(qualified=True)}),2)
        self.assertEqual(profile.maximum_layout_queries(layout,{'0':dict(qualified=True),'1':dict(qualified=False),'2':dict(qualified=True)}),1)
    def test_runtime_density_and_chunk_safety_not_window_change(self):
        prefixes=[dict(frames=4096,queries=8192,cal_seconds=3.,test_upper_seconds=2.) for _ in range(7)]
        r=profile.runtime_projection(prefixes,self.population(),2,1e-8);self.assertEqual(r['chunk_rows'],524288);self.assertTrue(r['planning_passed'])
        for x in prefixes:x['cal_seconds']=10000.
        slow=profile.runtime_projection(prefixes,self.population(),20,1e-8);self.assertLess(slow['chunk_rows'],524288);self.assertEqual(slow['chunk_rows']%32,0)
        self.assertEqual(slow['density_multiplier'],10.)
        with self.assertRaises(ValueError):profile.runtime_projection(prefixes[:-1],self.population(),2,1e-8)
    def test_pilot_counts_successful_updates_not_attempted_batches(self):
        config=dict(method_sha256=profile.METHOD_SHA,cache_manifest_sha256=profile.CACHE_SHA,schema='can-P1-training-003-v1',kind='P1',seed=42,pilot_steps=100,epochs=0,batch_rows=256,device='cpu',pilot_weights_are_not_formal=True,source_hashes={'source':'hash'})
        status=dict(seed=42,kind='P1',method_sha256=profile.METHOD_SHA,cache_manifest_sha256=profile.CACHE_SHA,status='complete',phase='003-pilot',formal_model=False,pilot_updates=100,optimizer_updates=100,config_sha256='cfg')
        saved=dict(epoch=1,pilot=True,kind='P1',seed=42,optimizer_updates=100,method_sha256=profile.METHOD_SHA,cache_manifest_sha256=profile.CACHE_SHA,source_hashes=config['source_hashes'],config_sha256='cfg',optimizer=dict(param_groups=[dict(lr=.001,weight_decay=.00001)],state={0:dict(step=100.)}),history=[dict(epoch=1,updates=100,batches=109,eligible_rows=1000,wall_seconds=1.)])
        self.assertEqual(profile.validate_pilot(config,status,saved,'cpu')[0]['batches'],109)
        for field in ('optimizer_updates','pilot_updates'):
            bad=dict(status);bad[field]=99
            with self.assertRaises(ValueError):profile.validate_pilot(config,bad,saved,'cpu')
        bad=copy.deepcopy(saved);bad['optimizer']['state'][0]['step']=99
        with self.assertRaises(ValueError):profile.validate_pilot(config,status,bad,'cpu')
    def test_old_formal_checkpoint_status_and20epochs_are_exact(self):
        config=dict(channel='A',seed=42,epochs=20,pilot_steps=0,cache_manifest_sha256=profile.CACHE_SHA,source_hashes={'source':'hash'})
        status=dict(status='complete',formal_model=True,epoch=20,channel='A',seed=42)
        saved=dict(channel='A',seed=42,epoch=20,config_sha256='cfg',source_hashes=config['source_hashes'],cache_manifest_sha256=profile.CACHE_SHA,history=[dict(epoch=i) for i in range(1,21)])
        profile.validate_old_formal(config,status,saved,'A','cfg')
        for key,value in [('status','running'),('epoch',19),('seed',43),('channel','B')]:
            bad=dict(status);bad[key]=value
            with self.assertRaises(ValueError):profile.validate_old_formal(config,bad,saved,'A','cfg')
        bad=copy.deepcopy(saved);bad['history']=bad['history'][:-1]
        with self.assertRaises(ValueError):profile.validate_old_formal(config,status,bad,'A','cfg')
    def test_guard_checks_cheap_everycall_and_inventory_for_each_write(self):
        clock=[0.];calls=[]
        with tempfile.TemporaryDirectory() as directory,patch.object(profile.time,'monotonic',side_effect=lambda:clock[0]):
            guard=profile.Guard(Path(directory),lambda p:calls.append('resource'),lambda p,**kw:calls.append(kw['planned_extra_bytes']))
            guard.check();clock[0]=1.;guard.check();guard.check(100);clock[0]=6.;guard.check();guard.check(force=True)
            self.assertEqual(calls.count('resource'),5);self.assertEqual([x for x in calls if type(x) is int],[0,100,0,0])
            clock[0]=7201
            with self.assertRaises(ValueError):guard.check()
    def test_foreign_or_relative_output_rejected_without_release_reads(self):
        with self.assertRaisesRegex(ValueError,'Canonical absolute'):profile.execute(SimpleNamespace(out='relative',review='relative'))
        with tempfile.TemporaryDirectory() as directory,patch.object(profile,'EXPERIMENT',Path(directory)):
            out=Path(directory)/'profile-attempt-1';out.mkdir();(out/'keep').write_text('same')
            with self.assertRaisesRegex(ValueError,'Fresh fixed'):profile.execute(SimpleNamespace(out=str(out),review=str(Path(directory)/'none.json')))
            self.assertEqual((out/'keep').read_text(),'same')
    def test_import_stdlib_only_and_NO_cal_test_array_load_paths(self):
        tree=ast.parse(Path(profile.__file__).read_text())
        self.assertFalse(any(isinstance(n,ast.Import) and any(x.name in ('torch','numpy') for x in n.names) for n in tree.body))
        text=Path(profile.__file__).read_text();self.assertIn("'Calibration/test arrays cannot be profile inputs'",text)
        self.assertIn("sha(out/'FROZEN.json',guard.check)==frozen_digest",text)
        self.assertIn('for name,h in generated.items()',text)
        self.assertIn('rechecked=PackedDataset(CACHE,verify=True)',text)
        self.assertIn('sample_global_rows_receipt=sample_receipt',text)
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='load']
        self.assertEqual(len(calls),2) # CPUcheckpoint + raw fitting-prefix only
    def test_missing_sample_reference_is_explicit_triage_not_dropped(self):
        import numpy as np
        result=profile.mixed_profile_frames(np.array([1.,2.]),np.ones(2,bool),np.array([1,2]),np.array([0,1]),{1:dict(count=1,center=0.,scale=.1)},2)
        self.assertEqual(result['missing_reference_queries'],1);self.assertEqual(result['missing_reference_frames'].tolist(),[False,True]);self.assertEqual(result['score'].tolist(),[10.,0.])

if __name__=='__main__':unittest.main()
