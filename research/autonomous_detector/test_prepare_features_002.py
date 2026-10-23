"""Tiny synthetic preparation/shard/loader tests; no ROAD arrays or models."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from decoder import Signal
from native_fields_002 import NativeLayout
import features_002 as features
import prepare_features_002 as prepare


DTYPE=[('timestamp','f8'),('can_id','i8'),('dlc','u1'),('payload','u1',(8,)),('label','i1')]


def tiny_frames():
    frames=np.zeros(5,DTYPE);frames['timestamp']=[0,0,.1,.2,2];frames['can_id']=[1,2,1,1,1];frames['dlc']=8;frames['payload'][2,0]=1
    return frames


class Preparation002Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.vocab=np.array([1,2]);self.layout=NativeLayout({1:[Signal('field',0,1,True,False)]},self.vocab)
    def tearDown(self):self.temp.cleanup()
    def shard(self,capture,selected,frames=None):
        parent=self.root/'captures'/capture;destination=prepare.attempt_directory(parent);frames=tiny_frames() if frames is None else frames
        receipt=prepare.prepare_capture(frames,np.asarray(selected,np.int64),self.vocab,self.layout,capture,destination,'synthetic-source-hash')
        return destination,receipt
    def test_single_pass_counts_selected_lineage_and_verified_resume(self):
        path,receipt=self.shard('fit-a',[0,2,4]);self.assertEqual(receipt['source_rows'],5);self.assertEqual(receipt['rows'],3)
        selected=np.load(path/'source_row.npy');np.testing.assert_array_equal(selected,[0,2,4])
        with np.load(path/'COUNTS.npz') as counts:
            self.assertEqual(counts['a_observed'][1,0],2);self.assertEqual(counts['a_changed'][1,0],2)
            self.assertEqual(counts['b_observed'][1,0],4);self.assertEqual(counts['b_ones'][1,0],1)
        matched=prepare.completed_shard(path.parent,'fit-a','synthetic-source-hash',np.array([0,2,4],np.int64),2)
        self.assertEqual(matched[0],path)
        bad=np.load(path/'payload.npy',mmap_mode='r+');bad[0,0]=3;bad.flush()
        with self.assertRaises(ValueError):prepare.completed_shard(path.parent,'fit-a','synthetic-source-hash',np.array([0,2,4],np.int64),2)
    def test_incomplete_capture_is_preserved_and_restarted_fresh(self):
        frames=tiny_frames();frames['label'][3]=1;path=prepare.attempt_directory(self.root/'captures'/'fit-a')
        with self.assertRaises(ValueError):prepare.prepare_capture(frames,np.array([0,2,4],np.int64),self.vocab,self.layout,'fit-a',path,'same-hash')
        self.assertTrue((path/'FAILURE.json').exists());self.assertFalse((path/'COMPLETE.json').exists())
        original=(path/'FAILURE.json').read_bytes();fresh,receipt=self.shard('fit-a',[0,2,4])
        self.assertNotEqual(fresh,path);self.assertEqual((path/'FAILURE.json').read_bytes(),original)
        match=prepare.completed_shard(path.parent,'fit-a','synthetic-source-hash',np.array([0,2,4],np.int64),2);self.assertEqual(match[0],fresh)
    def test_loader_exact_global_identities_unsorted_duplicate_rows_readonly(self):
        p1,r1=self.shard('fit-a',[0,2,4]);p2,r2=self.shard('fit-b',[1,3]);shards=[];offset=0;aggregate={key:np.zeros((3,64),np.int64) for key in ('a_observed','a_changed','b_observed','b_ones')};per_capture={}
        for name,path,receipt in [('fit-a',p1,r1),('fit-b',p2,r2)]:
            shards.append(dict(capture=name,selected_offset=offset,rows=receipt['rows'],directory=str(path),completion_sha256=features.file_sha(path/'COMPLETE.json')));offset+=receipt['rows']
            with np.load(path/'COUNTS.npz') as counts:
                for key in aggregate:aggregate[key]+=counts[key]
            per_capture[name]=prepare.read(path/'TASK_COUNTS.json')
        np.savez_compressed(self.root/'BASE_COUNTS.npz',**aggregate);prepare.write(self.root/'QUALIFICATION.json',features.qualify_tasks(self.layout,per_capture))
        prepare.write(self.root/'NATIVE_LAYOUT.json',dict(version=self.layout.VERSION,width=self.layout.width,slots=self.layout.slots,specs=self.layout.specs))
        manifest=dict(schema='packed-causal-features-002-v1',complete=True,selected_rows=5,vocabulary=[1,2],shards=shards)
        for key,name in [('base_counts','BASE_COUNTS.npz'),('qualification','QUALIFICATION.json'),('native_layout','NATIVE_LAYOUT.json')]:manifest[key]=dict(path=str(self.root/name),sha256=features.file_sha(self.root/name))
        prepare.write(self.root/'PREPARATION.json',manifest);dataset=features.PackedDataset(self.root/'PREPARATION.json')
        self.assertEqual(dataset.capture_names,('fit-a','fit-b'));np.testing.assert_array_equal(dataset.identities['source_row'],[0,2,4,1,3])
        packed=dataset.batch(np.array([4,0,4,2]));np.testing.assert_array_equal(packed['global_row'],[4,0,4,2]);np.testing.assert_array_equal(packed['source_row'],[3,0,3,4]);np.testing.assert_array_equal(packed['capture_code'],[1,0,1,0])
        self.assertFalse(dataset.counts['a_observed'].flags.writeable);self.assertFalse(dataset.identities.flags.writeable)
        self.assertEqual(dataset.layout.specs,self.layout.specs);self.assertEqual(sum(len(indices) for indices,_ in dataset.iter_batches(2)),5)
        query,diagnostics=features.b_query_batch(packed,np.array([1]),np.array([1]),dataset.qualification,dataset.layout);self.assertEqual(query['field_codes'][0],1)
    def test_invalid_selected_rows_and_occupied_attempt_rejected(self):
        path=prepare.attempt_directory(self.root/'captures'/'fit-a')
        with self.assertRaises(ValueError):prepare.prepare_capture(tiny_frames(),np.array([2,0],np.int64),self.vocab,self.layout,'fit-a',path,'hash')
        (path/'preserve.txt').write_text('user-content')
        with self.assertRaises(ValueError):prepare.prepare_capture(tiny_frames(),np.array([0],np.int64),self.vocab,self.layout,'fit-a',path,'hash')
        self.assertEqual((path/'preserve.txt').read_text(),'user-content')
    def test_owned_worker_blocks_preflight_and_output_before_any_real_io(self):
        foreign=dict(pid=123,kind='foreign');(self.root/'EXPERIMENT_LEDGER.json').write_text(json.dumps(dict(owned_numerical_job=foreign)))
        out=self.root/'experiments/002-change-and-conditional-evidence/preparation';args=SimpleNamespace(out=str(out),review='missing',resume=False)
        with patch.object(prepare,'ROOT',self.root),patch.object(prepare,'preflight') as preflight:
            with self.assertRaises(ValueError):prepare.execute(args)
            preflight.assert_not_called()
        self.assertFalse(out.exists());self.assertEqual(prepare.read(self.root/'EXPERIMENT_LEDGER.json')['owned_numerical_job'],foreign)
    def test_root_phase_release_requires_sources_receipts_and_method(self):
        method=self.root/'EXPERIMENT_BRIEF_002_EFFECTIVE.json';method.write_text('{}')
        module=Path(prepare.__file__).resolve()
        required=[module,Path(features.__file__).resolve()]+[module.with_name(name) for name in ('native_fields_002.py','decoder.py','run_owned_audit.py','resource_budget_002.py')]
        receipt=self.root/'independent-review.json';receipt.write_text('{"passed":true}')
        review=dict(passed=True,method_sha256=features.file_sha(method),approved_phases=['prepare'],source_hashes={str(path):features.file_sha(path) for path in required},review_receipts={str(receipt):features.file_sha(receipt)})
        release=self.root/'release.json';prepare.write(release,review)
        with patch.object(prepare,'ROOT',self.root):
            self.assertEqual(prepare.check_review(release),{**review['source_hashes'],**review['review_receipts']})
            for key,value in [('passed',False),('approved_phases',['reference']),('review_receipts',{}),('source_hashes',{}),('method_sha256','bad')]:
                broken=copy.deepcopy(review);broken[key]=value;release.write_text(json.dumps(broken))
                with self.assertRaises(ValueError):prepare.check_review(release)
            release.write_text(json.dumps(review));receipt.write_text('changed')
            with self.assertRaises(ValueError):prepare.check_review(release)
    def test_storage_plan_is_packed_not_global_float_cache(self):
        estimate=prepare.bytes_for_rows(174602,106)
        self.assertLess(estimate,1024**3);self.assertGreater(estimate,400*1024**2)
        self.assertLess(estimate,174602*106*64*4)


if __name__=='__main__':unittest.main()
