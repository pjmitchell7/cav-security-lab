"""Tiny synthetic/source-guard tests only; no model/cache/actual worker I/O."""
import copy
import json
import tempfile
import types
import unittest
from unittest import mock
from pathlib import Path
import numpy as np
import qualify_chunked_parity_002 as parity


def fixture():
    f=np.zeros(128,dtype=[('timestamp','f8'),('label','u1')]);f['timestamp']=np.arange(128)/100;f['label'][70]=1
    scores=np.arange(128*9,dtype=np.float32).reshape(128,9)/1000
    warning=np.zeros((128,3),bool);warning[10,0]=True
    none=np.ones((128,6),bool);none[70,2]=False
    return f,(scores,warning,none)


def baseline_receipt(root):
    stage=root/'cpu'/'baseline';stage.mkdir(parents=True)
    names=('FRAME_SCORES.npy','CORE_WARNING.npy','B_NO_EVIDENCE.npy','WINDOWS.npz','CONTRIBUTIONS.json','THROUGHPUT.json','STORAGE_PREALLOCATION.json','PROGRESS.json')
    for name in names:(stage/name).write_text('tiny-bound-artifact')
    receipt=dict(complete=True,stage='baseline',device='cpu',pid=123,files={name:parity.sha(stage/name) for name in names},chunk_receipts={},input_binding_sha256='bound',source_ordinals=[0,1024])
    (stage/'COMPLETE.json').write_text(json.dumps(receipt));return stage,receipt


class ChunkParityFixtures(unittest.TestCase):
    def test_training_source_guard_rejects_wrong_role_or_population(self):
        rows=[dict(capture=str(i),split='train',role='benign') for i in range(7)]
        self.assertEqual(parity.check_training_row(dict(segments=rows))['capture'],'0')
        bad=copy.deepcopy(rows);bad[0]['role']='attack'
        with self.assertRaises(ValueError):parity.check_training_row(dict(segments=bad))
        with self.assertRaises(ValueError):parity.check_training_row(dict(segments=rows[:-1]))

    def test_original_preparation_binding_rejects_relabelled_first_cal_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);data=root/'data';data.mkdir();prep=root/'preparation';prep.mkdir()
            original=data/'fit.npy';original.write_bytes(b'first original fitting source')
            foreign=data/'cal.npy';foreign.write_bytes(b'calibration source must never open')
            rows=[dict(capture='fit'+str(i),split='train',role='benign',file='fit.npy') for i in range(7)]
            metadata=data/'metadata.json';metadata.write_text(json.dumps(dict(segments=rows)))
            shard=prep/'first';shard.mkdir();(shard/'COMPLETE.json').write_text(json.dumps(dict(capture='fit0',source_sha256=parity.sha(original))))
            sources={str(metadata):parity.sha(metadata),str(original):parity.sha(original)}
            frozen=prep/'FROZEN.json';frozen.write_text(json.dumps(dict(hashes=sources,capture_order=[r['capture'] for r in rows])))
            manifest=prep/'PREPARATION.json';manifest.write_text(json.dumps(dict(complete=True,schema='packed-causal-features-002-v1',source_hashes=sources,shards=[dict(capture=r['capture'],directory=str(shard)) for r in rows])))
            binding={str(path):parity.sha(path) for path in (metadata,original,frozen,manifest)}
            row,path=parity.accepted_training_source(metadata,data,manifest,binding);self.assertEqual(path,original);self.assertEqual(row['capture'],'fit0')
            changed=copy.deepcopy(rows);changed[0]['file']='cal.npy';metadata.write_text(json.dumps(dict(segments=changed)))
            binding.update({str(metadata):parity.sha(metadata),str(foreign):parity.sha(foreign)})
            with self.assertRaisesRegex(ValueError,'accepted original preparation'):
                parity.accepted_training_source(metadata,data,manifest,binding)
            metadata.write_text(json.dumps(dict(segments=rows)));binding[str(metadata)]=parity.sha(metadata)
            wrong=parity.read(frozen);wrong['capture_order'][0],wrong['capture_order'][1]=wrong['capture_order'][1],wrong['capture_order'][0];frozen.write_text(json.dumps(wrong));binding[str(frozen)]=parity.sha(frozen)
            with self.assertRaisesRegex(ValueError,'capture order'):
                parity.accepted_training_source(metadata,data,manifest,binding)

    def test_model_guard_denial_precedes_any_checkpoint_or_device_allocation(self):
        fake_torch=types.SimpleNamespace(set_num_threads=mock.Mock(),use_deterministic_algorithms=mock.Mock(),backends=types.SimpleNamespace(cudnn=types.SimpleNamespace(benchmark=True)),load=mock.Mock(),as_tensor=mock.Mock())
        fake_network=types.SimpleNamespace(ChangeNetwork=object,ConditionNetwork=object,jeffreys_bit_logits=object)
        for permitted in (0,1):
            calls=[]
            def guard():
                calls.append(1)
                if len(calls)>permitted:raise RuntimeError('resource denied')
            with mock.patch.dict('sys.modules',{'torch':fake_torch,'network_002':fake_network}),mock.patch.object(parity,'sha',return_value='digest'),mock.patch.object(parity,'read') as read:
                with self.assertRaisesRegex(RuntimeError,'resource denied'):
                    parity.models_on('cpu',types.SimpleNamespace(path='never-open'),{},lambda pid:False,guard)
                read.assert_not_called();fake_torch.load.assert_not_called();fake_torch.as_tensor.assert_not_called()
            self.assertEqual(len(calls),permitted+1)

    def test_foreign_directory_is_unchanged_and_empty_foreign_not_adopted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);foreign=root/'foreign';foreign.mkdir();marker=foreign/'user.txt';marker.write_bytes(b'preserve')
            with self.assertRaises(ValueError):parity.own_root(foreign,dict(owned=True),'baseline')
            self.assertEqual(marker.read_bytes(),b'preserve');self.assertEqual([p.name for p in foreign.iterdir()],['user.txt'])
            empty=root/'empty';empty.mkdir()
            with self.assertRaises(ValueError):parity.own_root(empty,dict(owned=True),'baseline')
            self.assertEqual(list(empty.iterdir()),[])
            own=root/'own';parity.own_root(own,dict(owned=True),'baseline');parity.own_root(own,dict(owned=True),'split-first')
            before=(own/'OWNER.json').read_bytes()
            with self.assertRaises(ValueError):parity.own_root(own,dict(owned=False),'compare')
            self.assertEqual((own/'OWNER.json').read_bytes(),before)

    def test_chunk_override_is_scoped_even_on_failure(self):
        module=types.SimpleNamespace(MAX_ROWS=524288)
        with self.assertRaises(RuntimeError):
            with parity.odd_chunks(module):
                self.assertEqual(module.MAX_ROWS,257);raise RuntimeError('fixture')
        self.assertEqual(module.MAX_ROWS,524288)

    def test_independent_windows_masks_and_flags(self):
        f,old=fixture();w=parity.analytic_windows(f,*old)
        np.testing.assert_array_equal(w['start'],[0,32,64]);np.testing.assert_array_equal(w['end'],[63,95,127])
        np.testing.assert_array_equal(w['label'],[False,True,True])
        result=parity.compare_outputs(f,old,old,w,w)
        self.assertTrue(result['frame_scores_bit_exact']);self.assertEqual(result['frame_max_absolute_difference'],0.)
        changed=[v.copy() for v in old];changed[1][0,1]=True
        with self.assertRaisesRegex(ValueError,'flags/support'):parity.compare_outputs(f,old,changed,w,parity.analytic_windows(f,*changed))
        bad=dict(w);bad['start']=w['start']+1
        with self.assertRaisesRegex(ValueError,'aggregation'):parity.compare_outputs(f,old,old,w,bad)

    def test_tolerance_does_not_relax_fixed_cutoff_flags(self):
        f,old=fixture();old[0][:]=.5;w=parity.analytic_windows(f,*old)
        changed=[v.copy() for v in old];changed[0][:]=.5000001
        with self.assertRaisesRegex(ValueError,'flags/support'):parity.compare_outputs(f,old,changed,w,parity.analytic_windows(f,*changed))
        changed=[v.copy() for v in old];changed[0][:]=.6
        with self.assertRaisesRegex(ValueError,'tolerance'):parity.compare_outputs(f,old,changed,w,parity.analytic_windows(f,*changed))

    def test_real_process_resume_guard_and_prior_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);stage,receipt=baseline_receipt(root)
            parity.previous_stage(root,'cpu','baseline',lambda pid:False,'bound','fit0')
            with self.assertRaisesRegex(ValueError,'actual process'):parity.previous_stage(root,'cpu','baseline',lambda pid:True,'bound','fit0')
            with self.assertRaisesRegex(ValueError,'binding'):parity.previous_stage(root,'cpu','baseline',lambda pid:False,'stale','fit0')
            del receipt['files']['CORE_WARNING.npy'];(stage/'COMPLETE.json').write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError,'mandatory'):parity.previous_stage(root,'cpu','baseline',lambda pid:False,'bound','fit0')
            receipt['files']['CORE_WARNING.npy']=parity.sha(stage/'CORE_WARNING.npy');(stage/'COMPLETE.json').write_text(json.dumps(receipt))
            (stage/'FRAME_SCORES.npy').write_text('changed')
            with self.assertRaisesRegex(ValueError,'changed'):parity.previous_stage(root,'cpu','baseline',lambda pid:False,'bound','fit0')

    def test_split_receipt_requires_exact_indices_intervals_and_hash_chain(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);stage=root/'cpu'/'split-first';stage.mkdir(parents=True);chunks={};previous=None
            needed=('STATE_BEFORE.npz','STATE_AFTER.npz','TAIL_BEFORE.npz','TAIL_AFTER.npz','FRAME_SCORES.npy','CORE_WARNING.npy','B_NO_EVIDENCE.npy','WINDOWS.npz','CONTRIBUTIONS.json','THROUGHPUT.json')
            for index in (0,1):
                path=root/'cpu'/'chunks'/'fitting'/'fit0'/f'chunk-{index:05d}'/'attempt-0001';path.mkdir(parents=True)
                for name in needed:(path/name).write_text('tiny')
                value=dict(schema='can-evaluation-chunk-002-v1',complete=True,capture='fit0',chunk=index,start_row=index*257,stop_row=(index+1)*257,input_binding_sha256='bound',previous_complete_sha256=previous,files={name:parity.sha(path/name) for name in needed})
                item=path/'COMPLETE.json';item.write_text(json.dumps(value));chunks[str(item)]=parity.sha(item);previous=chunks[str(item)]
            receipt=dict(complete=True,stage='split-first',device='cpu',pid=123,input_binding_sha256='bound',source_ordinals=[0,1024],files={},chunk_receipts=chunks)
            (stage/'COMPLETE.json').write_text(json.dumps(receipt));parity.previous_stage(root,'cpu','split-first',lambda pid:False,'bound','fit0')
            item=Path(next(p for p in chunks if parity.read(p)['chunk']==1));bad=parity.read(item);bad['start_row']=258;item.write_text(json.dumps(bad));receipt['chunk_receipts'][str(item)]=parity.sha(item);(stage/'COMPLETE.json').write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError,'interval'):parity.previous_stage(root,'cpu','split-first',lambda pid:False,'bound','fit0')


if __name__=='__main__':unittest.main()
