"""Invented tiny bank publication/parity fixtures; no real models/cache/run."""
import contextlib
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import bank_003 as bank


def fixture(ids=(1,99,1),dlcs=None):
    import numpy as np
    from features_002 import CausalSnapshots,stack_snapshots
    dlcs=dlcs or [1]*len(ids);builder=CausalSnapshots(np.array([1],np.int64),'invented')
    records=[builder.observe(i*.01,int(ident),int(dlc),np.zeros(8,np.uint8),i,True) for i,(ident,dlc) in enumerate(zip(ids,dlcs))]
    packed=stack_snapshots(records,1);packed['global_row']=np.arange(len(ids),dtype=np.int64)
    layout=types.SimpleNamespace(width=1,groups={1:[0]},specs=[dict(global_index=0,can_id=1,positions_lsb=[0],task_dlcs=[1])])
    counts=np.ones((2,64),np.int64);counts[0]=0
    dataset=types.SimpleNamespace(layout=layout,qualification={'0':{'qualified':True}},counts={'b_observed':counts})
    return packed,dataset


def fake_infer(model,packed,layout,qualification,metadata,guard):
    import numpy as np
    counts=np.ones((2,64),np.int64);counts[0]=0
    index,rows,offset=bank.query_geometry(packed,layout,qualification,counts)
    return dict(query_row=rows,field_code=index['field_code'].copy(),query_available=index['available'].copy(),target_offsets=offset,
        target_conditional_logits=np.zeros(int(offset[-1]),np.float32),raw_S0_float64=np.where(index['available'],0.,np.nan).astype(np.float64))


class BankFixtures(unittest.TestCase):
    def guard(self):return types.SimpleNamespace(check=lambda *args,**kwargs:None)

    def test_seven_file_exact_codec_row_coverage_and_finalization(self):
        import numpy as np
        packed,dataset=fixture();models={seed:{'P0':None,'P1':None} for seed in bank.SEEDS}
        with tempfile.TemporaryDirectory() as directory,patch.object(bank,'ROWS',3),patch.object(bank,'QUERIES',2),patch.object(bank,'BITS',2):
            out=Path(directory);parent=out/'batches/batch-0000'
            destination,receipt=bank.write_batch(parent,0,0,3,packed,dataset,models,self.guard(),'f'*64,fake_infer)
            self.assertEqual(receipt['source_rows'],3);self.assertEqual(receipt['queries'],2);self.assertEqual(receipt['target_bits'],2)
            self.assertEqual(len(receipt['files']),7);self.assertLessEqual((destination/'COMPLETE.json').stat().st_size,4096)
            index=np.load(destination/'INDEX.npy',allow_pickle=False)
            self.assertEqual(index.dtype.itemsize,25);self.assertEqual(index['global_row'].tolist(),[0,2])
            checked=bank.verify_completed_batch(destination,'f'*64,self.guard());self.assertEqual(checked['hi'],3)
            result=bank.finalize_bank(out,'f'*64,self.guard());self.assertEqual(result['source_rows'],3)
            self.assertTrue(result['complete']);self.assertEqual(result['total_queries'],2)
            self.assertEqual(bank.finalize_bank(out,'f'*64,self.guard()),result)

    def test_zero_query_batch_retains_original_rows_and_all_seven_empty_arrays(self):
        import numpy as np
        packed,dataset=fixture(ids=(99,99));models={seed:{'P0':None,'P1':None} for seed in bank.SEEDS}
        with tempfile.TemporaryDirectory() as directory,patch.object(bank,'ROWS',2):
            destination,receipt=bank.write_batch(Path(directory)/'batches/batch-0000',0,0,2,packed,dataset,models,self.guard(),'f'*64,fake_infer)
            self.assertEqual((receipt['lo'],receipt['hi'],receipt['source_rows']),(0,2,2))
            self.assertEqual(receipt['queries'],0);self.assertEqual(len(receipt['files']),7)
            for seed in bank.SEEDS:
                self.assertEqual(np.load(destination/f'seed{seed}-LOGITS.npy').shape,(4,0))
                self.assertEqual(np.load(destination/f'seed{seed}-P1S0.npy').shape,(2,0))
            bank.verify_completed_batch(destination,'f'*64,self.guard())

    def test_unavailable_retained_partial_DLC_activation_and_nonfinite_rejected(self):
        import numpy as np
        packed,dataset=fixture(ids=(1,1),dlcs=(1,0));dataset.counts['b_observed'][1,0]=0
        index,rows,offset=bank.query_geometry(packed,dataset.layout,dataset.qualification,dataset.counts['b_observed'])
        self.assertEqual(rows.tolist(),[0]);self.assertEqual(len(index),1);self.assertFalse(index['available'][0])
        logits=np.zeros((4,1),np.float32);raw=np.full((2,1),np.nan,np.float64)
        bank.validate_arrays(index,logits,raw)
        raw[:]=0
        with self.assertRaises(ValueError):bank.validate_arrays(index,logits,raw)
        raw[:]=np.nan;logits[0,0]=np.inf
        with self.assertRaises(ValueError):bank.validate_arrays(index,logits,raw)
        index['available']=True;logits[:]=0;raw[:]=-1
        with self.assertRaisesRegex(ValueError,'negative'):bank.validate_arrays(index,logits,raw)

    def test_seed_geometry_mismatch_preserves_partial_without_commit(self):
        packed,dataset=fixture(ids=(1,));models={seed:{'P0':None,'P1':None} for seed in bank.SEEDS}
        def wrong(*args,**kwargs):
            result=fake_infer(*args,**kwargs);result['field_code']=result['field_code']+1;return result
        with tempfile.TemporaryDirectory() as directory,patch.object(bank,'ROWS',1):
            parent=Path(directory)/'batches/batch-0000'
            with self.assertRaisesRegex(ValueError,'geometry'):bank.write_batch(parent,0,0,1,packed,dataset,models,self.guard(),'f'*64,wrong)
            self.assertTrue((parent/'attempt-1/INDEX.npy').exists())
            self.assertFalse(list(parent.glob('attempt-*/COMPLETE.json')))

    def test_committed_tamper_and_ambiguous_completion_rejected(self):
        import shutil
        packed,dataset=fixture(ids=(1,));models={seed:{'P0':None,'P1':None} for seed in bank.SEEDS}
        with tempfile.TemporaryDirectory() as directory,patch.object(bank,'ROWS',1):
            parent=Path(directory)/'batches/batch-0000';destination,_=bank.write_batch(parent,0,0,1,packed,dataset,models,self.guard(),'f'*64,fake_infer)
            shutil.copytree(destination,parent/'attempt-2')
            with self.assertRaisesRegex(ValueError,'Ambiguous'):bank.find_completed(parent,'f'*64,self.guard())
            path=destination/'seed42-LOGITS.npy';with_extra=path.read_bytes()+b'bad';path.write_bytes(with_extra)
            with self.assertRaisesRegex(ValueError,'changed'):bank.verify_completed_batch(destination,'f'*64,self.guard())

    def test_forged_empty_negative_duplicate_and_missing_row_ranges_rejected(self):
        import copy
        packed,dataset=fixture(ids=(99,)*512);models={seed:{'P0':None,'P1':None} for seed in bank.SEEDS}
        with tempfile.TemporaryDirectory() as directory,patch.object(bank,'ROWS',1024),patch.object(bank,'QUERIES',0),patch.object(bank,'BITS',0):
            out=Path(directory);first,_=bank.write_batch(out/'batches/batch-0000',0,0,512,packed,dataset,models,self.guard(),'f'*64,fake_infer)
            packed['global_row']+=512;second,_=bank.write_batch(out/'batches/batch-0001',1,512,1024,packed,dataset,models,self.guard(),'f'*64,fake_infer)
            original=bank.read(second/'COMPLETE.json')
            duplicate=copy.deepcopy(original);duplicate.update(batch=0,lo=0,hi=512,source_rows=512)
            (second/'COMPLETE.json').write_text(bank.json.dumps(duplicate))
            with self.assertRaisesRegex(ValueError,'directory identity'):bank.finalize_bank(out,'f'*64,self.guard())
            missing=copy.deepcopy(original);missing.update(hi=1023,source_rows=511)
            (second/'COMPLETE.json').write_text(bank.json.dumps(missing))
            with self.assertRaisesRegex(ValueError,'row coverage'):bank.finalize_bank(out,'f'*64,self.guard())
            negative=bank.read(first/'COMPLETE.json');negative.update(batch=-1,lo=-512,hi=0,source_rows=512)
            (first/'COMPLETE.json').write_text(bank.json.dumps(negative))
            with self.assertRaisesRegex(ValueError,'outside fixed'):bank.find_completed(first.parent,'f'*64,self.guard())

    def test_complete_empty_final_ten_rows_count_towards_coverage(self):
        models={seed:{'P0':None,'P1':None} for seed in bank.SEEDS}
        with tempfile.TemporaryDirectory() as directory,patch.object(bank,'ROWS',522),patch.object(bank,'QUERIES',0),patch.object(bank,'BITS',0):
            out=Path(directory);packed,dataset=fixture(ids=(99,)*512)
            bank.write_batch(out/'batches/batch-0000',0,0,512,packed,dataset,models,self.guard(),'f'*64,fake_infer)
            packed,dataset=fixture(ids=(99,)*10);packed['global_row']+=512
            last,receipt=bank.write_batch(out/'batches/batch-0001',1,512,522,packed,dataset,models,self.guard(),'f'*64,fake_infer)
            self.assertEqual(receipt['source_rows'],10);self.assertEqual(receipt['queries'],0)
            self.assertEqual(bank.finalize_bank(out,'f'*64,self.guard())['source_rows'],522)

    def test_whole_bank_reservation_counts_partial_actuals_not_double_commits(self):
        from unittest.mock import Mock
        models={seed:{'P0':None,'P1':None} for seed in bank.SEEDS};packed,dataset=fixture(ids=(1,))
        with tempfile.TemporaryDirectory() as directory,patch.object(bank,'ROWS',1),patch.object(bank,'BANK_BYTES',10000):
            out=Path(directory);check=Mock();guard=types.SimpleNamespace(check=check)
            initial=bank.reserve_bank_allocation(out,'f'*64,guard)
            self.assertEqual(initial['remaining_reservation_bytes'],10000)
            destination,receipt=bank.write_batch(out/'batches/batch-0000',0,0,1,packed,dataset,models,self.guard(),'f'*64,fake_infer)
            committed=sum(v['bytes'] for v in receipt['files'].values())+(destination/'COMPLETE.json').stat().st_size
            partial=destination.parent/'attempt-2';partial.mkdir();(partial/'partial.bin').write_bytes(b'x'*17)
            reservation=bank.reserve_bank_allocation(out,'f'*64,guard)
            self.assertEqual(reservation['verified_committed_bytes'],committed)
            self.assertEqual(reservation['remaining_reservation_bytes'],10000-committed)
            actual=sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
            cap=actual+reservation['remaining_reservation_bytes']-1
            def limited(reserve=0,force=False):
                if actual+reserve>cap:raise RuntimeError('whole bank exceeds cumulative capacity')
            with self.assertRaisesRegex(RuntimeError,'whole bank'):bank.reserve_bank_allocation(out,'f'*64,types.SimpleNamespace(check=limited))

    def test_exclusive_publication_and_planned_byte_guard(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'test.npy';bank.save_npy(path,np.zeros(2,np.float32),self.guard())
            with self.assertRaises(ValueError):bank.save_npy(path,np.zeros(2,np.float32),self.guard())
            blocked=types.SimpleNamespace(check=lambda *args,**kwargs:(_ for _ in ()).throw(RuntimeError('budget')))
            with self.assertRaisesRegex(RuntimeError,'budget'):bank.save_npy(Path(directory)/'absent.npy',np.zeros(2),blocked)
            self.assertFalse((Path(directory)/'absent.npy').exists())

    def test_blocked_serial_queue_no_requested_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);out=root/'bank-v1';review=root/'release.json'
            args=types.SimpleNamespace(out=str(out),review=str(review),start_batch=0,stop_batch=1,resume=False,finalize=False)
            with patch.object(bank,'DEFAULT',out),patch.object(bank,'assert_no_serial_queue',side_effect=RuntimeError('serial queue')):
                with self.assertRaisesRegex(RuntimeError,'serial queue'):bank.run(args)
            self.assertFalse(out.exists())

    def test_P1_checkpoint_payload_must_be_formal_not_pilot_or_wrong_method(self):
        good=dict(kind='P1',pilot=False,method_sha256=bank.METHOD_SHA);bank.require_formal_P1(good)
        for key,bad in (('kind','P0'),('pilot',True),('method_sha256','wrong')):
            forged=dict(good);forged[key]=bad
            with self.assertRaisesRegex(ValueError,'formal/nonpilot'):bank.require_formal_P1(forged)


if __name__=='__main__':unittest.main()
