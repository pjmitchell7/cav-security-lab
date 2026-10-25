"""Invented bank/cache metadata and tiny NPY fixtures only."""
import ast
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import audit_bank_003 as audit

class AuditBankFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):audit.load_numpy()
    def data(self):
        np=audit.np;n=3
        packed=dict(can_id=np.array([1,2,1],np.uint32),id_code=np.array([1,2,1],np.uint16),dlc=np.ones(n,np.uint8),payload=np.zeros((n,8),np.uint8),timestamp=np.array([0.,.01,.02]),source_row=np.array([0,1,2]),history_ref=np.array([[-1,-1],[0,-1],[0,1]]),history_timestamp=np.array([[0.,0.],[0.,0.],[0.,.01]]),history_dlc=np.array([[0,0],[1,0],[1,1]],np.uint8),lag_ref=np.full((n,2),-1,np.int64),lag_timestamp=np.zeros((n,2)))
        specs=[dict(global_index=0,can_id=1,positions_lsb=[0],task_dlcs=[1]),dict(global_index=1,can_id=1,positions_lsb=list(range(8)),task_dlcs=[1]),dict(global_index=2,can_id=1,positions_lsb=[8],task_dlcs=[1]),dict(global_index=3,can_id=2,positions_lsb=[0],task_dlcs=[1])]
        q={str(i):dict(qualified=True) for i in range(4)}
        return packed,np.arange(n,dtype=np.int64),specs,q,np.array([1,2],np.int64)
    def test_geometry_preserves_all_queries_partial_DLC_absence_and_offsets(self):
        np=audit.np;p,rows,s,q,v=self.data();index,positions,query_rows,bits=audit.geometry(p,rows,s,q,v)
        self.assertEqual(index.dtype.itemsize,25);self.assertEqual(len(index),7);self.assertEqual(bits,21)
        self.assertEqual(index['global_row'].tolist(),[0,0,0,1,2,2,2]);self.assertEqual(index['available'].tolist(),[True,False,False,True,True,True,False])
        self.assertEqual(index['bit_offset'].tolist(),[0,1,9,10,11,12,20])
        audit.validate_index(index,index.copy(),bits)
        bad=index.copy();bad['available'][1]=True
        with self.assertRaises(ValueError):audit.validate_index(bad,index,bits)
        bad=index.copy();bad['bit_offset'][1]=0
        with self.assertRaises(ValueError):audit.validate_index(bad,index,bits)
    def test_empty_and_causal_geometry_fail_closed(self):
        np=audit.np;p,rows,s,q,v=self.data();q={key:dict(qualified=False) for key in q}
        index,pos,rr,bits=audit.geometry(p,rows,s,q,v);self.assertEqual(len(index),0);self.assertEqual(bits,0);audit.validate_index(index,index,0)
        p['history_ref'][0,1]=0
        with self.assertRaisesRegex(ValueError,'Noncausal'):audit.geometry(p,rows,s,q,v)
    def test_native_positions_sorted_not_value_significance_order(self):
        p,rows,s,q,v=self.data();s[1]['positions_lsb']=[7,0,6]
        index,pos,rr,bits=audit.geometry(p,rows,s,q,v);self.assertEqual(pos[1],[0,6,7])
    def test_NPY_codec_exact_dtypes_bytes_headers_and_corruption(self):
        np=audit.np
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'index.npy';expected=np.zeros(2,dtype=audit.index_dtype());np.save(path,expected,allow_pickle=False)
            actual,meta=audit.npy(path,audit.index_dtype(),(2,));self.assertEqual(meta['bytes'],path.stat().st_size);self.assertLessEqual(meta['header_bytes'],256);np.testing.assert_array_equal(actual,expected);del actual
            with self.assertRaises(ValueError):audit.npy(path,np.dtype('float32'),(2,))
            with path.open('ab') as stream:stream.write(b'foreign')
            with self.assertRaisesRegex(ValueError,'byte bound'):audit.npy(path,audit.index_dtype(),(2,))
            path2=Path(temporary)/'objects.npy';np.save(path2,np.array([object()],object),allow_pickle=True)
            with self.assertRaises(ValueError):audit.npy(path2,np.dtype(object),(1,))
    def test_scalar_S1_width_invariance_unavailable_and_no_mixture(self):
        np=audit.np;p,rows,s,q,v=self.data();index,pos,rr,bits=audit.geometry(p,rows,s,q,v)
        base=np.zeros((3,64),np.float32);logits=np.zeros((4,bits),np.float32)
        # y=0 and positive logit2 contradicts marginal0: log(.5)-log(sigmoid(-2)).
        logits[:,int(index['bit_offset'][0])]=2
        values,nll=audit.s1_reconstruct(logits,base,index,pos,rr,p)
        expected=audit.scalar_log_mass(0,0)-audit.scalar_log_mass(2,0)
        self.assertAlmostEqual(values[0,0],expected);self.assertTrue(np.isnan(values[:,1]).all())
        logits[:,int(index['bit_offset'][5])]=2
        wide,_=audit.s1_reconstruct(logits,base,index,pos,rr,p);self.assertAlmostEqual(wide[0,5],expected)
        logits[0,0]=np.nan
        with self.assertRaises(ValueError):audit.s1_reconstruct(logits,base,index,pos,rr,p)
    def test_independent_full_median_MAD_counts_and_empty_rejected(self):
        result=audit.normalizer([1.,2.,3.,4.]);self.assertEqual(result,dict(center=2.5,mad=1.,scale=1.4826,count=4,zero_mad=False))
        self.assertEqual(audit.normalizer([2.,2.,2.]),dict(center=2.,mad=0.,scale=.1,count=3,zero_mad=True))
        with self.assertRaises(ValueError):audit.same({'scale':.1+1e-14},{'scale':.1})
        for values in ([],[1.,float('nan')],[float('inf')]):
            with self.assertRaises(ValueError):audit.normalizer(values)
    def test_full_tiny_committed_batch_and_forged_completion_rejected(self):
        np=audit.np;packed,rows,specs,qualification,vocab=self.data()
        expected,positions,query_rows,bits=audit.geometry(packed,rows,specs,qualification,vocab)
        class Cache:
            base=np.zeros((3,64),np.float32)
            def batch(self,lo,hi):return packed
        cache=Cache();cache.specs=specs;cache.qualification=qualification;cache.vocab=vocab
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary);files={};freeze='f'*64
            values={'INDEX.npy':expected}
            for seed in audit.SEEDS:
                values[f'seed{seed}-LOGITS.npy']=np.zeros((4,bits),np.float32)
                raw=np.zeros((2,len(expected)),np.float64);raw[:,~expected['available']]=np.nan
                values[f'seed{seed}-P1S0.npy']=raw
            def publish():
                for name,value in values.items():
                    path=directory/name;np.save(path,value,allow_pickle=False)
                    files[name]=dict(shape=list(value.shape),dtype=json.loads(json.dumps(value.dtype.descr)) if value.dtype.fields else value.dtype.str,bytes=path.stat().st_size,header_bytes=path.stat().st_size-value.nbytes,sha256=audit.sha(path))
                receipt=dict(schema='can003-bank-batch-v1',batch=0,lo=0,hi=3,source_rows=3,queries=len(expected),target_bits=bits,freeze_sha256=freeze,files=files)
                (directory/'COMPLETE.json').write_text(json.dumps(receipt))
                return receipt
            receipt=publish();result=audit.audit_batch(directory,receipt,0,0,3,freeze,cache,lambda:None)
            self.assertEqual(result['queries'],7);self.assertEqual(result['available_queries'],4)
            # Release mmap handles before mutation on Windows.
            del result
            bad=copy.deepcopy(receipt);bad['queries']=6
            with self.assertRaises(ValueError):audit.audit_batch(directory,bad,0,0,3,freeze,cache,lambda:None)
            values['INDEX.npy']=expected.copy();values['INDEX.npy']['available'][1]=True
            receipt=publish()
            with self.assertRaisesRegex(ValueError,'index identity'):audit.audit_batch(directory,receipt,0,0,3,freeze,cache,lambda:None)
            values['INDEX.npy']=expected
            values['seed42-P1S0.npy'][0,0]=.1
            receipt=publish()
            with self.assertRaisesRegex(ValueError,'float32 values'):audit.audit_batch(directory,receipt,0,0,3,freeze,cache,lambda:None)
            values['seed42-P1S0.npy'][0,0]=-1.;receipt=publish()
            with self.assertRaisesRegex(ValueError,'nonnegative'):audit.audit_batch(directory,receipt,0,0,3,freeze,cache,lambda:None)
    def test_forged_empty_batch_cannot_supply_different_or_negative_row_coverage(self):
        packed,rows,specs,qualification,vocab=self.data()
        class Cache:
            base=None
            def batch(self,lo,hi):raise AssertionError('Range must fail before cache/index access')
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary);(directory/'COMPLETE.json').write_text('{}')
            receipt=dict(schema='can003-bank-batch-v1',batch=0,lo=0,hi=3,source_rows=3,freeze_sha256='freeze',queries=0,target_bits=0,files={})
            for mutation in [('batch',-1),('batch',1),('lo',-512),('hi',2),('source_rows',0)]:
                bad=dict(receipt);bad[mutation[0]]=mutation[1]
                with self.assertRaises(ValueError):audit.audit_batch(directory,bad,0,0,3,'freeze',Cache(),lambda:None)
            # Reusing a correctly named empty batch0 receipt as batch1 is rejected.
            with self.assertRaises(ValueError):audit.audit_batch(directory,receipt,1,512,515,'freeze',Cache(),lambda:None)
    def test_independent_reference_tables_counts_absence_and_even_medians(self):
        np=audit.np;index=np.array([(0,1,0,True),(1,1,1,True),(2,2,2,False)],dtype=audit.index_dtype())
        raw=[np.array([[1.,3.,np.nan],[2.,4.,np.nan]],np.float64) for _ in audit.SEEDS]
        tables,absent,counts=audit.reconstruct_normalizers([dict(index=index,raw=raw)],[1,2],lambda:None)
        self.assertEqual(tables['42']['full']['1'],dict(center=2.,mad=1.,scale=1.4826,count=2,zero_mad=False))
        self.assertEqual(absent['42']['metadata'],[2]);self.assertEqual(counts['44']['full'],dict(available_queries=2,represented_fields=1,absent_fields=1))
    def test_end_to_end_invented_seven_capture_bank_and_reference_audit(self):
        np=audit.np
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);experiment=root/'003';bank=experiment/'bank-v1';bank.mkdir(parents=True);prep=root/'002'/'preparation';prep.mkdir(parents=True)
            def write(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
            specs=[dict(global_index=i,can_id=i+1,positions_lsb=[0],task_dlcs=[1]) for i in range(2)]
            qualification={str(i):dict(qualified=True) for i in range(2)};vocab=[1,2];shards=[]
            for capture in range(7):
                directory=prep/'captures'/f'fit{capture}';directory.mkdir(parents=True)
                arrays=dict(can_id=np.array([1,2],np.uint32),id_code=np.array([1,2],np.uint16),dlc=np.ones(2,np.uint8),payload=np.zeros((2,8),np.uint8),timestamp=np.array([0.,.01]),source_row=np.array([0,1],np.int64),history_ref=np.full((2,2),-1,np.int64),history_timestamp=np.zeros((2,2)),history_dlc=np.zeros((2,2),np.uint8),lag_ref=np.full((2,2),-1,np.int64),lag_timestamp=np.zeros((2,2)))
                files={}
                for key,value in arrays.items():np.save(directory/(key+'.npy'),value,allow_pickle=False);files[key+'.npy']=audit.sha(directory/(key+'.npy'))
                write(directory/'COMPLETE.json',dict(complete=True,capture=f'fit{capture}',rows=2,files=files))
                shards.append(dict(capture=f'fit{capture}',rows=2,selected_offset=capture*2,directory=str(directory),completion_sha256=audit.sha(directory/'COMPLETE.json')))
            write(prep/'LAYOUT.json',dict(specs=specs));write(prep/'QUALIFICATION.json',qualification)
            observed=np.zeros((3,64),np.int64);observed[1:]=128;ones=observed//2;np.savez(prep/'COUNTS.npz',b_observed=observed,b_ones=ones)
            manifest=dict(schema='packed-causal-features-002-v1',complete=True,selected_rows=14,vocabulary=vocab,shards=shards,source_hashes={},counts_population='All original fitting frames')
            for key,name in [('native_layout','LAYOUT.json'),('qualification','QUALIFICATION.json'),('base_counts','COUNTS.npz')]:manifest[key]=dict(path=str(prep/name),sha256=audit.sha(prep/name))
            write(prep/'PREPARATION.json',manifest)
            write(prep/'FROZEN.json',dict(schema='packed-preparation-inputs-002-v1',hashes={},selected_rows=14,vocabulary=vocab,capture_order=[f'fit{x}' for x in range(7)]))
            source=root/'invented_writer.py';source.write_text('source only')
            source_map={str(source):audit.sha(source)};writer_review=root/'BANK_SOURCE_ACCEPTANCE_003.json';write(writer_review,dict(passed=True,source_hashes=source_map))
            cache_sha=audit.sha(prep/'PREPARATION.json')
            old_method=root/'EXPERIMENT_BRIEF_002_EFFECTIVE.json';write(old_method,dict(invented=True));old_method_sha=audit.sha(old_method)
            model_inputs={str(prep/'PREPARATION.json'):cache_sha,str(old_method):old_method_sha};pids=[]
            for seed in audit.SEEDS:
                for kind in ('P0','P1'):
                    folder=prep.parent/'models/B'/f'seed-{seed}' if kind=='P0' else experiment/'models/P1'/f'seed{seed}'
                    folder.mkdir(parents=True);checkpoint=folder/('model.pt' if kind=='P0' else 'checkpoint.pt');checkpoint.write_bytes(f'invented hash-only evidence {seed}{kind}'.encode())
                    cfg=dict(schema='can-two-channel-training-v1' if kind=='P0' else 'can-P1-training-003-v1',channel='B',kind=kind,seed=seed,epochs=20,pilot_steps=0,batch_rows=256,cache_manifest_sha256=cache_sha,method_sha256=old_method_sha if kind=='P0' else audit.METHOD_SHA,device='cpu',pilot_weights_are_not_formal=False,source_hashes=source_map)
                    write(folder/'config.json',cfg);pid=1000+seed*2+(kind=='P1');pids.append(pid)
                    status=dict(status='complete',formal_model=True,epoch=20,seed=seed,kind=kind,channel='B',phase='003-train' if kind=='P1' else 'formal',cache_manifest_sha256=cache_sha,method_sha256=cfg['method_sha256'],pid=pid,config_sha256=audit.sha(folder/'config.json'),checkpoint_sha256=audit.sha(checkpoint))
                    write(folder/'status.json',status)
                    for path in (folder/'config.json',folder/'status.json',checkpoint):model_inputs[str(path)]=audit.sha(path)
            bank_phase=root/'bank-release.json';phase=dict(passed=True,approved_phases=['003-bank'],method_sha256=audit.METHOD_SHA,format_sha256=audit.FORMAT_SHA,device='cpu',source_hashes=source_map,input_hashes=model_inputs,review_receipts={str(writer_review):audit.sha(writer_review)})
            write(bank_phase,phase)
            frozen=dict(schema='can003-bank-freeze-v1',method_sha256=audit.METHOD_SHA,format_sha256=audit.FORMAT_SHA,cache_manifest_sha256=cache_sha,selected_rows=14,device='cpu',source_hashes=source_map,input_hashes=model_inputs,review_receipts={str(writer_review):audit.sha(writer_review)},preparation_source_hashes={},counts_population=manifest['counts_population'])
            write(bank/'FROZEN.json',frozen);freeze_sha=audit.sha(bank/'FROZEN.json')
            directory=bank/'batches'/'batch-0000'/'attempt-1';directory.mkdir(parents=True)
            index=np.array([(row,row%2+1,row,True) for row in range(14)],dtype=audit.index_dtype());values={'INDEX.npy':index}
            for seed in audit.SEEDS:values[f'seed{seed}-LOGITS.npy']=np.zeros((4,14),np.float32);values[f'seed{seed}-P1S0.npy']=np.zeros((2,14),np.float64)
            files={}
            for name,value in values.items():
                path=directory/name;np.save(path,value,allow_pickle=False);files[name]=dict(sha256=audit.sha(path),shape=list(value.shape),dtype=json.loads(json.dumps(value.dtype.descr)) if value.dtype.fields else value.dtype.str,bytes=path.stat().st_size,header_bytes=path.stat().st_size-value.nbytes)
            write(directory/'COMPLETE.json',dict(schema='can003-bank-batch-v1',batch=0,lo=0,hi=14,source_rows=14,queries=14,target_bits=14,freeze_sha256=freeze_sha,files=files))
            completed=dict(directory='batches/batch-0000/attempt-1',completion_sha256=audit.sha(directory/'COMPLETE.json'))
            bank_manifest=dict(schema='can003-bank-v1',complete=True,source_rows=14,total_queries=14,total_target_bits=14,batch_rows=512,seed_order=list(audit.SEEDS),logit_paths=['P0full','P0metadata','P1full','P1metadata'],P1S0_modes=['full','metadata'],freeze_sha256=freeze_sha,method_sha256=audit.METHOD_SHA,format_sha256=audit.FORMAT_SHA,cache_manifest_sha256=cache_sha,batches=[completed])
            write(bank/'BANK.json',bank_manifest);bank_sha=audit.sha(bank/'BANK.json')
            norm=dict(center=0.,mad=0.,scale=.1,count=7,zero_mad=True)
            tables={str(seed):{mode:{str(field):dict(norm) for field in (1,2)} for mode in ('full','metadata')} for seed in audit.SEEDS}
            write(bank/'NORMALIZERS.json',dict(schema='can003-P1S0-normalizers-v1',population='ALL174602 selected fitting source rows; every available qualified task-active query',seed_order=list(audit.SEEDS),modes=['full','metadata'],tables=tables))
            phase=root/'reference-release.json';write(phase,dict(passed=True,approved_phases=['003-reference'],method_sha256=audit.METHOD_SHA,format_sha256=audit.FORMAT_SHA,input_hashes={str(bank/'BANK.json'):bank_sha,str(bank/'FROZEN.json'):freeze_sha}))
            counts={str(seed):{mode:dict(available_queries=14,represented_fields=2,absent_fields=0) for mode in ('full','metadata')} for seed in audit.SEEDS};absent={str(seed):{mode:[] for mode in ('full','metadata')} for seed in audit.SEEDS}
            write(bank/'REFERENCE.json',dict(schema='can003-bank-reference-v1',complete=True,bank_sha256=bank_sha,freeze_sha256=freeze_sha,normalizers_sha256=audit.sha(bank/'NORMALIZERS.json'),method_sha256=audit.METHOD_SHA,format_sha256=audit.FORMAT_SHA,cache_manifest_sha256=cache_sha,source_hashes=source_map,release_sha256=audit.sha(phase),counts=counts,absent_fields=absent))
            release=dict(source_hashes=source_map,input_hashes={**model_inputs,str(phase):audit.sha(phase),str(bank_phase):audit.sha(bank_phase)},phase_releases={str(phase):audit.sha(phase),str(bank_phase):audit.sha(bank_phase)},terminal_workers=pids)
            with patch.object(audit,'ROOT',root),patch.object(audit,'EXPERIMENT',experiment),patch.object(audit,'CACHE',prep/'PREPARATION.json'),patch.object(audit,'CACHE_SHA',cache_sha),patch.object(audit,'TOTAL_ROWS',14),patch.object(audit,'TOTAL_QUERIES',14),patch.object(audit,'TOTAL_BITS',14),patch.object(audit,'OLD_METHOD_SHA',old_method_sha):
                result=audit.audit_bank(bank,release,lambda:None)
                self.assertTrue(result['passed']);self.assertEqual(result['source_rows'],14);self.assertEqual(result['total_queries'],14);self.assertEqual(result['total_target_bits'],14)
                self.assertEqual(result['normalizer_counts']['44']['metadata']['available_queries'],14)
                self.assertEqual(len(result['final_model_provenance']),6)
                missing=copy.deepcopy(release);missing['phase_releases']={str(phase):audit.sha(phase)}
                with self.assertRaisesRegex(ValueError,'unique original003-bank'):audit.audit_bank(bank,missing,lambda:None)
                omitted=copy.deepcopy(release);omitted['input_hashes'].pop(str(experiment/'models/P1/seed44/checkpoint.pt'))
                with self.assertRaisesRegex(ValueError,'Six exact final'):audit.audit_bank(bank,omitted,lambda:None)
                wrong=copy.deepcopy(frozen);wrong['input_hashes']=dict(model_inputs);wrong['input_hashes'].pop(str(experiment/'models/P1/seed44/config.json'))
                with self.assertRaisesRegex(ValueError,'Six exact final'):audit.model_provenance(wrong,release,lambda:None)
                cfg_path=experiment/'models/P1/seed44/config.json';status_path=cfg_path.with_name('status.json');original_cfg=cfg_path.read_bytes();original_status=status_path.read_bytes()
                for key,value in [('epochs',19),('pilot_steps',100),('kind','P0'),('method_sha256','0'*64)]:
                    bad_cfg=json.loads(original_cfg);bad_cfg[key]=value;write(cfg_path,bad_cfg)
                    bad_status=json.loads(original_status);bad_status['config_sha256']=audit.sha(cfg_path);write(status_path,bad_status)
                    changed=copy.deepcopy(frozen);bound=copy.deepcopy(release)
                    for path in (cfg_path,status_path):changed['input_hashes'][str(path)]=bound['input_hashes'][str(path)]=audit.sha(path)
                    with self.assertRaises(ValueError):audit.model_provenance(changed,bound,lambda:None)
                cfg_path.write_bytes(original_cfg);status_path.write_bytes(original_status)
                bad_phase=root/'wrong-phase-release.json';write(bad_phase,dict(read=0,passed=True,approved_phases=['003-reference']))
                forged=copy.deepcopy(release);forged['phase_releases']={str(bad_phase):audit.sha(bad_phase)};forged['input_hashes'][str(bad_phase)]=audit.sha(bad_phase)
                with self.assertRaisesRegex(ValueError,'unique original003-bank'):audit.bank_phase_provenance(frozen,forged,lambda:None)
                # A bank with one extra committed batch is not an exactly-once full bank.
                extra=bank/'batches'/'foreign-unlisted-directory'/'nested-attempt';extra.mkdir(parents=True);write(extra/'COMPLETE.json',{})
                with self.assertRaisesRegex(ValueError,'Unlisted or duplicate'):audit.audit_bank(bank,release,lambda:None)
    def test_independent_imports_and_no_model_or_forward(self):
        tree=ast.parse(Path(audit.__file__).read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom):self.assertNotIn(node.module,('bank_003','reference_bank_003','scoring_003','scoring_002','features_002'))
            if isinstance(node,ast.Import):self.assertFalse(any(x.name=='torch' for x in node.names))
    def test_guard_cheap_everycallback_freshwrites_and_deadline(self):
        clock=[0.];calls=[]
        with tempfile.TemporaryDirectory() as temporary,patch.object(audit.time,'monotonic',side_effect=lambda:clock[0]):
            guard=audit.Guard(Path(temporary),lambda p:calls.append('resources'),lambda p,**kw:calls.append(kw['planned_extra_bytes']))
            guard.check();clock[0]=1.;guard.check();clock[0]=5.;guard.check();guard.check(25);guard.check(force=True)
            self.assertEqual(calls.count('resources'),5);self.assertEqual([x for x in calls if type(x) is int],[0,0,25,0])
            clock[0]=7201
            with self.assertRaises(ValueError):guard.check()

if __name__=='__main__':unittest.main()
