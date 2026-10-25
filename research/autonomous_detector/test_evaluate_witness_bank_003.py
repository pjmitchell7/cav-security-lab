"""Tiny invented witness caller fixtures; no actual arrays/models/jobs."""
import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
import evaluate_witness_bank_003 as w
class Tests(unittest.TestCase):
    def native_fixture(self):
        n=4;target=np.zeros((n,64),bool);target[0,0]=True;target[1,[1,7]]=True;target[2,:]=True;target[3,0]=True
        y=np.zeros((n,64),np.float32);y[0,0]=1;y[1,7]=1;y[2,::2]=1
        base=np.zeros((n,64),np.float32);logits=np.zeros((4,n,64),np.float32)
        for path in range(4):logits[path]=np.where(y,2.,-2.)*(1 if path%2==0 else 0)
        available=np.array([True,True,True,False]);present=np.ones((n,64),bool);fields=np.arange(1,n+1,dtype=np.int64)
        raw=np.stack([w.native_scores(logits[p],base,y,target,present,available,'cpu') for p in (2,3)])
        norms=({str(i):dict(center=0.,scale=.1,count=1) for i in fields},)*2
        return logits,base,y,target,present,available,fields,raw,norms
    def test_every_wide_bit_flip_and_precision_parity(self):
        f=self.native_fixture();observed,flipped,d=w.score_queries(*f,'cpu')
        self.assertEqual(d['target_bit_flips'],68);self.assertEqual(observed.shape,(3,2,4));self.assertTrue(np.isnan(observed[:,:,-1]).all())
        self.assertTrue(np.isfinite(flipped[:,:,0]).all());self.assertTrue(np.isnan(flipped[:,:,1:3]).all());self.assertFalse(d.get('test_permission',False))
        bad=list(f);bad[7]=f[7].copy();bad[7][0,0]=np.nextafter(bad[7][0,0],np.inf)
        with self.assertRaisesRegex(ValueError,'parity'):w.score_queries(*bad,'cpu')
    def test_replicated_shape_parity_checked_before_flip(self):
        f=self.native_fixture();original=w.native_scores;calls=[0]
        def changed(*a,**k):
            result=original(*a,**k);calls[0]+=1
            if calls[0]==3:result=result.copy();result[0]=np.nextafter(result[0],np.inf)
            return result
        with patch.object(w,'native_scores',changed):
            with self.assertRaisesRegex(ValueError,'parity'):w.score_queries(*f,'cpu')
    def test_geometry_forged_order_and_bank_precision(self):
        dtype=[('global_row','i8'),('field_code','i8'),('bit_offset','i8'),('available','?')];index=np.array([(0,1,0,True),(1,2,1,False)],dtype=dtype);positions=[[0],[1,2]];rows=np.array([0,1])
        w.geometry(index,index.copy(),positions,rows,3);saved=np.arange(12,dtype=np.float32).reshape(4,3);expanded=w.expand_logits(saved,index,positions)
        self.assertEqual(expanded.dtype,np.float32);self.assertTrue(np.array_equal(expanded[:,1,[1,2]],saved[:,1:3]));self.assertTrue(np.all(expanded[:,0,1:]==0))
        with self.assertRaises(ValueError):w.geometry(index[::-1],index,positions,rows,3)
        with self.assertRaises(ValueError):w.expand_logits(saved.astype(np.float64),index,positions)
        with self.assertRaises(ValueError):w.geometry(index,index,[[0],[1,1]],rows,3)
    def reports_fixture(self):
        dtype=[('global_row','i8'),('field_code','i8'),('capture','u1'),('outcome','u1'),('available','?'),('width','u1'),('marginal','f4')]
        ident=np.array([(r,f,r//2,r%2,True,1 if f==1 else 2,0) for r in range(4) for f in (1,2)],dtype=dtype)
        score=np.full((3,3,2,8),.2,np.float32);score[:,:,:,::2]=.1;flip=np.full_like(score,np.nan);flip[:,:,0,::2]=1.;flip[:,:,1,::2]=.3
        logits=np.zeros((3,4,8),np.float32)
        logits[:,0,::2]=np.where(ident['outcome'][::2],4.,-4.);logits[:,2,::2]=logits[:,0,::2]
        specs=[dict(positions_lsb=[0]),dict(positions_lsb=[1,2]),dict(positions_lsb=[3])];qualification={str(i):dict(qualified=True) for i in range(3)}
        cuts={str(s):{arm+'_'+mode:.5 for arm in w.ARMS for mode in ('full','metadata')} for s in w.SEEDS}
        return ident,score,flip,logits,('fit-a','fit-b'),qualification,specs,cuts
    def test_all_query_frame_blocks_false_binary_witness_and_empty_strata(self):
        args=self.reports_fixture()
        with patch.object(w,'ROWS',4):report,tasks=w.task_reports(*args)
        self.assertEqual(tasks,[1,3]);self.assertTrue(report['candidate_gate_passed']);self.assertFalse(report['test_permission'])
        r=report['arms']['P1S1'];self.assertEqual(r['declared_contexts_per_seed'],4);self.assertEqual(len(r['strata']),24)
        self.assertTrue(all(v['contexts']==0 and not v['passed'] for v in r['strata'] if v['task']==3))
        # A WIDE other field retains a metadata alarm after selected binary flip.
        args[1][:,:,1,1::2]=.9
        with patch.object(w,'ROWS',4):bad,_=w.task_reports(*args)
        self.assertFalse(bad['candidate_gate_passed'])
    def test_missing_context_support_is_retained(self):
        args=self.reports_fixture();args[0]['available'][0]=False;args[1][:,:,:,0]=np.nan;args[2][:,:,:,0]=np.nan
        with patch.object(w,'ROWS',4):report,_=w.task_reports(*args)
        self.assertFalse(report['candidate_gate_passed']);self.assertEqual(report['arms']['P1S1']['declared_contexts_per_seed'],4)
        self.assertTrue(any(v['unavailable_input'] for v in report['arms']['P1S1']['strata']))
    def test_forged_upstream_schema_sources_cutoffs_and_permissions(self):
        import copy
        import evaluate_calibration_003 as d
        class Guard:
            def check(self,*a,**k):pass
        bank=d.BANK;cal=w.EXPERIMENT/'calibration-finalize-attempt-1/CALIBRATION_FROZEN.json';audit=w.EXPERIMENT/'calibration-audit-attempt-1/AUDIT.json';ba=w.EXPERIMENT/'bank-audit-attempt-1/AUDIT.json'
        br=w.ROOT/'fake-bank-release.json';ar=w.ROOT/'fake-cal-audit-release.json';bar=w.ROOT/'fake-bank-audit-release.json';rr=w.ROOT/'fake-reference-release.json';fr=w.ROOT/'fake-finalize-release.json';bp=bank/'PHASE-123.json'
        identity=dict(method_sha256=d.METHOD_SHA,format_sha256=d.FORMAT_SHA,cache_manifest_sha256=d.CACHE_SHA)
        cuts={str(seed):dict(A=.5,**{arm+'_'+mode:.5 for arm in w.ARMS for mode in ('full','metadata')}) for seed in w.SEEDS}
        c=dict(identity,schema='calibration003-benign-frozen-v1',scope='BENIGN_CALIBRATION_ONLY',complete=True,windows=62387,test_permission=False,candidate_accepted=False,cutoffs=cuts)
        a=dict(identity,schema='independent-calibration-artifact-003-audit-v1',passed=True,complete=True,finalizer_result=str(cal),finalizer_result_sha256='h',calibration={str(seed):dict(channels=dict(A=dict(cutoff=.5),**{arm+mode:dict(cutoff=.5) for arm in w.ARMS for mode in ('full','metadata')})) for seed in w.SEEDS})
        provenance=[dict(checkpoint_path=str(p),checkpoint_sha256='h',config_path=str(p.parent/'config.json'),config_sha256='h',status_path=str(p.parent/'status.json'),status_sha256='h') for p in d.mandatory_models() if '/models/A/' not in str(p).replace(chr(92),'/')]
        b=dict(identity,schema='independent-bank-artifact-003-audit-v1',passed=True,complete=True,source_rows=w.ROWS,total_queries=w.QUERIES,total_target_bits=w.BITS,bank_directory=str(bank),bank_sha256='h',normalizers_sha256='h',reference_sha256='h',final_model_provenance=provenance)
        bf=dict(identity,source_hashes={},input_hashes={},review_receipts={},device='cpu')
        original=dict(passed=True,approved_phases=['003-bank'],method_sha256=d.METHOD_SHA,source_hashes={},input_hashes={},review_receipts={},device='cpu')
        mapping={str(cal):c,str(audit):a,str(ba):b,str(bank/'FROZEN.json'):bf,str(bank/'BANK.json'):{'complete':True},str(bank/'REFERENCE.json'):dict(release_sha256='h',normalizers_sha256='h'),str(br):original,str(ar):dict(passed=True,approved_phases=['003-calibration-audit'],method_sha256=d.METHOD_SHA,finalizer_result=str(cal),input_hashes={str(cal):'h'}),str(bar):dict(passed=True,approved_phases=['003-bank-audit'],method_sha256=d.METHOD_SHA),str(rr):dict(passed=True,approved_phases=['003-reference'],method_sha256=d.METHOD_SHA,input_hashes={str(bank/'BANK.json'):'h'}),str(audit.parent/'FROZEN.json'):dict(release_path=str(ar),release_sha256='h',bindings={}),str(ba.parent/'FROZEN.json'):dict(root_release=str(bar),root_release_sha256='h',bindings={}),str(bp):dict(result={'complete':True},release_sha256='h',freeze_sha256='h',pid=111),str(cal.with_name('FROZEN.json')):dict(release_path=str(fr),release_sha256='h'),str(cal.with_name('COMPLETE.json')):dict(schema='calibration003-finalization-complete-v1',complete=True,pid=111,files={'FROZEN.json':'h','CALIBRATION_FROZEN.json':'h'}),str(fr):dict(approved_phases=['003-calibration-finalize'])}
        inputs={p:'h' for p in mapping};inputs.update({str(p):'h' for p in (bank/'NORMALIZERS.json',d.CACHE,d.METHOD)})
        for rec in provenance:
            for key in ('checkpoint_path','config_path','status_path'):inputs[rec[key]]='h'
        release=dict(calibration_result=str(cal),calibration_audit_receipt=str(audit),bank_audit_receipt=str(ba),bank_release=str(br),calibration_audit_release=str(ar),bank_audit_release=str(bar),reference_release=str(rr),bank_phase_receipt=str(bp),terminal_workers=[111],device='cpu',input_hashes=inputs)
        import bank_003 as bank_module
        import finalize_calibration_003 as finalizer
        H='a'*64
        def replace_hash(value):
            if isinstance(value,dict):return {k:replace_hash(v) for k,v in value.items()}
            if isinstance(value,list):return [replace_hash(v) for v in value]
            return H if value=='h' else value
        mapping=replace_hash(mapping);release=replace_hash(release);c=mapping[str(cal)]
        allsources=set(bank_module.required_sources())|d.required_sources()|finalizer.required_sources()|{str(Path(w.__file__).with_name(n).resolve()) for n in ('audit_bank_003.py','test_audit_bank_003.py','audit_calibration_003.py','test_audit_calibration_003.py')}
        source_map=dict.fromkeys(allsources,H)
        contract={'BANK':'can-bank-source-acceptance-003-v1','BANK_AUDITOR':'independent-bank-auditor-source-review-003-v2','CALIBRATION_DRIVER':'can-calibration-driver-source-acceptance-003-v1','CALIBRATION_FINALIZER':'can-calibration-finalizer-source-acceptance-003-v1','CALIBRATION_AUDITOR':'can-calibration-auditor-source-acceptance-003-v1'}
        acceptance={label:w.ROOT/(label+'_SOURCE_ACCEPTANCE_003.json') for label in contract}
        for label,path in acceptance.items():mapping[str(path)]=dict(schema=contract[label],passed=True,source_hashes=source_map.copy())
        cp=w.ROOT/'fake-calibration-release.json';mapping[str(cp)]={}
        phases=[(br,'003-bank','BANK'),(rr,'003-reference','BANK'),(bar,'003-bank-audit','BANK_AUDITOR'),(ar,'003-calibration-audit','CALIBRATION_AUDITOR'),(cp,'003-calibration-chunk','CALIBRATION_DRIVER'),(fr,'003-calibration-finalize','CALIBRATION_FINALIZER')]
        schemas={kind:('can003-owned-fitting-bank-release-v1' if kind=='003-bank' else 'can003-owned-fitting-reference-release-v1' if kind=='003-reference' else 'fixture-'+kind+'-release-v1') for _,kind,_ in phases}
        for path,kind,label in phases:
            phase=mapping[str(path)];phase.update(schema=schemas[kind],passed=True,approved_phases=[kind],method_sha256=d.METHOD_SHA,format_sha256=d.FORMAT_SHA,cache_manifest_sha256=d.CACHE_SHA,device='cpu',source_hashes=source_map.copy(),review_receipts={str(acceptance[label]):H})
            phase.setdefault('input_hashes',{}).update({str(d.CACHE):d.CACHE_SHA,str(d.METHOD):d.METHOD_SHA})
        mapping[str(br)].pop('cache_manifest_sha256') # immutable actual bank has no top-level cache field
        mapping[str(ar)]['calibration_release']=str(cp);mapping[str(ar)]['input_hashes'][str(cp)]=H
        calroot=d.OUT;c.update(calibration_directory=str(calroot),calibration_release_sha256=H,calibration_freeze_sha256=H,calibration_owner_sha256=H)
        mapping[str(calroot/'FROZEN.json')]=dict(schema='calibration003-input-freeze-v1',chunk_rows=d.MAX_ROWS,hashes=w.merged_ledger(mapping[str(cp)]),method_sha256=d.METHOD_SHA,format_sha256=d.FORMAT_SHA)
        mapping[str(calroot/'OWNER.json')]=dict(schema='owned-calibration003-v1',experiment=str(w.EXPERIMENT),root_release_sha256=H,method_sha256=d.METHOD_SHA,format_sha256=d.FORMAT_SHA)
        mapping[str(fr)]['input_hashes'].update({str(calroot/'FROZEN.json'):H,str(calroot/'OWNER.json'):H})
        tp=w.ROOT/'fake-calibration-terminal.json';mapping[str(tp)]=dict(schema='calibration003-root-terminal-v1',complete=True,verified_dead=True,worker_pids=[111],calibration_directory=str(calroot),calibration_release_path=str(cp),calibration_release_sha256=H)
        mapping[str(fr)]['calibration_terminal_receipt']=str(tp);mapping[str(fr)]['input_hashes'][str(tp)]=H
        mapping[str(fr)]['review_receipts'].update(mapping[str(cp)]['review_receipts'])
        mapping[str(cal.with_name('FROZEN.json'))].update(schema='calibration003-finalizer-inputs-v1',bindings=w.merged_ledger(mapping[str(fr)]))
        for path,key in ((ba.parent/'FROZEN.json',bar),(audit.parent/'FROZEN.json',ar)):mapping[str(path)]['bindings']=w.merged_ledger(mapping[str(key)])
        mapping[str(bank/'FROZEN.json')].update({k:mapping[str(br)][k] for k in ('source_hashes','input_hashes','review_receipts','device')})
        release.update(source_hashes=source_map.copy(),review_receipts={str(p):H for p in acceptance.values()},upstream_release_schemas=schemas)
        release['input_hashes'].update({p:H for p in mapping});release['input_hashes'].update({str(d.CACHE):d.CACHE_SHA,str(d.METHOD):d.METHOD_SHA})
        for path,_,_ in phases:
            for p,h in w.merged_ledger(mapping[str(path)]).items():
                if p not in release['source_hashes'] and p not in release['review_receipts']:release['input_hashes'][p]=h
        fake_sha=lambda p,*a:d.CACHE_SHA if str(p)==str(d.CACHE) else d.METHOD_SHA if str(p)==str(d.METHOD) else H
        with patch.object(w,'read',side_effect=lambda p:mapping[str(p)]),patch.object(w,'sha',side_effect=fake_sha),patch.object(d,'require_parity'),patch.object(finalizer,'read',side_effect=lambda p:mapping[str(p)]),patch.object(finalizer,'sha',side_effect=fake_sha):

            self.assertEqual(w.prerequisites(release,Guard(),lambda p:False),c)
            for path,key,value in ((audit,'schema','SOURCE_ONLY'),(audit,'finalizer_result_sha256','wrong'),(cal,'test_permission',True),(br,'source_hashes',{'wrong':'source'}),(ba,'total_queries',1),(fr,'passed',False),(fr,'method_sha256','wrong'),(fr,'format_sha256','wrong'),(fr,'cache_manifest_sha256','wrong'),(fr,'device','cuda:0'),(cal.with_name('FROZEN.json'),'bindings',{}),(ba.parent/'FROZEN.json','bindings',{}),(audit.parent/'FROZEN.json','bindings',{})):
                old=mapping[str(path)][key];mapping[str(path)][key]=value
                with self.assertRaises(ValueError):w.prerequisites(release,Guard(),lambda p:False)
                mapping[str(path)][key]=old
            # Self-consistently altered finalizer maps still cannot omit its
            # mandatory SOURCE or a transitive calibration receipt.
            phase=mapping[str(fr)];own=str(Path(finalizer.__file__).resolve());prior=phase['source_hashes'].pop(own)
            frozen=mapping[str(cal.with_name('FROZEN.json'))];old_bindings=frozen['bindings'];frozen['bindings']=w.merged_ledger(phase)
            with self.assertRaises(ValueError):w.prerequisites(release,Guard(),lambda p:False)
            phase['source_hashes'][own]=prior;frozen['bindings']=old_bindings
            receipt_path=str(acceptance['CALIBRATION_FINALIZER']);old_schema=mapping[receipt_path]['schema'];mapping[receipt_path]['schema']='generic-passed-source'
            with self.assertRaises(ValueError):w.prerequisites(release,Guard(),lambda p:False)
            mapping[receipt_path]['schema']=old_schema
            omitted=str(acceptance['CALIBRATION_DRIVER']);prior=phase['review_receipts'].pop(omitted);frozen['bindings']=w.merged_ledger(phase)
            with self.assertRaises(ValueError):w.prerequisites(release,Guard(),lambda p:False)
            phase['review_receipts'][omitted]=prior;frozen['bindings']=old_bindings
            old=c['cutoffs']['42']['P1S1_full'];c['cutoffs']['42']['P1S1_full']=.2
            with self.assertRaises(ValueError):w.prerequisites(release,Guard(),lambda p:False)
            c['cutoffs']['42']['P1S1_full']=old
            with self.assertRaises(ValueError):w.prerequisites(release,Guard(),lambda p:True)
    def test_resource_source_and_no_permission_contract(self):
        self.assertLess(w.fixed_arrays(cache_bytes=10**6),2*1024**3)
        with self.assertRaises(ValueError):w.fixed_arrays(cache_bytes=2*1024**3)
        source=Path(w.__file__).read_text(encoding='utf-8-sig');tree=ast.parse(source)
        self.assertFalse(any('torch' in ast.unparse(n) or 'numpy' in ast.unparse(n) for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom))))
        self.assertNotIn('forward(',source);self.assertNotIn('infer_b',source);self.assertNotIn('allclose',source)
        with self.assertRaises(ValueError):w.execute(SimpleNamespace(out='relative',review='relative'))
if __name__=='__main__':unittest.main()
