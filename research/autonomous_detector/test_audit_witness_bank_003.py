"""Invented probability/bank metadata fixtures only, no corpus/model forward."""
import ast
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import audit_witness_bank_003 as a

class WitnessAuditFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):a.load_numpy()
    def scalar_s0(self,z,base,y,target,present,available,device,guard=lambda:None):
        np=a.np;out=np.full(len(z),np.nan,np.float64)
        for q in range(len(z)):
            p=np.flatnonzero(target[q])
            if not available[q] or not len(p) or not present[q,p].all():continue
            nll=lambda v,b:max(float(v) if not b else -float(v),0)+math.log1p(math.exp(-abs(float(v))))
            lc=-sum(nll(z[q,b],y[q,b]) for b in p);lm=-sum(nll(base[q,b],y[q,b]) for b in p);prior=.05*2.**(-len(p))
            out[q]=float(np.float32(max(0.,math.log(.95*math.exp(lm)+prior)-math.log(.95*math.exp(lc)+prior))))
        return out
    def query_fixture(self):
        np=a.np;n=2;logits=np.zeros((4,n,64),np.float32);logits[:,0,0]=2.;base=np.zeros((n,64),np.float32);y=np.zeros_like(base);target=np.zeros_like(base,bool);target[0,:2]=True;target[1,3]=True;present=np.ones_like(target);active=np.array([True,False]);fields=np.array([1,2],np.int64)
        raw=np.stack([self.scalar_s0(logits[m+2],base,y,target,present,active,'cpu') for m in (0,1)]);table={str(k):dict(center=0.,scale=.1,count=10) for k in (1,2)}
        return logits,base,y,target,present,active,fields,raw,(table,copy.deepcopy(table))
    def test_scalar_s1_s0_native_CPU_and_strict_ULP(self):
        np=a.np;z,base,y,target,present,active,fields,raw,tables=self.query_fixture()
        score=a.elementary(z[0],base,y,target,present,active);expected=math.log(.5)+math.log1p(math.exp(2))
        self.assertEqual(score[0],np.float32(expected));self.assertTrue(np.isnan(score[1]))
        actual=a.native_kernel(z[2],base,y,target,present,active,'cpu');self.assertAlmostEqual(actual[0],raw[0,0],places=6);self.assertTrue(np.isnan(actual[1]))
        a.raw_equal(actual,actual.copy());bad=actual.copy();bad[0]=float(np.nextafter(np.float32(bad[0]),np.float32(math.inf)))
        with self.assertRaises(ValueError):a.raw_equal(actual,bad)
    def test_ALL_wide_absent_flips_and_replicated_geometry_guard(self):
        np=a.np;args=self.query_fixture();observed,changed,diagnostic=a.rescore(*args,'cpu',kernel=self.scalar_s0)
        self.assertEqual(diagnostic['target_bit_flips'],3);self.assertEqual(len(diagnostic['sha256']),64);self.assertTrue(np.isnan(observed[:,:,1]).all());self.assertTrue(np.isnan(changed).all())
        again=a.rescore(*args,'cpu',kernel=self.scalar_s0);self.assertEqual(diagnostic,again[2])
        def bad_shape(*values):
            result=self.scalar_s0(*values)
            if len(values[0])==3:result[0]=np.nextafter(np.float32(result[0]),np.float32(math.inf))
            return result
        with self.assertRaisesRegex(ValueError,'EXACT'):a.rescore(*args,'cpu',kernel=bad_shape)
    def identity_fixture(self):
        np=a.np;q=8;identity=np.zeros(q,dtype=[('global_row','i8'),('field_code','i8'),('capture','u1'),('outcome','u1'),('available','?'),('width','u1'),('marginal','f4')])
        for row in range(4):
            for kind in range(2):
                i=row*2+kind;identity[i]=(row,kind+1,row//2,row%2 if kind==0 else 0,True,kind+1,0.)
        scores=np.zeros((3,3,2,q),np.float32);flips=np.full_like(scores,np.nan);flips[:,:,:,::2]=0;flips[:,:,0,::2]=2
        logits=np.zeros((3,4,q),np.float32)
        for row in range(4):logits[:,(0,2),row*2]=3 if row%2 else -3
        cuts={str(s):{arm+'_'+mode:1. for arm in a.ARMS for mode in ('full','metadata')} for s in a.SEEDS}
        return identity,scores,flips,logits,['fitA','fitB'],[1],cuts
    def test_wholeframe_wide_metadata_and_seed_intersection(self):
        args=self.identity_fixture()
        with patch.object(a,'QUERIES',8),patch.object(a,'ROWS',4):
            result=a.report_arms(*args);self.assertTrue(result['candidate_gate_passed']);self.assertEqual(result['arms']['P1S1']['common_tasks'],[1])
            changed=list(args);changed[1]=args[1].copy();changed[1][:,:,1,1::2]=2
            result=a.report_arms(*changed);self.assertFalse(result['candidate_gate_passed']);self.assertGreater(result['arms']['P1S1']['strata'][0]['predicate_failure_counts']['flipped_metadata_full_frame_below_cutoff'],0)
            changed=list(args);changed[3]=args[3].copy();changed[3][2]=0
            result=a.report_arms(*changed);self.assertFalse(result['candidate_gate_passed']);self.assertEqual(result['arms']['P1S1']['passing_tasks_by_seed']['44'],[])
    def test_strict_persisted_precision_absent_strata_and_forged_report(self):
        np=a.np;args=self.identity_fixture()
        with patch.object(a,'QUERIES',8),patch.object(a,'ROWS',4):
            changed=list(args);changed[5]=[1,3];result=a.report_arms(*changed);absent=[v for v in result['arms']['P1S1']['strata'] if v['task']==3];self.assertEqual(len(absent),12);self.assertTrue(all(v['full_mean_NLL'] is None and not v['passed'] for v in absent))
            changed=list(args);changed[2]=args[2].copy();changed[2][:,:,0,::2]=1.;changed[6]=copy.deepcopy(args[6])
            for s in a.SEEDS:changed[6][str(s)]['P1S1_full']=float(np.nextafter(np.float64(1),np.float64(0)))
            self.assertTrue(a.report_arms(*changed)['candidate_gate_passed'])
            for s in a.SEEDS:changed[6][str(s)]['P1S1_full']=1.
            self.assertFalse(a.report_arms(*changed)['candidate_gate_passed'])
            bad=copy.deepcopy(result);bad['candidate_gate_passed']=not bad['candidate_gate_passed']
            with self.assertRaises(ValueError):a.same(bad,result)
    def test_no_favorable_context_omission_wrong_source_or_invented_support(self):
        args=self.identity_fixture()
        with patch.object(a,'QUERIES',8),patch.object(a,'ROWS',4):
            changed=list(args);changed[0]=args[0][:-1]
            with self.assertRaises(ValueError):a.report_arms(*changed)
            changed=list(args);changed[0]=args[0].copy();changed[0]['global_row'][0]=99
            with self.assertRaises(ValueError):a.report_arms(*changed)
            changed[0]=args[0].copy();changed[0]['available'][0]=False
            with self.assertRaises(ValueError):a.report_arms(*changed)
    def test_tied_max_replacement_and_available_zero(self):
        np=a.np;v=np.array([2,2,0,np.nan],np.float32);rows=np.array([0,0,1,2]);selected=np.array([0,2,3]);flip=np.array([0,0,np.nan],np.float32)
        actual,absent,changed,no=a.replacements(v,rows,selected,flip,3);self.assertEqual(changed.tolist(),[2.,0.,0.]);self.assertEqual(no.tolist(),[False,False,True]);self.assertEqual(absent.tolist(),[False,False,True])
    def test_phase_fullmap_context_source_and_wrong_cutoff_lineage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);cache=root/'PREPARATION.json';cache.write_text('inventedcache');source=root/'source.py';source.write_text('inventedsource');phase=root/'phase.json'
            p=dict(schema='invented-fixed-schema',passed=True,approved_phases=['003-witness-bank'],method_sha256=a.METHOD_SHA,format_sha256=a.FORMAT_SHA,cache_manifest_sha256=a.CACHE_SHA,device='cpu',source_hashes={str(source):a.sha(source)},input_hashes={str(cache):a.CACHE_SHA},review_receipts={})
            # Hash-only fake cache demonstrates protocol identities, no real array.
            def hash_adapter(path,guard=lambda:None):return a.CACHE_SHA if Path(path)==cache else original_sha(path,guard)
            original_sha=a.sha
            with patch.object(a,'CACHE',cache),patch.object(a,'sha',side_effect=hash_adapter):
                def publish(value):phase.write_text(json.dumps(value));return dict(device='cpu',source_hashes=value['source_hashes'],input_hashes={**value['input_hashes'],str(phase):original_sha(phase)},review_receipts={},upstream_release_schemas={'003-witness-bank':'invented-fixed-schema'})
                r=publish(p);a.phase_closure(phase,'003-witness-bank',r,lambda:None,True)
                for key,value in [('passed',False),('method_sha256','wrong'),('format_sha256','wrong')]:
                    bad=dict(p,**{key:value});r=publish(bad)
                    with self.assertRaises(ValueError):a.phase_closure(phase,'003-witness-bank',r,lambda:None,True)
                r=publish(p);r['source_hashes']={}
                with self.assertRaises(ValueError):a.phase_closure(phase,'003-witness-bank',r,lambda:None,True)
                with self.assertRaises(ValueError):a.same({},a.merged(p),'Omitted original audit FROZEN')
    def test_source_import_scope_and_guard(self):
        tree=ast.parse(Path(a.__file__).read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom):self.assertNotIn(node.module,('evaluate_witness_bank_003','witness_gate_003','bank_003','reference_bank_003'))
            if isinstance(node,ast.Import):self.assertFalse(any(i.name in ('evaluate_witness_bank_003','witness_gate_003') for i in node.names))
        clock=[0.]
        with tempfile.TemporaryDirectory() as temporary,patch.object(a.time,'monotonic',side_effect=lambda:clock[0]):
            g=a.Guard(Path(temporary),lambda p:None,lambda p,**kw:None);g.check()
            with self.assertRaises(ValueError):g.check(a.LIMIT+1)
            clock[0]=7201
            with self.assertRaises(ValueError):g.check()
    def test_canonical_source_receipt_complete_dependency_binding(self):
        actual_source=Path(a.__file__).resolve();h=a.sha(actual_source)
        with tempfile.TemporaryDirectory() as temporary,patch.object(a,'ROOT',Path(temporary)):
            root=Path(temporary);receipt=root/'TINY_SOURCE_ACCEPTANCE_003.json';receipt.write_text(json.dumps(dict(schema='invented-source-schema',passed=True,source_hashes={str(actual_source):h})))
            phase=dict(source_hashes={str(actual_source):h},input_hashes={},review_receipts={str(receipt):a.sha(receipt)});rootmap=a.merged(phase)
            a.source_receipt(phase,receipt.name,'invented-source-schema',(actual_source.name,),rootmap,lambda:None)
            omitted=copy.deepcopy(phase);omitted['review_receipts']={}
            with self.assertRaises(ValueError):a.source_receipt(omitted,receipt.name,'invented-source-schema',(actual_source.name,),rootmap,lambda:None)
            changed=copy.deepcopy(phase);changed['source_hashes'][str(actual_source)]='0'*64
            with self.assertRaises(ValueError):a.source_receipt(changed,receipt.name,'invented-source-schema',(actual_source.name,),rootmap,lambda:None)
            with self.assertRaises(ValueError):a.source_receipt(phase,receipt.name,'unrelated-schema',(actual_source.name,),rootmap,lambda:None)
    def test_original_bank_release_and_final_PHASE_exact_context(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);bank=root/'bank';bank.mkdir();original=root/'original-bank-release.json';original.write_text('{"original":true}')
            manifest=dict(schema='can003-bank-v1',complete=True,source_rows=a.ROWS,total_queries=a.QUERIES,total_target_bits=a.BITS);(bank/'BANK.json').write_text(json.dumps(manifest));(bank/'FROZEN.json').write_text('{"immutable":true}')
            phase_path=bank/'PHASE-123.json';good=dict(result=manifest,release_sha256=a.sha(original),freeze_sha256=a.sha(bank/'FROZEN.json'),pid=23,wall_seconds=1.)
            phase_path.write_text(json.dumps(good));audit_phase=root/'original-bank-audit-release.json';audit_phase.write_text(json.dumps(dict(schema='can003-owned-bank-audit-release-v1',passed=True,approved_phases=['003-bank-audit'],method_sha256=a.METHOD_SHA,format_sha256=a.FORMAT_SHA,cache_manifest_sha256=a.CACHE_SHA,bank_phase_receipt=str(phase_path),input_hashes={str(p):a.sha(p) for p in (original,phase_path,bank/'BANK.json',bank/'FROZEN.json')})))
            audit=dict(bank_release_path=str(original),bank_release_sha256=a.sha(original),bank_sha256=a.sha(bank/'BANK.json'),bank_freeze_sha256=a.sha(bank/'FROZEN.json'))
            def publish(value):
                phase_path.write_text(json.dumps(value));inputs={str(p):a.sha(p) for p in (original,phase_path,bank/'BANK.json',bank/'FROZEN.json',audit_phase)};return dict(bank_release=str(original),bank_phase_receipt=str(phase_path),bank_audit_release=str(audit_phase),input_hashes=inputs,terminal_workers=[23,24]),inputs
            with patch.object(a,'BANK',bank):
                r,bound=publish(good);self.assertEqual(len(a.bank_completion_context(audit,r,bound,lambda:None)),5)
                for key,value in [('release_sha256','0'*64),('freeze_sha256','0'*64),('pid',999),('pid',24),('result',dict(complete=False,completed_range=[0,1])),('result',dict(complete=True))]:
                    r,bound=publish(dict(good,**{key:value}))
                    with self.assertRaises(ValueError):a.bank_completion_context(audit,r,bound,lambda:None)
                r,bound=publish(good);other=root/'self-consistently-rehashed-substitute-release.json';other.write_text('{"different_release":true}');r['bank_release']=str(other);r['input_hashes'][str(other)]=a.sha(other);bound[str(other)]=a.sha(other)
                with self.assertRaisesRegex(ValueError,'original release'):a.bank_completion_context(audit,r,bound,lambda:None)
                r,bound=publish(good);wrong=bank/'OTHER-123.json';wrong.write_text(phase_path.read_text());r['bank_phase_receipt']=str(wrong);r['input_hashes'][str(wrong)]=a.sha(wrong);bound[str(wrong)]=a.sha(wrong)
                with self.assertRaises(ValueError):a.bank_completion_context(audit,r,bound,lambda:None)
    def test_resealed_witness_cannot_forge_producer_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);phase=root/'producer-release.json';phase.write_text('{"original":true}')
            path=root/'WITNESS.json';freeze=dict(root_release_sha256=a.sha(phase));(root/'FROZEN.json').write_text(json.dumps(freeze))
            good=dict(root_release_sha256=a.sha(phase),frozen_sha256=a.sha(root/'FROZEN.json'),worker_pid=23,math_report='unchanged')
            def reseal(value):
                path.write_text(json.dumps(value));done=dict(pid=23,files={'WITNESS.json':a.sha(path),'FROZEN.json':a.sha(root/'FROZEN.json')});(root/'COMPLETE.json').write_text(json.dumps(done))
                # All rewritten public artifacts are consistently rebound; original anchors remain fixed.
                bound={str(p):a.sha(p) for p in (path,root/'FROZEN.json',root/'COMPLETE.json',phase)}
                self.assertEqual(done['files']['WITNESS.json'],bound[str(path)])
                return done
            done=reseal(good);a.producer_result_identity(good,freeze,done,phase,path,[23,24],lambda:None)
            for key,value in [('root_release_sha256','0'*64),('frozen_sha256','0'*64),('worker_pid',24),('worker_pid',True),('worker_pid',0),('worker_pid',23.)]:
                bad=dict(good,**{key:value});done=reseal(bad)
                with self.assertRaises(ValueError):a.producer_result_identity(bad,freeze,done,phase,path,[23,24],lambda:None)
            done=reseal(good)
            with self.assertRaises(ValueError):a.producer_result_identity(good,freeze,done,phase,path,[24],lambda:None)
            with self.assertRaises(ValueError):a.producer_result_identity(good,freeze,dict(done,pid=23.),phase,path,[23],lambda:None)
    def test_END_rechecks_selected_cache_and_own_FROZEN_via_phase_hook(self):
        for mutated in ('cache.npy','FROZEN.json'):
            with tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary)
                for n in ('root.json','bank.npy','cache.npy','release.json','FROZEN.json'):(root/n).write_bytes(b'invented initial artifact')
                inputs={str(root/'root.json'):a.sha(root/'root.json')};bank={str(root/'bank.npy'):a.sha(root/'bank.npy')};cache={str(root/'cache.npy'):a.sha(root/'cache.npy')};rh=a.sha(root/'release.json');fh=a.sha(root/'FROZEN.json')
                a.end_conservation(inputs,bank,cache,root/'release.json',rh,root/'FROZEN.json',fh,lambda:None)
                changed=[False]
                def guard():
                    if not changed[0]:(root/mutated).write_bytes(b'mutated after initial verification');changed[0]=True
                with self.assertRaisesRegex(ValueError,'selected-cache|FROZEN'):a.end_conservation(inputs,bank,cache,root/'release.json',rh,root/'FROZEN.json',fh,guard)

if __name__=='__main__':unittest.main()
