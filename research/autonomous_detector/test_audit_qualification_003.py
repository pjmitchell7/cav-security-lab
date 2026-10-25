"""Fast invented fixtures only; never read a qualification attempt or model."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import audit_qualification_003 as audit

class TeacherFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):audit.load_numpy()
    def test_independent_teacher_counts_disjoint_contexts_and_masks(self):
        np=audit.np;train,ti=audit.reconstruct('train');heldout,hi=audit.reconstruct('heldout')
        self.assertEqual(len(ti['target']),4096)
        self.assertEqual(set(ti['z'])&set(hi['z']),set())
        self.assertTrue(np.array_equal(ti['global_row'],np.arange(4096)))
        for route in (1,2):
            selected=ti['route']==route
            self.assertEqual(int(selected.sum()),2048)
            self.assertEqual(int((selected&(ti['c']==0)).sum()),32)
            self.assertEqual(int((selected&(ti['c']==1)).sum()),2016)
            self.assertEqual(int((selected&(ti['capture_code']==0)).sum()),1024)
        self.assertTrue(np.array_equal(train['current_bits'][:,0],ti['target']))
        self.assertTrue(np.all(train['history_id_codes'][ti['route']==1]==0))
        self.assertTrue(np.all(train['history_id_codes'][ti['route']==2]==[0,0,3]))
        observed,ones,base=audit.derive_counts(train)
        self.assertEqual(int(ones[1,0]),2016);self.assertEqual(int(ones[2,0]),32)
        self.assertEqual(int(observed[3,0]),2048);self.assertEqual(int(ones[3,0]),2016)
        self.assertEqual(base.dtype,np.float32);self.assertGreater(float(base[1,0]),4)
        self.assertLess(float(base[2,0]),-4)
        self.assertTrue(np.all(observed[0]==0));self.assertTrue(np.all(observed[1:,16:]==0))
    def freeze(self):
        tr,ti=audit.reconstruct('train');ho,hi=audit.reconstruct('heldout');o,n,b=audit.derive_counts(tr)
        return {'train_input_hashes':audit.hashes(tr),'train_identity_hashes':audit.hashes(ti),'heldout_input_hashes':audit.hashes(ho),'heldout_identity_hashes':audit.hashes(hi),'counts':audit.hashes(dict(observed=o,ones=n,base=b))}
    def test_frozen_types_validated_before_cast_and_hashes_match(self):
        frozen=self.freeze();audit.validate_typed_freeze(frozen)
        values,_=audit.reconstruct('train');audit.typed(values,frozen['train_input_hashes'])
        for mutation in ('dtype','shape','extra','hash'):
            bad=copy.deepcopy(frozen)
            if mutation=='dtype':bad['train_input_hashes']['history_bits']['dtype']='object'
            if mutation=='shape':bad['train_input_hashes']['history_bits']['shape']=[2**60]
            if mutation=='extra':bad['counts']['foreign']=bad['counts']['base']
            if mutation=='hash':bad['counts']['base']['sha256']='invalid'
            with self.assertRaises(ValueError):audit.validate_typed_freeze(bad)
        values['current_bits'][0,8]=1-values['current_bits'][0,8]
        with self.assertRaises(ValueError):audit.typed(values,frozen['train_input_hashes'])
    def test_independent_stable_gates_all_contexts_and_two_directions(self):
        np=audit.np;train,_=audit.reconstruct('train');_,identity=audit.reconstruct('heldout');_,_,base=audit.derive_counts(train)
        full=np.where(identity['target']>0,12.,-12.).astype(np.float32)
        metadata=base[identity['route'],0].copy()
        gate=audit.evaluate_gates(full,metadata,identity,base,'P1')
        self.assertTrue(gate['passed']);self.assertTrue(all(x['weighted_BCE_advantage'] for x in gate['routes']))
        full[0]=-full[0]
        self.assertFalse(audit.evaluate_gates(full,metadata,identity,base,'P1')['passed'])
        self.assertTrue(audit.evaluate_gates(metadata,metadata,identity,base,'P0')['passed'])
        bad=metadata.copy();bad[identity['c']==0]=np.where(identity['target'][identity['c']==0]>0,12.,-12.)
        self.assertFalse(audit.evaluate_gates(bad,metadata,identity,base,'P0')['passed'])
        with self.assertRaises(ValueError):audit.evaluate_gates(full.astype(np.float64),metadata,identity,base,'P1')
    def test_extreme_logits_finite_and_same_law_has_zero_flip_advantage(self):
        np=audit.np;tr,_=audit.reconstruct('train');_,hi=audit.reconstruct('heldout');_,_,base=audit.derive_counts(tr)
        m=base[hi['route'],0].copy();same=audit.evaluate_gates(m,m,hi,base,'P1')
        self.assertTrue(all(x['minimum_flip_minus_legal']==0 for x in same['routes']))
        extreme=np.where(hi['target']>0,10000,-10000).astype(np.float32)
        self.assertTrue(audit.evaluate_gates(extreme,m,hi,base,'P1')['passed'])
        extreme[0]=np.nan
        with self.assertRaises(ValueError):audit.evaluate_gates(extreme,m,hi,base,'P1')
    def test_mutations_change_only_prescribed_inputs_and_reports(self):
        np=audit.np;inputs,hi=audit.reconstruct('heldout')
        excluded=audit.mutation_inputs(inputs,'excluded')
        self.assertTrue(np.array_equal(excluded['current_bits'][:,0],1-inputs['current_bits'][:,0]))
        for row in (0,2048):self.assertTrue(excluded['history_present'][row,int(inputs['query_id'][row])-1])
        companion=audit.mutation_inputs(inputs,'companion')
        self.assertTrue(np.array_equal(companion['current_bits'][:,0],inputs['current_bits'][:,0]))
        full=np.zeros(4096,np.float32);meta=full.copy();changed=np.ones(4096,np.float32)
        report=audit.mutation_report(full,meta,full.copy(),meta.copy(),changed,hi)
        self.assertTrue(report['target_and_whole_own_history_invariant']);self.assertTrue(report['permitted_companion_changes_prediction'])
        changed[hi['route']==2]=0
        self.assertFalse(audit.mutation_report(full,meta,full,meta,changed,hi)['permitted_companion_changes_prediction'])

class ExecutionFixtures(unittest.TestCase):
    def test_checkpoint_history_permutations_and_Adam_steps_independently_checked(self):
        audit.load_numpy();np=audit.np
        history=[]
        for epoch in range(250):
            order=np.random.default_rng(42*1000003+epoch).permutation(4096).astype('<i8')
            history.append(dict(epoch=epoch+1,steps=8,mean_BCE=.5,permutation_sha256=hashlib.sha256(order.tobytes()).hexdigest()))
        initial=dict(seed=42,kind='P1',state={'buffer':'hash'})
        group=dict(lr=.001,weight_decay=.00001,betas=(.9,.999),eps=1e-8,amsgrad=False,params=[0])
        saved=dict(seed=42,kind='P1',epoch=250,optimizer_steps=2000,initial=initial['state'],history=history,permutation_hashes=[x['permutation_sha256'] for x in history],optimizer=dict(param_groups=[group],state={0:dict(step=2000.,exp_avg=np.zeros(1),exp_avg_sq=np.zeros(1))}))
        result=dict(seed=42,kind='P1',history=copy.deepcopy(history))
        model=SimpleNamespace(parameters=lambda:[SimpleNamespace(shape=(1,),dtype=np.dtype('float64'),numel=lambda:1)])
        class DummyTensor:pass
        torch=SimpleNamespace(Tensor=DummyTensor)
        answer=audit.validate_training(saved,result,initial,42,'P1',model,torch)
        self.assertEqual(answer['steps'],2000)
        for mutation in ('step','permutation','epoch','initial','moment_dtype'):
            bad=copy.deepcopy(saved)
            if mutation=='step':bad['optimizer']['state'][0]['step']=1999
            if mutation=='permutation':bad['permutation_hashes'][0]='wrong'
            if mutation=='epoch':bad['epoch']=249
            if mutation=='initial':bad['initial']={'wrong':'hash'}
            if mutation=='moment_dtype':bad['optimizer']['state'][0]['exp_avg']=np.zeros(1,dtype=np.float32)
            with self.assertRaises(ValueError):audit.validate_training(bad,result,initial,42,'P1',model,torch)
    def test_checkpoint_tensor_dtype_and_shape_rejected_before_load_cast(self):
        audit.load_numpy();np=audit.np
        class Tensor:
            def __init__(self,shape,dtype,device='cpu'):self.shape=shape;self.dtype=dtype;self.device=SimpleNamespace(type=device)
        torch=SimpleNamespace(Tensor=Tensor)
        expected={'head':Tensor((2,3),np.dtype('float32'))}
        audit.validate_model_state({'head':Tensor((2,3),np.dtype('float32'))},expected,torch)
        for changed in [Tensor((2,3),np.dtype('float64')),Tensor((3,2),np.dtype('float32')),Tensor((2,3),np.dtype('float32'),'cuda')]:
            with self.assertRaisesRegex(ValueError,'schema'):audit.validate_model_state({'head':changed},expected,torch)
        with self.assertRaises(ValueError):audit.validate_model_state({'foreign':expected['head']},expected,torch)
    def test_top_level_method_and_exact_qualification_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            source=Path(temporary);outcome=source/'QUALIFICATION.json';outcome.write_text('{"passed":true}')
            identity=audit.result_identity(source,outcome)
            self.assertEqual(identity,dict(method_sha256=audit.METHOD_SHA,qualification_directory=str(source),qualification_sha256=audit.sha(outcome)))
            tree=ast.parse(Path(audit.__file__).read_text())
            audit_function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='audit')
            self.assertTrue(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='result_identity' for n in ast.walk(audit_function)))
    def test_import_and_arithmetic_independence_ast(self):
        tree=ast.parse(Path(audit.__file__).read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom):self.assertNotIn(node.module,('qualify_learning_003','scoring_003','training_002'))
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):self.assertNotIn(node.func.attr,('backward','step'))
        top_imports=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom))]
        self.assertFalse(any(isinstance(n,ast.Import) and any(v.name in ('torch','numpy') for v in n.names) for n in top_imports))
    def test_guard_cheap_limits_coalesced_readonly_and_fresh_reservation(self):
        calls=[];clock=[0.]
        with tempfile.TemporaryDirectory() as temporary,patch.object(audit.time,'monotonic',side_effect=lambda:clock[0]):
            guard=audit.AuditGuard(Path(temporary),lambda p:calls.append('resources'),lambda p,**kw:calls.append(('budget',kw['planned_extra_bytes'])))
            guard();clock[0]=1;guard();clock[0]=5;guard();guard(10);guard(force=True)
            self.assertEqual(calls.count('resources'),5)
            self.assertEqual([x for x in calls if isinstance(x,tuple)],[('budget',0),('budget',0),('budget',10),('budget',0)])
            clock[0]=601
            with self.assertRaises(ValueError):guard()
            with self.assertRaises(ValueError):guard(-1)
    def test_terminal_root_proof_and_partial_scientific_failure_scope(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary);source=folder/'qualification-attempt-1';source.mkdir();original='a'*64
            (source/'FROZEN.json').write_text(json.dumps({'release_sha256':original}))
            result=source/'FAILURE.json';result.write_text(json.dumps({'schema':'learning-qualification-003-v1','complete':False,'execution_complete':True,'results':[{}]*6}))
            proof=folder/'terminal.json';identity=dict(schema='root-owned-qualification-terminal-003-v1',out=str(source),worker_pid=123,launcher_pid=456,token='b'*32,started_unix=1.,exit_code=0,verified_dead=True,outcome_path=str(result),outcome_sha256=audit.sha(result),root_phase_release_sha256=original)
            proof.write_text(json.dumps(identity));release=dict(qualification_terminal_receipt=str(proof),input_hashes={str(proof):audit.sha(proof),str(result):audit.sha(result)})
            self.assertEqual(audit.terminal(release,source,lambda pid:False)[0],result)
            for key,value in [('worker_pid',0),('launcher_pid',-1),('started_unix',float('nan')),('started_unix',float('inf')),('started_unix',-1)]:
                bad=dict(identity);bad[key]=value;proof.write_text(json.dumps(bad));release['input_hashes'][str(proof)]=audit.sha(proof)
                with self.assertRaises(ValueError):audit.terminal(release,source,lambda pid:False)
            proof.write_text(json.dumps(identity));release['input_hashes'][str(proof)]=audit.sha(proof)
            with self.assertRaises(ValueError):audit.terminal(release,source,lambda pid:pid==123)
            identity['out']='foreign';proof.write_text(json.dumps(identity));release['input_hashes'][str(proof)]=audit.sha(proof)
            with self.assertRaises(ValueError):audit.terminal(release,source,lambda pid:False)
            identity['out']=str(source);result.write_text(json.dumps({'complete':False,'passed':False}));identity['outcome_sha256']=audit.sha(result);proof.write_text(json.dumps(identity));release['input_hashes']={str(proof):audit.sha(proof),str(result):audit.sha(result)}
            with self.assertRaisesRegex(ValueError,'Incomplete/resource'):audit.terminal(release,source,lambda pid:False)
    def test_foreign_output_rejected_before_release_or_numerical_import(self):
        with tempfile.TemporaryDirectory() as temporary,patch.object(audit,'EXPERIMENT',Path(temporary)):
            out=Path(temporary)/'qualification-audit-attempt-1';out.mkdir();(out/'keep').write_text('untouched')
            with self.assertRaisesRegex(ValueError,'Fresh fixed'):audit.execute(SimpleNamespace(out=str(out),qualification=str(Path(temporary)/'qualification-attempt-1'),review='never-read'))
            self.assertEqual((out/'keep').read_text(),'untouched')
    def test_recursive_compare_does_not_accept_wrong_boolean_or_extra_fields(self):
        audit.compare({'passed':False,'v':1.}, {'passed':False,'v':1.+1e-12})
        with self.assertRaises(ValueError):audit.compare({'passed':0},{'passed':False})
        with self.assertRaises(ValueError):audit.compare({'v':1.,'extra':0},{'v':1.})

if __name__=='__main__':unittest.main()
