"""Independent invented-learning audit. Stdlib-only until an owned audit phase.

No ROAD paths, training, qualifier generator/gates or scoring helpers are used.
Accepted P0/P1 network classes ARE reused for CPU architecture replay.
"""
import os
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_name]='2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

ROOT=Path(__file__).resolve().parents[2]/'outputs/detector-engineering/autonomous'
EXPERIMENT=ROOT/'experiments/003-elementary-conditional-evidence'
METHOD=ROOT/'EXPERIMENT_BRIEF_003_EFFECTIVE.json'
METHOD_SHA='f2943d0868a18de0e78f13cff93c5f5a18f9778875e5ba6afd0ef4ec5d5e4490'
LIMIT=32*1024**2
SEEDS=(42,43,44)
np=None

def need(value,message):
    if not value:raise ValueError(message)

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def sha(path,guard=lambda:None):
    digest=hashlib.sha256();guard()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024**2),b''):digest.update(block);guard()
    return digest.hexdigest()

def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(value):return hashlib.sha256(canonical(value)).hexdigest()

def load_numpy():
    global np
    if np is None:
        import numpy
        np=numpy

def hashes(values):
    return {k:dict(shape=list(v.shape),dtype=str(v.dtype),sha256=hashlib.sha256(v.tobytes(order='C')).hexdigest()) for k,v in values.items()}

def compare(actual,expected,where='receipt'):
    if isinstance(expected,dict):
        need(type(actual) is dict and set(actual)==set(expected),'Fields differ '+where)
        for key,value in expected.items():compare(actual[key],value,where+'/'+key)
    elif isinstance(expected,list):
        need(type(actual) is list and len(actual)==len(expected),'List differs '+where)
        for i,(a,b) in enumerate(zip(actual,expected)):compare(a,b,where+'/'+str(i))
    elif isinstance(expected,float):need(type(actual) in (int,float) and math.isfinite(actual) and math.isclose(actual,expected,rel_tol=1e-11,abs_tol=1e-11),'Arithmetic differs '+where)
    else:need(type(actual) is type(expected) and actual==expected,'Value differs '+where)

def reconstruct(partition):
    """Independent explicit teacher: no call/import of qualifier generation."""
    need(partition in ('train','heldout'),'Unknown partition')
    records=[];ordinal={0:0,1:0};parity=0 if partition=='train' else 1
    for route in range(1,3):
        for z in range(64):
            if sum((z>>b)&1 for b in range(6))%2!=parity:continue
            for c in range(2):
                for repetition in range(1+62*c):
                    capture=z//32;records.append((route,z,c,repetition,capture,ordinal[capture]));ordinal[capture]+=1
    need(len(records)==4096,'Teacher population')
    n=4096
    inputs={
        'query_id':np.empty(n,np.int64),'field_codes':np.empty(n,np.int64),
        'target_mask':np.zeros((n,64),bool),'alias_mask':np.zeros((n,64),bool),
        'current_bits':np.zeros((n,64),np.float32),'current_mask':np.zeros((n,64),bool),'current_dlc':np.full(n,2,np.int64),
        'history_bits':np.zeros((n,3,64),np.float32),'history_masks':np.zeros((n,3,64),bool),
        'history_id_codes':np.zeros((n,3),np.int64),'history_age_seconds':np.zeros((n,3),np.float64),
        'history_present':np.zeros((n,3),bool),'history_dlc':np.zeros((n,3),np.int64),
        'task_qualified':np.ones(n,bool),'metadata_only':np.zeros(n,bool)}
    identities={key:np.empty(n,np.int64) for key in ('global_row','route','z','c','replicate','capture_code','source_row')}
    identities['target']=np.empty(n,np.float32)
    for row,(route,z,c,rep,capture,ordinal) in enumerate(records):
        y=c if route==1 else 1-c
        inputs['query_id'][row]=inputs['field_codes'][row]=route
        inputs['target_mask'][row,0]=True;inputs['current_mask'][row,:16]=True
        inputs['current_bits'][row,0]=y;inputs['current_bits'][row,8]=c if route==1 else 0
        for bit in range(6):inputs['current_bits'][row,9+bit]=(z>>bit)&1
        if route==2:
            inputs['history_bits'][row,2,0]=c;inputs['history_masks'][row,2,:8]=True
            inputs['history_id_codes'][row,2]=3;inputs['history_age_seconds'][row,2]=.01
            inputs['history_present'][row,2]=True;inputs['history_dlc'][row,2]=1
        for key,value in zip(('global_row','route','z','c','replicate','capture_code','source_row'),(row,route,z,c,rep,capture+(2 if partition=='heldout' else 0),ordinal)):identities[key][row]=value
        identities['target'][row]=y
    return inputs,identities

def derive_counts(inputs):
    observed=np.zeros((4,64),np.int64);ones=np.zeros((4,64),np.int64)
    for row in range(len(inputs['query_id'])):
        code=int(inputs['query_id'][row]);mask=inputs['current_mask'][row]
        observed[code]+=mask;ones[code]+=inputs['current_bits'][row].astype(np.int64)*mask
        for slot in range(3):
            if inputs['history_present'][row,slot]:
                code=int(inputs['history_id_codes'][row,slot]);mask=inputs['history_masks'][row,slot]
                observed[code]+=mask;ones[code]+=inputs['history_bits'][row,slot].astype(np.int64)*mask
    # Reproduce the declared frozen float32 Jeffreys buffer arithmetic.
    base=(np.log(ones.astype(np.float64)+.5)-np.log((observed-ones).astype(np.float64)+.5)).astype(np.float32)
    return observed,ones,base

def validate_typed_freeze(frozen):
    inputs={
        'query_id':([4096],'int64'),'field_codes':([4096],'int64'),
        'target_mask':([4096,64],'bool'),'alias_mask':([4096,64],'bool'),
        'current_bits':([4096,64],'float32'),'current_mask':([4096,64],'bool'),'current_dlc':([4096],'int64'),
        'history_bits':([4096,3,64],'float32'),'history_masks':([4096,3,64],'bool'),
        'history_id_codes':([4096,3],'int64'),'history_age_seconds':([4096,3],'float64'),
        'history_present':([4096,3],'bool'),'history_dlc':([4096,3],'int64'),
        'task_qualified':([4096],'bool'),'metadata_only':([4096],'bool')}
    identity={k:([4096],'int64') for k in ('global_row','route','z','c','replicate','capture_code','source_row')}
    identity['target']=([4096],'float32')
    for key,schema in [('train_input_hashes',inputs),('heldout_input_hashes',inputs),('train_identity_hashes',identity),('heldout_identity_hashes',identity),('counts',{'observed':([4,64],'int64'),'ones':([4,64],'int64'),'base':([4,64],'float32')})]:
        actual=frozen.get(key)
        need(type(actual) is dict and set(actual)==set(schema),'Frozen typed inventory differs '+key)
        for name,(shape,dtype) in schema.items():
            value=actual[name]
            need(type(value) is dict and set(value)=={'shape','dtype','sha256'} and value['shape']==shape and value['dtype']==dtype and isinstance(value['sha256'],str) and re.fullmatch('[0-9a-f]{64}',value['sha256']),'Forbidden frozen typed declaration '+name)

def typed(values,declarations):
    """Reject unknown keys/shapes/types before using any declared dtype."""
    need(type(declarations) is dict and set(values)==set(declarations),'Typed schema keys differ')
    result={}
    for key,value in values.items():
        spec=declarations[key]
        need(type(spec) is dict and set(spec)=={'shape','dtype','sha256'} and spec['shape']==list(value.shape),'Typed shape differs '+key)
        need(spec['dtype']==str(value.dtype) and isinstance(spec['sha256'],str) and re.fullmatch('[0-9a-f]{64}',spec['sha256']),'Forbidden typed dtype/hash '+key)
        result[key]=value.astype(np.dtype(spec['dtype']),copy=False)
    need(hashes(result)==declarations,'Independent teacher typed hashes differ')
    return result

def evaluate_gates(full,metadata,identity,base,kind):
    need(kind in ('P0','P1'),'Unknown predictor')
    need(full.dtype==np.float32 and metadata.dtype==np.float32 and full.shape==(4096,) and metadata.shape==(4096,) and np.isfinite(full).all() and np.isfinite(metadata).all(),'Saved target logit schema')
    route=identity['route'];y=identity['target'];sign=2*y.astype(np.float64)-1
    legal=-np.logaddexp(0.,-sign*full.astype(np.float64));meta=-np.logaddexp(0.,-sign*metadata.astype(np.float64));marginal=-np.logaddexp(0.,-sign*base[route,0].astype(np.float64))
    wrong=-np.logaddexp(0.,sign*full.astype(np.float64));wrong_m=-np.logaddexp(0.,sign*base[route,0].astype(np.float64))
    contradiction=np.maximum(0.,wrong_m-wrong)-np.maximum(0.,marginal-legal)
    reports=[]
    for r in (1,2):
        use=route==r;rare=use&(identity['c']==0)
        bound=float(math.exp(-math.log1p(math.exp(abs(float(base[r,0]))-4))))
        bounded=bool(np.all(np.exp(legal[rare])<=bound) and np.all(np.exp(legal[rare])<.5))
        positive=(np.exp(legal[use])>.5)&(np.exp(legal[use])>np.exp(marginal[use])+1e-6)&(np.exp(legal[use])>np.exp(meta[use])+1e-6)
        advantage=bool((-legal[use]).mean()<(-meta[use]).mean()-1e-6)
        separated=bool(np.all(contradiction[use]>1e-6))
        outcomes=[]
        for c in (0,1):
            selected=use&(identity['c']==c)
            outcomes.append(dict(c=c,count=int(selected.sum()),full_BCE=float((-legal[selected]).mean()),metadata_BCE=float((-meta[selected]).mean()),marginal_BCE=float((-marginal[selected]).mean()),minimum_legal_probability=float(np.exp(legal[selected]).min())))
        reports.append(dict(route=r,passed=bounded if kind=='P0' else bool(positive.all() and advantage and separated),derived_rare_probability_bound=bound,bounded_impossibility_respected=bounded,
            all_context_probability_predicates=bool(positive.all()),weighted_full_BCE=float((-legal[use]).mean()),weighted_metadata_BCE=float((-meta[use]).mean()),weighted_marginal_BCE=float((-marginal[use]).mean()),
            weighted_BCE_advantage=advantage,all_fixed_input_flip_scores_separated=separated,minimum_flip_minus_legal=float(contradiction[use].min()),per_outcome=outcomes))
    return dict(passed=all(x['passed'] for x in reports),routes=reports)

def mutation_inputs(inputs,which):
    changed={k:v.copy() for k,v in inputs.items()}
    if which=='excluded':
        changed['current_bits'][:,0]=1-changed['current_bits'][:,0]
        for row,code in enumerate(changed['query_id']):
            slot=int(code)-1
            changed['history_bits'][row,slot,:]=1;changed['history_masks'][row,slot,:]=True
            changed['history_id_codes'][row,slot]=int(code);changed['history_age_seconds'][row,slot]=.02
            changed['history_present'][row,slot]=True;changed['history_dlc'][row,slot]=8
    elif which=='metadata':
        changed['current_bits']=1-changed['current_bits'];changed['history_bits']=1-changed['history_bits']
    elif which=='companion':
        for row,code in enumerate(changed['query_id']):
            if code==1:changed['current_bits'][row,8]=1-changed['current_bits'][row,8]
            else:changed['history_bits'][row,2,0]=1-changed['history_bits'][row,2,0]
    else:raise ValueError('Unknown mutation')
    return changed

def mutation_report(full,metadata,excluded,mutated_meta,companion,identity):
    changes={str(route):int(np.count_nonzero(np.abs(companion[identity['route']==route].astype(np.float64)-full[identity['route']==route])>1e-6)) for route in (1,2)}
    return dict(target_and_whole_own_history_invariant=bool(np.array_equal(full,excluded)),metadata_payload_invariant=bool(np.array_equal(metadata,mutated_meta)),permitted_companion_changes_prediction=all(v>0 for v in changes.values()),permitted_companion_changed_rows=changes,
        maximum_exclusion_difference=float(np.abs(excluded-full).max()),maximum_metadata_mutation_difference=float(np.abs(mutated_meta-metadata).max()))

def forward(model,inputs,metadata,torch,guard):
    parts=[]
    with torch.no_grad():
        for lo in range(0,4096,512):
            guard();values={k:torch.from_numpy(v[lo:lo+512].copy()) for k,v in inputs.items()}
            values['metadata_only']=torch.full((512,),metadata,dtype=torch.bool)
            result=model(**values)
            need(result['available'].all().item() and torch.isfinite(result['logits']).all().item(),'Replay unavailable/nonfinite')
            need(result['logits'].device.type=='cpu','Replay must be CPU')
            parts.append(result['logits'][:,0].numpy().copy())
    return np.concatenate(parts)

def cpu_tree(value,torch):
    if isinstance(value,torch.Tensor):need(value.device.type=='cpu' and (not value.is_floating_point() or torch.isfinite(value).all().item()),'Non-CPU/nonfinite checkpoint tensor')
    elif isinstance(value,dict):
        for child in value.values():cpu_tree(child,torch)
    elif isinstance(value,(list,tuple)):
        for child in value:cpu_tree(child,torch)

def validate_model_state(actual,expected,torch):
    need(type(actual) is dict or hasattr(actual,'keys'),'Checkpoint model state mapping required')
    need(set(actual)==set(expected),'Checkpoint model state keys differ')
    for key,reference in expected.items():
        value=actual[key]
        need(isinstance(value,torch.Tensor) and value.shape==reference.shape and value.dtype==reference.dtype and value.device.type=='cpu','Checkpoint model tensor schema differs '+key)

def validate_training(saved,result,initial,seed,kind,model,torch):
    need(saved['seed']==result['seed']==seed and saved['kind']==result['kind']==kind and saved['epoch']==250 and saved['optimizer_steps']==2000,'Final model identity/steps')
    need(saved['initial']==initial['state'] and initial['seed']==seed and initial['kind']==kind,'Initialization provenance')
    compare(saved['history'],result['history'],'history')
    need(len(saved['history'])==250,'Full250 epochs required')
    permutations=[]
    for epoch,record in enumerate(saved['history']):
        order=np.random.Generator(np.random.PCG64(seed*1000003+epoch)).permutation(4096).astype('<i8')
        expected=hashlib.sha256(order.tobytes()).hexdigest();permutations.append(expected)
        need(record['epoch']==epoch+1 and record['steps']==8 and record['permutation_sha256']==expected and math.isfinite(record['mean_BCE']) and record['mean_BCE']>=0,'History/order mismatch')
    need(saved['permutation_hashes']==permutations,'Permutation ledger differs')
    cpu_tree(saved,torch)
    optimizer=saved['optimizer'];need(len(optimizer['param_groups'])==1,'One Adam parameter group')
    group=optimizer['param_groups'][0]
    need(group['lr']==.001 and group['weight_decay']==.00001 and tuple(group['betas'])==(.9,.999) and group['eps']==1e-8 and group['amsgrad'] is False,'Adam configuration differs')
    parameters=list(model.parameters());ids=group['params'];need(len(ids)==len(parameters) and len(set(ids))==len(ids),'Adam parameter identities')
    need(set(optimizer['state'])==set(ids),'Adam state inventory differs')
    for key,param in zip(ids,parameters):
        value=optimizer['state'][key]
        step=value['step']
        if isinstance(step,torch.Tensor):need(step.ndim==0 and step.numel()==1,'Adam step must be scalar')
        else:need(type(step) in (int,float),'Adam step must be scalar numeric')
        need(math.isfinite(float(step)) and float(step)==2000 and value['exp_avg'].shape==param.shape and value['exp_avg_sq'].shape==param.shape and value['exp_avg'].dtype==param.dtype and value['exp_avg_sq'].dtype==param.dtype,'Adam per-parameter step/shape/dtype')
    return dict(epochs=250,steps=2000,permutation_digest=digest(permutations),parameters=sum(p.numel() for p in parameters))

class AuditGuard:
    def __init__(self,out,resources,budget):self.out=out;self.resources=resources;self.budget=budget;self.started=time.monotonic();self.last=-math.inf
    def __call__(self,reserve=0,force=False):
        need(type(reserve) is int and reserve>=0,'Exact reservation required')
        need(time.monotonic()-self.started<=600,'600second audit deadline')
        self.resources(EXPERIMENT)
        if force or reserve or time.monotonic()-self.last>=5:
            self.budget(EXPERIMENT,planned_extra_bytes=reserve)
            size=sum(p.stat().st_size for p in self.out.rglob('*') if p.is_file()) if self.out.exists() else 0
            need(size+reserve<=LIMIT,'32MiB audit output limit');self.last=time.monotonic()

def terminal(release,source,process_live):
    proof_path=Path(release.get('qualification_terminal_receipt',''))
    need(proof_path.is_absolute() and str(proof_path) in release['input_hashes'] and sha(proof_path)==release['input_hashes'][str(proof_path)],'Root terminal receipt not bound')
    proof=read(proof_path)
    need(proof.get('schema')=='root-owned-qualification-terminal-003-v1' and proof.get('out')==str(source) and proof.get('verified_dead') is True and proof.get('exit_code')==0,'Exact root terminal outcome proof required')
    for key in ('worker_pid','launcher_pid'):need(type(proof.get(key)) is int and proof[key]>0 and not process_live(proof[key]),'Qualification worker/launcher remains live')
    need(isinstance(proof.get('token'),str) and re.fullmatch('[0-9a-f]{32}',proof['token']) and type(proof.get('started_unix')) in (int,float) and math.isfinite(proof['started_unix']) and proof['started_unix']>0,'Original owned worker identity missing')
    outcome=Path(proof.get('outcome_path',''))
    need(outcome.parent==source and outcome.name in ('QUALIFICATION.json','FAILURE.json') and release['input_hashes'].get(str(outcome))==proof.get('outcome_sha256')==sha(outcome),'Outcome proof not root bound')
    value=read(outcome)
    need(value.get('schema')=='learning-qualification-003-v1' and len(value.get('results',[]))==6 and (value.get('complete') is True or value.get('execution_complete') is True),'Incomplete/resource failure has no full six-model audit; preserve for separate partial-failure review')
    frozen=read(source/'FROZEN.json')
    need(proof.get('root_phase_release_sha256')==frozen['release_sha256'],'Root original phase identity differs')
    return outcome,value

def result_identity(source,outcome_path):
    return dict(method_sha256=METHOD_SHA,qualification_directory=str(source),qualification_sha256=sha(outcome_path))

def audit(source,release,guard):
    import torch
    from network_002 import ConditionNetwork
    from network_003 import UnboundedConditionNetwork
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);guard(force=True)
    frozen=read(source/'FROZEN.json');frozen_sha=sha(source/'FROZEN.json',guard)
    need(frozen['schema']=='learning-input-freeze-003-v1' and frozen['method_sha256']==METHOD_SHA,'Frozen method schema')
    original_release=Path(frozen['release_path']);need(release['input_hashes'].get(str(original_release))==frozen['release_sha256']==sha(original_release,guard),'Original qualification release binding')
    old=read(original_release)
    need(old.get('passed') is True and 'qualify-learning-003' in old.get('approved_phases',[]) and old['method_sha256']==METHOD_SHA,'Original qualification release invalid')
    need(frozen['source_hashes']==old['source_hashes'] and frozen['generator_sha256']==old['generator_sha256']==digest(frozen['generator']) and frozen['config_sha256']==old['config_sha256']==digest(frozen['configuration']),'Generator/config/source binding')
    config=frozen['configuration'];need(config['seeds']==list(SEEDS) and config['epochs']==250 and config['steps_per_model']==2000 and config['batch_rows']==512 and config['device']=='cpu' and config['threads']==2 and config['lr']==.001 and config['weight_decay']==.00001 and config['positive_separation']==1e-6,'Qualification configuration')
    for p,h in frozen['source_hashes'].items():need(release['source_hashes'].get(p)==h and sha(p,guard)==h,'Qualification source not root bound')
    validate_typed_freeze(frozen);guard(force=True)
    train,ti=reconstruct('train');heldout,hi=reconstruct('heldout')
    for values,key in ((train,'train_input_hashes'),(ti,'train_identity_hashes'),(heldout,'heldout_input_hashes'),(hi,'heldout_identity_hashes')):typed(values,frozen[key])
    observed,ones,base=derive_counts(train);typed(dict(observed=observed,ones=ones,base=base),frozen['counts'])
    need(observed[1,0]==2048 and ones[1,0]==2016 and ones[2,0]==32 and abs(float(base[1,0]))>4 and abs(float(base[2,0]))>4,'Rare-direction base barrier')
    records=[];initial_by_seed={}
    outcome=read(Path(read(release['qualification_terminal_receipt'])['outcome_path']))
    for seed in SEEDS:
        for kind,cls in (('P0',ConditionNetwork),('P1',UnboundedConditionNetwork)):
            guard(force=True);name=f'{seed}-{kind}';result=read(source/(name+'-RESULT.json'));initial=read(source/(name+'-INITIAL.json'))
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            model=cls(torch.from_numpy(base.copy()),torch.from_numpy(observed.copy()),2)
            fresh=hashes({k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
            need(fresh==initial['state'],'Seeded initialized state differs')
            if kind=='P0':initial_by_seed[seed]=fresh
            else:need(initial_by_seed[seed]==fresh,'Paired initialization mismatch')
            checkpoint=source/(name+'-FINAL.pt');need(result['final_checkpoint_sha256']==sha(checkpoint,guard),'Result checkpoint hash')
            guard(force=True);saved=torch.load(checkpoint,map_location='cpu',weights_only=False);guard(force=True)
            need(saved['frozen_sha256']==frozen_sha,'Checkpoint input freeze differs')
            training=validate_training(saved,result,initial,seed,kind,model,torch)
            validate_model_state(saved['model'],model.state_dict(),torch)
            model.load_state_dict(saved['model'],strict=True)
            need(np.array_equal(model.base_logits.detach().numpy(),base) and np.array_equal(model.fitting_counts.detach().numpy(),observed),'Checkpoint base/count buffers differ')
            archive=source/(name+'-HELDOUT.npz');need(result['heldout_sha256']==sha(archive,guard),'Result heldout hash')
            with np.load(archive,allow_pickle=False) as pack:logits={k:pack[k] for k in pack.files}
            required=set(hi)|{'full_target_logits','metadata_target_logits','excluded_target_logits','metadata_payload_mutated_target_logits','companion_flipped_target_logits'}
            need(set(logits)==required,'Heldout saved schema differs')
            for key,value in hi.items():need(logits[key].dtype==value.dtype and np.array_equal(logits[key],value),'Heldout identities differ')
            full=forward(model,heldout,False,torch,guard);meta=forward(model,heldout,True,torch,guard)
            replay={'full_target_logits':full,'metadata_target_logits':meta}
            for mutation,mode,key in (('excluded',False,'excluded_target_logits'),('metadata',True,'metadata_payload_mutated_target_logits'),('companion',False,'companion_flipped_target_logits')):
                replay[key]=forward(model,mutation_inputs(heldout,mutation),mode,torch,guard)
            for key,value in replay.items():need(logits[key].dtype==np.float32 and np.array_equal(logits[key],value),'CPU replay differs '+name+'/'+key)
            gate=evaluate_gates(full,meta,hi,base,kind);mutations=mutation_report(full,meta,replay['excluded_target_logits'],replay['metadata_payload_mutated_target_logits'],replay['companion_flipped_target_logits'],hi)
            compare(result['gate'],gate,'gate');compare(result['mutations'],mutations,'mutations')
            passed=gate['passed'] and mutations['target_and_whole_own_history_invariant'] and mutations['metadata_payload_invariant'] and (kind=='P0' or mutations['permitted_companion_changes_prediction'])
            need(result['passed'] is passed,'Per-model scientific verdict differs')
            need(result==outcome['results'][len(records)],'Outcome model result differs')
            records.append(dict(seed=seed,kind=kind,scientific_passed=passed,gate=gate,mutations=mutations,training=training,checkpoint_sha256=sha(checkpoint,guard),heldout_sha256=sha(archive,guard)))
            del model,saved,logits,replay
    passed=all(r['scientific_passed'] for r in records)
    need(outcome['passed'] is passed and outcome['frozen_sha256']==frozen_sha and outcome['source_hashes']==frozen['source_hashes'],'Overall qualification outcome differs')
    if passed:need(outcome['complete'] is True and not (source/'FAILURE.json').exists(),'Successful qualification cannot contain failure')
    else:need(outcome['complete'] is False and outcome.get('execution_complete') is True and not (source/'QUALIFICATION.json').exists(),'Scientific failed attempt cannot publish qualification success')
    return dict(schema='independent-learning-qualification-003-audit-v1',passed=True,complete=True,scientific_qualification_passed=passed,records=records,frozen_sha256=frozen_sha,goal_complete=False,
        **result_identity(source,Path(read(release['qualification_terminal_receipt'])['outcome_path'])),
        limits=['Accepted002/003 network classes reused for CPU architecture replay; not a fresh network implementation. Independent teacher/count/type/order/CE/score/gate and mutation construction; no qualifier generator/gates or scoring003 arithmetic called.',
          'No optimizer updates/retraining. Checkpoint Adam/history/order/step/source claims are conserved and independently checked; historical training BCE cannot be independently reconstructed without retraining.',
          'Invented functional fixture only: no ROAD arrays, generalization, detector gain, qualified decoder pipeline or deployment acceptance.'])

def execute(args):
    source=Path(args.qualification).resolve();out=Path(args.out).resolve();rp=Path(args.review).resolve()
    need(source.parent==EXPERIMENT and re.fullmatch('qualification-attempt-[0-9]+',source.name),'Fixed qualification source required')
    need(out.parent==EXPERIMENT and re.fullmatch('qualification-audit-attempt-[0-9]+',out.name) and not out.exists(),'Fresh fixed audit output required')
    release=read(rp);release_sha=sha(rp)
    need(release.get('passed') is True and 'qualification_audit' in release.get('approved_phases',[]) and release.get('method_sha256')==METHOD_SHA==sha(METHOD),'Exact audit method/phase release')
    required=[Path(__file__).resolve(),Path(__file__).with_name('test_audit_qualification_003.py').resolve()]+[Path(__file__).with_name(n).resolve() for n in ('network_002.py','network_003.py','run_owned_audit.py','resource_budget_003.py')]
    need(set(map(str,required))<=set(release.get('source_hashes',{})) and release.get('review_receipts'),'Independent source acceptance bindings required')
    acceptance=ROOT/'QUALIFICATION_AUDITOR_SOURCE_ACCEPTANCE_003.json'
    need(str(acceptance) in release['review_receipts'] and sha(acceptance)==release['review_receipts'][str(acceptance)],'Independent auditor source receipt not bound')
    accepted=read(acceptance)
    need(accepted.get('passed') is True and all(accepted.get('source_hashes',{}).get(str(p))==release['source_hashes'][str(p)] for p in required),'Exact accepted auditor sources differ')
    bindings={}
    for group in (release['source_hashes'],release['review_receipts'],release.get('input_hashes',{}),{str(METHOD):METHOD_SHA}):
        for path,value in group.items():need(path not in bindings or bindings[path]==value,'Conflicting audit bindings');bindings[path]=value
    mandatory=[source/'FROZEN.json']+[source/(f'{seed}-{kind}-{suffix}') for seed in SEEDS for kind in ('P0','P1') for suffix in ('RESULT.json','INITIAL.json','FINAL.pt','HELDOUT.npz')]
    for path in release.get('input_hashes',{}):
        value=Path(path)
        need(value.is_absolute() and value.is_relative_to(ROOT),'Foreign input root forbidden')
        need(not value.is_relative_to(ROOT/'experiments') or value.is_relative_to(EXPERIMENT),'Other experiment inputs forbidden')
        need(value.suffix in ('.json','.pt','.npz') and (value.suffix=='.json' or value.parent==source),'Only fixture checkpoints/logits and JSON metadata allowed')
    need(source.is_dir() and all(p.is_file() and str(p) in release.get('input_hashes',{}) for p in source.iterdir()),'Entire immutable fixture file inventory must be root bound')
    need(set(map(str,mandatory))<=set(release.get('input_hashes',{})),'All six immutable model artifacts required')
    from run_owned_audit import numerical_lease,process_live,resources
    from resource_budget_003 import check_budget
    terminal(release,source,process_live)
    need(read(ROOT/'EXPERIMENT_LEDGER.json').get('owned_serial_queue') is None,'Serial owner blocks audit')
    with numerical_lease(ROOT,'independent-learning-qualification-003-audit',out=out):
        guard=AuditGuard(out,resources,check_budget);guard(force=True);terminal(release,source,process_live)
        need(read(ROOT/'EXPERIMENT_LEDGER.json').get('owned_serial_queue') is None,'Serial owner changed inside audit lease')
        check_budget(EXPERIMENT,planned_extra_bytes=1024**2);out.mkdir()
        def write(name,value):
            encoded=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode();need(len(encoded)<=4*1024**2,'Receipt bound4MiB');guard(len(encoded),force=True)
            with (out/name).open('xb') as stream:stream.write(encoded);stream.flush();os.fsync(stream.fileno())
        try:
            for p,h in bindings.items():need(Path(p).is_absolute() and sha(p,guard)==h,'Released artifact changed '+p)
            write('FROZEN.json',dict(root_release=str(rp),root_release_sha256=release_sha,bindings=bindings))
            load_numpy();guard(force=True);result=audit(source,release,guard)
            for p,h in bindings.items():need(sha(p,guard)==h,'Audit source/input changed '+p)
            need(sha(rp,guard)==release_sha,'Audit release changed');terminal(release,source,process_live);guard(force=True)
            result.update(auditor_sha256=sha(__file__,guard),root_release_sha256=release_sha,wall_seconds=time.monotonic()-guard.started)
            write('AUDIT.json',result);return result
        except BaseException as error:
            # A deadline/resource denial cannot be relabeled as successful audit.
            try:write('FAILURE.json',dict(passed=False,complete=False,error=repr(error),preserve_attempt=True))
            except BaseException:pass
            raise

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--qualification',required=True);parser.add_argument('--out',required=True);parser.add_argument('--review',required=True)
    value=execute(parser.parse_args());print(json.dumps(dict(passed=value['passed'],scientific_qualification_passed=value['scientific_qualification_passed'])))
