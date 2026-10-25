"""Source-reviewed invented learning qualification; NO ROAD/cache inputs.

Import is stdlib-only. Actual generation, Torch/model/optimizer work requires the
shared numerical lease and exact independent method/source/root phase release.
This fixture cannot certify detection accuracy or reuse its weights on ROAD.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_key]='2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback
from run_owned_audit import numerical_lease,resources
from resource_budget_003 import check_budget,EXPECTED_EXPERIMENT_ROOT

ROOT=Path(__file__).resolve().parents[2]/'outputs/detector-engineering/autonomous'
METHOD=ROOT/'EXPERIMENT_BRIEF_003_EFFECTIVE.json'
METHOD_SHA='f2943d0868a18de0e78f13cff93c5f5a18f9778875e5ba6afd0ef4ec5d5e4490'
EXPERIMENT=EXPECTED_EXPERIMENT_ROOT
LIMIT=32*1024**2
SEEDS=(42,43,44)
EPOCHS=250
BATCH=512
MARGIN=1e-6


def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(value):return hashlib.sha256(canonical(value)).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()


def generator_manifest():
    return dict(schema='invented-two-route-generator-003-v1',rows_per_partition=4096,
        enumeration='route1,2; Z0..63 ascending with even popcount train/odd heldout; C0,1; replicas1,63',
        route_teachers=['Y=C; currentbit8=C; no history','Y=1-C; currentbit8=0; only externalID3 bit0=C'],
        masks='currentDLC2/first16bits; targetbit0; aliasnone; tasktrue; externalDLC1/first8bits/age.01',
        nuisance='Z bitsLSBfirst in currentbits9..14',history='3slots; absent canonicalzero/codes0; no own-ID history',
        identities='partition globalrow0..4095; capture Z>>5; ordinal per capture under enumeration; heldout captures distinct',
        counts='training current snapshots ID1/2 plus present externalID3; Jeffreysfloat32; unknown/outsideDLC counts0')


def configuration_manifest():
    return dict(schema='qualification-config-003-v1',method_sha256=METHOD_SHA,seeds=list(SEEDS),order='seed thenP0,P1',
        epochs=EPOCHS,batch_rows=BATCH,steps_per_model=2000,optimizer='Adam',lr=.001,weight_decay=.00001,
        permutation='np.random.default_rng(seed*1000003+zero_based_epoch).permutation(4096); PCG64',
        modes='accepted metadata_modes(global_row,field_code,epoch);125presentations each modality',
        loss='mean stable bit0 BCE; one field per row; all4096 rows each epoch; no weighting',
        device='cpu',threads=2,deadline_seconds=600,attempt_output_bytes=LIMIT,working_array_limit_bytes=2*1024**3,
        positive_separation=MARGIN,final_epoch_only=True)


def generate(partition):
    import numpy as np
    if partition not in ('train','heldout'):raise ValueError('Exact partition required')
    records=[];ordinals=[0,0]
    for route in (1,2):
        for z in range(64):
            if z.bit_count()%2!=(partition=='heldout'):continue
            for c in (0,1):
                for replicate in range(1 if c==0 else 63):
                    capture=z>>5;records.append((route,z,c,replicate,capture,ordinals[capture]));ordinals[capture]+=1
    n=len(records)
    if n!=4096:raise ValueError('Generator population differs')
    r=np.asarray(records,np.int64);current=np.zeros((n,64),np.float32);target=np.zeros_like(current,bool);target[:,0]=True
    present=np.zeros((n,3),bool);hm=np.zeros((n,3,64),bool);hb=np.zeros((n,3,64),np.float32)
    hc=np.zeros((n,3),np.int64);ha=np.zeros((n,3),np.float64);hd=np.zeros((n,3),np.int64)
    route,z,c=r[:,0],r[:,1],r[:,2];y=np.where(route==1,c,1-c)
    current[:,0]=y;current[:,8]=np.where(route==1,c,0)
    current[:,9:15]=(z[:,None]>>np.arange(6))&1
    external=route==2;present[external,2]=True;hm[external,2,:8]=True;hb[external,2,0]=c[external]
    hc[external,2]=3;ha[external,2]=.01;hd[external,2]=1
    inputs=dict(query_id=route.copy(),field_codes=route.copy(),target_mask=target,alias_mask=np.zeros_like(target),
        current_bits=current,current_mask=np.tile(np.arange(64)<16,(n,1)),current_dlc=np.full(n,2,np.int64),
        history_bits=hb,history_masks=hm,history_id_codes=hc,history_age_seconds=ha,history_present=present,history_dlc=hd,
        task_qualified=np.ones(n,bool),metadata_only=np.zeros(n,bool))
    identities=dict(global_row=np.arange(n,dtype=np.int64),route=route,z=z,c=c,replicate=r[:,3],
        capture_code=r[:,4]+(2 if partition=='heldout' else 0),source_row=r[:,5],target=y.astype(np.float32))
    return inputs,identities


def training_counts(inputs):
    import numpy as np
    counts=np.zeros((4,64),np.int64);ones=np.zeros_like(counts)
    for code in (1,2):
        use=inputs['query_id']==code;counts[code,:16]=int(use.sum());ones[code,:16]=inputs['current_bits'][use,:16].sum(0,dtype=np.int64)
    present=inputs['history_present'][:,2];counts[3,:8]=int(present.sum());ones[3,:8]=inputs['history_bits'][present,2,:8].sum(0,dtype=np.int64)
    if counts[1,0]!=2048 or counts[2,0]!=2048 or ones[1,0]!=2016 or ones[2,0]!=32:
        raise ValueError('Prescribed training-only target counts differ')
    return counts,ones


def array_hashes(values):
    return {key:dict(shape=list(value.shape),dtype=str(value.dtype),sha256=hashlib.sha256(value.tobytes(order='C')).hexdigest()) for key,value in values.items()}


def required_sources():
    names=('qualify_learning_003.py','test_qualify_learning_003.py','network_002.py','network_003.py',
        'scoring_003.py','training_002.py','run_owned_audit.py','resource_budget_003.py',
        'test_resource_budget_003.py','test_network_002.py')
    return {str(Path(__file__).with_name(name).resolve()) for name in names}


def assert_no_serial_queue():
    if read(ROOT/'EXPERIMENT_LEDGER.json').get('owned_serial_queue') is not None:
        raise RuntimeError('Foreign or unreconciled owned serial queue blocks qualification')


def verify_conservation(release_path,initial_release_sha,frozen,train,ti,heldout,hi,counts,ones,base_array):
    if sha(release_path)!=initial_release_sha:raise ValueError('Initial immutable root release changed')
    actual=dict(train_input_hashes=array_hashes(train),train_identity_hashes=array_hashes(ti),
        heldout_input_hashes=array_hashes(heldout),heldout_identity_hashes=array_hashes(hi),
        counts=array_hashes(dict(observed=counts,ones=ones,base=base_array)))
    if any(actual[key]!=frozen[key] for key in actual):raise ValueError('Generated input/count/identity conservation failed')


def verify_release(path):
    release=read(path)
    if release.get('passed') is not True or 'qualify-learning-003' not in release.get('approved_phases',[]) or release.get('method_sha256')!=METHOD_SHA or sha(METHOD)!=METHOD_SHA:
        raise ValueError('Exact accepted003 qualification phase/method release required')
    if release.get('generator_sha256')!=digest(generator_manifest()) or release.get('config_sha256')!=digest(configuration_manifest()):
        raise ValueError('Immutable generator/config release binding required')
    required=required_sources()
    sources=release.get('source_hashes',{});receipts=release.get('review_receipts',{})
    acceptance=ROOT/'METHOD_ACCEPTANCE_003.json'
    source_acceptance=ROOT/'QUALIFICATION_SOURCE_ACCEPTANCE_003.json'
    if not required.issubset(sources) or str(acceptance) not in receipts or str(source_acceptance) not in receipts:
        raise ValueError('Exact independent method AND qualification source acceptance bindings required')
    merged={}
    for group in (sources,receipts,release.get('input_hashes',{})):
        for name,expected in group.items():
            if name in merged and merged[name]!=expected:raise ValueError('Conflicting release hash bindings')
            merged[name]=expected
    for name,expected in {**sources,**receipts}.items():
        if not Path(name).is_absolute() or sha(name)!=expected:raise ValueError('Released source/receipt changed: '+name)
    for name,expected in release.get('input_hashes',{}).items():
        if not Path(name).is_absolute() or sha(name)!=expected:raise ValueError('Released input changed: '+name)
    method_review=read(acceptance)
    if method_review.get('passed') is not True or method_review.get('method_sha256')!=METHOD_SHA:
        raise ValueError('Independent method receipt must accept exact effective method')
    source_review=read(source_acceptance)
    if source_review.get('passed') is not True or any(source_review.get('source_hashes',{}).get(name)!=sources[name] for name in required):
        raise ValueError('Independent qualification source receipt must pass and bind every exact required source/test')
    return release


class Guard:
    def __init__(self,out):self.out=out;self.started=time.monotonic();self.last=-float('inf');self.last_budget=None
    def check(self,reserve=0,force=False):
        if time.monotonic()-self.started>600:raise RuntimeError('600second whole qualification deadline; no truncated success')
        parent=self.out
        while not parent.exists():parent=parent.parent
        resource=resources(parent)
        if force or reserve or time.monotonic()-self.last>=5:
            self.last_budget=check_budget(EXPERIMENT,planned_extra_bytes=reserve);self.last=time.monotonic()
            size=sum(p.stat().st_size for p in self.out.rglob('*') if p.is_file()) if self.out.exists() else 0
            if size+reserve>LIMIT:raise RuntimeError('Qualification attempt32MiB output bound')
        return dict(resources=resource,budget=self.last_budget)


def publish_json(path,value,guard,replace_owned=False):
    encoded=json.dumps(value,indent=2,allow_nan=False).encode()+b'\n';guard.check(len(encoded),force=True)
    if path.exists() and not replace_owned:raise FileExistsError(path)
    temp=path.with_name(path.name+f'.tmp-{os.getpid()}')
    with temp.open('xb') as stream:stream.write(encoded);stream.flush();os.fsync(stream.fileno())
    os.replace(temp,path)


def save_checkpoint(path,value,torch,guard):
    import io
    buffer=io.BytesIO();torch.save(value,buffer);payload=buffer.getbuffer();guard.check(len(payload),force=True)
    if path.exists():raise FileExistsError(path)
    temp=path.with_name(path.name+f'.tmp-{os.getpid()}')
    with temp.open('xb') as stream:stream.write(payload);stream.flush();os.fsync(stream.fileno())
    os.replace(temp,path)


def finite_hooks(model,torch):
    def check(module,args,output):
        if isinstance(output,torch.Tensor) and not torch.isfinite(output).all().item():raise FloatingPointError('Nonfinite activation: '+type(module).__name__)
        if isinstance(output,dict):
            for key,value in output.items():
                if isinstance(value,torch.Tensor) and value.is_floating_point() and not torch.isfinite(value).all().item():raise FloatingPointError('Nonfinite output: '+key)
    return [module.register_forward_hook(check) for module in model.modules()]


def tensors(inputs,indices,torch):return {k:torch.as_tensor(v[indices],device='cpu') for k,v in inputs.items()}


def evaluate(model,inputs,torch,guard,metadata):
    import numpy as np
    values=[]
    with torch.no_grad():
        for lo in range(0,len(inputs['query_id']),BATCH):
            guard.check();args=tensors(inputs,slice(lo,lo+BATCH),torch)
            args['metadata_only']=torch.full_like(args['metadata_only'],metadata)
            result=model(**args)
            if not result['available'].all().item() or not torch.isfinite(result['logits']).all().item():raise ValueError('Dropped query/nonfinite heldout logits')
            values.append(result['logits'][:,0].numpy().copy())
    return np.concatenate(values)


def gate_predictions(full,metadata,identities,base,kind):
    import numpy as np
    from scoring_003 import elementary_bit_scores
    route=identities['route'];target=identities['target'];y=target.astype(bool)
    pc=-np.logaddexp(0.,np.where(y,-full.astype(np.float64),full.astype(np.float64)))
    mc=-np.logaddexp(0.,np.where(y,-metadata.astype(np.float64),metadata.astype(np.float64)))
    marginal=base[route,0].astype(np.float64);pm=-np.logaddexp(0.,np.where(y,-marginal,marginal))
    reports=[];passed=True
    for r in (1,2):
        use=route==r;rare=use&(identities['c']==0)
        bound=float(np.exp(-np.logaddexp(0.,abs(float(base[r,0]))-4)))
        rare_probability=np.exp(pc[rare]);bounded_ok=bool(np.all(rare_probability<=bound) and np.all(rare_probability<.5))
        positive=(np.exp(pc[use])>.5)&(np.exp(pc[use])>np.exp(pm[use])+MARGIN)&(np.exp(pc[use])>np.exp(mc[use])+MARGIN)
        bce_ok=bool((-pc[use]).mean()<(-mc[use]).mean()-MARGIN)
        field=np.zeros((int(use.sum()),64));field[:,0]=full[use]
        baseline=np.zeros_like(field);baseline[:,0]=marginal[use]
        truth=np.zeros_like(field);truth[:,0]=target[use]
        mask=np.zeros_like(field,bool);mask[:,0]=True
        legal=elementary_bit_scores(field,baseline,truth,mask,np.ones_like(mask),np.ones(len(field),bool))['score']
        truth[:,0]=1-truth[:,0]
        flipped=elementary_bit_scores(field,baseline,truth,mask,np.ones_like(mask),np.ones(len(field),bool))['score']
        contrast_ok=bool(np.all(flipped>legal+MARGIN))
        route_pass=bounded_ok if kind=='P0' else bool(np.all(positive) and bce_ok and contrast_ok)
        per=[]
        for c in (0,1):
            sel=use&(identities['c']==c)
            per.append(dict(c=c,count=int(sel.sum()),full_BCE=float((-pc[sel]).mean()),metadata_BCE=float((-mc[sel]).mean()),marginal_BCE=float((-pm[sel]).mean()),minimum_legal_probability=float(np.exp(pc[sel]).min())))
        reports.append(dict(route=r,passed=route_pass,derived_rare_probability_bound=bound,bounded_impossibility_respected=bounded_ok,
            all_context_probability_predicates=bool(positive.all()),weighted_full_BCE=float((-pc[use]).mean()),weighted_metadata_BCE=float((-mc[use]).mean()),weighted_marginal_BCE=float((-pm[use]).mean()),
            weighted_BCE_advantage=bce_ok,all_fixed_input_flip_scores_separated=contrast_ok,minimum_flip_minus_legal=float((flipped-legal).min()),per_outcome=per))
        passed &= route_pass
    return dict(passed=bool(passed),routes=reports)


def mutation_checks(model,inputs,original_full,original_meta,torch,guard):
    import numpy as np
    changed={k:v.copy() for k,v in inputs.items()};n=len(changed['query_id'])
    changed['current_bits'][:,0]=1-changed['current_bits'][:,0]
    for row,code in enumerate(changed['query_id']):
        slot=int(code)-1;changed['history_bits'][row,slot]=1;changed['history_masks'][row,slot]=True
        changed['history_id_codes'][row,slot]=code;changed['history_age_seconds'][row,slot]=.02
        changed['history_present'][row,slot]=True;changed['history_dlc'][row,slot]=8
    excluded=evaluate(model,changed,torch,guard,False)
    changed={k:v.copy() for k,v in inputs.items()};changed['current_bits'][:]=1-changed['current_bits'];changed['history_bits'][:]=1-changed['history_bits']
    meta=evaluate(model,changed,torch,guard,True)
    changed={k:v.copy() for k,v in inputs.items()}
    use=changed['query_id']==1;changed['current_bits'][use,8]=1-changed['current_bits'][use,8]
    changed['history_bits'][~use,2,0]=1-changed['history_bits'][~use,2,0]
    companion=evaluate(model,changed,torch,guard,False)
    changed_by_route={str(route):int(np.count_nonzero(np.abs(companion[inputs['query_id']==route].astype(np.float64)-original_full[inputs['query_id']==route])>MARGIN)) for route in (1,2)}
    summary=dict(target_and_whole_own_history_invariant=bool(np.array_equal(excluded,original_full)),
        metadata_payload_invariant=bool(np.array_equal(meta,original_meta)),
        permitted_companion_changes_prediction=all(value>0 for value in changed_by_route.values()),permitted_companion_changed_rows=changed_by_route,
        maximum_exclusion_difference=float(np.abs(excluded-original_full).max()),maximum_metadata_mutation_difference=float(np.abs(meta-original_meta).max()))
    return summary,dict(excluded_target_logits=excluded,metadata_payload_mutated_target_logits=meta,companion_flipped_target_logits=companion)


def execute(args):
    out=Path(args.out)
    if not out.is_absolute() or out.parent!=EXPERIMENT or not out.name.startswith('qualification-attempt-') or not out.name.removeprefix('qualification-attempt-').isdigit():raise ValueError('Fresh fixed003 qualification-attempt-N path required')
    created=False
    assert_no_serial_queue()
    with numerical_lease(ROOT,'qualify-learning-003',out=out):
        guard=Guard(out)
        try:
            assert_no_serial_queue()
            guard.check(force=True);initial_release_sha=sha(args.review);release=verify_release(args.review)
            if sha(args.review)!=initial_release_sha:raise ValueError('Root release changed during preflight')
            if out.exists():raise FileExistsError(out)
            # Only now may numerical dependencies, generator and CPU models load.
            import numpy as np
            import torch
            import platform
            from network_002 import ConditionNetwork,jeffreys_bit_logits
            from network_003 import UnboundedConditionNetwork
            from training_002 import seed_everything,metadata_modes
            torch.set_num_threads(2)
            train,ti=generate('train');heldout,hi=generate('heldout');counts,ones=training_counts(train)
            working=sum(v.nbytes for group in (train,ti,heldout,hi) for v in group.values())+256*1024**2
            if working>2*1024**3:raise RuntimeError('Qualification working arrays exceed2GiB')
            base=jeffreys_bit_logits(torch.as_tensor(ones),torch.as_tensor(counts));base_array=base.numpy().copy()
            out.mkdir(parents=True,exist_ok=False);created=True
            frozen=dict(schema='learning-input-freeze-003-v1',method_sha256=METHOD_SHA,generator=generator_manifest(),configuration=configuration_manifest(),
                generator_sha256=digest(generator_manifest()),config_sha256=digest(configuration_manifest()),release_path=str(Path(args.review).resolve()),release_sha256=initial_release_sha,
                train_input_hashes=array_hashes(train),train_identity_hashes=array_hashes(ti),heldout_input_hashes=array_hashes(heldout),heldout_identity_hashes=array_hashes(hi),
                counts=array_hashes(dict(observed=counts,ones=ones,base=base_array)),source_hashes=release['source_hashes'],working_array_planning_bytes=working)
            frozen['environment']=dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,device='cpu',threads=torch.get_num_threads())
            publish_json(out/'FROZEN.json',frozen,guard)
            frozen_sha=sha(out/'FROZEN.json')
            results=[];previous_initial=None;all_passed=True
            for seed in SEEDS:
                for kind,cls in (('P0',ConditionNetwork),('P1',UnboundedConditionNetwork)):
                    guard.check();seed_everything(seed);model=cls(base,torch.as_tensor(counts),2)
                    if any(p.device.type!='cpu' for p in model.parameters()):raise ValueError('CPU-only qualification')
                    initial=array_hashes({k:v.detach().numpy() for k,v in model.state_dict().items()})
                    if kind=='P0':previous_initial=initial
                    elif initial!=previous_initial:raise ValueError('Paired seed initialization differs')
                    name=f'{seed}-{kind}';publish_json(out/(name+'-INITIAL.json'),dict(seed=seed,kind=kind,state=initial),guard)
                    optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.00001);hooks=finite_hooks(model,torch)
                    history=[];permutations=[];start=time.monotonic()
                    for epoch in range(EPOCHS):
                        order=np.random.default_rng(seed*1000003+epoch).permutation(4096)
                        permutation_sha=hashlib.sha256(order.astype('<i8').tobytes()).hexdigest();permutations.append(permutation_sha)
                        epoch_loss=0.;steps=0
                        for lo in range(0,4096,BATCH):
                            guard.check();indices=order[lo:lo+BATCH];values=tensors(train,indices,torch)
                            values['metadata_only']=torch.as_tensor(metadata_modes(ti['global_row'][indices],train['field_codes'][indices],epoch))
                            optimizer.zero_grad(set_to_none=True);prediction=model(**values)
                            if not prediction['available'].all().item() or not torch.isfinite(prediction['logits']).all().item():raise ValueError('Nonfinite/dropped training query')
                            loss=torch.nn.functional.binary_cross_entropy_with_logits(prediction['logits'][:,0],torch.as_tensor(ti['target'][indices]))
                            if not torch.isfinite(loss).item():raise FloatingPointError('Nonfinite loss before optimizer')
                            loss.backward()
                            if any(p.grad is not None and not torch.isfinite(p.grad).all().item() for p in model.parameters()):raise FloatingPointError('Nonfinite gradient before optimizer')
                            optimizer.step()
                            if any(not torch.isfinite(p).all().item() for p in model.parameters()):raise FloatingPointError('Nonfinite parameters after optimizer')
                            epoch_loss+=float(loss.detach());steps+=1
                        if steps!=8:raise ValueError('Incomplete synthetic epoch')
                        history.append(dict(epoch=epoch+1,steps=steps,mean_BCE=epoch_loss/steps,permutation_sha256=permutation_sha))
                        if (epoch+1)%25==0:publish_json(out/(name+'-PROGRESS.json'),dict(completed_epochs=epoch+1,optimizer_steps=(epoch+1)*8,wall_seconds=time.monotonic()-start),guard,replace_owned=True)
                    if len(history)!=250:raise ValueError('No truncated qualification success')
                    save_checkpoint(out/(name+'-FINAL.pt'),dict(seed=seed,kind=kind,epoch=250,optimizer_steps=2000,model=model.state_dict(),optimizer=optimizer.state_dict(),history=history,
                        frozen_sha256=frozen_sha,initial=initial,permutation_hashes=permutations),torch,guard)
                    full=evaluate(model,heldout,torch,guard,False);meta=evaluate(model,heldout,torch,guard,True)
                    gate=gate_predictions(full,meta,hi,base_array,kind);mutations,mutation_logits=mutation_checks(model,heldout,full,meta,torch,guard)
                    passed=gate['passed'] and mutations['target_and_whole_own_history_invariant'] and mutations['metadata_payload_invariant']
                    if kind=='P1':passed &= mutations['permitted_companion_changes_prediction']
                    all_passed &= passed
                    logits_path=out/(name+'-HELDOUT.npz');guard.check(full.nbytes+meta.nbytes+sum(v.nbytes for v in hi.values())+sum(v.nbytes for v in mutation_logits.values())+16384,force=True)
                    with logits_path.open('xb') as stream:
                        np.savez_compressed(stream,full_target_logits=full,metadata_target_logits=meta,**hi,**mutation_logits);stream.flush();os.fsync(stream.fileno())
                    result=dict(seed=seed,kind=kind,passed=bool(passed),gate=gate,mutations=mutations,history=history,wall_seconds=time.monotonic()-start,
                        final_checkpoint_sha256=sha(out/(name+'-FINAL.pt')),heldout_sha256=sha(logits_path))
                    publish_json(out/(name+'-RESULT.json'),result,guard);results.append(result)
                    for hook in hooks:hook.remove()
                    del model,optimizer
            verify_release(args.review)
            if sha(out/'FROZEN.json')!=frozen_sha:raise ValueError('Initial generated-input freeze changed')
            verify_conservation(args.review,initial_release_sha,read(out/'FROZEN.json'),train,ti,heldout,hi,counts,ones,base_array)
            guard.check(force=True)
            receipt=dict(schema='learning-qualification-003-v1',complete=True,passed=bool(all_passed),results=results,source_hashes=release['source_hashes'],method_sha256=METHOD_SHA,
                frozen_sha256=frozen_sha,wall_seconds=time.monotonic()-guard.started,goal_complete=False,scope='Invented functional fixture only; no ROAD data or detector accuracy evidence')
            if all_passed:
                publish_json(out/'QUALIFICATION.json',receipt,guard)
            else:
                receipt.update(complete=False,execution_complete=True,reason='All six final models completed but at least one fixed scientific predicate failed; no qualification pass or corpus release')
                publish_json(out/'FAILURE.json',receipt,guard)
            return receipt
        except BaseException:
            if created:
                # Failure reporting uses the same resources/budget; no fake success
                # if even the failure receipt cannot be published within guards.
                error=dict(complete=False,passed=False,traceback=traceback.format_exc(),pid=os.getpid(),wall_seconds=time.monotonic()-guard.started)
                try:publish_json(out/'FAILURE.json',error,guard)
                except BaseException:
                    # Deadline has expired; bounded emergency diagnostic only.
                    payload=canonical(error)+b'\n'
                    if len(payload)<=65536:
                        resources(out);check_budget(EXPERIMENT,planned_extra_bytes=len(payload))
                        if sum(p.stat().st_size for p in out.rglob('*') if p.is_file())+len(payload)>LIMIT:raise RuntimeError('Cannot publish failure within32MiB attempt cap')
                        with (out/'FAILURE.json').open('xb') as stream:stream.write(payload);stream.flush();os.fsync(stream.fileno())
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--review',required=True);parser.add_argument('--out',required=True)
    value=execute(parser.parse_args());print(json.dumps(dict(complete=value['complete'],passed=value['passed'])))
