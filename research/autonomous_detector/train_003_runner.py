"""Isolated owned P1-B pilot/formal trainer. Import is stdlib-only.

Uses unchanged002 b_training_loss and cache-global metadata parity. No A model,
data copy, model search, heldout scoring or phase dispatch is performed here.
Resume is unsupported in this version. Saved checkpoints are preserved evidence;
using an interrupted checkpoint needs a future independently reviewed runner.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_key]='2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import io
import hashlib
import json
from pathlib import Path
import time
import traceback
from run_owned_audit import numerical_lease,resources
from resource_budget_003 import check_budget,EXPECTED_EXPERIMENT_ROOT
from qualify_learning_003 import finite_hooks,assert_no_serial_queue,read,sha

ROOT=Path(__file__).resolve().parents[2]/'outputs/detector-engineering/autonomous'
EXPERIMENT=EXPECTED_EXPERIMENT_ROOT
METHOD=ROOT/'EXPERIMENT_BRIEF_003_EFFECTIVE.json'
METHOD_SHA='f2943d0868a18de0e78f13cff93c5f5a18f9778875e5ba6afd0ef4ec5d5e4490'
CACHE=ROOT/'experiments/002-change-and-conditional-evidence/preparation/PREPARATION.json'
CACHE_SHA='fdc12e9d6b5046a8340fafcc2851d2562b1abf248452b57bba2defb867e38884'
QUALIFICATION_SHA='c6edfe153aa2c07e6fd458a79b6d7c92a18bffae35707677c1166dde25a15f52'
EPOCHS=20
BATCH=256
PILOT_UPDATES=100


def source_paths():
    return {str(Path(__file__).with_name(name).resolve()) for name in ('train_003_runner.py','test_train_003_runner.py',
        'network_003.py','network_002.py','features_002.py','native_fields_002.py','decoder.py','training_002.py',
        'train_002_runner.py','resource_budget_002.py','resource_budget_003.py','run_owned_audit.py','qualify_learning_003.py',
        'test_network_002.py','test_resource_budget_003.py')}


def validate_paths(out,cache,seed,pilot,resume):
    out=Path(out);cache=Path(cache)
    for value in (out,cache):
        if not value.is_absolute() or '..' in value.parts or value.resolve()!=value:raise ValueError('Canonical absolute paths without redirection required')
    if seed not in (42,43,44) or pilot and seed!=42:raise ValueError('Only declared seeds; pilotseed42')
    if cache!=CACHE.resolve():raise ValueError('Reuse only exact002 accepted cache, read-only')
    expected=EXPERIMENT/('pilot-v1' if pilot else 'models')/'P1'/f'seed{seed}'
    if out!=expected.resolve():raise ValueError('Fixed003 P1 phase/seed output path required')
    if resume:raise ValueError('Resume is DISABLED in this source version; a separately reviewed implementation is required')
    return out,cache


def check_bound_files(bindings):
    for name,expected in bindings.items():
        path=Path(name)
        if not path.is_absolute() or path.resolve()!=path or sha(path)!=expected:raise ValueError('Bound source/input changed: '+name)


def verify_release(path,phase):
    release=read(path)
    if release.get('passed') is not True or phase not in release.get('approved_phases',[]):raise ValueError('Separate accepted003 phase release required')
    if release.get('method_sha256')!=METHOD_SHA or sha(METHOD)!=METHOD_SHA:raise ValueError('Exact003 method required')
    if release.get('device') not in ('cpu','cuda:0'):raise ValueError('Root release must select cpu orcuda:0 explicitly')
    groups=[release.get(k,{}) for k in ('source_hashes','review_receipts','input_hashes')];merged={}
    for group in groups:
        for name,expected in group.items():
            if name in merged and merged[name]!=expected:raise ValueError('Conflicting release bindings')
            merged[name]=expected
    if not source_paths().issubset(groups[0]):raise ValueError('Phase release omits required execution/test/helper source')
    check_bound_files(merged)
    if groups[2].get(str(CACHE.resolve()))!=CACHE_SHA or sha(CACHE)!=CACHE_SHA:raise ValueError('Exact immutable002 cache manifest binding required')
    acceptance=ROOT/'TRAINING_SOURCE_ACCEPTANCE_003.json';method_review=ROOT/'METHOD_ACCEPTANCE_003.json'
    for receipt in (acceptance,method_review):
        if str(receipt) not in groups[1]:raise ValueError('Independent exact method/training source receipt required')
        reviewed=read(receipt)
        if reviewed.get('passed') is not True:raise ValueError('Independent acceptance must pass')
        if receipt==acceptance and any(reviewed.get('source_hashes',{}).get(name)!=groups[0][name] for name in source_paths()):raise ValueError('Source acceptance omits exact execution/test versions')
        if receipt==method_review and reviewed.get('method_sha256')!=METHOD_SHA:raise ValueError('Method acceptance differs')
    audit=EXPERIMENT/'qualification-audit-attempt-1/AUDIT.json'
    if release.get('qualification_audit_receipt')!=str(audit) or str(audit) not in groups[2]:raise ValueError('Root release must bind actual independent qualification replay audit')
    observed=read(audit)
    if observed.get('schema')!='independent-learning-qualification-003-audit-v1' or observed.get('passed') is not True or observed.get('complete') is not True or observed.get('scientific_qualification_passed') is not True or observed.get('method_sha256')!=METHOD_SHA or observed.get('qualification_directory')!=str(EXPERIMENT/'qualification-attempt-1'):raise ValueError('Actual independent synthetic qualification audit and science must pass')
    qualification=EXPERIMENT/'qualification-attempt-1/QUALIFICATION.json'
    if groups[2].get(str(qualification))!=QUALIFICATION_SHA or observed.get('qualification_sha256')!=QUALIFICATION_SHA:raise ValueError('Replay audit must bind exact actual qualification receipt')
    actual=read(qualification)
    if actual.get('passed') is not True or actual.get('complete') is not True or actual.get('method_sha256')!=METHOD_SHA:raise ValueError('Complete passed invented qualification required')
    return release


def verify_pilot(release):
    decision_path=EXPERIMENT/'PILOT_DECISION_003.json'
    inputs=release.get('input_hashes',{})
    if inputs.get(str(decision_path))!=sha(decision_path):raise ValueError('Formal release must bind accepted actual pilot resource decision')
    decision=read(decision_path)
    if decision.get('passed') is not True or decision.get('method_sha256')!=METHOD_SHA or decision.get('cache_manifest_sha256')!=CACHE_SHA:raise ValueError('Accepted actual resource pilot required')
    evidence=decision.get('evidence_hashes',{});reviews=decision.get('independent_review_receipts',{})
    if not reviews:raise ValueError('Independent pilot resource review required')
    if any(name in reviews and reviews[name]!=value for name,value in evidence.items()):raise ValueError('Conflicting pilot evidence/review hashes')
    check_bound_files({**evidence,**reviews})
    for name in source_paths():
        if decision.get('source_hashes',{}).get(name)!=release['source_hashes'][name]:raise ValueError('Pilot/formal numerical source differs')
    folder=EXPERIMENT/'pilot-v1/P1/seed42'
    for name in ('status.json','config.json','checkpoint.pt'):
        path=folder/name
        if evidence.get(str(path))!=sha(path):raise ValueError('Pilot decision lacks actual P1 pilot binding')
    status=read(folder/'status.json');config=read(folder/'config.json')
    if status.get('status')!='complete' or status.get('pilot_updates')!=100 or status.get('formal_model') is not False or config.get('pilot_steps')!=100 or config.get('seed')!=42 or config.get('cache_manifest_sha256')!=CACHE_SHA:raise ValueError('Exactly100 fresh P1 pilot updates required')
    if status.get('config_sha256')!=sha(folder/'config.json') or status.get('checkpoint_sha256')!=sha(folder/'checkpoint.pt'):raise ValueError('Pilot status evidence differs')
    if status.get('phase')!='003-pilot' or status.get('seed')!=42 or status.get('kind')!='P1' or config.get('epochs')!=0 or config.get('kind')!='P1' or config.get('channel')!='B' or config.get('batch_rows')!=256 or config.get('device')!=release['device'] or any(config.get('source_hashes',{}).get(name)!=release['source_hashes'][name] for name in source_paths()):
        raise ValueError('Actual pilot configuration/source/device differs')
    profile_path=Path(decision.get('profile_path',''))
    if not profile_path.is_absolute() or not profile_path.is_relative_to(EXPERIMENT) or evidence.get(str(profile_path))!=sha(profile_path):raise ValueError('Actual full source-to-score persisted-byte profile required')
    profile=read(profile_path)
    if profile.get('complete') is not True or profile.get('planning_passed') is not True:raise ValueError('Pilot resource profile must pass before formal training')
    if profile.get('device')!=release['device'] or profile.get('method_sha256')!=METHOD_SHA or profile.get('cache_manifest_sha256')!=CACHE_SHA or any(profile.get('source_hashes',{}).get(name)!=release['source_hashes'][name] for name in source_paths()):
        raise ValueError('Pilot profile must bind exact method/cache/execution sources')
    for name in reviews:
        independent=read(name)
        if independent.get('device')!=release['device'] or independent.get('passed') is not True or independent.get('method_sha256')!=METHOD_SHA or independent.get('cache_manifest_sha256')!=CACHE_SHA or independent.get('profile_path')!=str(profile_path) or independent.get('profile_sha256')!=sha(profile_path) or any(independent.get('source_hashes',{}).get(source)!=release['source_hashes'][source] for source in source_paths()):
            raise ValueError('Every independent resource review must pass and bind exact method/cache/profile/source identities')
    return decision


class Guard:
    def __init__(self,out):self.out=out;self.started=time.monotonic();self.last=-float('inf');self.budget=None
    def check(self,reserve=0,force=False):
        if time.monotonic()-self.started>7200:raise RuntimeError('7200second owned training phase deadline')
        parent=self.out
        while not parent.exists():parent=parent.parent
        result=resources(parent)
        if force or reserve or time.monotonic()-self.last>=5:
            self.budget=check_budget(EXPERIMENT,planned_extra_bytes=reserve);self.last=time.monotonic()
        return dict(resources=result,cumulative_budget=self.budget)


def json_write(path,value,guard,replace=False):
    payload=json.dumps(value,indent=2,allow_nan=False).encode()+b'\n';guard.check(len(payload),force=True)
    if path.exists() and not replace:raise FileExistsError(path)
    temporary=path.with_name(path.name+f'.tmp-{os.getpid()}-{time.time_ns()}')
    with temporary.open('xb') as stream:stream.write(payload);stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)


def checkpoint_write(path,value,torch,guard):
    # Reserve conservative serialization headroom before allocating the buffer.
    guard.check(16*1024**2,force=True);buffer=io.BytesIO();torch.save(value,buffer)
    data=buffer.getbuffer();guard.check(len(data),force=True)
    temporary=path.with_name(path.name+f'.tmp-{os.getpid()}-{time.time_ns()}')
    with temporary.open('xb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)


def training_config(args,release,release_sha,field_count,parameters):
    return dict(schema='can-P1-training-003-v1',kind='P1',channel='B',seed=args.seed,epochs=0 if args.pilot else EPOCHS,
        pilot_steps=PILOT_UPDATES if args.pilot else 0,batch_rows=BATCH,method_sha256=METHOD_SHA,
        cache_manifest=str(CACHE.resolve()),cache_manifest_sha256=CACHE_SHA,field_count=field_count,vocab_size=106,
        source_hashes=release['source_hashes'],release_path=str(Path(args.review).resolve()),release_sha256=release_sha,
        device=release['device'],parameters=parameters,optimizer=dict(name='Adam',lr=.001,weight_decay=.00001),
        mode_identity="Unchanged002 b_training_loss: packed['global_row'] cache-global identity; metadata_modes(global_row,field_code,epoch)",
        model_filename='checkpoint.pt',pilot_weights_are_not_formal=bool(args.pilot),resume_supported=False)


def ensure_finite_training(model,result,torch):
    loss=result.get('loss')
    if loss is not None and not torch.isfinite(loss).item():raise FloatingPointError('Nonfinite loss before backward')
    return loss


def checked_model_class(torch):
    """Numerical gate only; inherited architecture/init/state keys unchanged.

    The accepted loss calls forward_queries directly, bypassing outer nn.Module
    hooks. Check ALL64 final logits before it can mask non-target positions.
    """
    from network_003 import UnboundedConditionNetwork
    class CheckedP1Network(UnboundedConditionNetwork):
        def forward_queries(self,*args,**kwargs):
            result=super().forward_queries(*args,**kwargs)
            if not torch.isfinite(result['logits']).all().item():raise FloatingPointError('Nonfinite all-bit query logits before masked BCE')
            return result
    return CheckedP1Network


def optimizer_update(model,optimizer,result,torch):
    loss=ensure_finite_training(model,result,torch)
    if loss is None:return False
    loss.backward()
    if any(p.grad is not None and not torch.isfinite(p.grad).all().item() for p in model.parameters()):raise FloatingPointError('Nonfinite gradients before optimizer')
    optimizer.step()
    if any(not torch.isfinite(p).all().item() for p in model.parameters()):raise FloatingPointError('Nonfinite parameters after optimizer')
    return True


def verify_model_buffers(model,expected_base,expected_counts,torch):
    if not torch.equal(model.base_logits.detach().cpu(),expected_base.cpu()) or not torch.equal(model.fitting_counts.detach().cpu(),torch.as_tensor(expected_counts)):
        raise ValueError('Fixed full-fitting Jeffreys/count buffers changed')


def run(args):
    out,manifest=validate_paths(args.out,args.cache,args.seed,args.pilot,args.resume);owned=False
    assert_no_serial_queue()
    with numerical_lease(ROOT,'003-pilot' if args.pilot else '003-train',out=out):
        guard=Guard(out)
        try:
            assert_no_serial_queue();guard.check(force=True)
            initial_release_sha=sha(args.review);phase='003-pilot' if args.pilot else '003-train'
            release=verify_release(args.review,phase)
            from train_002_runner import verify_cache_binding
            verify_cache_binding(manifest,release)
            if not args.pilot:verify_pilot(release)
            if sha(args.review)!=initial_release_sha:raise ValueError('Initial release changed during preflight')
            if out.exists():raise FileExistsError(out)
            import numpy as np
            import torch
            from features_002 import PackedDataset
            from network_002 import jeffreys_bit_logits
            from training_002 import seed_everything,b_training_loss,query_pairs
            guard.check();seed_everything(args.seed);dataset=PackedDataset(manifest,verify=True)
            if dataset.rows!=174602 or len(dataset.vocab)!=106:raise ValueError('Fixed selected fitting population required')
            packed_cache_bytes=sum(array.nbytes for shard in dataset._arrays for array in shard.values())
            if packed_cache_bytes>1024**3:raise RuntimeError('Reused packed cache exceeds1GiB; no copy allowed')
            device=torch.device(release['device'])
            if device.type=='cuda':
                if not torch.cuda.is_available():raise RuntimeError('Released CUDA0 unavailable; no silent device substitution')
                torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats(0)
            counts=dataset.counts['b_observed'];ones=dataset.counts['b_ones']
            base=jeffreys_bit_logits(torch.as_tensor(ones.copy()),torch.as_tensor(counts.copy()))
            model=checked_model_class(torch)(base,torch.as_tensor(counts.copy()),dataset.layout.width).to(device)
            optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=1e-5)
            config=training_config(args,release,initial_release_sha,dataset.layout.width,sum(p.numel() for p in model.parameters()))
            first=updates=0;history=[]
            out.mkdir(parents=True,exist_ok=False);owned=True;json_write(out/'config.json',config,guard)
            config_sha=sha(out/'config.json');hooks=finite_hooks(model,torch)
            verify_model_buffers(model,base,counts,torch)
            if any(not torch.isfinite(p).all().item() for p in model.parameters()):raise FloatingPointError('Nonfinite initial/resumed parameters')
            json_write(out/f'launch-{time.time_ns()}.json',dict(pid=os.getpid(),phase=phase,first_epoch=first,resources=guard.check(),packed_cache_bytes=packed_cache_bytes),guard)
            model.train();pilot_done=False
            for epoch in range(first,EPOCHS):
                order=np.random.default_rng(args.seed*1000003+epoch).permutation(dataset.rows)
                permutation_sha=hashlib.sha256(order.astype('<i8').tobytes()).hexdigest()
                started=time.monotonic();epoch_updates=eligible=fields=bits=batches=processed_rows=0;weighted_loss=0.;feature_seconds=step_seconds=0.
                for lo in range(0,dataset.rows,BATCH):
                    guard.check();tick=time.perf_counter();packed=dataset.batch(order[lo:lo+BATCH])
                    query_rows,_=query_pairs(packed,dataset.layout,dataset.qualification)
                    plan=sum(v.nbytes for v in packed.values() if isinstance(v,np.ndarray))+len(query_rows)*106*32*4*16+512*1024**2
                    if plan>2*1024**3:raise RuntimeError('Conservative minibatch working-array plan exceeds2GiB')
                    feature_seconds+=time.perf_counter()-tick
                    if device.type=='cuda':torch.cuda.synchronize(0)
                    tick=time.perf_counter();optimizer.zero_grad(set_to_none=True)
                    result=b_training_loss(model,packed,dataset.layout,dataset.qualification,epoch)
                    loss=ensure_finite_training(model,result,torch)
                    if optimizer_update(model,optimizer,result,torch):
                        updates+=1;epoch_updates+=1;eligible+=result['available_rows'];fields+=result['available_fields'];bits+=result['available_bits'];weighted_loss+=float(loss.detach().cpu())*result['available_rows']
                    if device.type=='cuda':torch.cuda.synchronize(0)
                    step_seconds+=time.perf_counter()-tick;batches+=1;processed_rows+=len(packed['can_id'])
                    if batches%25==0:json_write(out/'status.json',dict(status='running',pid=os.getpid(),phase=phase,epoch=epoch+1,completed_epoch=epoch,updates=updates,batches=batches,resources=guard.check()),guard,replace=True)
                    if args.pilot and updates==100:pilot_done=True;break
                if not eligible:raise ValueError('No eligible training rows; no fictional loss')
                if not args.pilot and (processed_rows!=174602 or batches!=683):raise ValueError('Every formal epoch must process all174602 source rows/683 batches')
                entry=dict(epoch=epoch+1,updates=epoch_updates,batches=batches,eligible_rows=eligible,available_fields=fields,available_bits=bits,
                    processed_rows=processed_rows,permutation_sha256=permutation_sha,full_epoch=processed_rows==174602,
                    mean_row_BCE=weighted_loss/eligible,packed_feature_seconds=feature_seconds,forward_backward_seconds=step_seconds,wall_seconds=time.monotonic()-started)
                history.append(entry)
                checkpoint_write(out/'checkpoint.pt',dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch+1,history=history,
                    optimizer_updates=updates,pilot=bool(args.pilot),kind='P1',seed=args.seed,config_sha256=config_sha,
                    cache_manifest_sha256=CACHE_SHA,method_sha256=METHOD_SHA,source_hashes=release['source_hashes']),torch,guard)
                json_write(out/'history.json',history,guard,replace=True)
                if args.pilot and pilot_done:break
            if args.pilot:
                if updates!=100:raise ValueError('No truncated pilot success')
            elif len(history)!=20:raise ValueError('All20 formal epochs required')
            verify_release(args.review,phase);verify_cache_binding(manifest,release);PackedDataset(manifest,verify=True)
            if sha(args.review)!=initial_release_sha or sha(out/'config.json')!=config_sha:raise ValueError('Initial release/config conservation failed')
            observed=guard.check(force=True)
            cuda={}
            if device.type=='cuda':cuda=dict(peak_allocated_bytes=int(torch.cuda.max_memory_allocated(0)),peak_reserved_bytes=int(torch.cuda.max_memory_reserved(0)))
            receipt=dict(status='complete',pid=os.getpid(),phase=phase,seed=args.seed,kind='P1',formal_model=not args.pilot,pilot_updates=updates if args.pilot else None,
                epoch=history[-1]['epoch'],optimizer_updates=updates,config_sha256=config_sha,checkpoint_sha256=sha(out/'checkpoint.pt'),checkpoint='checkpoint.pt',
                cache_manifest_sha256=CACHE_SHA,method_sha256=METHOD_SHA,source_hashes=release['source_hashes'],wall_seconds=time.monotonic()-guard.started,resources=observed,cuda=cuda,goal_complete=False)
            json_write(out/'status.json',receipt,guard,replace=True)
            for hook in hooks:hook.remove()
            return receipt
        except BaseException:
            if owned:
                failure=dict(status='incomplete_preserved',pid=os.getpid(),traceback=traceback.format_exc(),wall_seconds=time.monotonic()-guard.started)
                # A bounded diagnostic may outlive the numerical deadline; it never
                # advances epochs, mutates checkpoints or claims completion.
                payload=json.dumps(failure,indent=2).encode();resources(out);check_budget(EXPERIMENT,planned_extra_bytes=len(payload))
                with (out/f'FAILURE-{time.time_ns()}.json').open('xb') as stream:stream.write(payload);stream.flush();os.fsync(stream.fileno())
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',required=True);parser.add_argument('--out',required=True);parser.add_argument('--review',required=True)
    parser.add_argument('--seed',type=int,choices=(42,43,44),required=True);parser.add_argument('--pilot',action='store_true');parser.add_argument('--resume',action='store_true',help='Unsupported: always rejected before ownership/I/O; requires a future reviewed version')
    result=run(parser.parse_args());print(json.dumps(result,indent=2))
