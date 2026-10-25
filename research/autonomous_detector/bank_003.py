"""Owned complete selected-fitting bank, never calibration/test access.

Import is stdlib-only; numerical imports/data/model access are inside owned run.
Completed seven-file batches are immutable. Continuation never resumes training.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_key]='2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import hashlib
import io
import json
import re
from pathlib import Path
import time
import traceback
from run_owned_audit import numerical_lease,resources
from resource_budget_003 import check_budget,EXPECTED_EXPERIMENT_ROOT
from qualify_learning_003 import assert_no_serial_queue
from pilot_profile_003 import format_contract,digest

ROOT=Path(__file__).resolve().parents[2]/'outputs/detector-engineering/autonomous'
EXPERIMENT=EXPECTED_EXPERIMENT_ROOT
OLD=ROOT/'experiments/002-change-and-conditional-evidence'
DEFAULT=EXPERIMENT/'bank-v1'
CACHE=OLD/'preparation/PREPARATION.json'
CACHE_SHA='fdc12e9d6b5046a8340fafcc2851d2562b1abf248452b57bba2defb867e38884'
METHOD=ROOT/'EXPERIMENT_BRIEF_003_EFFECTIVE.json'
METHOD_SHA='f2943d0868a18de0e78f13cff93c5f5a18f9778875e5ba6afd0ef4ec5d5e4490'
FORMAT_SHA='1e7886915d3a0c1e291789b8933c9472c6397a7a369bf5168e2982b313cca349'
ROWS,QUERIES,BITS,BATCH=174602,693944,3673222,512
SEEDS=(42,43,44)
BANK_BYTES=228986264


def need(value,message):
    if not value:raise ValueError(message)
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path,guard=lambda:None):
    h=hashlib.sha256();guard()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024**2),b''):h.update(chunk);guard()
    return h.hexdigest()
def canonical(path):
    path=Path(path);need(path.is_absolute() and '..' not in path.parts and path.resolve()==path,'Canonical absolute path without redirects required');return path


def required_sources():
    names=('bank_003.py','reference_bank_003.py','test_bank_003.py','test_reference_bank_003.py',
        'features_002.py','native_fields_002.py','decoder.py','network_002.py','network_003.py',
        'inference_003.py','scoring_002.py','scoring_003.py','run_owned_audit.py','resource_budget_003.py',
        'qualify_learning_003.py','pilot_profile_003.py')
    return {str(Path(__file__).with_name(name).resolve()) for name in names}


class Guard:
    def __init__(self,out):self.out=out;self.started=time.monotonic();self.last=-float('inf');self.budget=None
    def check(self,reserve=0,force=False):
        need(type(reserve) is int and reserve>=0,'Exact planned bytes required')
        if time.monotonic()-self.started>7200:raise RuntimeError('7200second bank/reference phase deadline')
        parent=self.out
        while not parent.exists():parent=parent.parent
        resource=resources(parent)
        if force or reserve or time.monotonic()-self.last>=5:
            self.budget=check_budget(EXPERIMENT,planned_extra_bytes=reserve);self.last=time.monotonic()
        return dict(resources=resource,cumulative_budget=self.budget)


def write_json(path,value,guard,max_bytes=None):
    payload=json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()+b'\n'
    need(max_bytes is None or len(payload)<=max_bytes,'JSON exceeds frozen format bound')
    guard.check(len(payload),force=True);need(not path.exists(),'Refusing existing artifact '+str(path))
    temporary=path.with_name(path.name+f'.tmp-{os.getpid()}-{time.time_ns()}')
    with temporary.open('xb') as stream:stream.write(payload);stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)


def save_npy(path,array,guard):
    import numpy as np
    need(not array.dtype.hasobject,'Object arrays forbidden');need(not path.exists(),'Existing NPY forbidden')
    guard.check(int(array.nbytes)+256,force=True)
    buffer=io.BytesIO();np.save(buffer,array,allow_pickle=False);payload=buffer.getvalue();header=len(payload)-array.nbytes
    need(0<header<=256,'NPY header exceeds format256byte bound')
    with path.open('xb') as stream:stream.write(payload);stream.flush();os.fsync(stream.fileno())
    return dict(sha256=sha(path,guard.check),shape=list(array.shape),dtype=array.dtype.descr if array.dtype.names else array.dtype.str,
        bytes=len(payload),header_bytes=header)


def verify_release(path,phase,guard):
    release=read(path);need(release.get('passed') is True and phase in release.get('approved_phases',[]),'Exact accepted bank/reference phase required')
    need(release.get('method_sha256')==METHOD_SHA==sha(METHOD,guard.check),'Exact003 method required')
    need(release.get('format_sha256')==FORMAT_SHA==digest(format_contract()),'Exact accepted format required')
    need(release.get('device') in ('cpu','cuda:0'),'Explicit released device required')
    sources=release.get('source_hashes',{});receipts=release.get('review_receipts',{});inputs=release.get('input_hashes',{})
    need(required_sources()<=set(sources),'Bank release omits required source/tests')
    bindings={}
    for group in (sources,receipts,inputs):
        for name,expected in group.items():
            need(name not in bindings or bindings[name]==expected,'Conflicting release hashes');bindings[name]=expected
    for name,expected in bindings.items():need(sha(canonical(name),guard.check)==expected,'Released input/source changed: '+name)
    acceptance=ROOT/'BANK_SOURCE_ACCEPTANCE_003.json'
    need(str(acceptance) in receipts,'Independent exact bank/reference source acceptance required')
    reviewed=read(acceptance);need(reviewed.get('passed') is True and all(reviewed.get('source_hashes',{}).get(name)==sources[name] for name in required_sources()),'Bank source acceptance differs')
    need(inputs.get(str(CACHE))==CACHE_SHA==sha(CACHE,guard.check),'Exact002 cache input required')
    binding=ROOT/'PROFILE_FORMAT_SOURCE_BINDING_003.json'
    need(str(binding) in receipts and read(binding).get('passed') is True and read(binding).get('format_sha256')==FORMAT_SHA,'Accepted format receipt required')
    profile_path=canonical(release.get('profile_receipt',''))
    need(profile_path.is_relative_to(EXPERIMENT) and inputs.get(str(profile_path))==sha(profile_path,guard.check),'Actual accepted profile binding required')
    profile=read(profile_path)
    need(profile.get('complete') is True and profile.get('planning_passed') is True and profile.get('device')==release['device'] and profile.get('method_sha256')==METHOD_SHA and profile.get('cache_manifest_sha256')==CACHE_SHA and profile.get('format_sha256')==FORMAT_SHA,'Actual profile identities/resource result differ')
    need(profile.get('total_selected_rows')==ROWS and profile.get('total_qualified_active_queries')==QUERIES and profile.get('total_target_bit_observations')==BITS,'Full fitting profile population differs')
    review_path=canonical(release.get('profile_review_receipt',''))
    need(str(review_path) in receipts,'Independent actual profile review must be bound')
    review=read(review_path)
    need(review.get('passed') is True and review.get('method_sha256')==METHOD_SHA and review.get('cache_manifest_sha256')==CACHE_SHA and review.get('device')==release['device'] and review.get('profile_path')==str(profile_path) and review.get('profile_sha256')==inputs[str(profile_path)],'Actual profile review identities differ')
    return release,bindings


def model_files(seed,kind):
    folder=OLD/'models/B'/f'seed-{seed}' if kind=='P0' else EXPERIMENT/'models/P1'/f'seed{seed}'
    return folder,{name:folder/name for name in ('config.json','status.json')},folder/('model.pt' if kind=='P0' else 'checkpoint.pt')


def require_formal_P1(saved):
    need(saved.get('kind')=='P1' and saved.get('pilot') is False and saved.get('method_sha256')==METHOD_SHA,'Actual P1 checkpoint must be formal/nonpilot/exactmethod')


def load_final_models(dataset,release,guard):
    import torch
    from network_002 import ConditionNetwork,jeffreys_bit_logits
    from network_003 import UnboundedConditionNetwork
    device=torch.device(release['device']);torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    if device.type=='cuda':need(torch.cuda.is_available(),'Released CUDA0 unavailable');torch.cuda.set_device(0)
    count=dataset.counts['b_observed'];ones=dataset.counts['b_ones'];tc=torch.as_tensor(count.copy())
    base=jeffreys_bit_logits(torch.as_tensor(ones.copy()),tc);models={};inputs=release['input_hashes'];model_bytes=0
    for seed in SEEDS:
        models[seed]={}
        for kind,cls in (('P0',ConditionNetwork),('P1',UnboundedConditionNetwork)):
            folder,paths,checkpoint=model_files(seed,kind)
            for path in list(paths.values())+[checkpoint]:need(inputs.get(str(path))==sha(path,guard.check),'Every final model/config/status must be root-bound')
            config=read(paths['config.json']);status=read(paths['status.json'])
            need(config.get('seed')==seed and config.get('epochs')==20 and config.get('pilot_steps')==0 and config.get('cache_manifest_sha256')==CACHE_SHA,'Final fitting model config differs')
            need(status.get('status')=='complete' and status.get('formal_model') is True and status.get('epoch')==20 and status.get('seed')==seed and status.get('checkpoint_sha256')==inputs[str(checkpoint)] and status.get('config_sha256')==inputs[str(paths['config.json'])],'Final model terminal binding differs')
            if kind=='P1':need(config.get('kind')=='P1' and config.get('method_sha256')==METHOD_SHA and status.get('phase')=='003-train','P1 final model required')
            else:need(config.get('channel')=='B' and status.get('channel')=='B','P0 B model required')
            saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
            need(saved.get('epoch')==20 and saved.get('seed')==seed and saved.get('cache_manifest_sha256')==CACHE_SHA and saved.get('source_hashes')==config.get('source_hashes') and saved.get('config_sha256')==inputs[str(paths['config.json'])],'Checkpoint provenance differs')
            if kind=='P1':require_formal_P1(saved)
            need([item.get('epoch') for item in saved.get('history',[])]==list(range(1,21)),'Twenty completed epoch history required')
            for name,h in config.get('source_hashes',{}).items():need(sha(canonical(name),guard.check)==h,'Model execution source changed')
            model=cls(base,tc,dataset.layout.width);expected=model.state_dict()
            need(set(saved['model'])==set(expected),'Model state keys differ')
            for name,value in saved['model'].items():need(value.device.type=='cpu' and value.shape==expected[name].shape and value.dtype==expected[name].dtype and (not value.is_floating_point() or torch.isfinite(value).all().item()),'Model tensor schema/nonfinite differs')
            model.load_state_dict(saved['model']);need(torch.equal(model.base_logits,base) and torch.equal(model.fitting_counts,tc),'Fixed marginal/count buffers differ')
            model_bytes+=sum(v.numel()*v.element_size() for v in model.state_dict().values())
            need(model_bytes+512*1024**2<2*1024**3,'Resident model/working plan exceeds2GiB')
            model.to(device);model.eval();models[seed][kind]=model;del saved
    return models,model_bytes


def index_dtype():
    import numpy as np
    return np.dtype([('global_row','<i8'),('field_code','<i8'),('bit_offset','<i8'),('available','?')],align=False)


def query_geometry(packed,layout,qualification,counts):
    import numpy as np
    from scoring_002 import query_indices
    from features_002 import b_query_batch
    rows,codes=query_indices(packed,layout,qualification);query,diagnostics=b_query_batch(packed,rows,codes,qualification,layout)
    widths=query['target_mask'].sum(1,dtype=np.int64);offset=np.r_[0,np.cumsum(widths,dtype=np.int64)]
    support=np.all(~query['target_mask']|(counts[packed['id_code'][rows]]>0),axis=1)
    index=np.empty(len(rows),dtype=index_dtype());index['global_row']=packed['global_row'][rows];index['field_code']=codes
    index['bit_offset']=offset[:-1];index['available']=diagnostics['relational_available']&support
    return index,rows,offset


def validate_arrays(index,logits,raw):
    import numpy as np
    need(index.dtype==index_dtype() and index.ndim==1,'Exact25byte query index required')
    q=len(index);need(logits.dtype==np.dtype('float32') and logits.ndim==2 and logits.shape[0]==4,'Four float32 target-logit paths required')
    b=logits.shape[1];need(raw.dtype==np.dtype('float64') and raw.shape==(2,q),'Two original-Torch float64-storage paths required')
    need(np.isfinite(logits).all(),'All emitted target logits must be finite')
    need(np.isfinite(raw[:,index['available']]).all() and np.isnan(raw[:,~index['available']]).all(),'Raw support/NaN conservation failed')
    need(np.all(raw[:,index['available']]>=0),'Available P1S0 positive-part score cannot be negative')
    if q:
        widths=np.diff(np.r_[index['bit_offset'],b]);need(index['bit_offset'][0]==0 and np.all((widths>=1)&(widths<=64)),'Invalid target offsets/widths')
        need(np.all(index['field_code']>0) and np.all(index['global_row']>=0),'Invalid query identity')
    else:need(b==0,'Zero-query batch cannot contain target bits')


def write_batch(parent,batch,lo,hi,packed,dataset,models,guard,freeze_sha,infer=None):
    import numpy as np
    if infer is None:
        from inference_003 import infer_b_dual as infer
    need(0<=lo<hi<=ROWS and hi-lo<=BATCH,'Explicit original selected-row range required')
    need(lo==batch*BATCH and hi==min(ROWS,lo+BATCH),'Full original batch boundaries required')
    need(parent.name==f'batch-{batch:04d}' and parent.parent.name=='batches','Exact batch directory required')
    need(np.array_equal(packed['global_row'],np.arange(lo,hi)),'Packed source-row range differs')
    index,query_rows,offset=query_geometry(packed,dataset.layout,dataset.qualification,dataset.counts['b_observed'])
    working=len(query_rows)*64*64*4+512*106*32*4*16+sum(v.nbytes for v in packed.values() if isinstance(v,np.ndarray))+512*1024**2
    need(working<=2*1024**3,'Conservative retained dual-query working plan exceeds2GiB')
    reserved=index.nbytes+len(index)*48+int(offset[-1])*48+7*256+4096
    guard.check(int(reserved),force=True)
    parent.mkdir(parents=True,exist_ok=True)
    number=1
    while (parent/f'attempt-{number}').exists():number+=1
    destination=parent/f'attempt-{number}';destination.mkdir(exist_ok=False)
    files={'INDEX.npy':save_npy(destination/'INDEX.npy',index,guard)}
    for seed in SEEDS:
        results=[]
        for kind in ('P0','P1'):
            for metadata in (False,True):
                guard.check();result=infer(models[seed][kind],packed,dataset.layout,dataset.qualification,metadata,guard.check)
                need(np.array_equal(result['query_row'],query_rows) and np.array_equal(result['field_code'],index['field_code']) and np.array_equal(result['query_available'],index['available']) and np.array_equal(result['target_offsets'],offset),'Seed/path geometry or support mismatch')
                results.append(result)
        logits=np.stack([r['target_conditional_logits'] for r in results]);raw=np.stack([r['raw_S0_float64'] for r in results[2:]])
        validate_arrays(index,logits,raw)
        for suffix,value in (('LOGITS',logits),('P1S0',raw)):
            name=f'seed{seed}-{suffix}.npy';files[name]=save_npy(destination/name,value,guard)
        del results,logits,raw
    receipt=dict(schema='can003-bank-batch-v1',batch=batch,lo=lo,hi=hi,source_rows=hi-lo,queries=len(index),target_bits=int(offset[-1]),freeze_sha256=freeze_sha,files=files)
    for name,item in files.items():need(sha(destination/name,guard.check)==item['sha256'],'Generated batch file changed before commit')
    write_json(destination/'COMPLETE.json',receipt,guard,max_bytes=4096)
    return destination,receipt


def verify_completed_batch(directory,freeze_sha,guard,expected_batch=None):
    import numpy as np
    directory=canonical(directory);complete_path=canonical(directory/'COMPLETE.json')
    receipt=read(complete_path);need(receipt.get('schema')=='can003-bank-batch-v1' and receipt.get('freeze_sha256')==freeze_sha,'Committed batch freeze/schema differs')
    lo,hi,batch=receipt['lo'],receipt['hi'],receipt['batch']
    need(type(batch) is int and 0<=batch<(ROWS+BATCH-1)//BATCH,'Committed batch outside fixed population')
    need(directory.parent.name==f'batch-{batch:04d}' and directory.parent.parent.name=='batches','Receipt batch/directory identity differs')
    need(expected_batch is None or batch==expected_batch,'Receipt batch differs from requested batch')
    need(type(lo) is int and type(hi) is int and lo==batch*BATCH and hi==min(ROWS,lo+BATCH) and type(receipt['source_rows']) is int and receipt['source_rows']==hi-lo,'Committed row coverage differs')
    expected={'INDEX.npy'}|{f'seed{seed}-{kind}.npy' for seed in SEEDS for kind in ('LOGITS','P1S0')}
    need(set(receipt['files'])==expected and (directory/'COMPLETE.json').stat().st_size<=4096,'Incomplete file set/receipt bound')
    need({p.name for p in directory.iterdir()}==expected|{'COMPLETE.json'},'Unexpected file in committed seven-file batch')
    arrays={}
    for name,item in receipt['files'].items():
        path=canonical(directory/name);need(path.is_relative_to(directory),'Bank file path escaped')
        need(path.stat().st_size==item['bytes'] and sha(path,guard.check)==item['sha256'],'Committed file changed')
        value=np.load(path,mmap_mode='r',allow_pickle=False);descriptor=value.dtype.descr if value.dtype.names else value.dtype.str
        need(json.loads(json.dumps(descriptor))==item['dtype'] and list(value.shape)==item['shape'] and 0<path.stat().st_size-value.nbytes<=256 and item['header_bytes']==path.stat().st_size-value.nbytes,'Committed NPY dtype/shape/header differs')
        arrays[name]=value
    index=arrays['INDEX.npy'];need(len(index)==receipt['queries'],'Committed query count differs')
    need(np.all((index['global_row']>=lo)&(index['global_row']<hi)),'Query global row outside original batch')
    for seed in SEEDS:
        logits=arrays[f'seed{seed}-LOGITS.npy'];validate_arrays(index,logits,arrays[f'seed{seed}-P1S0.npy']);need(logits.shape[1]==receipt['target_bits'],'Committed target-bit count differs')
    return receipt


def find_completed(parent,freeze_sha,guard):
    match=re.fullmatch(r'batch-([0-9]{4})',parent.name)
    need(match is not None and parent.parent.name=='batches','Requested batch directory malformed')
    expected_batch=int(match.group(1));need(0<=expected_batch<(ROWS+BATCH-1)//BATCH,'Requested batch outside fixed population')
    if not parent.exists():return None
    candidates=sorted(p.parent for p in parent.glob('attempt-*/COMPLETE.json'))
    need(len(candidates)<=1,'Ambiguous multiple completed bank attempts')
    return (candidates[0],verify_completed_batch(candidates[0],freeze_sha,guard,expected_batch)) if candidates else None


def reserve_bank_allocation(out,freeze_sha,guard):
    """Remaining full-bank reservation; failed/partial bytes stay in actuals.

    Only hash-verified committed batch bytes offset the declared full-bank plan.
    Root/reference/phase files and all partial attempts remain extra actual
    outputs in check_budget; nothing is deleted, exempted or counted reusable
    merely because a filename exists.
    """
    committed=0
    for batch in range((ROWS+BATCH-1)//BATCH):
        complete=find_completed(out/'batches'/f'batch-{batch:04d}',freeze_sha,guard)
        if complete is not None:
            directory,receipt=complete
            committed+=sum(item['bytes'] for item in receipt['files'].values())+(directory/'COMPLETE.json').stat().st_size
    need(committed<=BANK_BYTES,'Committed bank exceeds frozen full-bank allocation')
    remaining=BANK_BYTES-committed;guard.check(remaining,force=True)
    return dict(planned_bank_bytes=BANK_BYTES,verified_committed_bytes=committed,remaining_reservation_bytes=remaining)


def finalize_bank(out,freeze_sha,guard,dataset=None,conservation=lambda:None):
    import numpy as np
    batches=[];queries=bits=source_rows=committed_bytes=0
    for batch in range((ROWS+BATCH-1)//BATCH):
        complete=find_completed(out/'batches'/f'batch-{batch:04d}',freeze_sha,guard);need(complete is not None,'Missing committed bank batch')
        directory,receipt=complete;queries+=receipt['queries'];bits+=receipt['target_bits']
        need(receipt['batch']==batch and receipt['lo']==batch*BATCH and receipt['hi']==min(ROWS,(batch+1)*BATCH),'Finalization loop/batch range identity differs')
        source_rows+=receipt['source_rows'];committed_bytes+=sum(item['bytes'] for item in receipt['files'].values())+(directory/'COMPLETE.json').stat().st_size
        if dataset is not None:
            packed=dataset.batch(np.arange(receipt['lo'],receipt['hi']))
            index,_,offset=query_geometry(packed,dataset.layout,dataset.qualification,dataset.counts['b_observed'])
            need(np.array_equal(index,np.load(directory/'INDEX.npy',mmap_mode='r',allow_pickle=False)) and int(offset[-1])==receipt['target_bits'],'Final bank/cache geometry mismatch')
        batches.append(dict(directory=str(directory.relative_to(out)),completion_sha256=sha(directory/'COMPLETE.json',guard.check)))
    need(source_rows==ROWS and queries==QUERIES and bits==BITS,'Complete fitting row/query/bit totals differ')
    need(committed_bytes<=BANK_BYTES,'Final committed bank exceeds frozen allocation')
    result=dict(schema='can003-bank-v1',complete=True,source_rows=source_rows,total_queries=queries,total_target_bits=bits,
        batch_rows=BATCH,seed_order=list(SEEDS),logit_paths=['P0full','P0metadata','P1full','P1metadata'],P1S0_modes=['full','metadata'],
        freeze_sha256=freeze_sha,method_sha256=METHOD_SHA,format_sha256=FORMAT_SHA,cache_manifest_sha256=CACHE_SHA,batches=batches,goal_complete=False)
    conservation()
    if (out/'BANK.json').exists():need(read(out/'BANK.json')==result,'Existing bank finalization differs')
    else:write_json(out/'BANK.json',result,guard)
    return result


def run(args):
    out=canonical(args.out);release_path=canonical(args.review);need(out==DEFAULT,'Use fixed003 bank-v1 output')
    total=(ROWS+BATCH-1)//BATCH;need(type(args.start_batch) is int and type(args.stop_batch) is int and 0<=args.start_batch<=args.stop_batch<=total,'Declared bounded batch range required')
    assert_no_serial_queue()
    with numerical_lease(ROOT,'003-bank',out=out):
        guard=Guard(out);owned=False
        try:
            assert_no_serial_queue();guard.check(force=True);release_sha=sha(release_path,guard.check);release,bindings=verify_release(release_path,'003-bank',guard)
            import numpy as np
            from features_002 import PackedDataset
            dataset=PackedDataset(CACHE,verify=True);need(dataset.rows==ROWS and len(dataset.vocab)==106,'Fixed packed population required')
            need(sum(v.nbytes for group in dataset._arrays for v in group.values())<=1024**3,'Reused packed cache exceeds1GiB')
            models,model_bytes=load_final_models(dataset,release,guard)
            frozen=dict(schema='can003-bank-freeze-v1',method_sha256=METHOD_SHA,format_sha256=FORMAT_SHA,cache_manifest_sha256=CACHE_SHA,
                device=release['device'],source_hashes=release['source_hashes'],input_hashes=release['input_hashes'],review_receipts=release['review_receipts'],
                preparation_source_hashes=dataset.manifest['source_hashes'],counts_population=dataset.manifest['counts_population'],selected_rows=ROWS,model_resident_bytes=model_bytes,
                scope='All fixed selected fitting queries; no calibration/test scores, thresholds or candidate gate')
            if out.exists():need(args.resume and read(out/'FROZEN.json')==frozen,'Explicit continuation with identical bank freeze required')
            else:
                need(not args.resume,'Cannot continue absent bank');guard.check(BANK_BYTES,force=True)
                out.mkdir(parents=True);write_json(out/'FROZEN.json',frozen,guard)
            owned=True;freeze_sha=sha(out/'FROZEN.json',guard.check)
            allocation=reserve_bank_allocation(out,freeze_sha,guard)
            for batch in range(args.start_batch,args.stop_batch):
                guard.check();lo=batch*BATCH;hi=min(ROWS,lo+BATCH);parent=out/'batches'/f'batch-{batch:04d}'
                complete=find_completed(parent,freeze_sha,guard)
                if complete is not None:
                    # Reconstruct geometry from immutable packed inputs as well.
                    index,_,offset=query_geometry(dataset.batch(np.arange(lo,hi)),dataset.layout,dataset.qualification,dataset.counts['b_observed'])
                    observed=np.load(complete[0]/'INDEX.npy',mmap_mode='r',allow_pickle=False)
                    need(np.array_equal(index,observed) and int(offset[-1])==complete[1]['target_bits'],'Completed bank/cache geometry differs');continue
                guard.check(allocation['remaining_reservation_bytes'],force=True)
                packed=dataset.batch(np.arange(lo,hi));directory,receipt=write_batch(parent,batch,lo,hi,packed,dataset,models,guard,freeze_sha)
                allocation['verified_committed_bytes']+=sum(item['bytes'] for item in receipt['files'].values())+(directory/'COMPLETE.json').stat().st_size
                need(allocation['verified_committed_bytes']<=BANK_BYTES,'Written bank exceeds declared allocation')
                allocation['remaining_reservation_bytes']=BANK_BYTES-allocation['verified_committed_bytes']
            def conservation():
                need(sha(release_path,guard.check)==release_sha and sha(out/'FROZEN.json',guard.check)==freeze_sha,'Initial release/bank freeze changed')
                verify_release(release_path,'003-bank',guard);PackedDataset(CACHE,verify=True);guard.check(force=True)
            conservation()
            result=finalize_bank(out,freeze_sha,guard,dataset,conservation) if args.finalize else dict(complete=False,completed_range=[args.start_batch,args.stop_batch],scope='Bank range only, not finalized')
            write_json(out/f'PHASE-{time.time_ns()}.json',dict(result=result,release_sha256=release_sha,freeze_sha256=freeze_sha,pid=os.getpid(),wall_seconds=time.monotonic()-guard.started),guard)
            return result
        except BaseException:
            if owned:
                payload=json.dumps(dict(complete=False,error=traceback.format_exc(),pid=os.getpid())).encode();resources(out);check_budget(EXPERIMENT,planned_extra_bytes=len(payload))
                with (out/f'FAILURE-{time.time_ns()}.json').open('xb') as stream:stream.write(payload);stream.flush();os.fsync(stream.fileno())
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',default=str(DEFAULT));parser.add_argument('--review',required=True)
    parser.add_argument('--start-batch',type=int,required=True);parser.add_argument('--stop-batch',type=int,required=True);parser.add_argument('--resume',action='store_true');parser.add_argument('--finalize',action='store_true')
    print(json.dumps(run(parser.parse_args())))
