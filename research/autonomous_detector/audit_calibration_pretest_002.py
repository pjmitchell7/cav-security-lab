"""Independent saved full-calibration/pretest audit; no model inference.

Actual arrays and CPU checkpoint extraction require a separate exact root
release, terminal calibration queue/workers and the shared numerical lease.
Scientific failed feasibility can coexist with a successful artifact audit.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_key]='2'
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import time
from audit_reference_002_v2 import ReadOnlyAuditGuard

ROOT=Path(__file__).resolve().parents[2]/'outputs/detector-engineering/autonomous'
EXPERIMENT=ROOT/'experiments/002-change-and-conditional-evidence'
EVALUATION=EXPERIMENT/'evaluation-chunked-v1'
DATA=Path('C:/Users/mitch/Documents/cav-security-lab/data/processed/road-capture-v1')
METHOD=ROOT/'EXPERIMENT_BRIEF_002_EFFECTIVE.json'
MAX_ROWS=524288
SEEDS=(42,43,44)
np=None


def require(condition,message):
    if not condition:raise ValueError(message)


def load_numpy():
    global np
    if np is None:
        import numpy as numeric
        np=numeric


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path,guard=lambda:None):
    guard();digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024**2),b''):digest.update(block);guard()
    return digest.hexdigest()


def binding(hashes):return hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()


def safe(value):
    if isinstance(value,dict):return {str(k):safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [safe(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):
        return 'positive_infinity' if value==math.inf else 'negative_infinity' if value==-math.inf else 'unavailable'
    return value


def same(actual,expected,where='root'):
    expected=safe(expected)
    if isinstance(expected,dict):
        require(isinstance(actual,dict) and set(actual)==set(expected),'Dictionary fields differ '+where)
        for key,value in expected.items():same(actual[key],value,where+'/'+str(key))
    elif isinstance(expected,list):
        require(isinstance(actual,list) and len(actual)==len(expected),'List shape differs '+where)
        for i,(a,b) in enumerate(zip(actual,expected)):same(a,b,where+'/'+str(i))
    elif isinstance(expected,bool) or expected is None or isinstance(expected,str):require(type(actual)==type(expected) and actual==expected,'Value differs '+where)
    elif isinstance(expected,int):require(type(actual) is int and actual==expected,'Integer differs '+where)
    else:require(type(actual) in (int,float) and math.isfinite(actual) and math.isclose(actual,expected,rel_tol=1e-11,abs_tol=1e-11),'Arithmetic differs '+where)


def arrays(path):
    with np.load(path,allow_pickle=False) as archive:return {k:archive[k] for k in archive.files}


def exact_arrays(actual,expected,where):
    require(set(actual)==set(expected),'Array fields differ '+where)
    for key,value in expected.items():
        require(actual[key].dtype==value.dtype and actual[key].shape==value.shape and np.array_equal(actual[key],value),'Array values/type differ '+where+'/'+key)


def empty_state(vocab,capture):
    shape=(len(vocab)+1,2)
    return dict(vocab=np.asarray(vocab,np.int64),capture_identity=np.asarray(str(capture)),
        payload=np.zeros(shape+(8,),np.uint8),dlc=np.zeros(shape,np.uint8),timestamp=np.zeros(shape,np.float64),ref=np.full(shape,-1,np.int64),
        has_last_bus=np.asarray(False,bool),last_bus=np.asarray(0.,np.float64),next_row=np.asarray(0,np.int64),unknown_frames=np.asarray(0,np.int64))


def empty_tail():
    return dict(score=np.empty((0,9),np.float32),core_warning=np.empty((0,3),bool),B_no_evidence=np.empty((0,6),bool),
        timestamp=np.empty(0,np.float64),label=np.empty(0,bool),run=np.empty(0,np.int64),source_row=np.empty(0,np.int64))


def replay_state_and_support(frames,start,state,specs,qualification,a_observed,normalizers,guard=lambda:None):
    """Independent chronological state and input support; no neural probabilities."""
    state={k:v.copy() for k,v in state.items()};vocab=state['vocab'];codes={int(v):i+1 for i,v in enumerate(vocab)}
    groups={}
    for spec in specs:
        if qualification[str(spec['global_index'])]['qualified']:groups.setdefault(int(spec['can_id']),[]).append(spec)
    support=np.zeros((3,len(vocab)+1,9),bool)
    for si,seed in enumerate(SEEDS):
        for code in range(1,len(vocab)+1):
            for dlc in range(1,9):support[si,code,dlc]=all(a_observed[code,bit]>0 and str(code*64+bit) in normalizers[seed]['A'] for bit in range(8*dlc))
    warning=np.empty((len(frames),3),bool);none=np.empty((len(frames),6),bool)
    for offset,frame in enumerate(frames):
        if offset%8192==0:guard()
        ordinal=start+offset;t=float(frame['timestamp']);ident=int(frame['can_id']);dlc=int(frame['dlc']);code=codes.get(ident,0)
        require(int(state['next_row'])==ordinal and math.isfinite(t) and (not bool(state['has_last_bus']) or t>=float(state['last_bus'])) and 0<=dlc<=8,'Invalid original chronological frame')
        if bool(state['has_last_bus']) and t-float(state['last_bus'])>1:
            for key in ('payload','dlc','timestamp'):state[key].fill(0)
            state['ref'].fill(-1)
        prior=code>0 and state['ref'][code,0]>=0 and state['dlc'][code,0]>=dlc
        warning[offset]=not (code>0 and dlc>0 and prior)
        warning[offset]|=~support[:,code,dlc]
        other=state['ref'][1:,0]>=0
        other&=(t-state['timestamp'][1:,0]>=0)&(t-state['timestamp'][1:,0]<=1)&(state['dlc'][1:,0]>0)
        if code:other[code-1]=False
        eligible=[]
        for spec in groups.get(ident,[]):
            positions=spec['positions_lsb']
            if dlc in spec['task_dlcs'] and positions and max(positions)<dlc*8 and (len(set(positions))<dlc*8 or other.any()):eligible.append(str(spec['global_index']+1))
        for si,seed in enumerate(SEEDS):
            for mi,mode in enumerate(('Bfull','Bmetadata')):
                require(all(key in normalizers[seed][mode] for key in eligible),'Eligible B field missing reference normalizer')
                none[offset,si*2+mi]=not eligible
        if code:
            for key in ('payload','dlc','timestamp','ref'):state[key][code,1]=state[key][code,0]
            state['payload'][code,0]=frame['payload'];state['dlc'][code,0]=dlc;state['timestamp'][code,0]=t;state['ref'][code,0]=ordinal
        else:state['unknown_frames']=np.asarray(int(state['unknown_frames'])+1,np.int64)
        state['has_last_bus']=np.asarray(True,bool);state['last_bus']=np.asarray(t,np.float64);state['next_row']=np.asarray(ordinal+1,np.int64)
    return state,warning,none


def windows_from_chunk(score,warning,none,timestamps,labels,start,tail,guard=lambda:None):
    """Rebuild original globally anchored windows using only chunk plus63 rows."""
    n=len(timestamps);count=min(start,63)
    require(score.dtype==np.float32 and score.shape==(n,9) and np.isfinite(score).all() and (score>=0).all(),'Frame score schema/finite/nonnegative')
    require(warning.dtype==bool and warning.shape==(n,3) and none.dtype==bool and none.shape==(n,6),'Frame support flags schema')
    require(np.all(score[:,[1,2,4,5,7,8]][none]==0),'Absent B evidence must retain identity zero')
    require(set(tail)==set(empty_tail()) and len(tail['timestamp'])==count,'Tail coverage differs')
    require(np.array_equal(tail['source_row'],np.arange(start-count,start,dtype=np.int64)),'Tail ordinals differ')
    ts=np.concatenate((tail['timestamp'],np.asarray(timestamps,np.float64)))
    require(np.isfinite(ts).all() and np.all(np.diff(ts)>=0),'Nonfinite or reversed original times')
    run=np.empty(len(ts),np.int64);run[0]=int(tail['run'][0]) if count else 0
    run[1:]=run[0]+np.cumsum(np.diff(ts)>1)
    require(not count or np.array_equal(run[:count],tail['run']),'Tail continuity differs')
    values=dict(score=np.concatenate((tail['score'],score)),core_warning=np.concatenate((tail['core_warning'],warning)),
        B_no_evidence=np.concatenate((tail['B_no_evidence'],none)),timestamp=ts,label=np.concatenate((tail['label'],np.asarray(labels,bool))),
        run=run,source_row=np.arange(start-count,start+n,dtype=np.int64))
    # A window belongs to the first chunk in which its end exists.
    first=((max(0,start-63)+31)//32)*32;starts=np.arange(first,start+n-63,32,dtype=np.int64)
    result=dict(score=np.empty((len(starts),9),np.float32),core_warning=np.empty((len(starts),3),bool),
        B_no_evidence=np.empty((len(starts),6),bool),B_partial_no_evidence=np.empty((len(starts),6),bool),
        start=starts,end=starts+63,valid=np.empty(len(starts),bool),continuity=np.empty(len(starts),np.int64),label=np.empty(len(starts),bool))
    for i,ordinal in enumerate(starts):
        if i%8192==0:guard()
        lo=int(ordinal)-start+count;hi=lo+64
        result['score'][i]=values['score'][lo:hi].max(axis=0);result['core_warning'][i]=values['core_warning'][lo:hi].any(axis=0)
        result['B_no_evidence'][i]=values['B_no_evidence'][lo:hi].all(axis=0);result['B_partial_no_evidence'][i]=values['B_no_evidence'][lo:hi].any(axis=0)
        result['label'][i]=values['label'][lo:hi].any();result['valid'][i]=run[lo]==run[hi-1];result['continuity'][i]=run[hi-1]
    return result,{k:v[-min(63,len(ts)):].copy() for k,v in values.items()}


def calibration_report(scores,warning,none):
    require(scores.ndim==2 and scores.shape[1]==3 and len(scores)>0 and np.isfinite(scores).all(),'Nonempty finite full valid-calibration scores required')
    require(warning.shape==(len(scores),) and warning.dtype==bool and none.shape==(len(scores),2) and none.dtype==bool,'Calibration support shapes')
    risks=scores.astype(np.float64).copy();risks[warning,0]=np.inf
    rank=(199*(len(risks)-1)+199)//200  # exact ceil(.995*(N-1))
    cuts=[float(np.sort(risks[:,i])[rank]) for i in range(3)]
    counts=dict(windows=len(risks),forced=int(warning.sum()),a_finite=int((~warning).sum()),
        bfull_no_evidence=int(none[:,0].sum()),bmetadata_no_evidence=int(none[:,1].sum()),cutoff_ties=[int((risks[:,i]==cuts[i]).sum()) for i in range(3)])
    if not all(math.isfinite(c) for c in cuts):return dict(passed=False,reason='Nonfinite required cutoff; no test access allowed',cutoffs=cuts,counts=counts)
    a=(risks[:,0]>cuts[0])&~warning
    for name,column in (('full',1),('metadata',2)):
        stat=a|(risks[:,column]>cuts[column]);union=stat|warning
        counts[name]=dict(statistical=int(stat.sum()),forced=int(warning.sum()),union=int(union.sum()),overlap=int((stat&warning).sum()),
            empirical_union_fraction=float(union.sum()/len(union)),empirical_union_at_most_one_percent=bool(union.sum()/len(union)<=.01))
    return dict(passed=True,cutoffs=cuts,counts=counts)


def exact_cutoffs(actual,expected):
    require(isinstance(actual,list) and len(actual)==len(expected) and all(a==b for a,b in zip(actual,safe(expected))),'Exact higher-rank cutoffs differ')


def softplus(value):return max(0.,value)+math.log1p(math.exp(-abs(value)))
def logsum(a,b):return max(a,b)+math.log1p(math.exp(-abs(a-b)))
def mixed_log(log_mass,width):return logsum(math.log(.95)+log_mass,math.log(.05)-width*math.log(2))
def excess(raw,norm):return max(0.,(raw-norm['center'])/norm['scale'])
def mass(logits,bits):return sum(-softplus(-float(x) if bit else float(x)) for x,bit in zip(logits,bits))


def a_table(base,normalizers):
    result=[]
    for key,norm in sorted((int(k),v) for k,v in normalizers.items()):
        code,bit=divmod(key,64);value=float(base[code,bit]);outcomes=[softplus(value+4),softplus(-value+4)];raw=max(outcomes)
        result.append(dict(task_key=key,id_code=code,bit=bit,loose_raw_cap=raw,fitted_outcome_caps=outcomes,excess_cap=excess(raw,norm)))
    return result


def field_table(base,positions,norm,cutoff):
    logits=[float(base[bit]) for bit in positions];width=len(logits);require(1<=width<=64,'Native field width')
    mode=[int(x>=0) for x in logits];single=[]
    for i,position in enumerate(positions):
        outcomes=[]
        for bit in (0,1):
            observed=mode.copy();observed[i]=bit;conditional=logits.copy();conditional[i]+=4 if bit==0 else -4
            raw=max(0.,mixed_log(mass(logits,observed),width)-mixed_log(mass(conditional,observed),width))
            outcomes.append(dict(native_bit_value=bit,raw_cap=raw,excess_cap=excess(raw,norm)))
        single.append(dict(physical_bit=int(position),outcomes=outcomes,excess_cap=max(v['excess_cap'] for v in outcomes)))
    loose=min(4.*width,softplus(math.log(19)+width*math.log(2)))
    fitted=max(0.,mixed_log(sum(-softplus(-abs(x)) for x in logits),width)-mixed_log(sum(-softplus(abs(x)+4) for x in logits),width))
    maximum=max(v['excess_cap'] for v in single[0]['outcomes']) if width==1 else None
    return dict(width=width,loose_raw_cap=loose,fitted_marginal_raw_upper_bound=min(loose,fitted),
        fitted_excess_upper_bound=excess(min(loose,fitted),norm),single_bit_scenarios=single,exact_binary_excess_max=maximum,
        binary_can_cross_strict_cutoff=None if width!=1 else maximum>cutoff)


def binary_diagnostic(logit,norm,cutoff):
    outcomes=[]
    for bit in (0,1):
        observed_logit=float(logit) if bit else -float(logit)
        p=math.exp(-softplus(-observed_logit));conditional=math.exp(-softplus(4-observed_logit))
        unmixed=math.log(p+(1-p)*math.exp(4));mixed=math.log((.95*p+.025)/(.95*conditional+.025))
        outcomes.append(dict(native_bit_value=bit,fitted_observed_probability=p,unmixed_raw_cap=unmixed,mixed_raw_cap=mixed,
            unmixed_excess_cap=excess(unmixed,norm),mixed_excess_cap=excess(mixed,norm),
            unmixed_can_cross_strict_cutoff=excess(unmixed,norm)>cutoff,mixed_can_cross_strict_cutoff=excess(mixed,norm)>cutoff))
    return dict(cutoff=cutoff,normalizer=norm,outcomes=outcomes,source_max_of_two_can_cross=any(v['mixed_can_cross_strict_cutoff'] for v in outcomes),
        both_outcomes_can_cross=all(v['mixed_can_cross_strict_cutoff'] for v in outcomes),
        scope='Theoretical residual-box outcome supremum: finite4*tanh corrections do not attain endpoints. Not a learned predictor guarantee. Same frozen normalizer/cutoff comparison is a mechanism diagnostic only; any new scoring branch needs prospective fitting references and benign calibration.')


def admissible_positive_toy():
    correction=math.log(.1/.9)
    return dict(base_probability=.5,conditional_probability=.1,correction=correction,strictly_within_four=abs(correction)<4,
        mixed_raw_nats=math.log((.95*.5+.025)/(.95*.1+.025)),
        interpretation='Parameterization-respecting arithmetic toy only; no trained predictor, empirical outcome or additional abort predicate.')


def completed(parent,expected,guard):
    candidates=[]
    for path in sorted(parent.glob('attempt-*')):
        guard()
        if not (path/'COMPLETE.json').exists():continue
        receipt=read(path/'COMPLETE.json')
        for key,value in expected.items():same(receipt.get(key),value,'completion/'+key)
        for name,digest in receipt['files'].items():
            require(Path(name).name==name and sha(path/name,guard)==digest,'Completion artifact changed/unsafe '+name)
        candidates.append((path,receipt))
    require(len(candidates)==1,'Exactly one completed artifact required; missing/ambiguous '+str(parent))
    return candidates[0]


def checkpoint_base(folder,channel,seed,hashes,counts,guard):
    # This function is called only from audit() within execute's owned phase.
    import torch
    torch.set_num_threads(2)
    cfg=read(folder/'config.json');status=read(folder/'status.json');path=folder/'model.pt'
    require(cfg.get('channel')==channel and cfg.get('seed')==seed and cfg.get('epochs')==20 and cfg.get('pilot_steps')==0 and
        cfg.get('method_sha256')==sha(METHOD,guard) and cfg.get('cache_manifest_sha256')==sha(EXPERIMENT/'preparation/PREPARATION.json',guard) and
        status.get('status')=='complete' and status.get('epoch')==20 and status.get('formal_model') is True,'Final formal model identity')
    for source_path,digest in cfg['source_hashes'].items():require(hashes.get(source_path)==digest,'Model execution source not frozen')
    require(hashes.get(str(path))==sha(path,guard) and hashes.get(str(folder/'config.json'))==sha(folder/'config.json',guard),'Model/config not source-bound')
    require(status.get('checkpoint_sha256')==sha(path,guard) and status.get('config_sha256')==sha(folder/'config.json',guard),'Model terminal hash mismatch')
    guard(force=True)
    saved=torch.load(path,map_location='cpu',weights_only=False)
    require(saved.get('channel')==channel and saved.get('seed')==seed and saved.get('epoch')==20 and saved.get('config_sha256')==sha(folder/'config.json',guard) and
        saved.get('source_hashes')==cfg['source_hashes'] and saved.get('cache_manifest_sha256')==cfg['cache_manifest_sha256'] and
        [v.get('epoch') for v in saved.get('history',[])]==list(range(1,21)),'Checkpoint provenance/history mismatch')
    require(all(math.isfinite(v['mean_row_loss']) and v['mean_row_loss']>=0 for v in saved['history']),'Checkpoint loss history invalid')
    base=saved['model']['base_logits'].detach().cpu().numpy().copy()
    require(base.dtype==np.float32 and base.ndim==2 and base.shape[1]==64 and np.isfinite(base).all(),'Checkpoint base logits invalid')
    observed=counts['a_observed' if channel=='A' else 'b_observed'];ones=counts['a_changed' if channel=='A' else 'b_ones']
    fitted=saved['model']['fitting_counts'].detach().cpu().numpy()
    require(np.array_equal(fitted,observed) and np.all((ones>=0)&(ones<=observed)),'Checkpoint fitting counts differ')
    expected=(np.log(ones.astype(np.float64)+.5)-np.log((observed-ones).astype(np.float64)+.5)).astype(np.float32)
    require(np.allclose(base,expected,rtol=0,atol=1e-6),'Checkpoint Jeffreys base differs from accepted fitting counts')
    del saved
    guard(force=True)
    return base


def expanded_hashes(frozen,manifest):
    hashes=dict(frozen['hashes'])
    def add(path,digest):
        require(path not in hashes or hashes[path]==digest,'Conflicting frozen/packed binding');hashes[path]=digest
    for shard in manifest['shards']:
        receipt=Path(shard['directory'])/'COMPLETE.json';add(str(receipt),shard['completion_sha256'])
        for name,digest in read(receipt)['files'].items():
            require(Path(name).name==name,'Packed completion path escapes');add(str(Path(shard['directory'])/name),digest)
    for key in ('qualification','base_counts','native_layout'):add(manifest[key]['path'],manifest[key]['sha256'])
    return hashes


def audit(guard):
    pretest=read(EVALUATION/'PRETEST_FEASIBILITY.json');frozen=read(EVALUATION/'FROZEN.json')
    manifest=read(EXPERIMENT/'preparation/PREPARATION.json');hashes=expanded_hashes(frozen,manifest)
    require(frozen.get('schema')=='can-evaluation-002-v1' and pretest.get('schema')=='can-pretest-feasibility-002-v1' and pretest.get('hashes')==hashes,'Pretest expanded source identity differs')
    for path,digest in hashes.items():require(Path(path).is_absolute() and sha(path,guard)==digest,'Frozen source/input changed '+path)
    require(hashes.get(str(EXPERIMENT/'preparation/PREPARATION.json'))==sha(EXPERIMENT/'preparation/PREPARATION.json',guard),'Preparation not frozen')
    for key in ('native_layout','qualification','base_counts'):
        entry=manifest[key];require(sha(entry['path'],guard)==entry['sha256'],'Fitting input changed '+key)
    vocab=np.asarray(manifest['vocabulary'],np.int64);specs=read(manifest['native_layout']['path'])['specs'];qualification=read(manifest['qualification']['path']);counts=arrays(manifest['base_counts']['path'])
    normalizers={seed:read(EXPERIMENT/'references'/f'seed-{seed}'/'NORMALIZERS.json') for seed in SEEDS}
    for seed in SEEDS:
        for mode,table in normalizers[seed].items():
            require(mode in ('A','Bfull','Bmetadata'),'Unexpected normalizer modality')
            for key,value in table.items():require(str(int(key))==key and value['count']>0 and math.isfinite(value['center']) and math.isfinite(value['scale']) and value['scale']>=.1,'Invalid frozen normalizer')
        for name in ('NORMALIZERS.json','REFERENCE.json'):
            path=EXPERIMENT/'references'/f'seed-{seed}'/name;require(hashes.get(str(path))==sha(path,guard),'Fitting reference unbound')
    rows=[r for r in read(DATA/'metadata.json')['segments'] if r['split']=='cal']
    require(len(rows)==2 and len({r['capture'] for r in rows})==2 and all(r['role']=='benign' for r in rows),'Original two benign calibration captures required')
    require(sum((r['rows']+MAX_ROWS-1)//MAX_ROWS for r in rows)==5,'Original five calibration chunks required')
    collected=[];capture_counts=[];chunk_hashes={};aggregate_hashes={}
    for row in rows:
        guard(force=True);frames=np.load(DATA/row['file'],mmap_mode='r',allow_pickle=False)
        require(len(frames)==row['rows'] and hashes.get(str(DATA/row['file']))==sha(DATA/row['file'],guard),'Original calibration source unbound/row count')
        require(frames['timestamp'].dtype==np.float64 and frames['payload'].dtype==np.uint8 and frames['payload'].shape==(len(frames),8) and np.all(frames['label']==0),'Original benign source schema/labels differ')
        state=empty_state(vocab,row['capture']);tail=empty_tail();previous=None;parts=[];receipts=[]
        for chunk,start in enumerate(range(0,len(frames),MAX_ROWS)):
            guard();stop=min(start+MAX_ROWS,len(frames))
            expected=dict(schema='can-evaluation-chunk-002-v1',complete=True,capture=row['capture'],chunk=chunk,start_row=start,stop_row=stop,input_binding_sha256=binding(hashes),previous_complete_sha256=previous)
            path,receipt=completed(EVALUATION/'calibration'/row['capture']/f'chunk-{chunk:05d}',expected,guard)
            mandatory={'STATE_BEFORE.npz','STATE_AFTER.npz','TAIL_BEFORE.npz','TAIL_AFTER.npz','FRAME_SCORES.npy','CORE_WARNING.npy','B_NO_EVIDENCE.npy','WINDOWS.npz','CONTRIBUTIONS.json','THROUGHPUT.json'}
            require(mandatory.issubset(receipt['files']),'Mandatory chunk artifacts missing')
            for role in ('state_before','state_after','tail_before','tail_after'):require(receipt.get(role+'_sha256')==receipt['files'][role.upper()+'.npz'],'State/tail digest relation differs')
            exact_arrays(arrays(path/'STATE_BEFORE.npz'),state,'state-before');exact_arrays(arrays(path/'TAIL_BEFORE.npz'),tail,'tail-before')
            score=np.load(path/'FRAME_SCORES.npy',mmap_mode='r',allow_pickle=False);warn=np.load(path/'CORE_WARNING.npy',mmap_mode='r',allow_pickle=False);none=np.load(path/'B_NO_EVIDENCE.npy',mmap_mode='r',allow_pickle=False)
            state,expected_warning,expected_none=replay_state_and_support(frames[start:stop],start,state,specs,qualification,counts['a_observed'],normalizers,guard)
            require(np.array_equal(warn,expected_warning) and np.array_equal(none,expected_none),'Saved frame support differs from immutable source/fitting support')
            w,tail=windows_from_chunk(score,warn,none,frames['timestamp'][start:stop],frames['label'][start:stop],start,tail,guard)
            exact_arrays(arrays(path/'WINDOWS.npz'),w,'chunk-windows');exact_arrays(arrays(path/'STATE_AFTER.npz'),state,'state-after');exact_arrays(arrays(path/'TAIL_AFTER.npz'),tail,'tail-after')
            parts.append(w);previous=sha(path/'COMPLETE.json',guard);receipts.append(previous);chunk_hashes[str(path/'COMPLETE.json')]=previous
            del score,warn,none,expected_warning,expected_none
        w={key:np.concatenate([part[key] for part in parts]) for key in parts[0]}
        starts=np.arange(max(0,(len(frames)-64)//32+1),dtype=np.int64)*32
        require(np.array_equal(w['start'],starts) and np.array_equal(w['end'],starts+63),'Full original lattice omitted/duplicated')
        identity=dict(schema='can-capture-aggregation-002-v1',capture=row['capture'],phase='calibration',input_binding_sha256=binding(hashes),cutoffs=None,intervals=None,chunk_receipts=receipts)
        path,receipt=completed(EVALUATION/'aggregation/calibration'/row['capture'],dict(complete=True,identity=identity),guard)
        require(set(receipt['files'])=={'WINDOWS.npz','DETAILS.json'},'Calibration aggregation fields differ')
        exact_arrays(arrays(path/'WINDOWS.npz'),w,'aggregate-windows');same(read(path/'DETAILS.json'),{},'calibration-details')
        aggregate_hashes[str(path/'COMPLETE.json')]=sha(path/'COMPLETE.json',guard)
        capture_counts.append(dict(capture=row['capture'],full_windows=len(starts),valid_windows=int(w['valid'].sum()),invalid_windows=int((~w['valid']).sum())))
        collected.append(w);del frames,parts
        guard(force=True)
    same(pretest['capture_counts'],capture_counts,'capture-counts')
    queue=read(EXPERIMENT/'calibration-queue-v1/STATE.json')
    require(len(queue.get('completed',[]))==5 and {v['complete_path']:v['sha256'] for v in queue['completed']}==chunk_hashes,'Queue/chunk completion lineage differs')
    reports={};caps={};diagnostics={};cutoffs={};passed=True
    for si,seed in enumerate(SEEDS):
        guard();scores=np.concatenate([w['score'][w['valid'],si*3:si*3+3] for w in collected]);warning=np.concatenate([w['core_warning'][w['valid'],si] for w in collected]);none=np.concatenate([w['B_no_evidence'][w['valid'],si*2:si*2+2] for w in collected])
        report=calibration_report(scores,warning,none);reports[str(seed)]=report
        if not report['passed']:passed=False
        cuts=report['cutoffs']
        if report['passed']:cutoffs[str(seed)]=cuts
        base={channel:checkpoint_base(EXPERIMENT/'models'/channel/f'seed-{seed}',channel,seed,hashes,counts,guard) for channel in ('A','B')}
        require(all(v.shape==(len(vocab)+1,64) for v in base.values()),'Base vocabulary shape')
        taskcaps=dict(A=a_table(base['A'],normalizers[seed]['A']),Bfull=[],Bmetadata=[]);diagnostics[str(seed)]={}
        reference=read(EXPERIMENT/'references'/f'seed-{seed}'/'REFERENCE.json')
        if reference['missing_A_reference_tasks']:passed=False
        for mode,cut in (('Bfull',cuts[1]),('Bmetadata',cuts[2])):
            diagnostics[str(seed)][mode]=[]
            for spec in specs:
                guard();key=str(spec['global_index']+1)
                if not qualification[str(spec['global_index'])]['qualified']:continue
                if key not in normalizers[seed][mode]:taskcaps[mode].append(dict(field_code=int(key),missing_optional_reference=True));continue
                code=int(np.searchsorted(vocab,spec['can_id']))+1;require(code<=len(vocab) and int(vocab[code-1])==spec['can_id'],'Descriptor vocabulary differs')
                norm=normalizers[seed][mode][key];cap=field_table(base['B'][code],spec['positions_lsb'],norm,cut);cap.update(field_code=int(key),can_id=spec['can_id']);taskcaps[mode].append(cap)
                if cap['width']==1:
                    diagnostic=binary_diagnostic(base['B'][code,spec['positions_lsb'][0]],norm,cut);diagnostic.update(field_code=int(key),can_id=spec['can_id'],physical_bit=spec['positions_lsb'][0]);diagnostics[str(seed)][mode].append(diagnostic)
                    if mode=='Bfull' and not cap['binary_can_cross_strict_cutoff']:passed=False
        # Frozen source skips caps when any required cutoff is nonfinite. Keep
        # its exact table inventory, but still report descriptive binary bounds.
        if report['passed']:caps[str(seed)]=taskcaps
    positive=mixed_log(math.log(.9),1)-mixed_log(math.log(.1),1);passed&=positive>0
    for seed,report in reports.items():exact_cutoffs(pretest['calibration'][seed]['cutoffs'],report['cutoffs'])
    same(pretest['calibration'],reports,'calibration');same(pretest['caps'],caps,'caps');same(pretest['synthetic_relational_positive_raw_nats'],positive,'synthetic-positive');same(pretest['passed'],bool(passed),'scientific-pretest')
    calibration_path=EVALUATION/'CALIBRATION_FROZEN.json'
    if passed:
        for seed,values in cutoffs.items():exact_cutoffs(read(calibration_path)['cutoffs'][seed],values)
        same(read(calibration_path),dict(schema='can-calibration-002-v1',cutoffs=cutoffs,counts=reports,hashes=hashes,feasibility_sha256=sha(EVALUATION/'PRETEST_FEASIBILITY.json',guard)),'frozen-calibration')
    else:require(not calibration_path.exists(),'Failed feasibility must not freeze/release test access')
    for path,digest in hashes.items():require(sha(path,guard)==digest,'Frozen source/input changed during audit')
    return dict(schema='independent-calibration-pretest-002-audit-v1',passed=True,complete=True,scientific_pretest_passed=bool(passed),
        calibration=reports,capture_counts=capture_counts,chunk_receipt_hashes=chunk_hashes,aggregation_receipt_hashes=aggregate_hashes,
        source_hashes=hashes,binary_outcome_capacity_diagnostics=diagnostics,admissible_positive_toy=admissible_positive_toy(),goal_complete=False,
        independence_limits=['Saved frame probability/score values are not independently inferred; original source state/support, saved frame-to-window geometry/maxima/flags, full valid calibration quantile and source analytic caps are independently reconstructed.',
            'Fitting normalizers/qualification/counts are immutable hash-bound inputs, not refitted or raw-recounted by this auditor. CPU checkpoint base_logits only are extracted; no forward inference or network construction.',
            'Frozen feasibility uses maximum of two binary outcomes; it does not establish both outcomes or a common wrong state can cross, learned accuracy, or physical signal meaning.',
            'The arbitrary .1/.9 synthetic positive verifies score algebra, not Jeffreys-base/residual-box reachability or predictor learning. Same-cutoff unmixed diagnostics are not a newly calibrated detector.',
            'No original32 test capture scoring/results, detector improvement, deployment readiness or industry-grade acceptance follows.'])


def terminal(process_live):
    queue=read(EXPERIMENT/'calibration-queue-v1/STATE.json');status=read(EVALUATION/'status.json')
    require(queue.get('schema')=='accepted-calibration-only-serial-queue-002-v1' and queue.get('status') in ('complete','pretest_failed'),'Terminal calibration-only queue required')
    for pid in (queue.get('parent_pid'),queue.get('child_pid'),status.get('pid')):require(type(pid) is int and not process_live(pid),'Calibration owner live/uncertain')
    require(status.get('stage')=='finalize-calibration' and status.get('status')==('complete' if queue['status']=='complete' else 'failed'),'Final calibration terminal status differs')
    require(queue.get('child_status_sha256')==sha(EVALUATION/'status.json') and queue.get('pretest_sha256')==sha(EVALUATION/'PRETEST_FEASIBILITY.json'),'Queue terminal evidence differs')


def execute(args):
    out=Path(args.out).resolve();release_path=Path(args.review).resolve()
    require(out.parent==EXPERIMENT.resolve() and re.fullmatch('calibration-pretest-audit-attempt-[0-9]+',out.name) and not out.exists(),'Fresh fixed calibration audit attempt required')
    release=read(release_path);digest=sha(release_path)
    required=[Path(__file__).resolve(),Path(__file__).with_name('test_audit_calibration_pretest_002.py').resolve()]+[Path(__file__).with_name(n).resolve() for n in ('audit_reference_002_v2.py','run_owned_audit.py','resource_budget_002.py','evaluate_002_chunked.py','evaluate_002_chunked_guarded.py','reference_002.py','scoring_002.py','chunked_state_002.py','features_002.py','native_fields_002.py')]
    require(release.get('passed') is True and 'pretest_audit' in release.get('approved_phases',[]) and release.get('method_sha256')==sha(METHOD) and bool(release.get('review_receipts')),'Exact root pretest audit release required')
    require(set(map(str,required)).issubset(release.get('source_hashes',{})),'Required auditor/helper source binding missing')
    inputs=release.get('input_hashes',{});mandatory=[EVALUATION/n for n in ('PRETEST_FEASIBILITY.json','FROZEN.json','status.json')]+[EXPERIMENT/'preparation/PREPARATION.json',EXPERIMENT/'calibration-queue-v1/STATE.json']
    mandatory.extend(EXPERIMENT/'models'/channel/f'seed-{seed}'/'status.json' for channel in ('A','B') for seed in SEEDS)
    require(set(map(str,mandatory)).issubset(inputs),'Calibration/queue input binding incomplete')
    bindings={}
    for group in (release['source_hashes'],release['review_receipts'],inputs,{str(METHOD):release['method_sha256']}):
        for path,value in group.items():require(path not in bindings or bindings[path]==value,'Conflicting audit binding');bindings[path]=value
    from run_owned_audit import numerical_lease,process_live,resources
    from resource_budget_002 import check_budget
    terminal(process_live)
    with numerical_lease(ROOT,'independent-calibration-pretest-002-audit',out=out):
        terminal(process_live);started=time.monotonic();resources(EXPERIMENT);check_budget(EXPERIMENT,planned_extra_bytes=8*1024**2);out.mkdir()
        guard=ReadOnlyAuditGuard(EXPERIMENT,started,resources,check_budget)
        def write(name,value):
            encoded=(json.dumps(safe(value),indent=2,allow_nan=False)+'\n').encode('utf-8');require(len(encoded)<=4*1024**2,'Audit receipt exceeds4MiB bound')
            guard(force=True);check_budget(EXPERIMENT,planned_extra_bytes=len(encoded))
            with (out/name).open('xb') as stream:stream.write(encoded);stream.flush();os.fsync(stream.fileno())
        try:
            for path,value in bindings.items():require(Path(path).is_absolute() and sha(path,guard)==value,'Released input/source changed '+path)
            accepted=release.get('reference_audit_receipts',{})
            require(set(accepted)==set(map(str,SEEDS)),'All three independent fitting reference audits required')
            for seed,path in accepted.items():
                require(path in release['review_receipts'],'Fitting reference audit not root bound')
                receipt=read(path)
                require(receipt.get('passed') is True and receipt.get('complete') is True and receipt.get('seed')==int(seed) and
                    receipt.get('reference_receipt_sha256')==sha(EXPERIMENT/'references'/f'seed-{seed}'/'REFERENCE.json',guard),'Matching independent fitting reference audit required')
            for channel in ('A','B'):
                for seed in SEEDS:
                    status=read(EXPERIMENT/'models'/channel/f'seed-{seed}'/'status.json')
                    require(type(status.get('pid')) is int and not process_live(status['pid']),'Model worker live/uncertain')
            write('FROZEN.json',dict(release=str(release_path),release_sha256=digest,bindings=bindings))
            load_numpy();result=audit(guard)
            for path,value in bindings.items():require(sha(path,guard)==value,'Audit input/source changed '+path)
            terminal(process_live);require(sha(release_path,guard)==digest,'Root release changed');guard(force=True)
            result.update(auditor_sha256=sha(Path(__file__),guard),fixture_sha256=sha(Path(__file__).with_name('test_audit_calibration_pretest_002.py'),guard),root_release_sha256=digest,wall_seconds=time.monotonic()-started)
            write('AUDIT.json',result);return result
        except BaseException as error:
            write('FAILURE.json',dict(passed=False,complete=False,error=repr(error),preserve_attempt=True));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',required=True);parser.add_argument('--review',required=True)
    print(json.dumps(execute(parser.parse_args())))
