"""Independent003 fixed-bank capability audit; stdlib-only import.
Future owned stage: saved logits + probability kernels, NEVER neural forward.
"""
import os
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_k]='2'
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import time

ROOT=Path(__file__).resolve().parents[2]/'outputs/detector-engineering/autonomous'
EXPERIMENT=ROOT/'experiments/003-elementary-conditional-evidence'
BANK=EXPERIMENT/'bank-v1'
CACHE=ROOT/'experiments/002-change-and-conditional-evidence/preparation/PREPARATION.json'
METHOD_SHA='f2943d0868a18de0e78f13cff93c5f5a18f9778875e5ba6afd0ef4ec5d5e4490'
FORMAT_SHA='1e7886915d3a0c1e291789b8933c9472c6397a7a369bf5168e2982b313cca349'
CACHE_SHA='fdc12e9d6b5046a8340fafcc2851d2562b1abf248452b57bba2defb867e38884'
SEEDS=(42,43,44)
ARMS=('P0S1','P1S0','P1S1')
KINDS=('elementary-bit-max','mixed-field-MAD','elementary-bit-max')
ROWS=174602
QUERIES=693944
BITS=3673222
LIMIT=32*1024**2
np=None

def need(x,message):
    if not x:raise ValueError(message)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p,guard=lambda:None):
    h=hashlib.sha256();guard()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b);guard()
    return h.hexdigest()
def load_numpy():
    global np
    if np is None:import numpy;np=numpy
def array_hash(x):
    h=hashlib.sha256();h.update(x.dtype.str.encode());h.update(json.dumps(x.shape).encode());h.update(x.tobytes());return h.hexdigest()
def merged(value):
    out={}
    for group in ('source_hashes','input_hashes','review_receipts'):
        need(type(value.get(group)) is dict,'Complete original phase binding maps')
        for p,h in value[group].items():need(Path(p).is_absolute() and Path(p).resolve()==Path(p) and type(h) is str and re.fullmatch('[0-9a-f]{64}',h) and (p not in out or out[p]==h),'Canonical conflict-free exact SHA256 provenance');out[p]=h
    return out
def same(a,b,where='report'):
    need(type(a) is type(b),where+' type')
    if isinstance(b,dict):
        need(set(a)==set(b),where+' keys')
        for k in b:same(a[k],b[k],where+'/'+str(k))
    elif isinstance(b,list):
        need(len(a)==len(b),where+' length')
        for i,(x,y) in enumerate(zip(a,b)):same(x,y,where+'/'+str(i))
    else:need(a==b,where+' exact arithmetic/value')

def bit_nll(z,y):
    """Independent stable binary arithmetic in float64 from immutable f32 logits."""
    z=np.asarray(z);y=np.asarray(y)
    need(z.dtype==np.float32 and np.isfinite(z).all() and np.all((y==0)|(y==1)),'Exact finite saved logits/binary values')
    return np.logaddexp(0.,np.where(y,-z.astype(np.float64),z.astype(np.float64)))

def elementary(z,base,y,target,present,available):
    need(z.shape==base.shape==y.shape==target.shape==present.shape and z.shape[1]==64,'Full64 bit layouts')
    valid=available&target.any(1)&~(target&~present).any(1)
    contrast=np.maximum(0.,bit_nll(z,y)-bit_nll(base,y));contrast=np.where(target&valid[:,None],contrast,0.)
    result=contrast.max(1).astype(np.float32);result[~valid]=np.nan
    need(np.isfinite(result[valid]).all(),'Persisted S1 overflow');return result

def native_kernel(z,base,y,target,present,available,device,guard=lambda:None):
    """Accepted LOW-LEVEL original native64 f32 law only, not caller predicates."""
    import torch
    from network_002 import native_field_log_mass,shared_uniform_ratio
    need(len(z)<=512 and z.dtype==base.dtype==y.dtype==np.float32 and target.dtype==present.dtype==available.dtype==np.bool_,'Original native float32/mask domain')
    need(z.shape==base.shape==y.shape==target.shape==present.shape and z.shape[1]==64 and available.shape==(len(z),),'Native64 bounded shape')
    guard();t=[torch.from_numpy(np.ascontiguousarray(v)).to(device) for v in (z,base,y,target,present,available)]
    with torch.no_grad():
        c=native_field_log_mass(t[0],t[2],t[3],t[4],t[5]);m=native_field_log_mass(t[1],t[2],t[3],t[4],t[5]);value=shared_uniform_ratio(c['log_mass'],m['log_mass'],c['width'],c['available'])['score'].cpu().numpy()
    need(value.dtype==np.float32,'Original S0 output f32');guard();return value.astype(np.float64)

def raw_equal(a,b):
    need(a.dtype==b.dtype==np.float64 and a.shape==b.shape and np.array_equal(np.isnan(a),np.isnan(b)) and a[np.isfinite(a)].tobytes()==b[np.isfinite(b)].tobytes() and not np.isinf(a).any() and not np.isinf(b).any(),'EXACT original-device S0 observed/replicated parity; no tolerance')

def normalized(raw,fields,table,available):
    out=np.full(len(fields),np.nan,np.float32)
    for q in np.flatnonzero(available):
        norm=table.get(str(int(fields[q])))
        if norm is None:continue
        need(norm['count']>0 and math.isfinite(norm['center']) and math.isfinite(norm['scale']) and norm['scale']>=.1,'Frozen complete-fit normalizer')
        out[q]=np.maximum(0.,(float(raw[q])-norm['center'])/norm['scale'])
    need(not np.isinf(out).any(),'Persisted S0 normalization overflow');return out

def rescore(logits,base,y,target,present,available,fields,saved_raw,tables,device,guard=lambda:None,kernel=None):
    """All observations and ALL query-local physical target flips, independently."""
    kernel=native_kernel if kernel is None else kernel;n=len(fields)
    need(logits.dtype==np.float32 and logits.shape==(4,n,64) and np.isfinite(logits).all(),'Four finite saved f32 paths')
    observed=np.full((3,2,n),np.nan,np.float32);binary=target.sum(1)==1;changed=np.full_like(observed,np.nan)
    for lo in range(0,n,512):
        sl=slice(lo,min(n,lo+512))
        for mode in (0,1):
            observed[0,mode,sl]=elementary(logits[mode,sl],base[sl],y[sl],target[sl],present[sl],available[sl]);observed[2,mode,sl]=elementary(logits[mode+2,sl],base[sl],y[sl],target[sl],present[sl],available[sl])
            raw=kernel(logits[mode+2,sl],base[sl],y[sl],target[sl],present[sl],available[sl],device,guard);raw_equal(raw,saved_raw[mode,sl]);observed[1,mode,sl]=normalized(raw,fields[sl],tables[mode],available[sl])
    h=hashlib.sha256();pairs=[];count=0
    def flush():
        nonlocal count
        if not pairs:return
        q=np.array([v[0] for v in pairs],np.int64);bits=np.array([v[1] for v in pairs],np.int64);new=y[q].copy();new[np.arange(len(q)),bits]=1-new[np.arange(len(q)),bits]
        values=np.full((3,2,len(q)),np.nan,np.float32)
        for mode in (0,1):
            # An unchanged observation MUST reproduce the saved original rawS0
            # even in this replicated flip-batch geometry before its flip counts.
            check=kernel(logits[mode+2,q],base[q],y[q],target[q],present[q],available[q],device,guard);raw_equal(check,saved_raw[mode,q])
            raw=kernel(logits[mode+2,q],base[q],new,target[q],present[q],available[q],device,guard);values[1,mode]=normalized(raw,fields[q],tables[mode],available[q])
            values[0,mode]=elementary(logits[mode,q],base[q],new,target[q],present[q],available[q]);values[2,mode]=elementary(logits[mode+2,q],base[q],new,target[q],present[q],available[q])
        for j,query in enumerate(q):
            if binary[query]:changed[:,:,query]=values[:,:,j]
        identity=np.empty(len(q),dtype=[('query','<i8'),('physical_bit','<i8'),('outcome','u1'),('available','?')]);identity['query']=q;identity['physical_bit']=bits;identity['outcome']=y[q,bits].astype(np.uint8);identity['available']=available[q]
        h.update(identity.tobytes());h.update(values.tobytes());count+=len(q);pairs.clear();guard()
    for query in range(n):
        for bit in np.flatnonzero(target[query]):
            pairs.append((query,int(bit)))
            if len(pairs)==512:flush()
    flush();need(count==int(target.sum()),'Every binary/wide/absent bit probe conserved')
    return observed,changed,dict(target_bit_flips=count,sha256=h.hexdigest(),scope='Selected-query target-only counterfactuals, including unavailable and wide fields; not packet attacks')

def replacements(values,rows,selected,flips,row_count):
    """Independent per-frame scans, retaining ALL wide queries and tied maxima."""
    need(values.dtype==flips.dtype==np.float32 and len(values)==len(rows),'Persisted frame substitution domain')
    byrow={}
    for q,row in enumerate(rows):byrow.setdefault(int(row),[]).append(q)
    actual=np.zeros(len(selected),np.float32);changed=np.zeros_like(actual);absent=np.ones(len(selected),bool);newabs=np.ones_like(absent)
    for j,q in enumerate(selected):
        group=byrow[int(rows[q])];current=[float(values[k]) for k in group if math.isfinite(float(values[k]))]
        other=[float(values[k]) for k in group if k!=q and math.isfinite(float(values[k]))]
        if current:actual[j]=max(current);absent[j]=False
        if math.isfinite(float(flips[j])):other.append(float(flips[j]))
        if other:changed[j]=max(other);newabs[j]=False
    return actual,absent,changed,newabs

def stable_mean(v):
    need(len(v)>0 and np.isfinite(v).all(),'Common finite proper loss population');largest=float(v.max());return 0. if largest==0 else float(np.mean(v/largest,dtype=np.float64)*largest)

def report_arms(identity,scores,flip,logits,captures,tasks,cutoffs,guard=lambda:None):
    """Independent stratum construction/predicates; no witness_gate import."""
    need(len(identity)==QUERIES and scores.shape==flip.shape==(3,3,2,QUERIES) and logits.shape==(3,4,QUERIES),'Entire fixed query population; no omitted contexts')
    need(scores.dtype==flip.dtype==logits.dtype==np.float32 and np.isfinite(logits).all(),'Exact persisted score/logit domains')
    need(not np.isinf(scores).any() and not np.isinf(flip).any() and np.all(scores[np.isfinite(scores)]>=0) and np.all(flip[np.isfinite(flip)]>=0),'Finite nonnegative available query scores')
    need(not (np.isfinite(scores)&~identity['available'][None,None,None,:]).any(),'No score for unsupported context')
    need(np.all((identity['global_row']>=0)&(identity['global_row']<ROWS)) and np.all(identity['capture']<len(captures)) and np.all((identity['outcome']==0)|(identity['outcome']==1)),'Declared source/capture/outcome domains')
    need(len(set(zip(identity['global_row'].tolist(),identity['field_code'].tolist())))==len(identity),'Exactly once source/task identities')
    binary=np.flatnonzero(identity['width']==1);where=np.full(len(identity),-1,np.int64);where[binary]=np.arange(len(binary));reports={}
    need(np.array_equal(np.isfinite(scores[:,:,:,binary]),np.isfinite(flip[:,:,:,binary])),'All binary flips preserve score support')
    need(sum(int((identity['field_code'][binary]==t).sum()) for t in tasks)==len(binary),'All declared binary contexts, none omitted')
    for ai,arm in enumerate(ARMS):
        strata=[];passing={str(s):[] for s in SEEDS};totalwitness=0;path=0 if ai==0 else 2;frames={}
        for si,_ in enumerate(SEEDS):
            for mode in (0,1):frames[si,mode]=replacements(scores[si,ai,mode],identity['global_row'],binary,flip[si,ai,mode,binary],ROWS)
        for task in tasks:
            selected=np.flatnonzero((identity['field_code']==task)&(identity['width']==1));byseed={}
            for si,seed in enumerate(SEEDS):
                guard();cuts=cutoffs[str(seed)];cf=float(cuts[arm+'_full']);cm=float(cuts[arm+'_metadata']);need(math.isfinite(cf) and math.isfinite(cm) and cf>=0 and cm>=0,'Own exact finite full/meta cutoffs')
                q=scores[si,ai,0,selected];fl=flip[si,ai,0,selected];available=np.isfinite(q)&np.isfinite(scores[si,ai,1,selected]);input_available=identity['available'][selected]
                need(not (available&~input_available).any(),'No invented input support')
                f,fa,_,_=frames[si,0];_,_,mf,ma=frames[si,1];loc=where[selected];fullframe=f[loc];metaframe=mf[loc]
                need(not (available&(fa[loc]|ma[loc])).any(),'Available selected query belongs to available frames')
                sign=identity['outcome'][selected].astype(np.int64)*2-1;full=logits[si,path,selected];meta=logits[si,path+1,selected];marg=identity['marginal'][selected]
                pred=dict(score_available=available,actual_query_below_cutoff=available&(q.astype(np.float64)<=cf),actual_full_frame_below_cutoff=fullframe.astype(np.float64)<=cf,legal_full_probability_above_metadata=sign*full.astype(np.float64)>sign*meta.astype(np.float64),legal_full_probability_above_marginal=sign*full.astype(np.float64)>sign*marg.astype(np.float64),flipped_full_query_crosses=available&(fl.astype(np.float64)>cf),flipped_metadata_full_frame_below_cutoff=metaframe.astype(np.float64)<=cm)
                witness=np.logical_and.reduce(list(pred.values()));totalwitness+=int(witness.sum());lossfull=bit_nll(full,identity['outcome'][selected]);lossmeta=bit_nll(meta,identity['outcome'][selected]);passcaps={0:[],1:[]}
                for outcome in (0,1):
                    for ci,capture in enumerate(captures):
                        take=np.flatnonzero((identity['outcome'][selected]==outcome)&(identity['capture'][selected]==ci));take=take[np.argsort(identity['global_row'][selected[take]],kind='stable')];common=take[input_available[take]];n=len(common)
                        fm=stable_mean(lossfull[common]) if n else None;mm=stable_mean(lossmeta[common]) if n else None;adv=mm-fm if n else None;competent=bool(n and adv>1e-6);wit=take[witness[take]];scored=int(available[take].sum());reasons=[]
                        if not len(take):reasons.append('absent_declared_outcome_capture')
                        if not n:reasons.append('no_common_available_contexts')
                        if not scored:reasons.append('no_score_available_contexts')
                        if not competent:reasons.append('no_full_NLL_advantage_gt1e-6')
                        if not len(wit):reasons.append('no_context_crossing_witness')
                        passed=competent and bool(len(wit))
                        if passed:passcaps[outcome].append(capture)
                        strata.append(dict(seed=seed,task=task,outcome=outcome,capture=capture,contexts=len(take),common_input_available=n,score_available=scored,unavailable_input=len(take)-n,full_mean_NLL=fm,metadata_mean_NLL=mm,metadata_minus_full_NLL=adv,competent=competent,witness_count=len(wit),witness_global_rows=[int(v) for v in identity['global_row'][selected[wit]]],predicate_failure_counts={key:int((~flag[take]).sum()) for key,flag in pred.items()},passed=passed,reasons=reasons))
                byseed[str(seed)]=all(len(passcaps[y])>=2 for y in (0,1))
            for seed in SEEDS:
                if byseed[str(seed)]:passing[str(seed)].append(task)
        common=set(tasks)
        for seed in SEEDS:common&=set(passing[str(seed)])
        reports[arm]=dict(arm=arm,score_kind=KINDS[ai],score_dtype='float32',passed=bool(common),common_tasks=sorted(common),passing_tasks_by_seed=passing,strata=strata,declared_tasks=tasks,declared_captures=list(captures),strata_denominator=len(tasks)*3*2*len(captures),declared_contexts_per_seed=len(binary),witness_contexts=totalwitness,test_permission=False)
    return dict(arms=reports,candidate='P1S1',candidate_gate_passed=reports['P1S1']['passed'],test_permission=False,controls_can_replace_candidate=False)

def checkpoint_bases(cache,release,guard):
    """CPU hash-bound checkpoint buffers only; no network construction/forward."""
    import torch
    from network_002 import jeffreys_bit_logits
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    with np.load(cache.manifest['base_counts']['path'],allow_pickle=False) as z:ones=z['b_ones'].copy();counts=z['b_observed'].copy()
    expected=jeffreys_bit_logits(torch.from_numpy(ones),torch.from_numpy(counts));base=None
    for seed in SEEDS:
        for kind in ('P0','P1'):
            folder=ROOT/'experiments/002-change-and-conditional-evidence/models/B'/f'seed-{seed}' if kind=='P0' else EXPERIMENT/'models/P1'/f'seed{seed}'
            path=folder/('model.pt' if kind=='P0' else 'checkpoint.pt');cfg=read(folder/'config.json');status=read(folder/'status.json')
            for p in (path,folder/'config.json',folder/'status.json'):need(release['input_hashes'].get(str(p))==sha(p,guard),'Exact final model input hash')
            need(cfg.get('seed')==seed and cfg.get('epochs')==20 and cfg.get('pilot_steps')==0 and cfg.get('cache_manifest_sha256')==CACHE_SHA and status.get('formal_model') is True and status.get('epoch')==20 and status.get('status')=='complete' and status.get('pid') in release['terminal_workers'] and status.get('checkpoint_sha256')==release['input_hashes'][str(path)] and status.get('config_sha256')==release['input_hashes'][str(folder/'config.json')],'Final/nonpilot checkpoint JSON identity')
            guard();saved=torch.load(path,map_location='cpu',weights_only=False);state=saved['model']
            need(saved.get('seed')==seed and saved.get('epoch')==20 and saved.get('cache_manifest_sha256')==CACHE_SHA and saved.get('config_sha256')==status['config_sha256'] and saved.get('source_hashes')==cfg.get('source_hashes') and [r['epoch'] for r in saved['history']]==list(range(1,21)),'Actual checkpoint final history/lineage')
            need(cfg.get('channel')=='B' and cfg.get('method_sha256')==(METHOD_SHA if kind=='P1' else '696f0a4f63bdc2d3330c6adedaf0f6cd592c17dda5e06036bacbd1f8544a90ee'),'Exact original P0/P1 method identity')
            if kind=='P1':need(cfg.get('kind')=='P1' and saved.get('kind')=='P1' and saved.get('pilot') is False and saved.get('method_sha256')==METHOD_SHA and status.get('phase')=='003-train','Fresh formal P1 not toy/pilot')
            for p,h in cfg['source_hashes'].items():need(release['source_hashes'].get(p)==h==sha(p,guard),'Original checkpoint execution source current/root-bound')
            need(all(isinstance(v,torch.Tensor) and v.device.type=='cpu' and (not v.is_floating_point() or torch.isfinite(v).all().item()) for v in state.values()),'Finite CPU checkpoint tensors')
            need(state['base_logits'].dtype==expected.dtype==torch.float32 and state['fitting_counts'].dtype==torch.int64 and torch.equal(state['base_logits'],expected) and torch.equal(state['fitting_counts'],torch.from_numpy(counts)),'Actual checkpoint full-fitting marginal/count identity and dtype')
            current=state['base_logits'].numpy().copy();need(base is None or np.array_equal(base,current),'Allsix bases identical');base=current;del saved,state
    return base

def population(cache,release,base,guard):
    """Accepted independent bank-audit codec/geometry, no producer bank helpers."""
    import audit_bank_003 as independent
    independent.load_numpy();document=read(BANK/'BANK.json');freeze_sha=sha(BANK/'FROZEN.json',guard);normalizers=read(BANK/'NORMALIZERS.json')['tables']
    need(document.get('complete') is True and document.get('source_rows')==ROWS and document.get('total_queries')==QUERIES and document.get('total_target_bits')==BITS and document.get('seed_order')==list(SEEDS) and document.get('batch_rows')==512 and len(document['batches'])==(ROWS+511)//512,'Complete original fixed bank')
    scores=np.full((3,3,2,QUERIES),np.nan,np.float32);flipped=np.full_like(scores,np.nan);binary_logits=np.zeros((3,4,QUERIES),np.float32)
    identity=np.empty(QUERIES,dtype=[('global_row','i8'),('field_code','i8'),('capture','u1'),('outcome','u1'),('available','?'),('width','u1'),('marginal','f4')]);cursor=totalbits=totalrows=0;digests=[];receipts={}
    for bi,entry in enumerate(document['batches']):
        guard();lo=bi*512;hi=min(ROWS,lo+512);relative=Path(entry['directory']);need(not relative.is_absolute() and '..' not in relative.parts,'Canonical relative bank batch');directory=BANK/relative
        need(directory.parent==BANK/'batches'/f'batch-{bi:04d}' and re.fullmatch('attempt-[1-9][0-9]*',directory.name),'Original batch order/namespace')
        receipt=read(directory/'COMPLETE.json');need(sha(directory/'COMPLETE.json',guard)==entry['completion_sha256'],'Frozen bank completion hash')
        checked=independent.audit_batch(directory,receipt,bi,lo,hi,freeze_sha,cache,guard);receipts.update(checked['artifact_hashes'])
        packed=cache.batch(lo,hi);index,positions,qr,bits=independent.geometry(packed,np.arange(lo,hi,dtype=np.int64),cache.specs,cache.qualification,cache.vocab);n=len(index);sl=slice(cursor,cursor+n)
        need(cursor+n<=QUERIES,'Fixed query allocation');identity['global_row'][sl]=index['global_row'];identity['field_code'][sl]=index['field_code'];identity['capture'][sl]=np.searchsorted(cache.ends,index['global_row'],side='right');identity['available'][sl]=index['available'];identity['width'][sl]=[len(p) for p in positions];identity['outcome'][sl]=0;identity['marginal'][sl]=0
        target=np.zeros((n,64),bool)
        for q,p in enumerate(positions):target[q,p]=True
        y=np.unpackbits(packed['payload'][qr],axis=1,bitorder='little').astype(np.float32);present=np.arange(64)[None,:]<packed['dlc'][qr,None]*8;marginal=base[packed['id_code'][qr]]
        for q,p in enumerate(positions):
            if len(p)==1:identity['outcome'][cursor+q]=int(y[q,p[0]]);identity['marginal'][cursor+q]=marginal[q,p[0]]
        for si,seed in enumerate(SEEDS):
            saved=np.load(directory/f'seed{seed}-LOGITS.npy',mmap_mode='r',allow_pickle=False);raw=np.load(directory/f'seed{seed}-P1S0.npy',mmap_mode='r',allow_pickle=False);expanded=np.zeros((4,n,64),np.float32)
            for q,p in enumerate(positions):expanded[:,q,p]=saved[:,int(index['bit_offset'][q]):int(index['bit_offset'][q])+len(p)]
            a,b,d=rescore(expanded,marginal,y,target,present,index['available'],index['field_code'],np.asarray(raw),(normalizers[str(seed)]['full'],normalizers[str(seed)]['metadata']),release['device'],guard)
            scores[si,:,:,sl]=a;flipped[si,:,:,sl]=b;digests.append(dict(batch=bi,seed=seed,queries=n,**d))
            for q,p in enumerate(positions):
                if len(p)==1:binary_logits[si,:,cursor+q]=expanded[:,q,p[0]]
            del saved,raw,expanded
        cursor+=n;totalbits+=bits;totalrows+=hi-lo
    need((cursor,totalbits,totalrows)==(QUERIES,BITS,ROWS),'ALL source rows/query/bit conservation')
    return identity,scores,flipped,binary_logits,digests,receipts

CORE=('evaluate_calibration_003.py','test_evaluate_calibration_003.py','chunked_state_003.py','window_trace_003.py','chunked_state_002.py','bank_003.py','reference_bank_003.py','features_002.py','native_fields_002.py','decoder.py','network_002.py','network_003.py','inference_003.py','scoring_002.py','scoring_003.py','run_owned_audit.py','resource_budget_003.py')
BANK_SOURCE=('bank_003.py','decoder.py','reference_bank_003.py','test_reference_bank_003.py','run_owned_audit.py','qualify_learning_003.py','features_002.py','resource_budget_003.py','pilot_profile_003.py','test_bank_003.py','native_fields_002.py','scoring_002.py','inference_003.py','scoring_003.py','network_002.py','network_003.py')

def source_receipt(phase,name,schema,names,rootmap,guard):
    path=ROOT/name;accepted=read(path);wanted={str(Path(__file__).with_name(n).resolve()) for n in names}
    need(phase['review_receipts'].get(str(path))==rootmap.get(str(path))==sha(path,guard),'Canonical SOURCE receipt bound')
    need(accepted.get('schema')==schema and accepted.get('passed') is True and wanted<=set(accepted.get('source_hashes',{})),'Exact SOURCE schema/full required dependencies')
    for p,h in accepted['source_hashes'].items():need(phase['source_hashes'].get(p)==rootmap.get(p)==h==sha(p,guard),'Accepted current complete SOURCE identity')

def phase_closure(path,scope,root_release,guard,device=False):
    rootmap=merged(root_release);need(root_release['input_hashes'].get(str(path))==sha(path,guard),'Original actual phase bound')
    phase=read(path);schemas={'003-bank':'can003-owned-fitting-bank-release-v1','003-reference':'can003-owned-fitting-reference-release-v1','003-bank-audit':'can003-owned-bank-audit-release-v1','003-calibration-chunk':'can003-owned-calibration-release-v1','003-calibration-finalize':'can003-owned-calibration-finalize-release-v1','003-calibration-audit':'can003-owned-calibration-audit-release-v1'};schema=schemas.get(scope,root_release.get('upstream_release_schemas',{}).get(scope))
    if scope in schemas and scope in root_release.get('upstream_release_schemas',{}):need(root_release['upstream_release_schemas'][scope]==schemas[scope],'Root-pinned registry phase schema mismatch')
    need(type(schema) is str and bool(schema) and phase.get('schema')==schema and phase.get('passed') is True and phase.get('approved_phases')==[scope] and phase.get('method_sha256')==METHOD_SHA and phase.get('format_sha256')==FORMAT_SHA,'Exact actual phase schema/passed/scope/method/format')
    need(phase.get('cache_manifest_sha256',CACHE_SHA)==CACHE_SHA and phase['input_hashes'].get(str(CACHE))==CACHE_SHA,'Exact original cache input identity')
    if scope not in ('003-bank','003-reference'):need(phase.get('cache_manifest_sha256')==CACHE_SHA,'Nonhistorical phase requires explicit cache identity')
    if device:need(phase.get('device')==root_release['device'],'Original probability device context')
    values=merged(phase)
    for p,h in values.items():need(rootmap.get(p)==h==sha(p,guard),'Every transitive phase binding present/same/current')
    return phase,values

def bank_completion_context(audit,release,rootmap,guard):
    """Exact original audited release and successful final bank PHASE witness."""
    original=Path(release['bank_release']);original_hash=sha(original,guard)
    need(original.is_absolute() and original.resolve()==original and release['input_hashes'].get(str(original))==rootmap.get(str(original))==original_hash,'Original bank release exact root binding')
    need(audit.get('bank_release_path')==str(original) and audit.get('bank_release_sha256')==original_hash,'Actual bank audit original release path/hash differs')
    phase_path=Path(release['bank_phase_receipt']);need(phase_path.is_absolute() and phase_path.resolve()==phase_path and phase_path.parent==BANK and re.fullmatch('PHASE-[0-9]+[.]json',phase_path.name),'Canonical original final bank PHASE')
    need(release['input_hashes'].get(str(phase_path))==rootmap.get(str(phase_path))==sha(phase_path,guard),'Final bank PHASE root binding')
    bank_path=BANK/'BANK.json';freeze_path=BANK/'FROZEN.json'
    for p in (bank_path,freeze_path):need(release['input_hashes'].get(str(p))==rootmap.get(str(p))==sha(p,guard),'Final bank manifest/freeze current root binding')
    audit_phase_path=Path(release['bank_audit_release']);need(release['input_hashes'].get(str(audit_phase_path))==rootmap.get(str(audit_phase_path))==sha(audit_phase_path,guard),'Original bank audit anchor phase root-bound')
    audit_phase=read(audit_phase_path)
    need(audit_phase.get('schema')=='can003-owned-bank-audit-release-v1' and audit_phase.get('passed') is True and audit_phase.get('approved_phases')==['003-bank-audit'] and audit_phase.get('method_sha256')==METHOD_SHA and audit_phase.get('format_sha256')==FORMAT_SHA and audit_phase.get('cache_manifest_sha256')==CACHE_SHA,'Actual independent bank audit anchor phase')
    need(audit_phase.get('bank_phase_receipt')==str(phase_path) and audit_phase['input_hashes'].get(str(phase_path))==sha(phase_path,guard),'PHASE path/hash anchored in original immutable bank audit phase, including worker identity')
    for p in (original,bank_path,freeze_path):need(audit_phase['input_hashes'].get(str(p))==rootmap.get(str(p))==sha(p,guard),'Original bank audit anchored manifest/freeze/release context')
    document=read(bank_path);phase=read(phase_path)
    need(document.get('schema')=='can003-bank-v1' and document.get('complete') is True and (document.get('source_rows'),document.get('total_queries'),document.get('total_target_bits'))==(ROWS,QUERIES,BITS),'Successful full original bank manifest')
    need(set(phase)=={'result','release_sha256','freeze_sha256','pid','wall_seconds'} and type(phase['pid']) is int and phase['pid']>0 and phase['pid'] in release['terminal_workers'] and type(phase['wall_seconds']) in (int,float) and math.isfinite(phase['wall_seconds']) and phase['wall_seconds']>=0,'Original final bank PHASE terminal worker/context')
    need(phase['release_sha256']==original_hash and phase['freeze_sha256']==sha(freeze_path,guard),'Original final bank PHASE release/freeze identity')
    same(phase['result'],document,'Successful final PHASE exact result, never partial outcome')
    need(audit.get('bank_sha256')==sha(bank_path,guard) and audit.get('bank_freeze_sha256')==sha(freeze_path,guard),'Actual bank audit successful manifest/freeze identity')
    return {str(p):sha(p,guard) for p in (original,phase_path,bank_path,freeze_path,audit_phase_path)}

def end_conservation(inputs,artifacts,cache_artifacts,release_path,release_sha,freeze_path,freeze_sha,guard):
    """Recheck every observed dependency, including non-root-enumerated cache files."""
    for label,values in (('root',inputs),('bank',artifacts),('selected-cache',cache_artifacts)):
        for p,h in values.items():need(sha(p,guard)==h,label+' input/artifact changed at audit completion')
    need(sha(release_path,guard)==release_sha,'Original root release changed at completion')
    need(sha(freeze_path,guard)==freeze_sha,'Own original audit FROZEN changed at completion')

def producer_result_identity(result,freeze,done,producer_phase,result_path,terminal_workers,guard):
    """Bind the report's own execution claims to its sealed original producer."""
    need(result.get('root_release_sha256')==sha(producer_phase,guard)==freeze.get('root_release_sha256'),'Witness result original producer phase identity')
    need(result.get('frozen_sha256')==sha(result_path.with_name('FROZEN.json'),guard),'Witness result original producer FROZEN identity')
    pid=result.get('worker_pid')
    need(type(pid) is int and pid>0 and type(done.get('pid')) is int and pid==done['pid'] and pid in terminal_workers,'Witness result exact positive terminal producer worker identity')

def prerequisites(release,guard):
    rootmap=merged(release);result_path=Path(release['witness_result']);need(result_path.name=='WITNESS.json' and result_path.parent.parent==EXPERIMENT and re.fullmatch('witness-bank-attempt-[1-9][0-9]*',result_path.parent.name),'Canonical actual witness output')
    for p in (result_path,result_path.with_name('FROZEN.json'),result_path.with_name('COMPLETE.json')):need(rootmap.get(str(p))==sha(p,guard),'Complete actual producer artifacts bound')
    result=read(result_path);need(result.get('schema')=='can003-fixed-bank-witness-result-v1' and result.get('scope')=='IN_SAMPLE_CAPABILITY_ONLY' and result.get('complete') is True and result.get('method_sha256')==METHOD_SHA and result.get('format_sha256')==FORMAT_SHA and result.get('cache_manifest_sha256')==CACHE_SHA and result.get('device')==release['device'] and result.get('test_permission') is False and result.get('independent_actual_acceptance') is False and result.get('actual_acceptance_still_required') is True and result.get('goal_complete') is False,'Actual producer capability-only identity')
    freeze=read(result_path.with_name('FROZEN.json'));producer_phase=Path(freeze['root_release']);need(freeze['root_release_sha256']==sha(producer_phase,guard),'Producer original phase hash')
    pp,pmap=phase_closure(producer_phase,'003-witness-bank',release,guard,True);same(freeze['bindings'],pmap,'Complete original producer freeze')
    source_receipt(pp,'WITNESS_BANK_SOURCE_ACCEPTANCE_003.json','can-witness-bank-source-acceptance-003-v1',CORE+('evaluate_witness_bank_003.py','test_evaluate_witness_bank_003.py','witness_gate_003.py','test_witness_gate_003.py'),rootmap,guard)
    done=read(result_path.with_name('COMPLETE.json'));need(done.get('schema')=='can003-fixed-bank-witness-complete-v1' and done.get('complete') is True and done.get('pid') in release['terminal_workers'] and done['files'].get('WITNESS.json')==sha(result_path,guard) and done['files'].get('FROZEN.json')==sha(result_path.with_name('FROZEN.json'),guard),'Producer complete/terminal/result identity')
    producer_result_identity(result,freeze,done,producer_phase,result_path,release['terminal_workers'],guard)
    # Original bank maps, current source review, and reference authorization.
    bf=read(BANK/'FROZEN.json');bp,_=phase_closure(Path(release['bank_release']),'003-bank',release,guard,True)
    for key in ('source_hashes','input_hashes','review_receipts','device'):same(bf[key],bp[key],'Complete original bank '+key)
    need(bf.get('cache_manifest_sha256')==CACHE_SHA and bf.get('method_sha256')==METHOD_SHA and bf.get('format_sha256')==FORMAT_SHA,'Bank immutable method/cache/format')
    source_receipt(bp,'BANK_SOURCE_ACCEPTANCE_003.json','can-bank-source-acceptance-003-v1',BANK_SOURCE,rootmap,guard)
    ref=read(BANK/'REFERENCE.json');rp=Path(release['reference_release']);reference,_=phase_closure(rp,'003-reference',release,guard,True)
    need(ref.get('complete') is True and ref.get('release_sha256')==sha(rp,guard) and ref.get('bank_sha256')==sha(BANK/'BANK.json',guard) and ref.get('normalizers_sha256')==sha(BANK/'NORMALIZERS.json',guard) and reference['input_hashes'].get(str(BANK/'BANK.json'))==ref['bank_sha256'],'Complete full-fit reference identity')
    source_receipt(reference,'BANK_SOURCE_ACCEPTANCE_003.json','can-bank-source-acceptance-003-v1',BANK_SOURCE,rootmap,guard)
    for key,scope,schema,srcname,srcschema,names,pk,hk in (
        ('bank_audit_receipt','003-bank-audit','independent-bank-artifact-003-audit-v1','BANK_AUDITOR_SOURCE_ACCEPTANCE_003.json','independent-bank-auditor-source-review-003-v2',('audit_bank_003.py','test_audit_bank_003.py','run_owned_audit.py','resource_budget_003.py'),'root_release','root_release_sha256'),
        ('calibration_audit_receipt','003-calibration-audit','independent-calibration-artifact-003-audit-v1','CALIBRATION_AUDITOR_SOURCE_ACCEPTANCE_003.json','can-calibration-auditor-source-acceptance-003-v1',CORE+('finalize_calibration_003.py','test_finalize_calibration_003.py','audit_calibration_003.py','test_audit_calibration_003.py'),'release_path','release_sha256')):
        p=Path(release[key]);audit=read(p);need(rootmap.get(str(p))==sha(p,guard) and audit.get('schema')==schema and audit.get('passed') is True and audit.get('complete') is True and audit.get('method_sha256')==METHOD_SHA and audit.get('format_sha256')==FORMAT_SHA and audit.get('cache_manifest_sha256')==CACHE_SHA,'Exact independent ACTUAL upstream audit')
        fpath=p.with_name('FROZEN.json');f=read(fpath);phase=Path(release['bank_audit_release' if key=='bank_audit_receipt' else 'calibration_audit_release']);q,qmap=phase_closure(phase,scope,release,guard)
        need(rootmap.get(str(fpath))==sha(fpath,guard) and f.get(pk)==str(phase) and f.get(hk)==sha(phase,guard),'Actual audit original freeze/phase identity');same(f['bindings'],qmap,'EXACT complete audit phase freeze');source_receipt(q,srcname,srcschema,names,rootmap,guard)
        if key=='bank_audit_receipt':
            need((audit.get('source_rows'),audit.get('total_queries'),audit.get('total_target_bits'))==(ROWS,QUERIES,BITS) and audit.get('bank_sha256')==sha(BANK/'BANK.json',guard) and audit.get('normalizers_sha256')==sha(BANK/'NORMALIZERS.json',guard) and audit.get('reference_sha256')==sha(BANK/'REFERENCE.json',guard),'Actual full bank population/source identity')
            bank_completion_context(audit,release,rootmap,guard)
        else:need(audit.get('finalizer_result')==release['calibration_result'] and audit.get('finalizer_result_sha256')==sha(release['calibration_result'],guard),'Actual calibration audit exact finalized result')
    cal_path=Path(release['calibration_result']);cal=read(cal_path);need(rootmap.get(str(cal_path))==sha(cal_path,guard) and cal.get('schema')=='calibration003-benign-frozen-v1' and cal.get('scope')=='BENIGN_CALIBRATION_ONLY' and cal.get('complete') is True and cal.get('windows')==62387 and cal.get('test_permission') is False and cal.get('candidate_accepted') is False,'Complete benign-only finalized calibration')
    ff=read(cal_path.with_name('FROZEN.json'));fp=Path(ff['release_path']);fr,fmap=phase_closure(fp,'003-calibration-finalize',release,guard,True);need(ff['release_sha256']==sha(fp,guard) and rootmap.get(str(cal_path.with_name('FROZEN.json')))==sha(cal_path.with_name('FROZEN.json'),guard),'Finalizer original freeze/phase bound');same(ff['bindings'],fmap,'Complete finalizer original input freeze');source_receipt(fr,'CALIBRATION_FINALIZER_SOURCE_ACCEPTANCE_003.json','can-calibration-finalizer-source-acceptance-003-v1',CORE+('finalize_calibration_003.py','test_finalize_calibration_003.py'),rootmap,guard)
    need(result['calibration_result']==str(cal_path) and result['calibration_result_sha256']==sha(cal_path,guard) and cal['calibration_release_sha256']==sha(release['calibration_release'],guard),'Exact original source/calibration/probability context')
    cp,cmap=phase_closure(Path(release['calibration_release']),'003-calibration-chunk',release,guard,True);cf=read(EXPERIMENT/'calibration-v1/FROZEN.json');same(cf['hashes'],cmap,'Complete original calibration freeze');source_receipt(cp,'CALIBRATION_DRIVER_SOURCE_ACCEPTANCE_003.json','can-calibration-driver-source-acceptance-003-v1',CORE,rootmap,guard)
    return result,cal

def necessary_bounds(specs,tasks,base,normalizers,vocab,qualification):
    fields=[]
    for number,spec in enumerate(specs):
        if not qualification[str(number)]['qualified']:continue
        task=number+1;physical=sorted(spec['positions_lsb']);width=len(physical);code=int(np.searchsorted(vocab,spec['can_id']))+1;bb=base[code,physical].astype(np.float64);prior=math.log(.05)-width*math.log(2);modes=-np.logaddexp(0.,-np.abs(bb));bits=[]
        for at,bit in enumerate(physical):
            b=float(bb[at]);outcomes=[]
            for y in (0,1):
                nll=lambda z:float(np.logaddexp(0.,-z if y else z));bounded=max(0.,nll(b+(-4 if y else 4))-nll(b));logpm=-nll(b)+float(np.sum(modes))-float(modes[at]);cap=float(np.logaddexp(math.log(.95)+logpm,prior)-prior)
                scaled={str(seed):{mode:None if str(task) not in normalizers[str(seed)][mode] else max(0.,(cap-normalizers[str(seed)][mode][str(task)]['center'])/normalizers[str(seed)][mode][str(task)]['scale']) for mode in ('full','metadata')} for seed in SEEDS}
                outcomes.append(dict(outcome=y,P0S1_bit_raw_upper_bound=bounded,P1S0_prior_raw_supremum=cap,P1S0_normalized_suprema=scaled,P1S1_parameterization_wide_finite_cap=None))
            bits.append(dict(physical_bit=bit,outcomes=outcomes))
        fields.append(dict(task=task,width=width,binary_gate_task=task in tasks,single_bit_outcome_upper_bounds=bits))
    return fields

class Guard:
    def __init__(self,out,resources,budget):self.out=out;self.resources=resources;self.budget=budget;self.start=time.monotonic();self.last=-1e99
    def check(self,reserve=0,force=False):
        need(type(reserve) is int and reserve>=0 and time.monotonic()-self.start<=7200,'7200s owned witness audit deadline/reservation')
        self.resources(EXPERIMENT)
        if force or reserve or time.monotonic()-self.last>5:
            self.budget(EXPERIMENT,planned_extra_bytes=reserve);used=sum(p.stat().st_size for p in self.out.rglob('*') if p.is_file()) if self.out.exists() else 0;need(used+reserve<=LIMIT,'Whole audit output32MiB');self.last=time.monotonic()

def execute(args):
    out=Path(args.out);rp=Path(args.review);need(out.is_absolute() and out.resolve()==out and out.parent==EXPERIMENT and re.fullmatch('witness-bank-audit-attempt-[1-9][0-9]*',out.name) and not out.exists(),'Fresh exact witness audit attempt')
    release=read(rp);release_sha=sha(rp);need(release.get('passed') is True and release.get('approved_phases')==['003-witness-bank-audit'] and release.get('method_sha256')==METHOD_SHA and release.get('format_sha256')==FORMAT_SHA and release.get('cache_manifest_sha256')==CACHE_SHA and release.get('device') in ('cpu','cuda:0'),'Exact capability audit permission')
    inputs=merged(release);sources=[Path(__file__).resolve(),Path(__file__).with_name('test_audit_witness_bank_003.py').resolve(),Path(__file__).with_name('audit_bank_003.py').resolve(),Path(__file__).with_name('test_audit_bank_003.py').resolve(),Path(__file__).with_name('network_002.py').resolve(),Path(__file__).with_name('run_owned_audit.py').resolve(),Path(__file__).with_name('resource_budget_003.py').resolve()]
    receipt=ROOT/'WITNESS_BANK_AUDITOR_SOURCE_ACCEPTANCE_003.json';r=read(receipt);need(release['review_receipts'].get(str(receipt))==sha(receipt) and r.get('passed') is True and all(r['source_hashes'].get(str(p))==release['source_hashes'].get(str(p))==sha(p) for p in sources),'Independent current auditor source/dependency acceptance')
    byte_only_originals=set(read(BANK/'FROZEN.json')['preparation_source_hashes'])
    cp=read(release['calibration_release']);byte_only_originals|={p for p in cp['input_hashes'] if Path(p).name.endswith('.cal.npy')}
    for p in release['input_hashes']:
        path=Path(p)
        if path.suffix.lower() in ('.npy','.npz'):need(path.is_relative_to(CACHE.parent) or path.is_relative_to(BANK) or p in byte_only_originals,'No unrelated raw recording/cal/test array access; originals hash-only')
    from run_owned_audit import numerical_lease,resources,process_live
    from resource_budget_003 import check_budget
    def terminal():
        need(read(ROOT/'EXPERIMENT_LEDGER.json').get('owned_serial_queue') is None,'Serial owner blocks witness audit')
        pids=release.get('terminal_workers');need(type(pids) is list and pids and all(type(p) is int and p>0 and not process_live(p) for p in pids),'All prior workers explicitly terminal')
    terminal()
    with numerical_lease(ROOT,'003-independent-witness-bank-audit',out=out):
        guard=Guard(out,resources,check_budget);guard.check(force=True);terminal();out.mkdir()
        def write(name,value):
            data=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode();guard.check(len(data),True)
            with (out/name).open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        try:
            for p,h in inputs.items():need(sha(p,guard.check)==h,'Root-bound audit input/source changed')
            write('FROZEN.json',dict(schema='independent-witness-bank-audit-inputs-003-v1',release_path=str(rp),release_sha256=release_sha,bindings=inputs));own_freeze_sha=sha(out/'FROZEN.json',guard.check);load_numpy();result,cal=prerequisites(release,guard.check)
            import audit_bank_003 as independent
            independent.load_numpy();cache=independent.SelectedCache(guard.check);cache_bytes=sum(v.nbytes for group in cache.groups for v in group.values());planned=cache_bytes+QUERIES*400+ROWS*2048+512*1024**2+64*1024**2;need(planned<=2*1024**3,'Full bank/kernel/report working plan2GiB')
            base=checkpoint_bases(cache,release,guard.check);identity,scores,flips,logits,digests,artifacts=population(cache,release,base,guard.check)
            captures=[s['capture'] for s in cache.manifest['shards']];tasks=[i+1 for i,s in enumerate(cache.specs) if cache.qualification[str(i)]['qualified'] and len(s['positions_lsb'])==1]
            own=report_arms(identity,scores,flips,logits,captures,tasks,cal['cutoffs'],guard.check)
            for key,value in own.items():same(result[key],value,'Independent capability '+key)
            same(result['flip_batches'],digests,'All observed/wide/replicated flip digests');same(result['bank_receipts'],artifacts,'Exact bank artifact population')
            need(result['identity_sha256']==array_hash(identity) and result['source_captures']==captures and result['qualified_binary_tasks']==tasks and result['binary_contexts']==int((identity['width']==1).sum()) and (result['source_rows'],result['queries'],result['target_bits'],result['all_seed_target_bit_flips'])==(ROWS,QUERIES,BITS,BITS*3),'Complete selected row/query/bit/stratum identities')
            expected_identity=np.empty(ROWS,dtype=[('global_row','i8'),('capture_code','u1'),('source_row','i8'),('timestamp','f8'),('can_id','u4'),('id_code','u2')]);offset=0
            for ci,group in enumerate(cache.groups):
                n=len(group['source_row']);expected_identity['global_row'][offset:offset+n]=np.arange(offset,offset+n);expected_identity['capture_code'][offset:offset+n]=ci
                for key in ('source_row','timestamp','can_id','id_code'):expected_identity[key][offset:offset+n]=group[key]
                offset+=n
            need(result['selected_source_identity_sha256']==array_hash(expected_identity),'Original selected source ordinals including zero-query rows')
            same(result['selected_capture_rows'],[{k:s[k] for k in ('capture','rows','selected_offset')} for s in cache.manifest['shards']],'All selected capture lineage')
            same(result['theory']['qualified_fields'],necessary_bounds(cache.specs,tasks,base,read(BANK/'NORMALIZERS.json')['tables'],cache.vocab,cache.qualification),'Independent necessary bounds')
            end_conservation(inputs,artifacts,cache.artifacts,rp,release_sha,out/'FROZEN.json',own_freeze_sha,guard.check);terminal();guard.check(force=True)
            write('AUDIT.json',dict(schema='independent-fixed-bank-witness-audit-003-v1',passed=True,complete=True,scope='IN_SAMPLE_CAPABILITY_ONLY',method_sha256=METHOD_SHA,format_sha256=FORMAT_SHA,cache_manifest_sha256=CACHE_SHA,device=release['device'],witness_result=release['witness_result'],witness_result_sha256=sha(release['witness_result'],guard.check),source_rows=ROWS,queries=QUERIES,target_bits=BITS,all_seed_target_bit_flips=sum(x['target_bit_flips'] for x in digests),candidate_gate_passed=own['candidate_gate_passed'],arms={arm:dict(passed=own['arms'][arm]['passed'],common_tasks=own['arms'][arm]['common_tasks'],strata=own['arms'][arm]['strata_denominator'],witness_contexts=own['arms'][arm]['witness_contexts']) for arm in ARMS},original_device_S0_observed_and_replicated_exact=True,all_wide_bit_flip_digests_exact=True,working_array_plan_bytes=planned,wall_seconds=time.monotonic()-guard.start,test_permission=False,goal_complete=False,limits=['No neural forward or retraining. Saved checkpoint CPU buffers and accepted native64 probability primitives only.','Full fixed fitting-bank capability is in-sample query-local mathematical evidence, not physical attacks, six-family coverage, independent confirmation or test authorization.','Deadline/resource/S0 exact failures preserve this attempt; no partial bit/seed/query scope can pass. Any prospective chunked audit amendment must conserve all targets.']))
        except BaseException as e:
            try:write('FAILURE.json',dict(passed=False,complete=False,error=repr(e),preserve_attempt=True))
            except BaseException:pass
            raise

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--review',required=True);execute(p.parse_args())
