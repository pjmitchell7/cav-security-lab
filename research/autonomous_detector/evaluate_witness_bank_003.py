"""003 fixed-bank capability caller. No training, inference, attack or test permission."""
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
ROWS=174602
QUERIES=693944
BITS=3673222
SEEDS=(42,43,44)
ARMS=('P0S1','P1S0','P1S1')
LIMIT=128*1024**2

def need(v,m):
    if not v:raise ValueError(m)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p,guard=lambda:None):
    h=hashlib.sha256()
    with Path(p).open('rb') as stream:
        for data in iter(lambda:stream.read(4*1024**2),b''):guard();h.update(data)
    guard();return h.hexdigest()
def array_hash(a):
    h=hashlib.sha256();h.update(a.dtype.str.encode());h.update(json.dumps(a.shape).encode());h.update(a.tobytes());return h.hexdigest()
def required_sources():
    import evaluate_calibration_003 as d
    import bank_003 as bank
    import finalize_calibration_003 as finalizer
    return d.required_sources()|bank.required_sources()|finalizer.required_sources()|{str(Path(__file__).with_name(n).resolve()) for n in ('evaluate_witness_bank_003.py','test_evaluate_witness_bank_003.py','witness_gate_003.py','test_witness_gate_003.py')}
def geometry(index,expected,positions,query_rows,bits):
    import numpy as np
    need(index.dtype==expected.dtype and index.shape==expected.shape and np.array_equal(index,expected) and np.all(index['available'].view(np.uint8)<=1),'Complete immutable bank query identity differs')
    need(len(index)==len(positions)==len(query_rows) and sum(map(len,positions))==bits,'Complete target-bit population differs')
    need(all(1<=len(p)<=64 and list(p)==sorted(set(p)) and all(0<=x<64 for x in p) for p in positions),'Sorted exact native physical bit geometry')
def expand_logits(saved,index,positions):
    import numpy as np
    need(saved.dtype==np.float32 and saved.shape==(4,sum(map(len,positions))) and np.isfinite(saved).all(),'Exact finite four-path float32 bank required')
    need(np.array_equal(index['bit_offset'],np.r_[0,np.cumsum(list(map(len,positions)),dtype=np.int64)[:-1]]) if len(index) else saved.shape[1]==0,'Exact contiguous target-logit offsets required')
    result=np.zeros((4,len(index),64),np.float32)
    for q,(entry,p) in enumerate(zip(index,positions)):
        lo=int(entry['bit_offset']);result[:,q,p]=saved[:,lo:lo+len(p)]
    return result

def native_scores(conditional,marginal,observed,target,present,available,device,guard=lambda:None):
    """Original Torch f32 device kernels; no NumPy S0 approximation."""
    import numpy as np
    import torch
    from network_002 import native_field_log_mass,shared_uniform_ratio
    need(len(conditional)<=512 and all(a.shape==conditional.shape for a in (marginal,observed,target,present)) and conditional.shape[1:]==(64,),'Bounded aligned native kernel shapes')
    need(conditional.dtype==marginal.dtype==observed.dtype==np.float32 and target.dtype==present.dtype==available.dtype==bool and np.isfinite(conditional).all() and np.isfinite(marginal).all(),'Native float32 precision/support required')
    guard();arrays=[torch.from_numpy(np.ascontiguousarray(v)).to(device) for v in (conditional,marginal,observed,target,present,available)]
    c,m,y,t,p,a=arrays
    with torch.no_grad():
        cm=native_field_log_mass(c,y,t,p,a);mm=native_field_log_mass(m,y,t,p,a)
        raw=shared_uniform_ratio(cm['log_mass'],mm['log_mass'],cm['width'],cm['available'])['score'].cpu().numpy()
    need(raw.dtype==np.float32,'Original native score dtype');guard();return raw.astype(np.float64)
def exact_raw(observed,saved):
    import numpy as np
    need(observed.dtype==saved.dtype==np.float64 and observed.shape==saved.shape and np.array_equal(observed,saved,equal_nan=True),'S0 original-device observed parity failed; preserve without tolerance or substitution')
def elementary(conditional,base,y,target,present,available):
    import numpy as np
    from scoring_003 import elementary_bit_scores
    value=elementary_bit_scores(conditional,base,y,target,present,available)['score'].astype(np.float32)
    need(np.isfinite(value[available]).all() and (value[available]>=0).all() and np.isnan(value[~available]).all(),'S1 persisted query domain')
    return value
def normalize(raw,fields,normalizers,available):
    from scoring_002 import normalize as original_normalize
    import numpy as np
    value,missing=original_normalize(raw,fields,normalizers,available)
    result=value.astype(np.float32);need(np.isfinite(result[np.isfinite(result)]).all() and not np.isinf(result).any(),'Persisted normalized score overflow')
    return result

def score_queries(logits,base,y,target,present,available,fields,raw_saved,normalizers,device,guard=lambda:None):
    """Observed all-query scores plus EVERY qualified target-bit flip, <=512 each.
    P0S1/P1S0/P1S1 full/meta. Return binary flip values; wide flips conserved by digest.
    """
    import numpy as np
    n=len(fields);out=np.full((3,2,n),np.nan,np.float32);binary=np.sum(target,axis=1)==1;flips=np.full_like(out,np.nan);digest=hashlib.sha256();count=0
    for lo in range(0,n,512):
        sl=slice(lo,lo+512)
        for mode in (0,1):
            out[0,mode,sl]=elementary(logits[mode,sl],base[sl],y[sl],target[sl],present[sl],available[sl])
            out[2,mode,sl]=elementary(logits[mode+2,sl],base[sl],y[sl],target[sl],present[sl],available[sl])
            raw=native_scores(logits[mode+2,sl],base[sl],y[sl],target[sl],present[sl],available[sl],device,guard);exact_raw(raw,raw_saved[mode,sl])
            out[1,mode,sl]=normalize(raw,fields[sl],normalizers[mode],available[sl])
    pairs=[]
    def flush():
        nonlocal count
        if not pairs:return
        q=np.asarray([x[0] for x in pairs],np.int64);bit=np.asarray([x[1] for x in pairs],np.int64);changed=y[q].copy();changed[np.arange(len(q)),bit]=1-changed[np.arange(len(q)),bit]
        result=np.full((3,2,len(q)),np.nan,np.float32)
        for mode in (0,1):
            # Re-evaluate unchanged observations in this exact replicated shape.
            same=native_scores(logits[mode+2,q],base[q],y[q],target[q],present[q],available[q],device,guard);exact_raw(same,raw_saved[mode,q])
            altered=native_scores(logits[mode+2,q],base[q],changed,target[q],present[q],available[q],device,guard)
            result[1,mode]=normalize(altered,fields[q],normalizers[mode],available[q])
            result[0,mode]=elementary(logits[mode,q],base[q],changed,target[q],present[q],available[q])
            result[2,mode]=elementary(logits[mode+2,q],base[q],changed,target[q],present[q],available[q])
        for j,qi in enumerate(q):
            if binary[qi]:flips[:,:,qi]=result[:,:,j]
        identity=np.rec.fromarrays([q,bit,y[q,bit].astype(np.uint8),available[q]],names='query,physical_bit,outcome,available')
        digest.update(identity.tobytes());digest.update(result.tobytes());count+=len(q);pairs.clear();guard()
    for q in range(n):
        for bit in np.flatnonzero(target[q]):
            pairs.append((q,int(bit)))
            if len(pairs)==512:flush()
    flush();need(count==int(target.sum()),'Every target-bit flip must be enumerated')
    return out,flips,dict(target_bit_flips=count,sha256=digest.hexdigest(),scope='Selected-query target-only counterfactuals, including unavailable and wide fields; not packet attacks')

def model_bases(dataset,release,guard):
    import numpy as np
    import torch
    from network_002 import ConditionNetwork,jeffreys_bit_logits
    from network_003 import UnboundedConditionNetwork
    import bank_003 as bank
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    count=torch.from_numpy(dataset.counts['b_observed'].copy());expected=jeffreys_bit_logits(torch.from_numpy(dataset.counts['b_ones'].copy()),count);base=None
    for seed in SEEDS:
        for kind,cls in (('P0',ConditionNetwork),('P1',UnboundedConditionNetwork)):
            folder,paths,path=bank.model_files(seed,kind);guard.check(force=True)
            for p in (*paths.values(),path):need(release['input_hashes'].get(str(p))==sha(p,guard.check),'Every frozen final model/config/status must be bound')
            cfg=read(paths['config.json']);status=read(paths['status.json']);need(cfg.get('seed')==seed and cfg.get('epochs')==20 and cfg.get('pilot_steps')==0 and cfg.get('cache_manifest_sha256')==bank.CACHE_SHA and status.get('status')=='complete' and status.get('formal_model') is True and status.get('epoch')==20 and status.get('checkpoint_sha256')==release['input_hashes'][str(path)] and status.get('config_sha256')==release['input_hashes'][str(paths['config.json'])],'Exact final20epoch model provenance')
            need(type(status.get('pid')) is int and status['pid'] in release.get('terminal_workers',[]),'Each actual model worker must be terminal-bound')
            saved=torch.load(path,map_location='cpu',weights_only=False);guard.check(force=True)
            need(saved.get('seed')==seed and saved.get('epoch')==20 and saved.get('cache_manifest_sha256')==bank.CACHE_SHA and saved.get('config_sha256')==status['config_sha256'] and saved.get('source_hashes')==cfg.get('source_hashes') and [x.get('epoch') for x in saved.get('history',[])]==list(range(1,21)),'Checkpoint final/source/history identities differ')
            for name,h in cfg.get('source_hashes',{}).items():need(release['source_hashes'].get(name)==h and sha(name,guard.check)==h,'Original model execution sources differ')
            if kind=='P1':
                bank.require_formal_P1(saved);need(cfg.get('kind')=='P1' and cfg.get('method_sha256')==bank.METHOD_SHA and status.get('phase')=='003-train','Exact formal P1 identity')
            else:need(cfg.get('channel')=='B' and status.get('channel')=='B','Exact old B P0 identity')
            model=cls(expected,count,dataset.layout.width);template=model.state_dict();state=saved['model'];need(set(state)==set(template),'Saved exact network state keys')
            for k,v in state.items():need(v.device.type=='cpu' and v.shape==template[k].shape and v.dtype==template[k].dtype and (not v.is_floating_point() or torch.isfinite(v).all().item()),'Saved network CPU dtype/shape/finite state')
            need(torch.equal(state['base_logits'],expected) and torch.equal(state['fitting_counts'],count),'Actual frozen marginal/count buffers differ')
            current=state['base_logits'].numpy().copy();need(base is None or np.array_equal(base,current),'All six actual marginal buffers must match');base=current
            del saved,model,state
    return base

def fixed_arrays(query_count=QUERIES,row_count=ROWS,cache_bytes=0):
    """Conservative bound includes cache, CPU checkpoints, NumPy/Torch temporaries,
    per-task predicate Python records and final serialized output buffers."""
    planned=int(cache_bytes)+query_count*400+row_count*2048+512*1024**2+LIMIT*2
    need(planned<=2*1024**3,'Fixed caller arrays/cache/checkpoint/serialization working plan exceeds2GiB')
    return planned

def bank_population(dataset,release,guard,base):
    import numpy as np
    import bank_003 as bank
    from features_002 import bits
    root=EXPERIMENT/'bank-v1';document=read(root/'BANK.json');freeze_sha=sha(root/'FROZEN.json',guard.check)
    need(document.get('schema')=='can003-bank-v1' and document.get('complete') is True and document.get('source_rows')==ROWS and document.get('total_queries')==QUERIES and document.get('total_target_bits')==BITS and document.get('seed_order')==list(SEEDS) and document.get('batch_rows')==512 and document.get('freeze_sha256')==freeze_sha and len(document.get('batches',[]))==(ROWS+511)//512,'Full fixed bank population required')
    refs=read(root/'NORMALIZERS.json')['tables']
    fixed_arrays(cache_bytes=sum(v.nbytes for group in dataset._arrays for v in group.values()));guard.check(force=True)
    scores=np.full((3,3,2,QUERIES),np.nan,np.float32);flip=np.full_like(scores,np.nan);saved_binary=np.zeros((3,4,QUERIES),np.float32)
    identity=np.empty(QUERIES,dtype=[('global_row','i8'),('field_code','i8'),('capture','u1'),('outcome','u1'),('available','?'),('width','u1'),('marginal','f4')]);cursor=bit_total=rows_total=0;digests=[];receipts={}
    for batch,item in enumerate(document['batches']):
        guard.check();lo=batch*512;hi=min(ROWS,lo+512);directory=(root/item['directory']).resolve()
        need(directory.is_relative_to(root) and directory.parent==root/'batches'/f'batch-{batch:04d}' and re.fullmatch('attempt-[1-9][0-9]*',directory.name),'Ordered exact bank batch path')
        receipt=bank.verify_completed_batch(directory,freeze_sha,guard,expected_batch=batch);receipt_sha=sha(directory/'COMPLETE.json',guard.check);need(item['completion_sha256']==receipt_sha,'BANK receipt differs');receipts[str(directory/'COMPLETE.json')]=receipt_sha
        for name,info in receipt['files'].items():receipts[str(directory/name)]=info['sha256']
        packed=dataset.batch(np.arange(lo,hi,dtype=np.int64));expected,qr,offset=bank.query_geometry(packed,dataset.layout,dataset.qualification,dataset.counts['b_observed']);index=np.load(directory/'INDEX.npy',mmap_mode='r',allow_pickle=False)
        positions=[sorted(dataset.layout.specs[int(c)-1]['positions_lsb']) for c in index['field_code']];geometry(index,expected,positions,qr,receipt['target_bits'])
        n=len(index);sl=slice(cursor,cursor+n);need(cursor+n<=QUERIES,'Query allocation overflow');width=np.asarray(list(map(len,positions)),np.uint8)
        identity['global_row'][sl]=index['global_row'];identity['field_code'][sl]=index['field_code'];identity['capture'][sl]=packed['capture_code'][qr];identity['available'][sl]=index['available'];identity['width'][sl]=width;identity['outcome'][sl]=0;identity['marginal'][sl]=0
        target=np.zeros((n,64),bool)
        for q,p in enumerate(positions):target[q,p]=True
        y=bits(packed['payload'][qr]).astype(np.float32);present=np.arange(64)[None,:]<8*packed['dlc'][qr,None];marginal=base[packed['id_code'][qr]]
        for q in np.flatnonzero(width==1):
            physical=positions[q][0];identity['outcome'][cursor+q]=int(y[q,physical]);identity['marginal'][cursor+q]=marginal[q,physical]
        for si,seed in enumerate(SEEDS):
            saved=np.load(directory/f'seed{seed}-LOGITS.npy',mmap_mode='r',allow_pickle=False);raw=np.load(directory/f'seed{seed}-P1S0.npy',mmap_mode='r',allow_pickle=False);logits=expand_logits(saved,index,positions)
            observed,changed,diagnostic=score_queries(logits,marginal,y,target,present,np.asarray(index['available']),np.asarray(index['field_code']),(np.asarray(raw)),(refs[str(seed)]['full'],refs[str(seed)]['metadata']),release['device'],guard.check)
            scores[si,:,:,sl]=observed;flip[si,:,:,sl]=changed
            for q in np.flatnonzero(width==1):saved_binary[si,:,cursor+q]=logits[:,q,positions[q][0]]
            digests.append(dict(batch=batch,seed=seed,queries=n,**diagnostic))
        cursor+=n;bit_total+=int(width.sum());rows_total+=hi-lo
    need((cursor,bit_total,rows_total)==(QUERIES,BITS,ROWS),'Full query/bit/source-row conservation failed')
    return identity,scores,flip,saved_binary,digests,receipts

def task_reports(identity,scores,flip,logits,captures,qualification,specs,cutoffs,guard=lambda:None):
    import numpy as np
    from witness_gate_003 import assess_arm,KINDS,substitute_query_frames
    tasks=[i+1 for i,s in enumerate(specs) if qualification[str(i)]['qualified'] and len(s['positions_lsb'])==1]
    need(tasks and len(set(tasks))==len(tasks) and set(np.unique(identity['field_code'][identity['width']==1]))<=set(tasks),'All qualified binary tasks, including absent tasks, required')
    binary=np.flatnonzero(identity['width']==1);rows=identity['global_row'];fields=identity['field_code'];allreports={};conservation={}
    # Frame maxima/replacement are formed from ALL queries, including wide fields.
    frame={}
    for si,seed in enumerate(SEEDS):
        for ai,arm in enumerate(ARMS):
            for mode in (0,1):
                guard();values=scores[si,ai,mode];active=np.isfinite(values);change=flip[si,ai,mode,binary]
                need(np.array_equal(np.isfinite(change),active[binary]),'Binary flip support cannot change')
                reduced=substitute_query_frames(values,active,rows,binary,change,active[binary],ROWS)
                frame[si,ai,mode]={k:reduced[k] for k in ('actual_frame','actual_frame_no_evidence','counterfactual_frame','counterfactual_frame_no_evidence')}
                del reduced
    binary_position=np.full(len(identity),-1,np.int64);binary_position[binary]=np.arange(len(binary));shared_tasks=set(tasks)
    for ai,arm in enumerate(ARMS):
        strata=[];passing={str(seed):[] for seed in SEEDS};context_count=0;witnesses=0
        for task in tasks:
            guard();selected=np.flatnonzero((fields==task)&(identity['width']==1));where=binary_position[selected];n=len(selected);context_count+=n
            expected=[dict(global_row=int(identity['global_row'][q]),task=task,capture=captures[int(identity['capture'][q])],outcome=int(identity['outcome'][q]),input_available=bool(identity['available'][q])) for q in selected]
            evidence={k:[] for k in ('seed','global_row','task','capture','outcome','input_available','score_available','full_logits','metadata_logits','marginal_logits','actual_full_query','actual_full_frame','actual_full_no_evidence','flipped_full_query','flipped_metadata_frame','flipped_metadata_no_evidence')}
            for si,seed in enumerate(SEEDS):
                fm=frame[si,ai,0];mm=frame[si,ai,1];path=0 if arm=='P0S1' else 2
                data=dict(seed=np.full(n,seed,np.int64),global_row=identity['global_row'][selected],task=np.full(n,task,np.int64),capture=np.asarray([captures[int(c)] for c in identity['capture'][selected]],dtype='U128'),outcome=identity['outcome'][selected].astype(np.int64),input_available=identity['available'][selected],score_available=np.isfinite(scores[si,ai,0,selected])&np.isfinite(scores[si,ai,1,selected]),full_logits=logits[si,path,selected],metadata_logits=logits[si,path+1,selected],marginal_logits=identity['marginal'][selected],actual_full_query=scores[si,ai,0,selected].copy(),actual_full_frame=fm['actual_frame'][where],actual_full_no_evidence=fm['actual_frame_no_evidence'][where],flipped_full_query=flip[si,ai,0,selected].copy(),flipped_metadata_frame=mm['counterfactual_frame'][where],flipped_metadata_no_evidence=mm['counterfactual_frame_no_evidence'][where])
                # A missing reference in either modality cannot yield a joint witness;
                # retain the context/input population and explicit score absence.
                unavailable=~data['score_available'];data['actual_full_query'][unavailable]=np.nan;data['flipped_full_query'][unavailable]=np.nan
                for k,v in data.items():evidence[k].append(v)
            evidence={k:np.concatenate(v) for k,v in evidence.items()};cuts={str(seed):dict(full=cutoffs[str(seed)][arm+'_full'],metadata=cutoffs[str(seed)][arm+'_metadata'],score_kind=KINDS[arm],score_dtype='float32') for seed in SEEDS}
            report=assess_arm(arm,KINDS[arm],evidence,[task],captures,expected,cuts);need(report['declared_contexts_per_seed']==n and report['strata_denominator']==3*2*len(captures),'Full task context/stratum conservation')
            for seed in SEEDS:passing[str(seed)].extend(report['passing_tasks_by_seed'][str(seed)])
            strata.extend(report['strata']);witnesses+=int(report['row_witness_mask'].sum())
        common=set(tasks)
        for seed in SEEDS:common&=set(passing[str(seed)])
        allreports[arm]=dict(arm=arm,score_kind=KINDS[arm],score_dtype='float32',passed=bool(common),common_tasks=sorted(common),passing_tasks_by_seed=passing,strata=strata,declared_tasks=tasks,declared_captures=list(captures),strata_denominator=len(tasks)*3*2*len(captures),declared_contexts_per_seed=context_count,witness_contexts=witnesses,test_permission=False)
        need(context_count==len(binary),'Every binary context, including unavailable, must be assessed')
    return dict(arms=allreports,candidate='P1S1',candidate_gate_passed=allreports['P1S1']['passed'],test_permission=False,controls_can_replace_candidate=False),tasks

def theory(specs,tasks,base,normalizers,vocab,qualification):
    import numpy as np
    result=[]
    for index,spec in enumerate(specs):
        if not qualification[str(index)]['qualified']:continue
        task=index+1;code=int(np.searchsorted(vocab,spec['can_id']))+1;physical=sorted(spec['positions_lsb']);width=len(physical);bb=base[code,physical].astype(np.float64);prior=math.log(.05)-width*math.log(2);mode_mass=-np.logaddexp(0.,-np.abs(bb));per_bit=[]
        for at,bit in enumerate(physical):
            b=float(bb[at]);outcomes=[]
            for y in (0,1):
                nll=lambda z:float(np.logaddexp(0.,-z if y else z));p0cap=max(0.,nll(b+(-4 if y else 4))-nll(b))
                # Other target bits may take their most probable marginal outcomes:
                # this is a necessary bound, not a saved-context prediction.
                logpm=-nll(b)+float(np.sum(mode_mass))-float(mode_mass[at]);mixedcap=float(np.logaddexp(math.log(.95)+logpm,prior)-prior)
                scaled={str(seed):{mode:(None if str(task) not in normalizers[str(seed)][mode] else max(0.,(mixedcap-normalizers[str(seed)][mode][str(task)]['center'])/normalizers[str(seed)][mode][str(task)]['scale'])) for mode in ('full','metadata')} for seed in SEEDS}
                outcomes.append(dict(outcome=y,P0S1_bit_raw_upper_bound=p0cap,P1S0_prior_raw_supremum=mixedcap,P1S0_normalized_suprema=scaled,P1S1_parameterization_wide_finite_cap=None))
            per_bit.append(dict(physical_bit=bit,outcomes=outcomes))
        result.append(dict(task=task,width=width,binary_gate_task=task in tasks,single_bit_outcome_upper_bounds=per_bit))
    return dict(qualified_fields=result,limits=['Necessary mathematical bounds only; other target bits are maximized for P1S0 caps. A supremum need not be attainable by saved trained contexts.','P0S1 native-query maximum is bounded by the largest applicable per-bit cap; all exact saved target bits are still empirically enumerated.','P1S1 has no parameterization-wide finite ceiling; infinity never passes empirical competence/witness gates.','Query-local counterfactuals retain other aliases and predictor inputs; not complete packet attacks, authenticated physical causality, or test performance.'])

def merged_ledger(phase):
    result={}
    for group in ('source_hashes','input_hashes','review_receipts'):
        values=phase.get(group);need(type(values) is dict,group+': complete immutable map required')
        for p,h in values.items():
            path=Path(p);need(path.is_absolute() and path.resolve()==path and type(h) is str and re.fullmatch('[0-9a-f]{64}',h) and (p not in result or result[p]==h),'Canonical conflict-free exact SHA256 ledger required')
            result[p]=h
    return result

def source_contract(phase,label,receipt_schema,names,root_bindings,guard):
    expected={str(Path(__file__).with_name(n).resolve()) for n in names};receipt=ROOT/(label+'_SOURCE_ACCEPTANCE_003.json')
    need(expected<=set(phase['source_hashes']) and phase['review_receipts'].get(str(receipt))==root_bindings.get(str(receipt))==sha(receipt,guard),'Complete canonical upstream SOURCE acceptance binding required')
    accepted=read(receipt);need(accepted.get('schema')==receipt_schema and accepted.get('passed') is True and type(accepted.get('source_hashes')) is dict,'Exact upstream SOURCE acceptance schema/verdict required')
    for p in expected:need(accepted['source_hashes'].get(p)==phase['source_hashes'][p]==root_bindings.get(p)==sha(p,guard),'Omitted/wrong current accepted upstream source')
    return expected

def phase_ledger(path,expected_phase,release,guard,device=None):
    import evaluate_calibration_003 as d
    need(release['input_hashes'].get(str(path))==sha(path,guard),'Original phase release must be root-bound')
    phase=read(path);need(phase.get('passed') is True and phase.get('approved_phases')==[expected_phase] and phase.get('method_sha256')==d.METHOD_SHA and phase.get('format_sha256')==d.FORMAT_SHA and phase.get('cache_manifest_sha256',d.CACHE_SHA)==d.CACHE_SHA,'Exact upstream phase passed/method/format/cache required')
    known={'003-bank':'can003-owned-fitting-bank-release-v1','003-reference':'can003-owned-fitting-reference-release-v1'}
    expected_schema=known.get(expected_phase,release.get('upstream_release_schemas',{}).get(expected_phase))
    need(type(expected_schema) is str and bool(expected_schema) and phase.get('schema')==expected_schema,'Exact root-pinned original phase schema required')
    if expected_phase=='003-calibration-finalize':need(phase.get('cache_manifest_sha256')==d.CACHE_SHA,'Finalizer explicit immutable cache identity required')
    if device is not None:need(phase.get('device')==device,'Upstream original device/context differs')
    values=merged_ledger(phase);root_values=merged_ledger(release)
    for p,h in values.items():need(root_values.get(p)==h and sha(p,guard)==h,'Root omitted/changed transitive upstream binding')
    need(sha(d.METHOD,guard)==d.METHOD_SHA and phase['input_hashes'].get(str(d.CACHE))==d.CACHE_SHA,'Upstream exact cache manifest input binding required')
    return phase,values

def prerequisites(release,guard,process_live):
    import evaluate_calibration_003 as d
    bank=d.BANK;cal=Path(release['calibration_result']);audit_path=Path(release['calibration_audit_receipt']);bank_audit=Path(release['bank_audit_receipt'])
    need(cal.is_relative_to(EXPERIMENT) and re.fullmatch('calibration-finalize-attempt-[1-9][0-9]*',cal.parent.name) and cal.name=='CALIBRATION_FROZEN.json','Exact benign calibration result path')
    for p in (cal,audit_path,bank_audit,bank/'FROZEN.json',bank/'BANK.json',bank/'NORMALIZERS.json',bank/'REFERENCE.json',d.CACHE,d.METHOD):need(release['input_hashes'].get(str(p))==sha(p,guard.check),'Mandatory actual artifact digest differs')
    c=read(cal);a=read(audit_path);b=read(bank_audit);bf=read(bank/'FROZEN.json')
    need(c.get('schema')=='calibration003-benign-frozen-v1' and c.get('scope')=='BENIGN_CALIBRATION_ONLY' and c.get('complete') is True and c.get('windows')==62387 and c.get('test_permission') is False and c.get('candidate_accepted') is False,'Complete frozen benign calibration only')
    need(a.get('schema')=='independent-calibration-artifact-003-audit-v1' and a.get('passed') is True and a.get('complete') is True and a.get('finalizer_result')==str(cal) and a.get('finalizer_result_sha256')==sha(cal,guard.check),'Independent actual calibration artifact audit required')
    need(b.get('schema')=='independent-bank-artifact-003-audit-v1' and b.get('passed') is True and b.get('complete') is True and b.get('source_rows')==ROWS and b.get('total_queries')==QUERIES and b.get('total_target_bits')==BITS and b.get('bank_directory')==str(bank) and b.get('bank_sha256')==sha(bank/'BANK.json',guard.check) and b.get('normalizers_sha256')==sha(bank/'NORMALIZERS.json',guard.check) and b.get('reference_sha256')==sha(bank/'REFERENCE.json',guard.check),'Independent full fixed-bank audit required')
    for value in (c,a,b,bf):need(value.get('method_sha256')==d.METHOD_SHA and value.get('format_sha256')==d.FORMAT_SHA and value.get('cache_manifest_sha256')==d.CACHE_SHA,'Exact audited method/format/cache identities')
    need(bf.get('device')==release['device'],'Original S0 scoring device must be preserved')
    for group in ('source_hashes','input_hashes','review_receipts'):
        for p,h in bf[group].items():need(any(release.get(g,{}).get(p)==h for g in ('source_hashes','input_hashes','review_receipts')) and sha(p,guard.check)==h,'Original bank binding omitted/changed')
    # Both original phase and independently accepted actual audit releases are
    # explicitly retained; a generic SOURCE_ONLY passed receipt cannot replace them.
    for key,phase in (('bank_release','003-bank'),('calibration_audit_release','003-calibration-audit')):
        path=Path(release[key]);need(release['input_hashes'].get(str(path))==sha(path,guard.check),'Original actual phase release omitted');r=read(path)
        need(r.get('passed') is True and phase in r.get('approved_phases',[]) and r.get('method_sha256')==d.METHOD_SHA,'Actual phase release identity differs')
        if key=='bank_release':need(all(r.get(k)==bf[k] for k in ('source_hashes','input_hashes','review_receipts','device')),'Exact original bank release differs from immutable freeze')
        else:need(r.get('finalizer_result')==str(cal) and r.get('input_hashes',{}).get(str(cal))==sha(cal,guard.check),'Calibration audit release/result identity differs')
    reference=read(bank/'REFERENCE.json');refphase=Path(release['reference_release'])
    need(release['input_hashes'].get(str(refphase))==reference.get('release_sha256')==sha(refphase,guard.check),'Original full-reference phase binding required')
    r=read(refphase);need(r.get('passed') is True and '003-reference' in r.get('approved_phases',[]) and r.get('method_sha256')==d.METHOD_SHA and r.get('input_hashes',{}).get(str(bank/'BANK.json'))==sha(bank/'BANK.json',guard.check) and reference.get('normalizers_sha256')==sha(bank/'NORMALIZERS.json',guard.check),'Original full-fitting reference authorization')
    for artifact,release_key,pk,hk in ((bank_audit,'bank_audit_release','root_release','root_release_sha256'),(audit_path,'calibration_audit_release','release_path','release_sha256')):
        freeze=artifact.parent/'FROZEN.json';phase=Path(release[release_key]);need(release['input_hashes'].get(str(freeze))==sha(freeze,guard.check) and release['input_hashes'].get(str(phase))==sha(phase,guard.check),'Actual auditor original freeze/release binding')
        phase_value=read(phase);need(phase_value.get('passed') is True and ('003-bank-audit' if release_key=='bank_audit_release' else '003-calibration-audit') in phase_value.get('approved_phases',[]) and phase_value.get('method_sha256')==d.METHOD_SHA,'Independent audit phase authorization differs')
        f=read(freeze);need(f.get(pk)==str(phase) and f.get(hk)==sha(phase,guard.check),'Auditor result original phase differs')
        for p,h in f['bindings'].items():need(any(release.get(g,{}).get(p)==h for g in ('source_hashes','input_hashes','review_receipts')),'Actual audited input omitted from witness release')
    bank_phase=Path(release['bank_phase_receipt']);need(bank_phase.parent==bank and re.fullmatch('PHASE-[0-9]+.json',bank_phase.name) and release['input_hashes'].get(str(bank_phase))==sha(bank_phase,guard.check),'Exact final bank PHASE receipt required')
    phase=read(bank_phase);need(phase.get('result')==read(bank/'BANK.json') and phase.get('release_sha256')==sha(release['bank_release'],guard.check) and phase.get('freeze_sha256')==sha(bank/'FROZEN.json',guard.check) and phase.get('pid') in release.get('terminal_workers',[]),'Bank terminal finalize result identity differs')
    done_path=cal.with_name('COMPLETE.json');ff_path=cal.with_name('FROZEN.json')
    need(all(release['input_hashes'].get(str(p))==sha(p,guard.check) for p in (done_path,ff_path)),'Finalizer completion/freeze must be bound')
    done=read(done_path);ff=read(ff_path);fr=Path(ff['release_path'])
    need(done.get('schema')=='calibration003-finalization-complete-v1' and done.get('complete') is True and done.get('pid') in release.get('terminal_workers',[]) and done.get('files')=={'FROZEN.json':sha(ff_path,guard.check),'CALIBRATION_FROZEN.json':sha(cal,guard.check)},'Exact successful finalizer completion required')
    need(release['input_hashes'].get(str(fr))==ff.get('release_sha256')==sha(fr,guard.check) and read(fr).get('approved_phases')==['003-calibration-finalize'],'Original finalizer release required')
    for seed in SEEDS:
        channels=a['calibration'][str(seed)]['channels'];need(c['cutoffs'][str(seed)]['A']==channels['A']['cutoff'],'Audited inherited A cutoff differs')
        for arm in ARMS:
            for mode in ('full','metadata'):need(c['cutoffs'][str(seed)][arm+'_'+mode]==channels[arm+mode]['cutoff'],'Audited arm-specific cutoff differs')
    workers=release.get('terminal_workers',[]);need(type(workers) is list and workers and len(set(workers))==len(workers) and all(type(p) is int and p>0 and not process_live(p) for p in workers),'All declared owned workers must be terminal')
    need({str(p) for p in d.mandatory_models() if '/models/A/' not in str(p).replace('\\','/')}=={r['checkpoint_path'] for r in b.get('final_model_provenance',[])} and len(b['final_model_provenance'])==6,'Six audited exact B model identities')
    for record in b['final_model_provenance']:
        for pk,hk in (('checkpoint_path','checkpoint_sha256'),('config_path','config_sha256'),('status_path','status_sha256')):need(release['input_hashes'].get(record[pk])==record[hk],'Audited model provenance differs')
    import bank_003 as accepted_bank
    import finalize_calibration_003 as accepted_finalizer
    root_values=merged_ledger(release)
    bank_names=[Path(p).name for p in accepted_bank.required_sources()]
    driver_names=[Path(p).name for p in d.required_sources()]
    finalizer_names=[Path(p).name for p in accepted_finalizer.required_sources()]
    auditor_names=lambda name:[name+'.py','test_'+name+'.py','run_owned_audit.py','resource_budget_003.py']
    contracts=[('bank_release','003-bank','BANK','can-bank-source-acceptance-003-v1',bank_names,release['device']),('reference_release','003-reference','BANK','can-bank-source-acceptance-003-v1',bank_names,release['device']),('bank_audit_release','003-bank-audit','BANK_AUDITOR','independent-bank-auditor-source-review-003-v2',auditor_names('audit_bank_003'),None),('calibration_audit_release','003-calibration-audit','CALIBRATION_AUDITOR','can-calibration-auditor-source-acceptance-003-v1',auditor_names('audit_calibration_003'),None)]
    ledgers={}
    for key,kind,label,schema,names,dev in contracts:
        phase_path=Path(release[key]);phase,ledger=phase_ledger(phase_path,kind,release,guard.check,dev);source_contract(phase,label,schema,names,root_values,guard.check);ledgers[key]=(phase,ledger)
    need(all(ledgers['bank_release'][0][k]==bf[k] for k in ('source_hashes','input_hashes','review_receipts','device')),'Bank immutable complete ledger differs')
    for artifact,key,pk,hk in ((bank_audit,'bank_audit_release','root_release','root_release_sha256'),(audit_path,'calibration_audit_release','release_path','release_sha256')):
        f=read(artifact.parent/'FROZEN.json');need(f.get('bindings')==ledgers[key][1] and f.get(pk)==release[key] and f.get(hk)==sha(release[key],guard.check),'Actual auditor FROZEN must equal complete original phase ledger')
    calpath=Path(ledgers['calibration_audit_release'][0]['calibration_release']);calphase,calledger=phase_ledger(calpath,'003-calibration-chunk',release,guard.check,release['device']);source_contract(calphase,'CALIBRATION_DRIVER','can-calibration-driver-source-acceptance-003-v1',driver_names,root_values,guard.check)
    need(c.get('calibration_release_sha256')==sha(calpath,guard.check),'Finalizer original calibration release context differs')
    calroot=Path(c['calibration_directory']);need(calroot==d.OUT and c.get('calibration_freeze_sha256')==root_values.get(str(calroot/'FROZEN.json'))==sha(calroot/'FROZEN.json',guard.check) and c.get('calibration_owner_sha256')==root_values.get(str(calroot/'OWNER.json'))==sha(calroot/'OWNER.json',guard.check),'Actual calibration owner/freeze context')
    cf=read(calroot/'FROZEN.json');co=read(calroot/'OWNER.json');need(cf.get('schema')=='calibration003-input-freeze-v1' and cf.get('hashes')==calledger and cf.get('method_sha256')==d.METHOD_SHA and cf.get('format_sha256')==d.FORMAT_SHA and cf.get('chunk_rows')==d.MAX_ROWS and co==dict(schema='owned-calibration003-v1',experiment=str(EXPERIMENT),root_release_sha256=sha(calpath,guard.check),method_sha256=d.METHOD_SHA,format_sha256=d.FORMAT_SHA),'Calibration FROZEN complete original phase map required');d.require_parity(calphase,guard.check)
    finalphase,finalledger=phase_ledger(fr,'003-calibration-finalize',release,guard.check,release['device']);source_contract(finalphase,'CALIBRATION_FINALIZER','can-calibration-finalizer-source-acceptance-003-v1',finalizer_names,root_values,guard.check)
    need(ff.get('bindings')==finalledger and ff.get('schema')=='calibration003-finalizer-inputs-v1' and ff.get('release_path')==str(fr) and ff.get('release_sha256')==sha(fr,guard.check),'Finalizer FROZEN must equal complete original finalization ledger')
    need(all(finalledger.get(p)==h for p,h in calledger.items()),'Original finalizer omitted/changed calibration transitive binding')
    terminal=accepted_finalizer.terminal(finalphase,calroot,process_live,guard.check)
    need(terminal.get('calibration_release_path')==str(calpath) and terminal.get('calibration_release_sha256')==sha(calpath,guard.check) and set(terminal['worker_pids'])<=set(release['terminal_workers']),'Finalizer original calibration terminal context differs')
    need(finalphase['input_hashes'].get(str(calroot/'FROZEN.json'))==sha(calroot/'FROZEN.json',guard.check) and finalphase['input_hashes'].get(str(calroot/'OWNER.json'))==sha(calroot/'OWNER.json',guard.check),'Original finalizer calibration inputs differ')
    return c

def execute(args):
    out=Path(args.out);rp=Path(args.review)
    need(out.is_absolute() and out.resolve()==out and out.parent==EXPERIMENT and re.fullmatch('witness-bank-attempt-[1-9][0-9]*',out.name) and not out.exists(),'Fresh fixed witness attempt required')
    need(rp.is_absolute() and rp.resolve()==rp,'Canonical root release required');release=read(rp);rh=sha(rp)
    import evaluate_calibration_003 as d
    need(release.get('passed') is True and release.get('approved_phases')==['003-witness-bank'] and release.get('method_sha256')==d.METHOD_SHA and release.get('format_sha256')==d.FORMAT_SHA and release.get('cache_manifest_sha256')==d.CACHE_SHA and release.get('device') in ('cpu','cuda:0'),'Exact fixed method/scoring-device witness phase required')
    need(required_sources()<=set(release.get('source_hashes',{})),'All witness and accepted dependencies must be bound')
    acceptance=ROOT/'WITNESS_BANK_SOURCE_ACCEPTANCE_003.json';accepted=read(acceptance)
    need(release['review_receipts'].get(str(acceptance))==sha(acceptance) and accepted.get('schema')=='can-witness-bank-source-acceptance-003-v1' and accepted.get('passed') is True and all(accepted.get('source_hashes',{}).get(p)==release['source_hashes'][p] for p in required_sources()),'Exact independent witness source acceptance required')
    bindings={}
    for group in (release['source_hashes'],release['input_hashes'],release['review_receipts']):
        for p,h in group.items():need(Path(p).is_absolute() and Path(p).resolve()==Path(p) and (p not in bindings or bindings[p]==h),'Canonical conflict-free source/input binding required');bindings[p]=h
    from run_owned_audit import numerical_lease,resources,process_live
    from resource_budget_003 import check_budget
    def no_serial():need(read(ROOT/'EXPERIMENT_LEDGER.json').get('owned_serial_queue') is None,'Serial owner blocks independent witness phase')
    no_serial()
    with numerical_lease(ROOT,'003-witness-bank',out=out):
        guard=d.Guard(resources,check_budget);guard.check(force=True);no_serial();used=0
        def write(name,value):
            nonlocal used
            # The output bound applies to ALL metadata/IDs, without compression.
            data=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode();need(used+len(data)<=LIMIT,'128MiB complete witness output allocation exceeded');guard.check(len(data),force=True)
            with (out/name).open('xb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
            used+=len(data)
        for p,h in bindings.items():need(sha(p,guard.check)==h,'Released source/input changed '+p)
        cal=prerequisites(release,guard,process_live);guard.check(LIMIT,force=True);out.mkdir()
        try:
            write('FROZEN.json',dict(schema='witness003-input-freeze-v1',root_release=str(rp),root_release_sha256=rh,bindings=bindings));fh=sha(out/'FROZEN.json',guard.check)
            import numpy as np
            import torch
            from features_002 import PackedDataset
            guard.check(force=True);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
            if release['device']=='cuda:0':need(torch.cuda.is_available(),'Original CUDA scoring device unavailable');torch.cuda.set_device(0)
            guard.check(force=True);dataset=PackedDataset(d.CACHE,verify=True);need(dataset.rows==ROWS and len(dataset.capture_names)==7,'Original entire selected fitting cache')
            fixed_arrays(cache_bytes=sum(v.nbytes for group in dataset._arrays for v in group.values()));base=model_bases(dataset,release,guard)
            identity,scores,flipped,logits,digests,receipts=bank_population(dataset,release,guard,base)
            report,tasks=task_reports(identity,scores,flipped,logits,dataset.capture_names,dataset.qualification,dataset.layout.specs,cal['cutoffs'],guard.check)
            result=dict(schema='can003-fixed-bank-witness-result-v1',complete=True,scope='IN_SAMPLE_CAPABILITY_ONLY',method_sha256=d.METHOD_SHA,format_sha256=d.FORMAT_SHA,cache_manifest_sha256=d.CACHE_SHA,device=release['device'],source_rows=ROWS,queries=QUERIES,target_bits=BITS,all_seed_target_bit_flips=BITS*3,flip_batches=digests,bank_receipts=receipts,identity_sha256=array_hash(identity),selected_source_identity_sha256=array_hash(dataset.identities),selected_capture_rows=[dict(capture=x['capture'],rows=x['rows'],selected_offset=x['selected_offset']) for x in dataset.shards],binary_contexts=int((identity['width']==1).sum()),qualified_binary_tasks=tasks,source_captures=list(dataset.capture_names),calibration_result=str(Path(release['calibration_result'])),calibration_result_sha256=sha(release['calibration_result'],guard.check),fixed_arrays_planned_bytes=fixed_arrays(cache_bytes=sum(v.nbytes for group in dataset._arrays for v in group.values())),theory=theory(dataset.layout.specs,tasks,base,read(d.BANK/'NORMALIZERS.json')['tables'],dataset.vocab,dataset.qualification),independent_actual_acceptance=False,actual_acceptance_still_required=True,goal_complete=False,**report)
            need(sum(x['target_bit_flips'] for x in digests)==BITS*3,'All seed/field/bit flips conserved')
            # Rehash packed artifacts as well as release/model/bank/cutoff sources.
            guard.check(force=True);check=PackedDataset(d.CACHE,verify=True);del check
            for p,h in receipts.items():need(sha(p,guard.check)==h,'Bank completion changed')
            for p,h in bindings.items():need(sha(p,guard.check)==h,'Immutable source/input changed before terminal')
            need(sha(rp,guard.check)==rh and sha(out/'FROZEN.json',guard.check)==fh,'Own release/freeze changed');prerequisites(release,guard,process_live);no_serial();guard.check(force=True)
            result.update(root_release_sha256=rh,frozen_sha256=fh,worker_pid=os.getpid(),wall_seconds=time.monotonic()-guard.started)
            write('WITNESS.json',result);write('COMPLETE.json',dict(schema='can003-fixed-bank-witness-complete-v1',complete=True,pid=os.getpid(),files={n:sha(out/n,guard.check) for n in ('FROZEN.json','WITNESS.json')},test_permission=False,goal_complete=False))
            return dict(complete=True,candidate_gate_passed=result['candidate_gate_passed'],test_permission=False)
        except BaseException as error:
            try:write('FAILURE.json',dict(complete=False,error=repr(error),preserve_attempt=True,pid=os.getpid()))
            except BaseException:pass
            raise
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',required=True);parser.add_argument('--review',required=True);print(json.dumps(execute(parser.parse_args())))
