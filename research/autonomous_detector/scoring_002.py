"""002 pure scoring/reference contract and lazy-Torch shared batch inference.

No dataset/model I/O or worker launch occurs at import. B evidence is TOTAL
nats. Unavailable raw evidence remains NaN; optional B aggregate identity zero
does not imply verified health. Mandatory A warnings are separate risk ranks.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='2'
import math
import numpy as np

SCALE_FLOOR=.1
MAD_MULTIPLIER=1.4826
UNIFORM_MIXTURE=.05


def shared_ratio(log_pc,log_pm,width,available=None):
    lc,lm,w=np.broadcast_arrays(np.asarray(log_pc,np.float64),np.asarray(log_pm,np.float64),np.asarray(width))
    active=np.ones(lc.shape,bool) if available is None else np.broadcast_to(np.asarray(available,bool),lc.shape)
    if np.any(active&((w<1)|(w>64)|(w!=np.floor(w)))):raise ValueError('Available native width must be integer1..64')
    if np.any(active&(np.isnan(lc)|np.isnan(lm)|(lc>0)|(lm>0))):raise ValueError('Available log masses must be nonpositive')
    prior=math.log(.05)-w*math.log(2);lc=np.where(active,lc,0);lm=np.where(active,lm,0)
    cm=np.logaddexp(math.log(.95)+lc,prior);mm=np.logaddexp(math.log(.95)+lm,prior)
    values=dict(score=np.maximum(0,mm-cm),signed_log_ratio=mm-cm,
        log_conditional_mixture=cm,log_marginal_mixture=mm,
        conditional_learned_responsibility=np.exp(math.log(.95)+lc-cm),
        marginal_learned_responsibility=np.exp(math.log(.95)+lm-mm),
        conditional_prior_responsibility=np.exp(prior-cm),marginal_prior_responsibility=np.exp(prior-mm))
    values={key:np.where(active,value,np.nan) for key,value in values.items()}
    values.update(available=active.copy(),width=w.copy())
    values['both_prior_dominated']=active&(values['conditional_learned_responsibility']<=.1)&(values['marginal_learned_responsibility']<=.1)
    return values


def bit_log_mass(logits,observed):
    logits,observed=np.broadcast_arrays(np.asarray(logits,np.float64),np.asarray(observed))
    if not np.isfinite(logits).all() or np.any((observed!=0)&(observed!=1)):raise ValueError('Finite logits and binary observations required')
    return -np.logaddexp(0,np.where(observed, -logits, logits))


def fit_normalizers(raw,task_keys,available=None):
    raw,keys=np.broadcast_arrays(np.asarray(raw),np.asarray(task_keys))
    if not np.issubdtype(keys.dtype,np.integer) or np.any(keys<0):raise ValueError('Nonnegative integer task keys required')
    use=np.isfinite(raw) if available is None else np.broadcast_to(np.asarray(available,bool),raw.shape)
    if not np.isfinite(raw[use]).all():raise ValueError('Available fitting reference score must be finite')
    values=raw[use].astype(np.float64);ids=keys[use].astype(np.int64)
    order=np.argsort(ids,kind='stable');values=values[order];ids=ids[order]
    starts=np.r_[0,np.flatnonzero(np.diff(ids))+1] if len(ids) else np.empty(0,np.int64)
    result={}
    for start,end in zip(starts,np.r_[starts[1:],len(ids)]):
        v=values[start:end];center=float(np.median(v));mad=float(np.median(np.abs(v-center)))
        result[int(ids[start])]=dict(center=center,mad=mad,scale=max(MAD_MULTIPLIER*mad,SCALE_FLOOR),count=len(v),zero_mad=mad==0)
    return result


def compile_normalizers(normalizers):
    """Compile once per frozen seed/modality; no score fitting occurs here."""
    if normalizers.get('__compiled_normalizers__',False):return normalizers
    maximum=max((int(k) for k in normalizers),default=0)
    if maximum<0 or maximum>1000000:raise ValueError('Unexpected task-key extent')
    center=np.zeros(maximum+1);scale=np.ones(maximum+1);present=np.zeros(maximum+1,bool)
    for key,norm in normalizers.items():
        key=int(key)
        if key<0 or norm['count']<1 or not np.isfinite([norm['center'],norm['scale']]).all() or norm['scale']<SCALE_FLOOR:raise ValueError('Invalid fitted normalizer')
        center[key],scale[key],present[key]=norm['center'],norm['scale'],True
    return dict(__compiled_normalizers__=True,center=center,scale=scale,present=present)


def normalize(raw,task_keys,normalizers,available=None):
    raw,keys=np.broadcast_arrays(np.asarray(raw),np.asarray(task_keys));use=np.isfinite(raw) if available is None else np.broadcast_to(np.asarray(available,bool),raw.shape)
    if not np.isfinite(raw[use]).all():raise ValueError('Available raw score must be finite')
    if not np.issubdtype(keys.dtype,np.integer) or np.any(keys<0):raise ValueError('Nonnegative integer task keys required')
    table=compile_normalizers(normalizers);extent=len(table['present'])
    safe=np.minimum(keys,extent-1);supported=(keys<extent)&table['present'][safe]
    missing=use&~supported;valid=use&supported;excess=np.full(raw.shape,np.nan,np.float64)
    excess[valid]=np.maximum(0,(raw[valid]-table['center'][safe[valid]])/table['scale'][safe[valid]])
    return excess,missing


def a_row_scores(raw,available,id_codes,normalizers,core_warning):
    raw=np.asarray(raw);available=np.asarray(available,bool);codes=np.asarray(id_codes)
    if raw.shape!=available.shape or raw.shape!=(len(codes),64):raise ValueError('A requires N by64 bit scores')
    keys=codes[:,None]*64+np.arange(64);excess,missing=normalize(raw,keys,normalizers,available)
    warning=np.asarray(core_warning,bool)|missing.any(1)
    score=np.max(np.where(np.isfinite(excess),excess,-np.inf),axis=1)
    warning|=~np.isfinite(score);score=np.where(np.isfinite(score),score,0.)
    return dict(score=score,risk=np.where(warning,np.inf,score),core_warning=warning,
        missing_reference_bits=missing,excess=excess)


def b_row_scores(raw,available,query_rows,field_codes,normalizers,row_count):
    raw=np.asarray(raw);use=np.asarray(available,bool);rows=np.asarray(query_rows);codes=np.asarray(field_codes)
    if raw.shape!=rows.shape or rows.shape!=codes.shape or use.shape!=raw.shape or np.any((rows<0)|(rows>=row_count)):raise ValueError('Aligned B query arrays required')
    excess,missing=normalize(raw,codes,normalizers,use)
    if missing.any():raise ValueError('Available B query lacks required fitting reference normalizer')
    aggregate=np.zeros(row_count,np.float64);count=np.zeros(row_count,np.int64)
    np.maximum.at(aggregate,rows[use],excess[use]);np.add.at(count,rows[use],1)
    return dict(score=aggregate,no_evidence=count==0,eligible_queries=count,excess=excess,
        raw_available=use,raw_unavailable=~use)


def calibration(risk_a,risk_full,risk_metadata,core_warning,no_full,no_metadata):
    risks=np.column_stack((risk_a,risk_full,risk_metadata)).astype(np.float64)
    warning=np.asarray(core_warning,bool)
    if not len(risks) or np.isnan(risks).any() or not np.array_equal(np.isinf(risks[:,0]),warning):raise ValueError('Full valid-cal risks and exact A warning ranks required')
    if np.any(~np.isfinite(risks[:,1:])):raise ValueError('B risk must retain finite zero identity for unavailable evidence')
    cuts=np.quantile(risks,.995,axis=0,method='higher')
    counts=dict(windows=len(risks),forced=int(warning.sum()),a_finite=int(np.isfinite(risks[:,0]).sum()),
        bfull_no_evidence=int(np.count_nonzero(no_full)),bmetadata_no_evidence=int(np.count_nonzero(no_metadata)),
        cutoff_ties=[int((risks[:,i]==cuts[i]).sum()) for i in range(3)])
    if not np.isfinite(cuts).all():return dict(passed=False,reason='Nonfinite required cutoff; no test access allowed',cutoffs=cuts,counts=counts)
    statistical=risks>cuts[None,:]
    # Forced rank is not a statistical likelihood crossing.
    statistical[:,0]&=~warning
    for name,bcolumn in (('full',1),('metadata',2)):
        stats=statistical[:,0]|statistical[:,bcolumn];union=stats|warning
        counts[name]=dict(statistical=int(stats.sum()),forced=int(warning.sum()),union=int(union.sum()),
            overlap=int((stats&warning).sum()),empirical_union_fraction=float(union.mean()),
            empirical_union_at_most_one_percent=bool(union.mean()<=.01))
    return dict(passed=True,cutoffs=cuts,counts=counts)


def a_caps(base_logits,normalizers):
    result=[]
    for key,norm in sorted((int(k),v) for k,v in normalizers.items()):
        code,bit=divmod(key,64);base=float(base_logits[code,bit])
        fitted=max(float(np.logaddexp(0,base+4)),float(np.logaddexp(0,-base+4)))
        result.append(dict(task_key=key,id_code=code,bit=bit,loose_raw_cap=fitted,
            fitted_outcome_caps=[float(np.logaddexp(0,base+4)),float(np.logaddexp(0,-base+4))],
            excess_cap=max(0,(fitted-norm['center'])/norm['scale'])))
    return result


def b_caps(base_logits,target_positions,normalizer,cutoff):
    """Declared analytic scenarios, never fitted/test context optimization."""
    base=np.asarray(base_logits,np.float64)[np.asarray(target_positions,int)];w=len(base)
    if not 1<=w<=64:raise ValueError('Native target width1..64 required')
    mode=(base>=0).astype(np.int8);single=[]
    for bit in range(w):
        outcomes=[]
        for value in (0,1):
            observed=mode.copy();observed[bit]=value
            conditional=base.copy();conditional[bit]=base[bit]+(4 if value==0 else -4)
            raw=float(shared_ratio(bit_log_mass(conditional,observed).sum(),bit_log_mass(base,observed).sum(),w)['score'])
            outcomes.append(dict(native_bit_value=value,raw_cap=raw,excess_cap=max(0,(raw-normalizer['center'])/normalizer['scale'])))
        single.append(dict(physical_bit=int(target_positions[bit]),outcomes=outcomes,
            excess_cap=max(v['excess_cap'] for v in outcomes)))
    loose=min(4*w,float(np.logaddexp(0,math.log(19)+w*math.log(2))))
    # A fitted-marginal upper bound: maximize Pm independently and minimize Pc independently.
    log_pm_max=float(bit_log_mass(base,mode).sum())
    log_pc_min=float((-np.logaddexp(0,np.abs(base)+4)).sum())
    fitted=float(shared_ratio(log_pc_min,log_pm_max,w)['score'])
    binary_max=max((v['excess_cap'] for v in single[0]['outcomes']),default=0) if w==1 else None
    return dict(width=w,loose_raw_cap=loose,fitted_marginal_raw_upper_bound=min(loose,fitted),
        fitted_excess_upper_bound=max(0,(min(loose,fitted)-normalizer['center'])/normalizer['scale']),
        single_bit_scenarios=single,exact_binary_excess_max=binary_max,
        binary_can_cross_strict_cutoff=None if w!=1 else binary_max>cutoff)


def query_indices(packed,layout,qualification):
    rows=[];fields=[]
    for row,(ident,dlc) in enumerate(zip(packed['can_id'],packed['dlc'])):
        for index in layout.groups.get(int(ident),[]):
            spec=layout.specs[int(index)]
            if qualification[str(int(index))]['qualified'] and int(dlc) in spec['task_dlcs']:
                rows.append(row);fields.append(int(index)+1)
    return np.asarray(rows,np.int64),np.asarray(fields,np.int64)


def _tensors(values,device):
    import torch
    return {key:torch.from_numpy(np.array(value,copy=True)).to(device) for key,value in values.items()}


def infer_a(model,packed,measure_forward=False):
    import torch
    from features_002 import a_batch
    from network_002 import bit_negative_log_mass
    device=model.base_logits.device
    inputs,target,available,warnings=a_batch(packed,model.fitting_counts.detach().cpu().numpy())
    tensor_inputs=_tensors(inputs,device)
    with torch.no_grad():
        if measure_forward:
            import time
            if device.type=='cuda':torch.cuda.synchronize()
            tick=time.perf_counter()
        result=model(**tensor_inputs)
        if measure_forward:
            if device.type=='cuda':torch.cuda.synchronize()
            elapsed=time.perf_counter()-tick
        if not np.array_equal(result['available'].cpu().numpy(),available):raise ValueError('Feature/network A availability differs')
        if not np.array_equal(result['history_warning'].cpu().numpy(),warnings['core_unavailable']):raise ValueError('Feature/network A mandatory warnings differ')
        raw=bit_negative_log_mass(result['logits'],torch.from_numpy(target).to(device),result['available']).cpu().numpy()
    output=dict(raw=raw,available=available,warnings=warnings,id_codes=inputs['id_codes'],source_row=packed['source_row'].copy())
    if measure_forward:output['forward_seconds']=elapsed
    return output


def infer_b(model,packed,layout,qualification,metadata_only=False,measure_forward=False,query_chunk_size=1024):
    import torch
    from features_002 import b_row_batch,b_query_batch,bits
    from network_002 import native_field_log_mass,shared_uniform_ratio
    device=model.base_logits.device;rows,codes=query_indices(packed,layout,qualification)
    if type(query_chunk_size) is not int or not 1<=query_chunk_size<=1024:raise ValueError('Bounded query chunk1..1024 required')
    working_estimate=query_chunk_size*model.vocab_size*32*4*16+len(packed['id_code'])*model.vocab_size*64*8+128*1024**2
    if working_estimate>2*1024**3:raise ValueError('B temporary working-array plan exceeds2GiB')
    row_inputs=b_row_batch(packed,metadata_only);query,diagnostics=b_query_batch(packed,rows,codes,qualification,layout)
    tensor=_tensors(row_inputs,device);q=_tensors(query,device);tr=torch.from_numpy(rows).to(device)
    history_keys=('query_id','history_bits','history_masks','history_id_codes','history_age_seconds','history_present','history_dlc','metadata_only')
    parts=[];elapsed=0.
    with torch.no_grad():
        if measure_forward:
            import time
            if device.type=='cuda':torch.cuda.synchronize()
            tick=time.perf_counter()
        state=model.encode_history(**{key:tensor[key] for key in history_keys})
        if measure_forward:
            if device.type=='cuda':torch.cuda.synchronize()
            elapsed+=time.perf_counter()-tick
        for start in range(0,max(1,len(rows)),query_chunk_size):
            sl=slice(start,start+query_chunk_size);sub={key:value[sl] for key,value in q.items()};rr=tr[sl]
            if measure_forward:
                if device.type=='cuda':torch.cuda.synchronize()
                tick=time.perf_counter()
            result=model.forward_queries(state,rr,**sub,current_bits=tensor['current_bits'],current_mask=tensor['current_mask'],current_dlc=tensor['current_dlc'])
            if measure_forward:
                if device.type=='cuda':torch.cuda.synchronize()
                elapsed+=time.perf_counter()-tick
            if not np.array_equal(result['available'].cpu().numpy(),diagnostics['relational_available'][sl]):raise ValueError('Feature/network B query availability differs')
            observed=torch.from_numpy(bits(packed['payload'][rows[sl]]).astype(np.float32)).to(device)
            cm=native_field_log_mass(result['logits'],observed,sub['target_mask'],tensor['current_mask'][rr],result['available'])
            marginal=model.base_logits[tensor['query_id'][rr]]
            mm=native_field_log_mass(marginal,observed,sub['target_mask'],tensor['current_mask'][rr],result['available'])
            ratio=shared_uniform_ratio(cm['log_mass'],mm['log_mass'],cm['width'],cm['available'])
            parts.append({key:value.cpu().numpy() for key,value in ratio.items()})
    output={key:np.concatenate([p[key] for p in parts]) for key in parts[0]}
    output.update(query_row=rows,field_code=codes,source_row=packed['source_row'][rows].copy(),
        id_code=packed['id_code'][rows].copy(),metadata_only=bool(metadata_only),diagnostics=diagnostics)
    output['both_prior_dominated']=output['available']&(output['conditional_learned_responsibility']<=.1)&(output['marginal_learned_responsibility']<=.1)
    if measure_forward:output['forward_seconds']=elapsed
    return output
