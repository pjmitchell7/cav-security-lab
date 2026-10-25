"""Dual S0/S1 inference from ONE accepted target-excluded forward.

Import is stdlib-only. Numerical callers must separately own their phase.
S0 uses original Torch likelihood arithmetic, not CPU reconstruction.
"""
import os
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_name]='2'
import time

def infer_b_dual(model,packed,layout,qualification,metadata_only=False,guard=lambda:None):
    import numpy as np
    import torch
    from features_002 import b_row_batch,b_query_batch,bits
    from scoring_002 import query_indices,_tensors
    from network_002 import native_field_log_mass,shared_uniform_ratio
    from scoring_003 import elementary_bit_scores,frame_max
    if not 1<=len(packed['id_code'])<=512:raise ValueError('One to512 source rows required')
    device=model.base_logits.device
    def sync():
        if device.type=='cuda':torch.cuda.synchronize(device)
    rows,codes=query_indices(packed,layout,qualification)
    plan=len(rows)*64*64+512*model.vocab_size*64*8+512*model.vocab_size*32*4*16+256*1024**2
    if plan>2*1024**3:raise RuntimeError('Dual inference working plan exceeds2GiB')
    guard();row_values=b_row_batch(packed,metadata_only);query,diagnostics=b_query_batch(packed,rows,codes,qualification,layout)
    row_tensor=_tensors(row_values,device);q=_tensors(query,device);tr=torch.from_numpy(rows).to(device)
    history_keys=('query_id','history_bits','history_masks','history_id_codes','history_age_seconds','history_present','history_dlc','metadata_only')
    original=[];elementary=[];targets=[];conditional=[];calls=0;encode_seconds=forward_seconds=s0_seconds=s1_seconds=0.
    with torch.no_grad():
        sync();tick=time.perf_counter();state=model.encode_history(**{k:row_tensor[k] for k in history_keys});sync();encode_seconds=time.perf_counter()-tick
        for lo in range(0,max(1,len(rows)),512):
            guard();sl=slice(lo,lo+512);rr=tr[sl];sub={k:v[sl] for k,v in q.items()}
            sync();tick=time.perf_counter()
            result=model.forward_queries(state,rr,**sub,current_bits=row_tensor['current_bits'],current_mask=row_tensor['current_mask'],current_dlc=row_tensor['current_dlc']);calls+=1
            sync();forward_seconds+=time.perf_counter()-tick
            if not torch.isfinite(result['logits']).all().item():raise FloatingPointError('Nonfinite all64 query logits')
            if not np.array_equal(result['available'].cpu().numpy(),diagnostics['relational_available'][sl]):raise ValueError('Support parity failure')
            observed=torch.from_numpy(bits(packed['payload'][rows[sl]]).astype(np.float32)).to(device)
            marginal=model.base_logits[row_tensor['query_id'][rr]]
            sync();tick=time.perf_counter()
            cm=native_field_log_mass(result['logits'],observed,sub['target_mask'],row_tensor['current_mask'][rr],result['available'])
            mm=native_field_log_mass(marginal,observed,sub['target_mask'],row_tensor['current_mask'][rr],result['available'])
            ratio=shared_uniform_ratio(cm['log_mass'],mm['log_mass'],cm['width'],cm['available'])
            sync();s0_seconds+=time.perf_counter()-tick
            original.append({k:v.cpu().numpy() for k,v in ratio.items()})
            logits=result['logits'].cpu().numpy();base=marginal.cpu().numpy();target=sub['target_mask'].cpu().numpy()
            tick=time.perf_counter()
            elementary.append(elementary_bit_scores(logits,base,observed.cpu().numpy(),target,row_tensor['current_mask'][rr].cpu().numpy(),result['available'].cpu().numpy()))
            s1_seconds+=time.perf_counter()-tick
            conditional.append(logits[target].astype(np.float32,copy=True));targets.append(target.sum(1,dtype=np.int64))
    old={k:np.concatenate([p[k] for p in original]) for k in original[0]}
    old.update(query_row=rows,field_code=codes,source_row=packed['source_row'][rows].copy(),id_code=packed['id_code'][rows].copy(),metadata_only=bool(metadata_only),diagnostics=diagnostics)
    old['both_prior_dominated']=old['available']&(old['conditional_learned_responsibility']<=.1)&(old['marginal_learned_responsibility']<=.1)
    new={k:np.concatenate([p[k] for p in elementary]) for k in elementary[0]}
    width=np.concatenate(targets);offset=np.r_[0,np.cumsum(width,dtype=np.int64)]
    return dict(S0=old,S1=new,S1_frame=frame_max(new,rows,len(packed['id_code'])),
        target_conditional_logits=np.concatenate(conditional),target_offsets=offset,query_row=rows,field_code=codes,query_available=old['available'].copy(),
        raw_S0_float64=old['score'].astype(np.float64),working_planning_bytes=plan,
        timings=dict(history_encodes=1,query_forward_calls=calls,history_seconds=encode_seconds,forward_seconds=forward_seconds,S0_seconds=s0_seconds,S1_seconds=s1_seconds,shared_forward=True))
