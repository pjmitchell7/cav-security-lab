"""003 elementary Bernoulli contrast: pure NumPy, no fitting or model I/O.

Caller must produce logits using the qualified TARGET-EXCLUDED forward path:
the score's target mask does not remove model inputs or prevent target leakage.
Marginal and conditional logits concern the same physical bit/native value.
This maximum of positive one-bit log contrasts is NOT a joint likelihood ratio,
e-process, calibrated attack probability or evidence of trained competence.
No mixture prior, field sum, width mean, MAD, ranks or numerical clipping is used.
The only positive-part operation is the statistic's declared max(0,contrast).
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='2'
import numpy as np


def _shape(value,shape,name,kind=None):
    array=np.asarray(value)
    if array.shape!=shape:raise ValueError(name+': exact aligned shape required')
    if kind=='bool' and array.dtype!=np.dtype(bool):raise ValueError(name+': boolean dtype required')
    if kind=='integer' and not np.issubdtype(array.dtype,np.integer):raise ValueError(name+': integer dtype required')
    return array


def _logits(value,shape,name):
    array=_shape(value,shape,name)
    if not np.issubdtype(array.dtype,np.number) or np.issubdtype(array.dtype,np.complexfloating):
        raise ValueError(name+': real numeric logits required')
    array=array.astype(np.float64,copy=False)
    if not np.isfinite(array).all():raise ValueError(name+': finite logits required, including masked positions')
    return array


def elementary_bit_scores(conditional_logits,marginal_logits,observed_bits,
                          target_mask,observed_mask,query_available):
    """Return raw [Q,64] bit contrasts and [Q] native-query maxima in nats.

    Physical position=8*byte+LSBbit. query_available is an explicit boolean
    qualification/context-support decision supplied by the caller, not inferred
    from predictions. Missing any target bit makes the whole query unavailable.
    Unavailable raw entries are NaN; winner=-1. For equal maxima choose the
    lowest selected physical bit, including supported all-zero contrasts.
    """
    conditional=np.asarray(conditional_logits)
    if conditional.ndim!=2 or conditional.shape[1]!=64:raise ValueError('Q by64 physical-bit logits required')
    shape=conditional.shape;n=shape[0]
    conditional=_logits(conditional,shape,'conditional_logits')
    marginal=_logits(marginal_logits,shape,'marginal_logits')
    observed=_shape(observed_bits,shape,'observed_bits')
    if not (np.issubdtype(observed.dtype,np.number) or observed.dtype==bool) or np.issubdtype(observed.dtype,np.complexfloating) or np.any((observed!=0)&(observed!=1)):
        raise ValueError('observed_bits must contain only binary values')
    target=_shape(target_mask,shape,'target_mask','bool')
    present=_shape(observed_mask,shape,'observed_mask','bool')
    qualified=_shape(query_available,(n,),'query_available','bool')
    width=target.sum(axis=1,dtype=np.int64)
    complete=(width>0)&~(target&~present).any(axis=1)
    available=qualified&complete
    active=target&present&available[:,None]
    # Stable exact Bernoulli log mass; no sigmoid->log cancellation or caps.
    log_conditional=-np.logaddexp(0.,np.where(observed, -conditional, conditional))
    log_marginal=-np.logaddexp(0.,np.where(observed, -marginal, marginal))
    contrast=log_marginal-log_conditional
    bit_score=np.where(active,np.maximum(0.,contrast),np.nan)
    candidates=np.where(active,bit_score,-np.inf)
    winner=np.argmax(candidates,axis=1).astype(np.int64)
    score=np.max(candidates,axis=1)
    winner=np.where(available,winner,-1)
    score=np.where(available,score,np.nan)
    return dict(score=score,available=available,raw_unavailable=~available,
        bit_score=bit_score,signed_bit_contrast=np.where(active,contrast,np.nan),
        winning_physical_bit=winner,width=width,target_complete=complete,
        query_support=qualified.copy(),bit_available=active)


def frame_max(query_result,query_row,row_count):
    """Frame max with zero aggregate identity and explicit no-evidence state.

    Tie order: highest score, then lowest physical bit, then earliest original
    query index. The zero identity is not a healthy raw observation.
    """
    if type(row_count) is not int or row_count<0:raise ValueError('Nonnegative exact source-row count required')
    score=np.asarray(query_result['score'])
    if score.ndim!=1:raise ValueError('Query score vector required')
    n=len(score)
    score=_shape(score,(n,),'score')
    if not np.issubdtype(score.dtype,np.floating):raise ValueError('Floating raw query scores required')
    available=_shape(query_result['available'],(n,),'available','bool')
    bit=_shape(query_result['winning_physical_bit'],(n,),'winning_physical_bit','integer')
    rows=_shape(query_row,(n,),'query_row','integer')
    if np.any((rows<0)|(rows>=row_count)):raise ValueError('Query row outside original source batch')
    if np.any(~np.isfinite(score[available])) or np.any(score[available]<0) or np.any(~np.isnan(score[~available])):
        raise ValueError('Available raw scores finite/nonnegative; unavailable raw scores must be NaN')
    if np.any((bit[available]<0)|(bit[available]>=64)) or np.any(bit[~available]!=-1):
        raise ValueError('Available winning physical bit0..63, unavailable winner-1 required')
    aggregate=np.zeros(row_count,np.float64);counts=np.zeros(row_count,np.int64)
    winning_bit=np.full(row_count,-1,np.int64);winning_query=np.full(row_count,-1,np.int64)
    for query in np.flatnonzero(available):
        row=int(rows[query]);value=float(score[query]);physical=int(bit[query])
        if counts[row]==0 or value>aggregate[row] or value==aggregate[row] and physical<winning_bit[row]:
            aggregate[row]=value;winning_bit[row]=physical;winning_query[row]=query
        counts[row]+=1
    return dict(score=aggregate,no_evidence=counts==0,eligible_queries=counts,
        winning_physical_bit=winning_bit,winning_query_index=winning_query,
        raw_available=available.copy(),raw_unavailable=~available)
