"""Strict typed causal-state checkpoints and globally anchored window bridging.

No file/model/data I/O. Callers persist NPZ values with their own hash chain.
"""
import numpy as np


def export_state(builder):
    if builder.fit_counts:raise ValueError('Evaluation state must not fit counts')
    return dict(vocab=builder.vocab.copy(),capture_identity=np.asarray(builder.capture_identity),
        payload=builder.payload.copy(),dlc=builder.dlc.copy(),timestamp=builder.timestamp.copy(),ref=builder.ref.copy(),
        has_last_bus=np.asarray(builder.last_bus is not None,np.bool_),
        last_bus=np.asarray(0. if builder.last_bus is None else builder.last_bus,np.float64),
        next_row=np.asarray(builder.next_row,np.int64),unknown_frames=np.asarray(builder.unknown_frames,np.int64))


def restore_state(values,vocab,capture_identity):
    from features_002 import CausalSnapshots
    builder=CausalSnapshots(np.asarray(vocab),capture_identity)
    expected=export_state(builder)
    if set(values)!=set(expected):raise ValueError('Causal state keys differ')
    for key,reference in expected.items():
        value=np.asarray(values[key])
        if value.dtype!=reference.dtype or value.shape!=reference.shape:raise ValueError('Causal state shape/dtype differs: '+key)
    if not np.array_equal(values['vocab'],builder.vocab) or str(values['capture_identity'])!=str(capture_identity):raise ValueError('Causal state capture/vocabulary differs')
    next_row=int(values['next_row']);unknown=int(values['unknown_frames']);ref=values['ref'];present=ref>=0
    if next_row<0 or not 0<=unknown<=next_row or np.any(ref < -1) or np.any(present&(ref>=next_row)):raise ValueError('Causal state source ordinals differ')
    if np.any(values['dlc']>8) or not np.isfinite(values['timestamp']).all() or not np.isfinite(values['last_bus']):raise ValueError('Invalid causal state payload metadata')
    if np.any(values['payload'][~present]!=0) or np.any(values['dlc'][~present]!=0) or np.any(values['timestamp'][~present]!=0):raise ValueError('Absent causal state slots must have canonical zero values')
    if np.any(ref[0]>=0) or np.any(present[:,1]&((~present[:,0])|(ref[:,1]>=ref[:,0]))):raise ValueError('Invalid predecessor order')
    if np.any(present[:,1]&(values['timestamp'][:,1]>values['timestamp'][:,0])):raise ValueError('Predecessor timestamps violate source ordinal order')
    has=bool(values['has_last_bus']);last=float(values['last_bus'])
    if has!=(next_row>0) or (not has and last!=0) or np.any(present&(values['timestamp']>last)):raise ValueError('Causal state temporal metadata differs')
    for key in ('payload','dlc','timestamp','ref'):setattr(builder,key,np.asarray(values[key]).copy())
    builder.last_bus=last if has else None;builder.next_row=next_row;builder.unknown_frames=unknown
    return builder


def empty_tail():
    return dict(score=np.empty((0,9),np.float32),core_warning=np.empty((0,3),bool),B_no_evidence=np.empty((0,6),bool),
        timestamp=np.empty(0,np.float64),label=np.empty(0,bool),run=np.empty(0,np.int64),source_row=np.empty(0,np.int64))


def bridge_windows(score,warning,no_evidence,timestamp,labels,start_row,tail=None):
    """Emit each original64/hop32 window once, including boundary crossings."""
    tail=empty_tail() if tail is None else tail
    n=len(timestamp)
    if type(start_row) is not int or start_row<0 or not n:raise ValueError('Nonempty contiguous chunk required')
    score=np.asarray(score);warning=np.asarray(warning);no_evidence=np.asarray(no_evidence);timestamp=np.asarray(timestamp);labels=np.asarray(labels,bool)
    if score.dtype!=np.float32 or score.shape!=(n,9) or warning.dtype!=bool or warning.shape!=(n,3) or no_evidence.dtype!=bool or no_evidence.shape!=(n,6) or timestamp.dtype!=np.float64 or labels.shape!=(n,):raise ValueError('Chunk shape/dtype differs')
    template=empty_tail()
    if set(tail)!=set(template):raise ValueError('Boundary tail keys differ')
    count=len(tail['timestamp'])
    if count!=min(63,start_row):raise ValueError('Boundary tail length/source coverage differs')
    for key,value in tail.items():
        if value.dtype!=template[key].dtype or value.shape!=(count,)+template[key].shape[1:]:raise ValueError('Boundary tail dtype/shape differs')
    if not np.isfinite(tail['score']).all():raise ValueError('Boundary tail scores must be finite')
    if not np.array_equal(tail['source_row'],np.arange(start_row-count,start_row,dtype=np.int64)):raise ValueError('Boundary tail source ordinals differ')
    ts=np.concatenate((tail['timestamp'],timestamp))
    if not np.isfinite(ts).all() or np.any(np.diff(ts)<0) or not np.isfinite(score).all():raise ValueError('Finite ordered timestamps/finite aggregate scores required')
    base_run=int(tail['run'][0]) if count else 0
    run=base_run+np.r_[0,np.cumsum(np.diff(ts)>1)].astype(np.int64)
    if count and not np.array_equal(run[:count],tail['run']):raise ValueError('Boundary tail continuity differs')
    values=dict(score=np.concatenate((tail['score'],score)),core_warning=np.concatenate((tail['core_warning'],warning)),
        B_no_evidence=np.concatenate((tail['B_no_evidence'],no_evidence)),timestamp=ts,
        label=np.concatenate((tail['label'],labels)),run=run,source_row=np.arange(start_row-count,start_row+n,dtype=np.int64))
    low=((max(0,start_row-63)+31)//32)*32
    starts=np.arange(low,start_row+n-63,32,dtype=np.int64);local=starts-(start_row-count);ends=starts+63
    result=dict(score=np.zeros((len(starts),9),np.float32),core_warning=np.zeros((len(starts),3),bool),
        B_no_evidence=np.zeros((len(starts),6),bool),B_partial_no_evidence=np.zeros((len(starts),6),bool),
        start=starts,end=ends,valid=np.zeros(len(starts),bool),continuity=np.zeros(len(starts),np.int64),label=np.zeros(len(starts),bool))
    for lo in range(0,len(starts),8192):
        rows=local[lo:lo+8192,None]+np.arange(64);k=len(rows)
        result['score'][lo:lo+k]=values['score'][rows].max(1)
        result['core_warning'][lo:lo+k]=values['core_warning'][rows].any(1)
        result['B_no_evidence'][lo:lo+k]=values['B_no_evidence'][rows].all(1)
        result['B_partial_no_evidence'][lo:lo+k]=values['B_no_evidence'][rows].any(1)
        result['label'][lo:lo+k]=values['label'][rows].any(1)
        result['continuity'][lo:lo+k]=run[rows[:,-1]]
        result['valid'][lo:lo+k]=run[rows[:,0]]==run[rows[:,-1]]
    next_tail={key:value[-min(63,len(ts)):].copy() for key,value in values.items()}
    return result,next_tail
