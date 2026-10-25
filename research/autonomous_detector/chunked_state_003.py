"""Typed003 boundary state and original64/hop32 windows with bounded traces.

No I/O, forward pass, fitting, thresholds or phase permission. The caller supplies
persisted float32 frame scores/support and per-frame B peaks. Causal export and
restore are reused unchanged from002; new trace data are packed in typed tails.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_key]='2'
import json
import math
import numpy as np
from chunked_state_002 import export_state,restore_state
from window_trace_003 import WindowTrace,frame_peak,checked_peak,MAX_POSITION,ABSENT

BOUND=98304
SEEDS=(42,43,44)
CAL_NAMES=('A','P0S1full','P0S1metadata','P1S0full','P1S0metadata','P1S1full','P1S1metadata')
TEST_NAMES=('A','P1S1full','P1S1metadata')


def channel_layout(phase):
    if phase not in ('cal','test'):raise ValueError('Exact cal/test phase required')
    names=CAL_NAMES if phase=='cal' else TEST_NAMES
    channels=tuple((seed,name) for seed in SEEDS for name in names)
    a=tuple(i for i,(_,name) in enumerate(channels) if name=='A');b=tuple(i for i,(_,name) in enumerate(channels) if name!='A')
    return dict(phase=phase,channels=channels,A_indices=a,B_indices=b,
        S0_paths=tuple('S0' in channels[index][1] for index in b),score_count=len(channels),B_count=len(b),
        base_window_bytes=149 if phase=='cal' else 77,window_bytes=347 if phase=='cal' else 143)


def persisted_frame_peak(queries):
    """Cast every query BEFORE field/bit ties; reject overflow/nonfinite values."""
    def converted():
        for value in queries:
            if value is None:yield None;continue
            if not isinstance(value,(tuple,list)) or len(value)!=3:raise ValueError('Query peak triple required')
            score,field,bit=value
            if isinstance(score,(bool,np.bool_)) or not isinstance(score,(int,float,np.integer,np.floating)):raise ValueError('Finite nonnegative score required')
            try:finite=math.isfinite(float(score))
            except (OverflowError,ValueError) as error:raise ValueError('Finite nonnegative score required') from error
            if not finite or score<0:raise ValueError('Finite nonnegative score required')
            if isinstance(field,(bool,np.bool_)) or not isinstance(field,(int,np.integer)) or isinstance(bit,(bool,np.bool_)) or not isinstance(bit,(int,np.integer)):raise ValueError('Exact field/bit integers required')
            with np.errstate(over='ignore',invalid='ignore'):stored=np.float32(score)
            yield checked_peak((float(stored),int(field),int(bit)))
    return frame_peak(converted())


def empty_tail(phase):
    layout=channel_layout(phase)
    return dict(score=np.empty((0,layout['score_count']),np.float32),core_warning=np.empty((0,3),bool),
        B_no_evidence=np.empty((0,layout['B_count']),bool),timestamp=np.empty(0,np.float64),
        label=np.empty(0,bool),run=np.empty(0,np.int64),source_row=np.empty(0,np.int64))


def _tail(phase,tail,next_row):
    template=empty_tail(phase);count=min(63,next_row)
    if not isinstance(tail,dict) or set(tail)!=set(template):raise ValueError('Exact typed tail keys required')
    for key,reference in template.items():
        value=tail[key]
        if not isinstance(value,np.ndarray) or value.dtype!=reference.dtype or value.shape!=(count,)+reference.shape[1:]:raise ValueError('Tail dtype/shape differs: '+key)
    if not np.array_equal(tail['source_row'],np.arange(next_row-count,next_row,dtype=np.int64)):raise ValueError('Tail source coverage differs')
    if not np.isfinite(tail['score']).all() or np.any(tail['score']<0) or not np.isfinite(tail['timestamp']).all() or np.any(np.diff(tail['timestamp'])<0) or np.any(tail['run']<0):raise ValueError('Invalid tail scores/time/continuity')
    if np.any(tail['run']>tail['source_row']) or count and tail['source_row'][0]==0 and tail['run'][0]!=0:
        raise ValueError('Continuity count impossible for original source ordinal')
    if count:
        jumps=np.diff(tail['timestamp'])>1
        if int(tail['run'][0])+int(jumps.sum())>MAX_POSITION:raise ValueError('Continuity int64 overflow')
        expected=int(tail['run'][0])+np.r_[0,np.cumsum(jumps,dtype=np.int64)]
        if not np.array_equal(tail['run'],expected):raise ValueError('Tail internal continuity differs')
    return count


def _trace(phase,trace_state,tail,next_row):
    layout=channel_layout(phase);count=_tail(phase,tail,next_row)
    trace=WindowTrace(layout['B_count']) if trace_state is None else WindowTrace.restore(trace_state)
    if trace.paths!=layout['B_count'] or trace.next_row!=next_row:raise ValueError('Trace phase/source extent differs')
    exported=trace.export()['tail']
    if len(exported)!=count:raise ValueError('Trace/typed-tail coverage differs')
    for index,(source,peaks) in enumerate(exported):
        if source!=int(tail['source_row'][index]):raise ValueError('Trace/source identity differs')
        _peaks(layout,peaks,tail['score'][index],tail['B_no_evidence'][index])
    return trace


def _peaks(layout,peaks,scores,no_evidence):
    if not isinstance(peaks,(tuple,list)) or len(peaks)!=layout['B_count']:raise ValueError('Exact B peak path extent required')
    for path,(channel,s0) in enumerate(zip(layout['B_indices'],layout['S0_paths'])):
        peak=checked_peak(peaks[path])
        if (peak is None)!=bool(no_evidence[path]):raise ValueError('Trace availability/support mismatch')
        if peak is None:
            if scores[channel]!=0:raise ValueError('Unavailable B aggregate must retain zero identity')
        elif peak[0]!=float(scores[channel]) or (peak[2]==-1)!=s0:raise ValueError('Trace score or S0/S1 physical-bit path mismatch')


def bridge_windows(score,warning,no_evidence,timestamp,labels,start_row,peaks,phase,tail=None,trace_state=None):
    """Emit geometric windows once, including invalid gap-crossing windows.

    Scores/support/labels/gap continuity are computed independently from trace
    identities; exact agreement of resulting B maxima is then checked.
    Input predecessor states are never mutated.
    """
    layout=channel_layout(phase);tail=empty_tail(phase) if tail is None else tail
    n=len(timestamp)
    if type(start_row) is not int or not 0<=start_row<MAX_POSITION or not n or start_row+n>MAX_POSITION:raise ValueError('Nonempty contiguous int64 source range required')
    inputs=((score,np.float32,(n,layout['score_count'])),(warning,np.bool_,(n,3)),(no_evidence,np.bool_,(n,layout['B_count'])),(timestamp,np.float64,(n,)),(labels,np.bool_,(n,)))
    if any(not isinstance(value,np.ndarray) or value.dtype!=np.dtype(dtype) or value.shape!=shape for value,dtype,shape in inputs):raise ValueError('Exact chunk array dtypes/shapes required')
    if not np.isfinite(score).all() or np.any(score<0) or not np.isfinite(timestamp).all():raise ValueError('Finite nonnegative scores/finite timestamps required')
    if not isinstance(peaks,(tuple,list)) or len(peaks)!=n:raise ValueError('One aligned B peak vector per source row required')
    # Validate complete incoming chunk before changing a private restored reducer.
    for row in range(n):_peaks(layout,peaks[row],score[row],no_evidence[row])
    trace=_trace(phase,trace_state,tail,start_row);count=len(tail['timestamp'])
    ts=np.concatenate((tail['timestamp'],timestamp))
    if np.any(np.diff(ts)<0):raise ValueError('Finite nondecreasing original timestamps required')
    jumps=np.diff(ts)>1;base=int(tail['run'][0]) if count else 0
    if base+int(jumps.sum())>MAX_POSITION:raise ValueError('Continuity int64 overflow')
    run=base+np.r_[0,np.cumsum(jumps,dtype=np.int64)]
    if count and not np.array_equal(run[:count],tail['run']):raise ValueError('Boundary continuity differs')
    values=dict(score=np.concatenate((tail['score'],score)),core_warning=np.concatenate((tail['core_warning'],warning)),
        B_no_evidence=np.concatenate((tail['B_no_evidence'],no_evidence)),timestamp=ts,
        label=np.concatenate((tail['label'],labels)),run=run,source_row=np.arange(start_row-count,start_row+n,dtype=np.int64))
    low=((max(0,start_row-63)+31)//32)*32
    starts=np.arange(low,start_row+n-63,32,dtype=np.int64);ends=starts+63;local=starts-(start_row-count);windows=len(starts)
    result=dict(score=np.zeros((windows,layout['score_count']),np.float32),core_warning=np.zeros((windows,3),bool),
        B_no_evidence=np.zeros((windows,layout['B_count']),bool),B_partial_no_evidence=np.zeros((windows,layout['B_count']),bool),
        start=starts,end=ends,valid=np.zeros(windows,bool),continuity=np.zeros(windows,np.int64),label=np.zeros(windows,bool),
        trace_source_row=np.full((windows,layout['B_count']),-1,np.int64),trace_field_code=np.full((windows,layout['B_count']),65535,np.uint16),trace_physical_bit=np.full((windows,layout['B_count']),-1,np.int8))
    for lo in range(0,windows,8192):
        rows=local[lo:lo+8192,None]+np.arange(64);k=len(rows)
        result['score'][lo:lo+k]=values['score'][rows].max(1);result['core_warning'][lo:lo+k]=values['core_warning'][rows].any(1)
        result['B_no_evidence'][lo:lo+k]=values['B_no_evidence'][rows].all(1);result['B_partial_no_evidence'][lo:lo+k]=values['B_no_evidence'][rows].any(1)
        result['label'][lo:lo+k]=values['label'][rows].any(1);result['continuity'][lo:lo+k]=run[rows[:,-1]];result['valid'][lo:lo+k]=run[rows[:,0]]==run[rows[:,-1]]
    emitted=0
    for row in range(n):
        item=trace.observe(start_row+row,peaks[row])
        if item is None:continue
        if emitted>=windows or item['start']!=int(starts[emitted]) or item['end']!=int(ends[emitted]):raise ValueError('Trace/geometric window lattice mismatch')
        for path,value in enumerate(item['paths']):
            if value['score']!=float(result['score'][emitted,layout['B_indices'][path]]) or value['available']==bool(result['B_no_evidence'][emitted,path]):raise ValueError('Trace/window score/support conservation failed')
            source,field,bit=value['identity'];result['trace_source_row'][emitted,path]=source;result['trace_field_code'][emitted,path]=field;result['trace_physical_bit'][emitted,path]=bit
        emitted+=1
    if emitted!=windows:raise ValueError('Missing trace window')
    if sum(value.nbytes for value in result.values())!=windows*layout['window_bytes']:raise ValueError('Frozen window byte format differs')
    next_tail={key:value[-min(63,len(ts)):].copy() for key,value in values.items()}
    return result,next_tail,trace.export()


def boundary_storage_bound(meta,values):
    payload=sum(value.nbytes for value in values.values())+len(json.dumps(meta,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
    # Both BEFORE/AFTER states, conservative uncompressed NPY headers and receipt.
    bound=2*(payload+256*(len(values)+1))+4096
    if bound>BOUND:raise ValueError('Boundary state/tail/receipt exceeds98304byte allocation')
    return bound


def export_boundary(builder,phase,tail,trace_state):
    if type(builder.next_row) is not int or not 0<=builder.next_row<=MAX_POSITION:raise ValueError('Causal source ordinal outside int64')
    trace=_trace(phase,trace_state,tail,builder.next_row);count=len(tail['timestamp']);layout=channel_layout(phase)
    if count and builder.last_bus!=float(tail['timestamp'][-1]):raise ValueError('Causal/scorer predecessor time differs')
    causal=export_state(builder);values={'causal_'+key:value.copy() for key,value in causal.items()}
    values.update({'tail_'+key:value.copy() for key,value in tail.items()})
    trace_score=np.zeros((count,layout['B_count']),np.float32);field=np.full((count,layout['B_count']),65535,np.uint16);bit=np.full((count,layout['B_count']),-1,np.int8)
    for row,(_,peaks) in enumerate(trace.export()['tail']):
        for path,peak in enumerate(peaks):
            if peak is not None:trace_score[row,path],field[row,path],bit[row,path]=peak
    values.update(trace_score=trace_score,trace_field_code=field,trace_physical_bit=bit)
    meta=dict(schema='can003-boundary-v1',phase=phase,next_row=builder.next_row,trace_paths=layout['B_count'],continuity=int(tail['run'][-1]) if count else 0)
    boundary_storage_bound(meta,values)
    return meta,values


def restore_boundary(meta,values,vocab,capture_identity,phase):
    if not isinstance(meta,dict) or set(meta)!={'schema','phase','next_row','trace_paths','continuity'} or meta['schema']!='can003-boundary-v1' or meta['phase']!=phase:raise ValueError('Exact boundary schema/phase required')
    layout=channel_layout(phase);n=meta['next_row']
    if type(n) is not int or not 0<=n<=MAX_POSITION or type(meta['continuity']) is not int or not 0<=meta['continuity']<=MAX_POSITION or type(meta['trace_paths']) is not int or meta['trace_paths']!=layout['B_count']:raise ValueError('Boundary scalar type/extent differs')
    if not isinstance(values,dict) or any(not isinstance(v,np.ndarray) or v.dtype.hasobject for v in values.values()):raise ValueError('Typed nonobject state arrays required')
    causal={key.removeprefix('causal_'):value for key,value in values.items() if key.startswith('causal_')}
    builder=restore_state(causal,vocab,capture_identity)
    tail={key.removeprefix('tail_'):value.copy() for key,value in values.items() if key.startswith('tail_')}
    count=_tail(phase,tail,n)
    expected_keys={'causal_'+key for key in export_state(builder)}|{'tail_'+key for key in empty_tail(phase)}|{'trace_score','trace_field_code','trace_physical_bit'}
    if set(values)!=expected_keys or builder.next_row!=n or (int(tail['run'][-1]) if count else 0)!=meta['continuity']:raise ValueError('Boundary causal/tail/source/continuity mismatch')
    for key,dtype in (('trace_score',np.float32),('trace_field_code',np.uint16),('trace_physical_bit',np.int8)):
        if values[key].dtype!=np.dtype(dtype) or values[key].shape!=(count,layout['B_count']):raise ValueError('Trace tail dtype/shape mismatch')
    traces=[]
    for row in range(count):
        peaks=[]
        for path in range(layout['B_count']):
            score=float(values['trace_score'][row,path]);field=int(values['trace_field_code'][row,path]);bit=int(values['trace_physical_bit'][row,path])
            if field==65535:
                if score!=0 or bit!=-1:raise ValueError('Noncanonical absent trace sentinel')
                peaks.append(None)
            else:peaks.append(checked_peak((score,field,bit)))
        traces.append((int(tail['source_row'][row]),tuple(peaks)))
    trace_state=dict(schema='can003-window-trace-state-v1',paths=layout['B_count'],next_row=n,tail=traces)
    _trace(phase,trace_state,tail,n)
    if count and builder.last_bus!=float(tail['timestamp'][-1]):raise ValueError('Restored causal/scorer predecessor timestamp differs')
    boundary_storage_bound(meta,values)
    return builder,tail,trace_state
