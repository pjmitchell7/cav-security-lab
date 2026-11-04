"""Same64/hop32/gap>1 geometry as qualified005 kernel, retaining F64 proper losses."""
np=None
FRAME=dict(source_row=('i8',()),timestamp=('f8',()),score=('f8',(2,)),warning=('?',(2,)),no_evidence=('?',(2,)),peak_bit=('i2',(2,)),run=('i8',()))
WINDOW=dict(start=('i8',()),end=('i8',()),start_s=('f8',()),end_s=('f8',()),valid=('?',()),score=('f8',(2,)),warning=('?',(2,)),no_evidence=('?',(2,)),peak_row=('i8',(2,)),peak_bit=('i2',(2,)))
def empty(schema):return {k:np.empty((0,)+shape,dtype) for k,(dtype,shape) in schema.items()}
def validate(tail,next_row):
    if set(tail)!=set(FRAME):raise ValueError('Exact typed carry fields')
    n=min(63,next_row)
    for key,(dtype,shape) in FRAME.items():
        if tail[key].dtype!=np.dtype(dtype) or tail[key].shape!=(n,)+shape:raise ValueError('Exact F64 carry geometry '+key)
    if not np.array_equal(tail['source_row'],np.arange(next_row-n,next_row,dtype=np.int64)):raise ValueError('Exact source-aligned carry')
    if not np.isfinite(tail['timestamp']).all() or np.any(np.diff(tail['timestamp'])<0) or not np.isfinite(tail['score']).all() or np.any(tail['score']<0) or np.any((tail['peak_bit']< -1)|(tail['peak_bit']>63)) or np.any(tail['no_evidence']!=(tail['peak_bit']<0)) or np.any(tail['score'][tail['no_evidence']]!=0) or np.any(tail['run']<0) or np.any(tail['run']>tail['source_row']):raise ValueError('Carry time/score/absence/run invariants')
    if n and (np.any(np.diff(tail['run'])!=(np.diff(tail['timestamp'])>1).astype(np.int64)) or tail['source_row'][0]==0 and tail['run'][0]!=0):raise ValueError('Exact gap continuity')
    return tail
def bridge(frame,start,tail=None):
    if type(start) is not int or start<0:raise ValueError('Integer absolute source start')
    tail=empty(FRAME) if tail is None else tail;n=len(frame['timestamp']);expected=min(63,start)
    validate(tail,start)
    cur={k:np.asarray(frame[k]) for k in ('timestamp','score','warning','no_evidence','peak_bit')};cur['source_row']=np.arange(start,start+n,dtype=np.int64)
    for key in cur:
        dtype,shape=FRAME[key]
        if cur[key].dtype!=np.dtype(dtype) or cur[key].shape!=(n,)+shape:raise ValueError('Exact F64 frame geometry '+key)
    if not n:return empty(WINDOW),tail
    prior=float(tail['timestamp'][-1]) if start else cur['timestamp'][0];run=int(tail['run'][-1]) if start else 0
    if not np.isfinite(cur['timestamp']).all() or np.any(np.diff(np.r_[prior,cur['timestamp']])<0) or not np.isfinite(cur['score']).all() or np.any(cur['score']<0):raise ValueError('Ordered finite source/score')
    if np.any((cur['peak_bit']< -1)|(cur['peak_bit']>63)) or np.any(cur['no_evidence']!=(cur['peak_bit']<0)) or np.any(cur['score'][cur['no_evidence']]!=0):raise ValueError('Explicit unavailable frame placeholders')
    cur['run']=run+np.cumsum(np.r_[cur['timestamp'][0]-prior>1,np.diff(cur['timestamp'])>1],dtype=np.int64)
    joined={k:np.concatenate((tail[k],cur[k])) for k in FRAME};stop=start+n;retained={k:v[-min(63,stop):].copy() for k,v in joined.items()}
    validate(retained,stop)
    starts=np.arange(max(0,((start-63+31)//32)*32),stop-63,32,dtype=np.int64);out={k:np.empty((len(starts),)+shape,dtype) for k,(dtype,shape) in WINDOW.items()};origin=start-len(tail['timestamp'])
    for i,s in enumerate(starts):
        lo=int(s)-origin;hi=lo+64
        if not 0<=lo<hi<=len(joined['timestamp']):raise ValueError('Full original64frame window, no negative indexing')
        out['start'][i]=s;out['end'][i]=s+63;out['start_s'][i]=joined['timestamp'][lo];out['end_s'][i]=joined['timestamp'][hi-1];out['valid'][i]=joined['run'][lo]==joined['run'][hi-1]
        out['warning'][i]=joined['warning'][lo:hi].any(0);out['no_evidence'][i]=joined['no_evidence'][lo:hi].all(0)
        for arm in range(2):
            usable=joined['peak_bit'][lo:hi,arm]>=0
            if usable.any():
                j=lo+int(np.argmax(np.where(usable,joined['score'][lo:hi,arm],-np.inf)))
                out['score'][i,arm]=joined['score'][j,arm];out['peak_row'][i,arm]=joined['source_row'][j];out['peak_bit'][i,arm]=joined['peak_bit'][j,arm]
            else:out['score'][i,arm]=0.;out['peak_row'][i,arm]=-1;out['peak_bit'][i,arm]=-1
    return out,retained
