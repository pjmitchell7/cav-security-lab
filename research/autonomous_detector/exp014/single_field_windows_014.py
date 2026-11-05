"""014 canonical source-lattice streaming reductions, not metric/owner authority.
All geometric64/hop32 windows retained; strictgap>1 invalid, no gap reset lattice.
R is resolved-frame alert evidence, not wholewindowqualification/causality.
"""

def need(ok,message):
    if not ok:raise ValueError(message)


class WindowStream:
    def __init__(self,np,*,cuts=None):
        self.np=np;self.next_row=0;self.last_timestamp=None;self.last_run=0
        self.cuts=None if cuts is None else np.asarray(cuts)
        need(self.cuts is None or self.cuts.dtype==np.float32 and self.cuts.shape==(3,) and np.isfinite(self.cuts).all(),
             'Exact frozenrepresentedF32cuts orcalibrationNone')
        if self.cuts is not None:self.cuts=np.frombuffer(self.cuts.tobytes(),dtype=np.float32)
        self.tail=dict(timestamp=np.empty(0,np.float64),scores=np.empty((0,3),np.float32),
                       u=np.empty(0,bool),causes=np.empty(0,np.uint8),run=np.empty(0,np.int64))

    def push(self,source_start,timestamps,scores,u,causes,check=lambda:None):
        np=self.np;n=len(timestamps)
        need(type(source_start) is int and source_start==self.next_row and 0<=n<=512,'Completeorderedboundedsourcebatch')
        need(isinstance(timestamps,np.ndarray) and timestamps.dtype==np.float64 and timestamps.shape==(n,)
             and isinstance(scores,np.ndarray) and scores.dtype==np.float32 and scores.shape==(n,3)
             and isinstance(u,np.ndarray) and u.dtype==np.bool_ and u.shape==(n,)
             and isinstance(causes,np.ndarray) and causes.dtype==np.uint8 and causes.shape==(n,), 'Exactsource/score/Udtypes')
        need(np.isfinite(timestamps).all() and np.isfinite(scores).all() and np.all(np.diff(timestamps)>=0)
             and np.all(causes<=7) and np.array_equal(u,causes!=0),'Finiteorderedsource/scores/exactUcauses')
        if n and self.last_timestamp is not None:need(timestamps[0]>=self.last_timestamp,'Crossbatchsourceorder')
        check();prior=timestamps[0] if n and self.last_timestamp is None else self.last_timestamp
        jumps=np.r_[bool(n and timestamps[0]-prior>1.) if n else False,np.diff(timestamps)>1.] if n else np.empty(0,bool)
        runs=self.last_run+np.cumsum(jumps,dtype=np.int64)
        joined={k:np.concatenate((self.tail[k],v)) for k,v in dict(timestamp=timestamps,scores=scores,u=u,causes=causes,run=runs).items()}
        origin=source_start-len(self.tail['timestamp']);stop=source_start+n
        starts=np.arange(max(0,((source_start-63+31)//32)*32),stop-63,32,dtype=np.int64) if n else np.empty(0,np.int64)
        count=len(starts);out=dict(start=starts,end=starts+63,start_s=np.empty(count,np.float64),end_s=np.empty(count,np.float64),
            valid=np.empty(count,bool),scores=np.empty((count,3),np.float32),peak_row=np.empty((count,3),np.int64),
            window_u=np.empty(count,bool),window_u_causes=np.empty(count,np.uint8),status_u1=np.empty(count,np.uint8),
            resolved_alert=None if self.cuts is None else np.empty((count,3),bool),
            nominal_cross=None if self.cuts is None else np.empty((count,3),bool),
            resolved_alert_scope='NOT_APPLICABLE_CALIBRATION_NO_CUT' if self.cuts is None else 'FROZEN_CUT_RESOLVED_FRAME_EVIDENCE')
        for i,start in enumerate(starts):
            check();lo=int(start)-origin;hi=lo+64;need(0<=lo<hi<=len(joined['timestamp']),'All64originalframesavailable')
            out['start_s'][i]=joined['timestamp'][lo];out['end_s'][i]=joined['timestamp'][hi-1]
            out['valid'][i]=joined['run'][lo]==joined['run'][hi-1]
            out['window_u'][i]=joined['u'][lo:hi].any();out['window_u_causes'][i]=np.bitwise_or.reduce(joined['causes'][lo:hi])
            for a in range(3):
                j=lo+int(np.argmax(joined['scores'][lo:hi,a]));out['scores'][i,a]=joined['scores'][j,a];out['peak_row'][i,a]=origin+j
            status=int(out['window_u_causes'][i])
            if self.cuts is not None:
                resolved=(~joined['u'][lo:hi,None])&(joined['scores'][lo:hi]>self.cuts[None,:])
                out['resolved_alert'][i]=resolved.any(axis=0)
                out['nominal_cross'][i]=out['scores'][i]>self.cuts
                status|=sum(int(x)<<(a+3) for a,x in enumerate(out['resolved_alert'][i]))
            out['status_u1'][i]=status
        if n:
            self.next_row=stop;self.last_timestamp=float(timestamps[-1]);self.last_run=int(runs[-1])
            self.tail={k:v[-min(63,stop):].copy() for k,v in joined.items()}
        need(len(self.tail['timestamp'])==min(63,self.next_row),'Exact63framecarry')
        check();return out
