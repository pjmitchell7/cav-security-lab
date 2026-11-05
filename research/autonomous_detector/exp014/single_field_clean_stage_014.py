"""014 full-clean numeric integration only; caller owns all authentication/I/O."""
import hashlib,math
from single_field_capture_014_v2 import CaptureStream,RAW
from single_field_metrics_014 import WindowCounts

def need(ok,message):
    if not ok:raise ValueError(message)

class Union:
    """Ordered closed window spans; touching/overlapping intervals merge."""
    def __init__(self):self.start=None;self.end=None;self.seconds=0.;self.episodes=0
    def add(self,start,end):
        need(math.isfinite(start) and math.isfinite(end) and start<=end,'Finite interval')
        if self.start is None:self.start=start;self.end=end
        elif start<=self.end:self.end=max(self.end,end)
        else:self.seconds+=self.end-self.start;self.episodes+=1;self.start=start;self.end=end
    def summary(self):
        return dict(episodes=self.episodes+int(self.start is not None),occupied_seconds=self.seconds+(self.end-self.start if self.start is not None else 0.))

def process_clean_capture(np,adapter,raw,binding,cuts,reference_flags,score_sink,status_sink,check=lambda:None):
    """Whole raw capture; no cut derivation, early rejection, file or role authority."""
    check();n=binding['source_rows'];valid=binding['valid_windows'];geometric=max(0,(n-64)//32+1)
    need(binding['role']=='benign' and binding['family']=='normal' and binding['positive_windows']==0 and binding['geometric_windows']==geometric,'Explicit complete clean geometry')
    need(isinstance(raw,np.ndarray) and raw.dtype==np.dtype(RAW) and raw.shape==(n,) and not raw.flags.writeable,'Exact readonly whole raw')
    need(isinstance(cuts,np.ndarray) and cuts.dtype==np.float32 and cuts.shape==(3,) and np.isfinite(cuts).all(),'Three frozen F32 cuts')
    for sink,dtype,shape in ((score_sink,np.float32,(valid,3)),(status_sink,np.uint8,(valid,))):
        need(isinstance(sink,np.ndarray) and sink.dtype==dtype and sink.shape==shape and sink.flags.writeable and sink.flags.c_contiguous and not np.shares_memory(sink,raw),'Exact distinct writable caller sink')
    need(not np.shares_memory(score_sink,status_sink),'Distinct output sinks')
    stream=CaptureStream(np,binding['capture'],n,calibration=False,cuts=cuts,reference_flags=reference_flags)
    metrics=WindowCounts(tuple(float(x) for x in cuts));exposure=Union();intervals={(a,v):Union() for a in ('M','A','F') for v in ('nominal','operational')}
    time_hash=hashlib.sha256();valid_hash=hashlib.sha256();score_hash=hashlib.sha256();status_hash=hashlib.sha256()
    frame_patterns=[0]*8;all_patterns=[0]*8;valid_patterns=[0]*8;written=0;batches=0;slices=0
    for start in range(0,n,4096):
        check();frames=raw[start:start+4096];need(not np.any(frames['label']>0),'Every clean label zero including tail')
        time_hash.update(frames['timestamp'].tobytes());outcome=adapter.forward(frames,check);batches+=1
        for i,v in enumerate(outcome['frame_u_causes']):
            if i%512==0:check()
            frame_patterns[int(v)]+=1
        for lo in range(0,len(frames),512):
            check();hi=min(lo+512,len(frames));out=stream.push(start+lo,frames[lo:hi],outcome['frame_scores_f32'][lo:hi],outcome['frame_u'][lo:hi],outcome['frame_u_causes'][lo:hi],check);slices+=1
            valid_hash.update(out['valid'].astype(np.uint8).tobytes())
            for i in range(len(out['start'])):
                check();cause=int(out['window_u_causes'][i]);all_patterns[cause]+=1
                if not out['valid'][i]:continue
                need(written<valid,'No output overflow');score=out['scores'][i];status=int(out['status_u1'][i]);need(not out['positive'][i],'No valid positive clean label')
                score_sink[written]=score;status_sink[written]=status;written+=1;valid_patterns[cause]+=1
                values=tuple(float(x) for x in score);metrics.add(False,values,status)
                begin=float(out['start_s'][i]);end=float(out['end_s'][i]);exposure.add(begin,end)
                for a,arm in enumerate(('M','A','F')):
                    nominal=values[a]>float(cuts[a])
                    if nominal:intervals[(arm,'nominal')].add(begin,end)
                    if nominal or cause:intervals[(arm,'operational')].add(begin,end)
            selected=out['valid'];score_hash.update(out['scores'][selected].tobytes());status_hash.update(out['status_u1'][selected].tobytes())
    completion=stream.finish(check);need(written==valid and completion['valid_windows']==valid and completion['labeled_positive_frames']==0 and completion['reference_geometry_labels_compared'],'Exact full clean closure/reference comparison')
    need(sum(frame_patterns)==n and sum(all_patterns)==geometric and sum(valid_patterns)==valid,'Full U populations')
    # Independently read caller sinks after filling, before ownership closure.
    hs=hashlib.sha256();hu=hashlib.sha256()
    for start in range(0,valid,4096):check();hs.update(score_sink[start:start+4096].tobytes());hu.update(status_sink[start:start+4096].tobytes())
    need(hs.hexdigest()==score_hash.hexdigest() and hu.hexdigest()==status_hash.hexdigest(),'Sink full payload readback')
    return dict(capture=binding['capture'],complete=True,raw_rows=n,geometric_windows=geometric,valid_windows=valid,invalid_gap_windows=geometric-valid,labeled_positive_frames=0,
        timestamp_f64_sha256=time_hash.hexdigest(),valid_u1_sha256=valid_hash.hexdigest(),valid_scores_f32_sha256=hs.hexdigest(),valid_status_u1_sha256=hu.hexdigest(),
        frame_U_joint_patterns=frame_patterns,all_geometric_U_joint_patterns=all_patterns,valid_U_joint_patterns=valid_patterns,metrics=metrics.summary(),
        valid_exposure=exposure.summary(),capture_span_seconds=float(raw['timestamp'][-1]-raw['timestamp'][0]),
        alert_intervals={arm:{view:intervals[(arm,view)].summary() for view in ('nominal','operational')} for arm in ('M','A','F')},
        interval_convention='Union of closed [timestamp[start],timestamp[start+63]] for ALL valid matching windows; merge touching/overlap; F64 durations summed online. Span differs from valid union. Not a legacy episode-equivalence claim.',
        reference_geometry_labels_compared=True,backend_batches_4096=batches,capture_slices_512=slices,cut_permission=False,goal_complete=False)
