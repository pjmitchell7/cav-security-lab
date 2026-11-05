"""014 bounded raw-capture label/geometry assembly; no I/O/model/metric authority.
Caller authenticates source/CAPTURE/hash/referencepackedflags. Labels annotate
already-supplied frozen backend scores and NEVER dispatch/alter a predictor.
Geometry-label bits are a separate namespace from014U/R status bits.
"""
from single_field_windows_014 import WindowStream

RAW=[('timestamp','<f8'),('can_id','<u4'),('dlc','|u1'),('payload','|u1',(8,)),
     ('label','|u1'),('dt_bus','<f4'),('dt_id','<f4')]


def need(ok,message):
    if not ok:raise ValueError(message)


class CaptureStream:
    def __init__(self,np,capture,expected_rows,*,calibration=False,cuts=None,reference_flags=None):
        need(isinstance(capture,str) and bool(capture) and len(capture)<=128,'Explicitcaptureidentity')
        need(type(expected_rows) is int and 0<=expected_rows<2**31 and type(calibration) is bool,'Exactboundedrawextent/role')
        need(not calibration or cuts is None,'014calibrationcannotcomputeRbeforecutsfrozen')
        self.np=np;self.capture=capture;self.expected_rows=expected_rows;self.calibration=calibration
        self.geometric=max(0,(expected_rows-64)//32+1)
        need(reference_flags is None or type(reference_flags) is bytes and len(reference_flags)==(self.geometric+1)//2,
             'Caller-authenticated immutablepackedlegacy4bit/window payload orNone')
        if reference_flags is not None and self.geometric%2:need(reference_flags[-1]>>4==0,'Unusedreferencehighnibblezero')
        self.reference=reference_flags;self.windows=WindowStream(np,cuts=cuts)
        self.labels=np.empty(0,bool);self.next_row=0;self.emitted=0;self.positive_frames=0
        self.valid_windows=0;self.positive_windows=0;self.valid_positive_windows=0
        self.closed=False;self.failed=False

    def push(self,source_start,frames,scores,u,causes,check=lambda:None):
        need(not self.closed and not self.failed,'Freshusablecapturestate; no implicitrestore/retry')
        try:
            np=self.np
            need(type(source_start) is int and source_start==self.next_row,'Everyrawsourceoffset exactlyonce')
            need(isinstance(frames,np.ndarray) and frames.ndim==1 and frames.dtype==np.dtype(RAW,align=False)
                 and frames.dtype.itemsize==30 and len(frames)<=512,'Exact30Bcanonicalrawschema/N<=512')
            n=len(frames);need(source_start+n<=self.expected_rows,'No sourceprefixoutsidecaptureextent')
            need(np.all(frames['can_id']<=0x1fffffff) and np.all(frames['dlc']<=8),'CANID/DLCsourcegrammar')
            current=frames['label']>0
            need(not self.calibration or not current.any(),'Everyoriginalcalrawlabelmustbezero')
            need(len(self.labels)==min(63,source_start) and self.windows.next_row==source_start,'Synchronouslabel/geometrycarry')
            check();joined=np.concatenate((self.labels,current));origin=source_start-len(self.labels)
            out=self.windows.push(source_start,frames['timestamp'],scores,u,causes,check)
            count=len(out['start']);need(np.array_equal(out['start'],np.arange(self.emitted,self.emitted+count,dtype=np.int64)*32),
                 'Everyabsolutegeometricwindowexactlyonce')
            positive=np.empty(count,bool)
            for i,start in enumerate(out['start']):
                check();lo=int(start)-origin;need(0<=lo and lo+64<=len(joined),'All64sourcealignedlabelsavailable')
                positive[i]=joined[lo:lo+64].any()
            flags=out['valid'].astype(np.uint8)|(positive.astype(np.uint8)<<3)
            if self.reference is not None:
                for i,value in enumerate(flags):
                    check();index=self.emitted+i;old=(self.reference[index//2]>>(4*(index%2)))&15
                    need((old&9)==int(value),'ALLcurrentvalid/ANYpositivebits match caller-authenticatedoldreference')
            self.positive_frames+=int(current.sum());self.valid_windows+=int(out['valid'].sum())
            self.positive_windows+=int(positive.sum());self.valid_positive_windows+=int((positive&out['valid']).sum())
            self.next_row+=n;self.emitted+=count;self.labels=joined[-min(63,self.next_row):].copy() if self.next_row else np.empty(0,bool)
            need(len(self.labels)==len(self.windows.tail['timestamp'])==min(63,self.next_row),'Exactparallel63labelcarry')
            out.update(capture=self.capture,source_start=source_start,source_count=n,positive=positive,geometry_label_u1=flags,
                reference_geometry_label_bits_compared=self.reference is not None,
                reference_authentication_scope='CallerONLY; thismoduledoesnotauthenticatepath/SHA/CAPTURE/native/sourceprovenance')
            check();return out
        except BaseException:
            # WindowStream can already have advanced if a callback/reference fails.
            # Poison thisinstance rather than silently replaying or misaligninglabels.
            self.failed=True
            raise

    def finish(self,check=lambda:None):
        need(not self.closed and not self.failed,'No implicitcapturecompletion/retry')
        try:
            check();need(self.next_row==self.expected_rows==self.windows.next_row and self.emitted==self.geometric,
                 'Exactcompletecapture/rawandgeometriccounts')
            need(len(self.labels)==min(63,self.expected_rows),'Completeparallelcarry')
            need(not self.calibration or self.positive_frames==self.positive_windows==0,'Wholecalibrationzeropositives')
            self.closed=True
            return dict(capture=self.capture,complete=True,raw_rows=self.next_row,geometric_windows=self.emitted,
                valid_windows=self.valid_windows,invalid_gap_windows=self.emitted-self.valid_windows,
                labeled_positive_frames=self.positive_frames,all_geometric_positive_windows=self.positive_windows,
                valid_positive_windows=self.valid_positive_windows,
                reference_geometry_labels_compared=self.reference is not None,
                independent_raw_membership_authenticated=False,
                scope='Librarycountcompletiononly; no source/native/hash/canonicalmembership or metric/health/goal acceptance')
        except BaseException:
            self.failed=True
            raise
