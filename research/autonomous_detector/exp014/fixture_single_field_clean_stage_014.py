"""Invented clean integration; caller injects qualified NumPy, no real data."""
from single_field_clean_stage_014 import process_clean_capture
from single_field_capture_014_v2 import RAW

def run(np):
    n=1091;raw=np.zeros(n,dtype=RAW);raw['timestamp']=np.arange(n,dtype=np.float64)/1000;raw['timestamp'][650:]+=2;raw['dlc']=8;raw['payload'][:,0]=np.arange(n)%256;raw.flags.writeable=False
    cuts=np.array([-1.,0.,1.],np.float32)
    class Fake:
        def forward(self,frames,check):
            check();x=frames['payload'][:,0].astype(np.int64)
            scores=np.column_stack(((x%4)-4,(x%5)-2,(x%7)-3)).astype(np.float32)
            causes=np.where(x%11==0,2,0).astype(np.uint8)
            return dict(frame_scores_f32=scores,frame_u=causes!=0,frame_u_causes=causes)
    fake=Fake();frames=fake.forward(raw,lambda:None);geo=max(0,(n-64)//32+1);flags=bytearray((geo+1)//2);expected=[]
    for i,start in enumerate(range(0,n-63,32)):
        valid=bool(np.all(np.diff(raw['timestamp'][start:start+64])<=1))
        flags[i//2]|=int(valid)<<(4*(i%2))
        if not valid:continue
        score=frames['frame_scores_f32'][start:start+64].max(axis=0);cause=int(np.bitwise_or.reduce(frames['frame_u_causes'][start:start+64]));resolved=((~frames['frame_u'][start:start+64,None])&(frames['frame_scores_f32'][start:start+64]>cuts)).any(axis=0)
        expected.append((score,cause|sum(int(x)<<(3+a) for a,x in enumerate(resolved))))
    valid=len(expected);binding=dict(capture='invented',source_rows=n,valid_windows=valid,geometric_windows=geo,role='benign',family='normal',positive_windows=0)
    scores=np.empty((valid,3),np.float32);status=np.empty(valid,np.uint8);calls=[0]
    def check():calls[0]+=1
    result=process_clean_capture(np,fake,raw,binding,cuts,bytes(flags),scores,status,check)
    assert np.array_equal(scores,np.stack([x[0] for x in expected])) and status.tolist()==[x[1] for x in expected]
    assert result['metrics']['windows']==valid and result['metrics']['positive_windows']==0 and result['valid_windows']<geo
    assert any((int(s)&7) and int(s)>>3 for s in status) and any(float(s[0])<0 for s in scores)
    assert result['metrics']['arms']['M']['nominal']['counts']['fp']==sum(float(s[0])>float(cuts[0]) for s in scores)
    assert np.all(scores[:,0]==np.float32(-1.)) and float(cuts[0])==-1.
    assert result['metrics']['arms']['M']['nominal']['counts']['fp']==0
    assert all(not (int(value)&8) for value in status)  # M exact-cut ties never nominal/R cross.
    rejects=0
    for kind in ('label_tail','reference','sink','cut_dtype'):
        altered=raw;ref=bytes(flags);dest=scores;cs=cuts
        if kind=='label_tail':altered=raw.copy();altered['label'][-1]=1;altered.flags.writeable=False
        if kind=='reference':ref=bytes([flags[0]^1])+bytes(flags[1:])
        if kind=='sink':dest=np.empty((valid-1,3),np.float32)
        if kind=='cut_dtype':cs=cuts.astype(np.float64)
        try:process_clean_capture(np,fake,altered,binding,cs,ref,dest,status,check)
        except ValueError:rejects+=1
        else:raise AssertionError('Expected invented rejection '+kind)
    return dict(passed=True,rows=n,geometric_windows=geo,valid_windows=valid,rejections=rejects,callbacks=calls[0],scope='Invented fake adapter only; no real model/source membership/throughput qualification')
