"""016 invented exhaustive projection/classification and wholelookup fixtures.
Inject qualifiedNumPy; no actual counts/model/raw and no fitting/scoring.
"""
from parent_input_resolution_016 import project,reconcile_009,attribute_capture,CLASS_NAMES,PAIRS
from parent_support_census_015 import RAW

def run(np):
    vocab=np.arange(1,107,dtype=np.uint32);parents=np.tile(np.array([-1,7,0,0,0,0,0,0],np.int16),(107,1));B=np.zeros((7,107,8,256),np.uint32);L=np.zeros((7,107,8),np.uint32);queries=np.zeros((7,107),np.uint32);dlc=np.zeros((7,9),np.uint32)
    hist=[np.zeros(256,np.uint32) for _ in range(107)];hist[1][0]=hist[1][1]=1;hist[2][0]=hist[2][3]=1;hist[3][:]=1;hist[3][255]=0;hist[0]=hist[1]+hist[2]+hist[3]
    for cap in range(7):
        for c in range(107):
            n=int(hist[c].sum());L[cap,c]=n
            if c:queries[cap,c]=n
            for j in range(1,8):B[cap,c,j]=hist[c]
        dlc[cap,8]=int(queries[cap].sum())
    B.flags.writeable=False;L.flags.writeable=False
    support=project(np,B,L,parents,queries,dlc,expected_train_rows=1813)
    checked=0
    for c in range(4):
        H=[int(x)*7 for x in hist[c]]
        for j in range(1,8):
            for v in range(256):
                bits=[sum(n for u,n in enumerate(H) if ((u>>b)&1)==((v>>b)&1)) for b in range(8)]
                pairs=[sum(n for u,n in enumerate(H) if ((u>>a)&1)==((v>>a)&1) and ((u>>b)&1)==((v>>b)&1)) for a,b in PAIRS]
                expected=0 if H[v]>0 else 1 if min(bits)==0 else 2 if min(pairs)==0 else 3
                assert int(support['classes'][c,j,v])==expected
                assert int(support['missing_bits'][c,j,v])==sum(int(n==0)<<b for b,n in enumerate(bits))
                assert int(support['missing_pairs'][c,j,v])==sum(int(n==0)<<b for b,n in enumerate(pairs));checked+=1
    assert np.all(support['classes'][:,0]==0) and np.all(support['classes'][4:,1:]==1) and np.all(support['missing_bits'][4:,1:]==255) and np.all(support['missing_pairs'][4:,1:]==2**28-1)
    states={}
    for q in vocab:
        H=hist[int(q)]
        for byte in range(8):
            for bit in range(8):
                for state in (0,1):
                    value=sum(int(n) for v,n in enumerate(H) if ((v>>bit)&1)==state) if byte in (0,7) else int(H.sum()) if state==0 else 0
                    states[int(q),8*byte+bit,state]=(value,)*7
    reconciliation=reconcile_009(np,support,vocab,tuple('fit'+str(c) for c in range(7)),states);assert reconciliation['full_count_cells_compared']==83888
    S=support['pooled_byte'].astype(np.uint32);selectedM=support['pooled_marginal'].copy()
    for j in range(1,8):S[1,j,0]-=7;S[0,j,0]-=7
    selectedM[1]-=7;selectedM[0]-=7;S.flags.writeable=False;selectedM.flags.writeable=False
    raw=np.zeros(321,dtype=RAW);raw['timestamp']=np.arange(321,dtype=np.float64)/1000;raw['timestamp'][170:]+=2;raw['dlc']=8
    for i in range(321):
        q,v=(1,2) if i<80 else (2,1) if i<160 else (3,255) if i<240 else (1,0);raw['can_id'][i]=q;raw['payload'][i,0]=raw['payload'][i,7]=v
    raw['can_id'][0]=999;raw['dlc'][0]=0;raw['can_id'][1]=4;raw['dlc'][1]=1;raw['dlc'][2]=2;raw['can_id'][20]=4;raw['can_id'][310]=999;raw['payload'][310,0]=raw['payload'][310,7]=255;raw.flags.writeable=False
    expectedBaseline=[];expectedDiag=[];expectedExposure=np.zeros((107,8,4),np.uint32);expectedDLC=np.zeros((107,9),np.uint32)
    for f in raw:
        c=int(f['can_id']) if int(f['can_id'])<=106 else 0;d=int(f['dlc']);old=parent=full=0 if c else 1;diag=0 if c else 1;expectedDLC[c,d]+=1
        for j in range(d):
            if selectedM[c,j]==0:old|=2;parent|=2
            if support['pooled_marginal'][c,j]==0:full|=2;diag|=2
            p=int(parents[c,j])
            if p<0 or p>=d:continue
            v=int(f['payload'][p]);kind=int(support['classes'][c,j,v]);expectedExposure[c,j,kind]+=1
            if S[c,j,v]==0:old|=4
            if not hist[c][v]:parent|=4;full|=4
            if kind:diag|=1<<(kind+1)
        expectedBaseline.append((old,parent,full));expectedDiag.append(diag)
    assert expectedBaseline[0]==(1,1,1) and expectedDiag[0]==1 and expectedBaseline[310][2]==5 and expectedDiag[310]==17
    flags=bytearray(5);oldstatus=[];expectedJoint=[0]*32;expectedFloors={k:0 for k in ('fixed','bit','pair','byte')}
    for w,start in enumerate(range(0,321-63,32)):
        valid=all(raw['timestamp'][i]-raw['timestamp'][i-1]<=1 for i in range(start+1,start+64));flags[w//2]|=int(valid)<<(4*(w%2));base=[0]*3;mask=0
        for i in range(start,start+64):
            for a in range(3):base[a]|=expectedBaseline[i][a]
            mask|=expectedDiag[i]
        if valid:
            oldstatus.append(base[0]);expectedJoint[mask]+=1
            for key,bits in (('fixed',3),('bit',7),('pair',15),('byte',31)):expectedFloors[key]+=int(bool(mask&bits))
    meta=dict(capture='invented',rows=321,valid_windows=len(oldstatus),cohort='clean_test',sha256='a'*64)
    def chunks(size):
        yield 0,raw[:0]
        for start in range(0,len(raw),size):yield start,raw[start:start+size]
        yield len(raw),raw[:0]
    outputs=[attribute_capture(np,chunks(size),meta,vocab,S,selectedM,support,bytes(oldstatus),bytes(flags)) for size in (1,17,8192)]
    first=outputs[0]
    for result in outputs:
        assert np.array_equal(result['exposure'],expectedExposure) and np.array_equal(result['query_DLC_counts'],expectedDLC)
        assert result['diagnostic_valid_patterns']==expectedJoint and result['descriptive_floor_counts']==expectedFloors
        for key in ('baseline015','witnesses','new016_hashes','diagnostic_frame_patterns','diagnostic_valid_patterns'):assert result[key]==first[key]
        unknown=result['witnesses']['UNKNOWN_ID'];m=result['witnesses']['ZERO_ACTIVE_MARGINAL']
        assert unknown['source_row']==0 and all(unknown[k] is None for k in ('child_byte','parent_byte','parent_value','missing_bit_mask','missing_pair_mask'))
        assert m['source_row']==1 and m['child_byte']==0 and all(m[k] is None for k in ('parent_byte','parent_value','missing_bit_mask','missing_pair_mask'))
        assert result['witnesses'][CLASS_NAMES[1]]['source_row']==3 and result['witnesses'][CLASS_NAMES[1]]['child_byte']==1
        assert result['witnesses'][CLASS_NAMES[2]]['source_row']==80 and result['witnesses'][CLASS_NAMES[2]]['missing_bit_mask']==0 and result['witnesses'][CLASS_NAMES[2]]['missing_pair_mask']
        assert result['witnesses'][CLASS_NAMES[3]]['source_row']==160 and result['witnesses'][CLASS_NAMES[3]]['missing_bit_mask']==result['witnesses'][CLASS_NAMES[3]]['missing_pair_mask']==0
    rejected=0
    for kind in ('notDLC8','bad009','oldstatus','positive_tail','stale_offset'):
        try:
            if kind=='notDLC8':
                bad=dlc.copy();bad[0,0]=1;project(np,B,L,parents,queries,bad,expected_train_rows=1813)
            elif kind=='bad009':
                bad=dict(states);bad[1,0,0]=(999,)*7;reconcile_009(np,support,vocab,tuple('fit'+str(c) for c in range(7)),bad)
            elif kind=='oldstatus':attribute_capture(np,chunks(17),meta,vocab,S,selectedM,support,bytes([oldstatus[0]^4])+bytes(oldstatus[1:]),bytes(flags))
            elif kind=='positive_tail':
                bad=raw.copy();bad['label'][-1]=1;bad.flags.writeable=False;attribute_capture(np,[(0,bad)],meta,vocab,S,selectedM,support,bytes(oldstatus),bytes(flags))
            else:attribute_capture(np,[(1,raw)],meta,vocab,S,selectedM,support,bytes(oldstatus),bytes(flags))
        except ValueError:rejected+=1
        else:raise AssertionError('Expected invented rejection '+kind)
    return dict(passed=True,projection_all256_checks=checked,all107states=True,pair_tables=28,lookup_rows=321,chunkplans=[1,17,8192],valid_windows=len(oldstatus),exact_scalar_floor_counts=expectedFloors,unknown_DLC0_nullable=True,unknown_active_global_causes_exact=True,root_marginal_nullable=True,mutations_rejected=rejected,actual_model_or_raw_read=False,model_or_health_or_execution_permission=False)
