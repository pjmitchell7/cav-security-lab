"""016 descriptive parent-input support resolution. Injected NumPy; no I/O/fit.
Validated015 baseline reader/cause logic reused unchanged, not independent replay.
"""
import hashlib
from parent_support_census_015 import need,RAW,categories,frame_causes
PAIRS=tuple((a,b) for a in range(8) for b in range(a+1,8))
CLASS_NAMES=('PRESENT_BYTE','ELEMENTARY_PARENT_BIT_STATE_ABSENT','PAIR_STATE_ABSENT_WITH_ALL_BITS_SEEN','HIGHER_ORDER_BYTE_COMBINATION_ONLY_ABSENT')

def project(np,B,L,parents,training_queries,training_dlc,check=lambda:None,*,expected_train_rows=11434857):
    need(isinstance(B,np.ndarray) and B.dtype==np.uint32 and B.shape==(7,107,8,256) and not B.flags.writeable and isinstance(L,np.ndarray) and L.dtype==np.uint32 and L.shape==(7,107,8) and not L.flags.writeable,'Exact readonly sealed015counts')
    need(isinstance(parents,np.ndarray) and parents.dtype==np.int16 and parents.shape==(107,8) and all(p[0]==-1 and sum(int(x==-1) for x in p)==1 for p in parents) and np.all((parents>=-1)&(parents<8)),'Exact frozenparent axes')
    for p in parents:
        for j in range(8):
            seen=set();i=j
            while i!=-1:need(i not in seen,'Acyclic fixedgraph');seen.add(i);i=int(p[i])
    need(isinstance(training_queries,np.ndarray) and training_queries.shape==(7,107) and training_queries.dtype.kind in 'iu' and np.all(training_queries>=0) and np.all(training_queries[:,0]==0),'All7 knownquery counts')
    need(isinstance(training_dlc,np.ndarray) and training_dlc.shape==(7,9) and training_dlc.dtype.kind in 'iu' and np.all(training_dlc[:,:8]==0) and np.array_equal(training_dlc[:,8],training_queries[:,1:].sum(axis=1)),'PROVENall7fitDLC8 before unconditional009reconciliation')
    expected=training_queries.astype(np.uint64).copy();expected[:,0]=expected[:,1:].sum(axis=1);need(int(expected[:,0].sum())==expected_train_rows,'Alloriginalfittingrows')
    N=B.sum(axis=3,dtype=np.uint64)
    for c in range(107):
        check();need(np.array_equal(L[:,c],np.repeat(expected[:,c,None],8,axis=1)),'L exactallDLC8 activity')
        for j,p in enumerate(parents[c]):need(np.array_equal(N[:,c,j],np.zeros(7,np.uint64) if p<0 else expected[:,c]),'Frozenrootunused/nonrootcoactive totals')
    values=np.arange(256,dtype=np.uint16);markers=np.zeros((256,128),np.uint64)
    for b in range(8):markers[values,2*b+((values>>b)&1)]=1
    for k,(a,b) in enumerate(PAIRS):markers[values,16+4*k+((values>>a)&1)+2*((values>>b)&1)]=1
    need(np.all(markers.sum(axis=1)==36),'Everycode contributes8bits+28pairs')
    projected=np.empty((7,107,8,128),np.uint32)
    for cap in range(7):
        src=B[cap].reshape(856,256);dest=projected[cap].reshape(856,128)
        for start in range(0,856,64):
            check();out=src[start:start+64].astype(np.uint64)@markers;need(np.all(out<=2**32-1),'Exactu4 projected count bounds');dest[start:start+64]=out.astype(np.uint32)
    bits=projected[...,:16].reshape(7,107,8,8,2);pairs=projected[...,16:].reshape(7,107,8,28,4)
    need(np.all(bits.sum(axis=-1,dtype=np.uint64)==N[...,None]) and np.all(pairs.sum(axis=-1,dtype=np.uint64)==N[...,None]),'ALLbit/pair normalization')
    for k,(a,b) in enumerate(PAIRS):
        check();p=pairs[...,k,:].astype(np.uint64)
        need(np.array_equal(np.stack((p[...,0]+p[...,2],p[...,1]+p[...,3]),axis=-1),bits[...,a,:]) and np.array_equal(np.stack((p[...,0]+p[...,1],p[...,2]+p[...,3]),axis=-1),bits[...,b,:]),'ALLpair marginals equalbit tables')
    pooled=projected.sum(axis=0,dtype=np.uint64);bit=pooled[...,:16].reshape(107,8,8,2);pair=pooled[...,16:].reshape(107,8,28,4);byte=B.sum(axis=0,dtype=np.uint64);classes=np.zeros((107,8,256),np.uint8);missing_bits=np.zeros_like(classes);missing_pairs=np.zeros((107,8,256),np.uint32)
    for c in range(107):
        for j,p in enumerate(parents[c]):
            check()
            if p<0:need(not byte[c,j].any(),'Unusedroot bytehistzero');continue
            bm=np.zeros(256,np.uint8);pm=np.zeros(256,np.uint32)
            for b in range(8):bm|=(bit[c,j,b,(values>>b)&1]==0).astype(np.uint8)<<b
            for k,(a,b) in enumerate(PAIRS):pm|=(pair[c,j,k,((values>>a)&1)+2*((values>>b)&1)]==0).astype(np.uint32)<<k
            present=byte[c,j]>0;code=np.where(present,0,np.where(bm!=0,1,np.where(pm!=0,2,3))).astype(np.uint8)
            need(np.all((code!=0)==(~present)) and np.all(~present|((bm==0)&(pm==0))) and np.all((code!=2)|((bm==0)&(pm!=0))) and np.all((code!=3)|((bm==0)&(pm==0))),'Exhaustive256code partition/equivalence toexactbyte absence')
            classes[c,j]=code;missing_bits[c,j]=bm;missing_pairs[c,j]=pm
    def seal(a):return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)
    return dict(projected=seal(projected),pooled_byte=seal(byte),pooled_marginal=seal(L.sum(axis=0,dtype=np.uint64)),parents=seal(parents),classes=seal(classes),missing_bits=seal(missing_bits),missing_pairs=seal(missing_pairs),class_names=CLASS_NAMES,projection_u4_sha256=hashlib.sha256(projected.tobytes()).hexdigest(),class_u1_sha256=hashlib.sha256(classes.tobytes()).hexdigest())

def reconcile_009(np,support,vocab,capture_order,states,check=lambda:None):
    """states[(query,physicalbit,state)] -> seven FULLcounts inoriginalcaptureorder."""
    need(len(vocab)==106 and len(set(int(q) for q in vocab))==106 and len(capture_order)==7,'Exactknownaxes/captureorder');bits=support['projected'][...,:16].reshape(7,107,8,8,2);compared=0
    need(all((int(q),b,s) in states for q in vocab for b in range(64) for s in (0,1)),'Complete009fullknownbitstate inventory')
    for c in range(107):
        for j,p in enumerate(support['parents'][c]):
            if p<0:continue
            check()
            for b in range(8):
                for state in (0,1):
                    target=tuple(sum(int(states[int(q),8*int(p)+b,state][cap]) for q in vocab) for cap in range(7)) if c==0 else tuple(int(v) for v in states[int(vocab[c-1]),8*int(p)+b,state])
                    need(len(target)==7 and tuple(int(x) for x in bits[:,c,j,b,state])==target,'Routeprojection equals009unconditionalfullparentbitcount ONLYunderDLC8proof');compared+=7
    return dict(passed=True,full_count_cells_compared=compared,count_predicate='N>0availability, NOT00932row/2capturequalification',raw_training_replayed=False)

def attribute_capture(np,blocks,meta,vocab,S,selected_marginal,support,old_status,reference_flags=None,check=lambda:None):
    """Pure caller-authenticated whole-capture blocks; no file/hash authority."""
    rows=meta['rows'];valid=meta['valid_windows'];geo=max(0,(rows-64)//32+1)
    need(type(rows)is int and 0<rows<2**32 and type(valid)is int and 0<=valid<=geo and meta['cohort'] in ('calibration','clean_test'),'Completeboundedbenigncapturemetadata')
    need(type(meta['sha256'])is str and len(meta['sha256'])==64 and all(c in '0123456789abcdef' for c in meta['sha256']),'ExplicitsourceSHA callerbinding')
    need(type(old_status)is bytes and len(old_status)==valid and all(v<=(7 if meta['cohort']=='calibration' else 63) for v in old_status),'All014oldstatusbytes')
    need(reference_flags is None or type(reference_flags)is bytes and len(reference_flags)==(geo+1)//2 and (not geo%2 or reference_flags[-1]>>4==0),'Exact originalgeometry/labelreference')
    need(isinstance(vocab,np.ndarray) and vocab.shape==(106,) and vocab.dtype.kind in 'iu' and np.all(vocab[1:]>vocab[:-1]),'Fixed106knownvocabulary')
    need(isinstance(S,np.ndarray) and S.dtype==np.uint32 and S.shape==(107,8,256) and not S.flags.writeable and isinstance(selected_marginal,np.ndarray) and selected_marginal.dtype.kind in 'iu' and selected_marginal.shape==(107,8) and not selected_marginal.flags.writeable and np.all(selected_marginal>=0) and np.all(S<=support['pooled_byte']) and np.all(selected_marginal<=support['pooled_marginal']),'Immutable selectedmodelcounts coveredby sealedfullfit')
    exposure=np.zeros((107,8,4),np.uint32);dlc_counts=np.zeros((107,9),np.uint32);witnesses={k:None for k in ('UNKNOWN_ID','ZERO_ACTIVE_MARGINAL')+CLASS_NAMES[1:]}
    parents=support['parents'];L=support['pooled_marginal'];B=support['pooled_byte'];lut=support['classes'];bm=support['missing_bits'];pm=support['missing_pairs'];tag=np.array([0,4,8,16],np.uint8)
    fh=np.zeros((3,8),np.uint64);gh=np.zeros_like(fh);vh=np.zeros_like(fh);df=np.zeros(32,np.uint64);dg=np.zeros(32,np.uint64);dv=np.zeros(32,np.uint64);joint={};next_row=emitted=written=0;last_t=None;last_run=0
    ttail=np.empty(0,np.float64);rtail=np.empty(0,np.int64);btail=np.empty((0,3),np.uint8);dtail=np.empty(0,np.uint8)
    th=hashlib.sha256();validhash=hashlib.sha256();frame_byte_hash=hashlib.sha256();geo_byte_hash=hashlib.sha256();valid_byte_hash=hashlib.sha256();diag_valid_hash=hashlib.sha256()
    def witness(kind,ordinal,frame,state,child=None,parent=None,value=None,missing_bitmask=None,missing_pairmask=None):
        current=witnesses[kind];key=(ordinal,-1 if child is None else child,-1 if parent is None else parent)
        if current is not None:
            oldkey=(current['source_row'],-1 if current['child_byte'] is None else current['child_byte'],-1 if current['parent_byte'] is None else current['parent_byte'])
            if oldkey<=key:return
        route_hash=None if parent is None or child is None or kind in ('UNKNOWN_ID','ZERO_ACTIVE_MARGINAL') else hashlib.sha256(B[state,child].tobytes()).hexdigest()
        witnesses[kind]=dict(capture=meta['capture'],source_sha256=meta['sha256'],source_row=ordinal,can_id=int(frame['can_id']),state=state,kind=kind,child_byte=child,parent_byte=parent,parent_value=value,missing_bit_mask=missing_bitmask,missing_pair_mask=missing_pairmask,pooled_route_u64_sha256=route_hash,healthy_classification=False)
    for start,frames in blocks:
        check();need(type(start)is int and start==next_row and isinstance(frames,np.ndarray) and frames.dtype==np.dtype(RAW) and frames.ndim==1 and len(frames)<=8192 and not frames.flags.writeable and start+len(frames)<=rows,'ALLsourceblocks exactorderedreadonlyRAW30')
        n=len(frames)
        if not n:continue
        t=frames['timestamp'];need(np.isfinite(t).all() and np.all(np.diff(t)>=0) and (last_t is None or t[0]>=last_t) and np.all(frames['can_id']<=0x1fffffff) and np.all(frames['dlc']<=8) and not (frames['label']>0).any(),'Everybenignrawtime/CAN/DLC/label includingtail')
        baseline=frame_causes(np,frames,vocab,parents,S,selected_marginal,B,L,check);diag=(baseline[:,2]&3).copy();codes=categories(np,frames['can_id'],vocab)
        unknown=np.flatnonzero(codes==0)
        if len(unknown):i=int(unknown[0]);witness('UNKNOWN_ID',start+i,frames[i],0)  # CANIDcause: no inventedchild/parent/value/masks.
        for c in np.unique(codes):
            check();c=int(c);ix=np.flatnonzero(codes==c);f=frames[ix];dlc=f['dlc'];payload=f['payload'];dlc_counts[c]+=np.bincount(dlc,minlength=9).astype(np.uint32)
            for j,p in enumerate(parents[c]):
                check();active=dlc>j
                if L[c,j]==0 and active.any():
                    k=int(np.flatnonzero(active)[0]);i=int(ix[k]);usable_parent=int(p) if 0<=p<int(dlc[k]) else None;value=int(payload[k,int(p)]) if usable_parent is not None else None
                    witness('ZERO_ACTIVE_MARGINAL',start+i,frames[i],c,j,usable_parent,value)  # Fixedcause masks stayNULL, evenifparentexists.
                if p<0:continue
                use=active&(dlc>p)
                if not use.any():continue
                selected=np.flatnonzero(use);values=payload[selected,int(p)];classes=lut[c,j,values];exposure[c,j]+=np.bincount(classes,minlength=4).astype(np.uint32);diag[ix[selected]]|=tag[classes]
                for code in (1,2,3):
                    hits=np.flatnonzero(classes==code)
                    if len(hits):
                        k=int(selected[int(hits[0])]);i=int(ix[k]);v=int(payload[k,int(p)]);witness(CLASS_NAMES[code],start+i,frames[i],c,j,int(p),v,int(bm[c,j,v]),int(pm[c,j,v]))
        mapped=(diag&3)|np.where((diag&28)!=0,4,0).astype(np.uint8);need(np.array_equal(mapped,baseline[:,2]),'Classificationmap EXACTsame015fullbyteframeU reason forEVERYframe')
        th.update(t.tobytes());frame_byte_hash.update(baseline[:,2].tobytes());df+=np.bincount(diag,minlength=32).astype(np.uint64)
        for a in range(3):fh[a]+=np.bincount(baseline[:,a],minlength=8).astype(np.uint64)
        jumps=np.r_[bool(last_t is not None and t[0]-last_t>1),np.diff(t)>1];runs=last_run+np.cumsum(jumps,dtype=np.int64);times=np.concatenate((ttail,t));rr=np.concatenate((rtail,runs));bb=np.concatenate((btail,baseline));dd=np.concatenate((dtail,diag));origin=start-len(ttail)
        for absolute in range(max(0,((start-63+31)//32)*32),start+n-63,32):
            check();lo=absolute-origin;is_valid=bool(rr[lo]==rr[lo+63]);base=np.bitwise_or.reduce(bb[lo:lo+64],axis=0);mask=int(np.bitwise_or.reduce(dd[lo:lo+64]));need(absolute==emitted*32,'Everygeometricpositionexactlyonce')
            if reference_flags is not None:need(((reference_flags[emitted//2]>>(4*(emitted%2)))&9)==int(is_valid),'ALLoldcanonicalvalid/ANYpositivebitsmatch')
            need(((mask&3)|(4 if mask&28 else 0))==int(base[2]),'WindowORclassificationmapexactbytebaseline');validhash.update(bytes([is_valid]));geo_byte_hash.update(bytes([int(base[2])]))
            for a in range(3):gh[a,int(base[a])]+=1
            dg[mask]+=1;emitted+=1
            if not is_valid:continue
            need(written<valid and int(base[0])==(old_status[written]&7),'ALL014oldvalidU perwindowmatched')
            for a in range(3):vh[a,int(base[a])]+=1
            dv[mask]+=1;k=tuple(int(x) for x in base);joint[k]=joint.get(k,0)+1;written+=1;valid_byte_hash.update(bytes([int(base[2])]));diag_valid_hash.update(bytes([mask]))
        next_row+=n;last_t=float(t[-1]);last_run=int(runs[-1]);keep=min(63,next_row);ttail=times[-keep:].copy();rtail=rr[-keep:].copy();btail=bb[-keep:].copy();dtail=dd[-keep:].copy()
    need(next_row==rows and emitted==geo and written==valid and int(dlc_counts.sum())==rows and all(int(x)==rows for x in fh.sum(axis=1)) and int(df.sum())==rows and int(dg.sum())==geo and int(dv.sum())==valid,'Fullsource/geometry/valid/DLC populations')
    for c in range(107):
        for j,p in enumerate(parents[c]):
            expected=0 if p<0 else sum(int(dlc_counts[c,d]) for d in range(max(j,int(p))+1,9));need(int(exposure[c,j].sum())==expected,'ALLrouteexposuredenominators inclinactive/unknown')
    residual={name:sum(int(v) for mask,v in enumerate(dv) if mask&bits) for name,bits in (('fixed',3),('bit',7),('pair',15),('byte',31))};need(residual['fixed']<=residual['bit']<=residual['pair']<=residual['byte']==int(vh[2,1:].sum()),'Fixed<=bit<=pair<=byte descriptivefloors')
    baseline_report=dict(capture=meta['capture'],cohort=meta['cohort'],raw_rows=rows,geometric_windows=geo,valid_windows=valid,frame_reason_patterns=fh.tolist(),geometric_reason_patterns=gh.tolist(),valid_reason_patterns=vh.tolist(),joint_old_parent_complete_reason_count=[list(k)+[v] for k,v in sorted(joint.items())],residual_valid_U_windows=dict(old=int(vh[0,1:].sum()),parent_only=int(vh[1,1:].sum()),complete_support=int(vh[2,1:].sum())),timestamp_f64_sha256=th.hexdigest(),valid_u1_sha256=validhash.hexdigest(),old_U_reproduced=True,healthy_relabel=False)
    return dict(baseline015=baseline_report,exposure=exposure,query_DLC_counts=dlc_counts,diagnostic_frame_patterns=df.tolist(),diagnostic_geometric_patterns=dg.tolist(),diagnostic_valid_patterns=dv.tolist(),descriptive_floor_counts=residual,witnesses=witnesses,new016_hashes=dict(byte_frame_reason_u1_sha256=frame_byte_hash.hexdigest(),byte_geometric_reason_u1_sha256=geo_byte_hash.hexdigest(),byte_valid_reason_u1_sha256=valid_byte_hash.hexdigest(),diagnostic_valid5bit_u1_sha256=diag_valid_hash.hexdigest()),caller_source_authentication_required=True,healthy_relabel=False)

def summarize(reports):
    need(len(reports)==5 and sum(r['baseline015']['cohort']=='clean_test' for r in reports)==3,'Complete2cal+3clean beforefloorbranch')
    clean=[r for r in reports if r['baseline015']['cohort']=='clean_test'];out={}
    for key in ('fixed','bit','pair','byte'):
        C=sum(r['descriptive_floor_counts'][key] for r in clean);out[key]=dict(C=C,cohorts={name:dict(P=P,optimistic_f1_ceiling=2*P/(2*P+C),strictly_above_70=7*(2*P+C)<20*P) for name,P in (('original19',24490),('full32',47537))})
    need(out['fixed']['C']<=out['bit']['C']<=out['pair']['C']<=out['byte']['C'],'Poolednestedfloors')
    return dict(descriptive_support_floors=out,excluded_scope_only='FamiliesretainingALLpredeclaredparentinputbits withempiricalstateavailability andsamefixedunknown/marginaloperationalU policy; NOTallfeatureselection/physics/defenses.',model_or_M_reuse_permission=False,goal_complete=False)
