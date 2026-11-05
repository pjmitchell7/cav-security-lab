"""015 fixed-tree denominator census and lookup-only U replay. No fit/scores.
All NumPy supplied by qualified owner; no input opened on import.
"""
from array import array
from bisect import bisect_left
from pathlib import Path
import hashlib,json,struct
from verify_calibration_saved_014 import need,ordinary,header
RAW=[('timestamp','<f8'),('can_id','<u4'),('dlc','|u1'),('payload','|u1',(8,)),('label','|u1'),('dt_bus','<f4'),('dt_id','<f4')]
SELECTED=1066579

def json_entries(path,check=lambda:None):
    """Bounded original list-of-objects reader; no full16MB JSON object graph."""
    with ordinary(path).open('r',encoding='ascii') as f:
        buf='';eof=False;decoder=json.JSONDecoder()
        def fill():
            nonlocal buf,eof
            check();need(len(buf)<=65536,'Bounded incomplete identity object');part=f.read(32768);eof=not part;buf+=part
        def content():
            nonlocal buf
            buf=buf.lstrip()
            while not buf and not eof:fill();buf=buf.lstrip()
        content();need(buf.startswith('['),'FIT_ROWS list');buf=buf[1:];first=True
        while True:
            content();need(bool(buf),'Closed FIT_ROWS list')
            if buf[0]==']':buf=buf[1:];break
            if not first:need(buf[0]==',','FIT_ROWS object separator');buf=buf[1:];content();need(not buf.startswith(']'),'No trailing comma')
            while True:
                try:value,end=decoder.raw_decode(buf);break
                except json.JSONDecodeError:
                    need(not eof,'Complete FIT_ROWS object');fill()
            need(end<=65536,'Bounded2048-row FIT_ROWS object');buf=buf[end:];yield value;first=False
        need(not buf.strip(),'No trailing FIT_ROWS material')
        while not eof:buf='';fill();need(not buf.strip(),'No trailing FIT_ROWS objects')

def selected_entries(np,path,train,vocab,check=lambda:None,*,expected_selected=SELECTED):
    categories={int(v):i+1 for i,v in enumerate(vocab)};caps={x['capture']:i for i,x in enumerate(train)};entries={};previous=(-1,-1);total=0
    for item in json_entries(path,check):
        need(type(item)is dict and set(item)=={'capture','can_id','rows'},'Exact original identity schema')
        cap=item['capture'];q=item['can_id'];rows=item['rows'];need(cap in caps and type(q)is int and q in categories,'Known fitting identity only')
        key=(caps[cap],categories[q]);need(key>previous and key not in entries,'Original capture/category entry order');previous=key
        need(type(rows)is list and 0<len(rows)<=2048 and all(type(v)is int and 0<=v<train[key[0]]['rows'] for v in rows) and all(a<b for a,b in zip(rows,rows[1:])),'Exact sorted bounded source rows')
        entries[key]=dict(rows=array('I',rows),global_rows=array('I'),source_digest=hashlib.sha256(),seen=0,global_seen=0);total+=len(rows)
    need(total==expected_selected and all(e['rows'].itemsize==4 for e in entries.values()),'Original r2 selected count/u4 coordinates')
    chosen=np.linspace(0,total-1,min(total,16384),dtype=int);offset=0
    for key in sorted(entries,key=lambda key:(key[1],key[0])):
        check();entry=entries[key];stop=offset+len(entry['rows']);lo=bisect_left(chosen,offset);hi=bisect_left(chosen,stop)
        entry['global_rows']=array('I',(entry['rows'][int(k)-offset] for k in chosen[lo:hi]));offset=stop
    need(offset==total and sum(len(e['global_rows']) for e in entries.values())==min(total,16384),'Exact original vocabulary/capture/ordinal global selection')
    return entries

def validate_bank(np,bank,check=lambda:None):
    need(bank.mode=='byte' and bank.alpha==.5 and bank.vocab.shape==(106,) and bank.vocab.dtype.kind in 'iu' and np.all(bank.vocab[1:]>bank.vocab[:-1]) and np.all((bank.vocab>=0)&(bank.vocab<=0x1fffffff)) and len(bank.states)==107,'Frozen original bytebank/vocabulary')
    parents=np.empty((107,8),np.int16);S=np.empty((107,8,256),np.uint32);marg=np.empty_like(S)
    for c,state in enumerate(bank.states):
        check();p=state['parent'];n=state['totals'];m=state['marginal']
        need(p.dtype==np.int16 and p.shape==(8,) and p[0]==-1 and np.sum(p==-1)==1 and np.all((p>=-1)&(p<8)),'Fixed rooted topology')
        for j in range(8):
            seen=set();i=j
            while i!=-1:need(i not in seen,'Acyclic topology');seen.add(i);i=int(p[i])
        limit=16384 if c==0 else 14336
        need(n.dtype==np.int64 and m.dtype==np.int64 and n.shape==m.shape==(8,256) and np.all((n>=0)&(n<=limit)) and np.all(m>=0) and np.all(m.sum(axis=1)<=limit) and not n[0].any(),'Exact selected denominator bounds')
        for j,(keys,values) in enumerate(state['edge']):
            need(keys.dtype==np.uint16 and values.dtype==np.uint32 and keys.ndim==values.ndim==1 and keys.shape==values.shape and np.all(keys[1:]>keys[:-1]) and np.all(values>0),'Sparse original joint schema')
            reduced=np.zeros(256,np.uint64);np.add.at(reduced,keys.astype(np.uint32)//256,values)
            need(np.array_equal(reduced,n[j].astype(np.uint64)),'Joint edge sums reproduce selected denominator')
        parents[c]=p;S[c]=n;marg[c]=m
    need(bank.dlc.dtype==np.int64 and bank.dlc.shape==(107,9) and bank.id_counts.dtype==np.int64 and bank.id_counts.shape==(107,) and np.all(bank.dlc>=0) and np.all(bank.id_counts>=0),'Original full-fitting census schema')
    return parents,S,marg

def raw_blocks(np,path,rows,check=lambda:None):
    with ordinary(path).open('rb') as f:
        offset=header(f,RAW,(rows,));need(Path(path).stat().st_size==offset+30*rows,'Exact full raw30 extent');last=None
        for start in range(0,rows,8192):
            check();n=min(8192,rows-start);data=f.read(n*30);need(len(data)==n*30,'Full bounded raw block');frames=np.frombuffer(data,dtype=np.dtype(RAW));t=frames['timestamp']
            need(np.all(np.isfinite(t)) and np.all(np.diff(t)>=0) and (last is None or t[0]>=last) and np.all(frames['can_id']<=0x1fffffff) and np.all(frames['dlc']<=8) and not np.any(frames['label']>0),'Whole benign raw grammar/chronology/zero labels including tail')
            last=float(t[-1]);yield start,frames
        need(not f.read(1),'No trailing raw bytes')

def categories(np,ids,vocab):
    pos=np.searchsorted(vocab,ids);known=(pos<len(vocab))&(vocab[np.minimum(pos,len(vocab)-1)]==ids)
    return np.where(known,pos+1,0).astype(np.int16)

def add_counts(np,B,L,c,frames,parents,marginal=None):
    """Pure count updates, no probability/log/score/model fitting calls."""
    dlc=frames['dlc'];x=frames['payload']
    for j,i in enumerate(parents[c]):
        active=dlc>j;L[c,j]+=int(np.count_nonzero(active))
        if marginal is not None:marginal[c,j]+=np.bincount(x[active,j],minlength=256).astype(np.uint32)
        if i>=0:
            good=active&(dlc>i);B[c,j]+=np.bincount(x[good,int(i)],minlength=256).astype(np.uint32)

def count_training(np,train,entries,vocab,parents,S,model_marginals,bank,check=lambda:None,*,expected_rows=11434857,expected_selected=SELECTED):
    need(len(train)==7 and sum(x['rows'] for x in train)==expected_rows,'Whole original7 fitting population')
    B=np.zeros((7,107,8,256),np.uint32);L=np.zeros((7,107,8),np.uint32);selected=np.zeros_like(S);selected_marg=np.zeros_like(S);reports=[];full_query=np.zeros(107,np.uint64);full_dlc=np.zeros((107,9),np.uint64)
    for cap,meta in enumerate(train):
        check();localS=np.zeros_like(S);localL=np.zeros((107,8),np.uint32);qcounts=np.zeros(107,np.uint32);dlcs=np.zeros((107,9),np.uint32);selected_rows=global_rows=0
        for start,frames in raw_blocks(np,meta['path'],meta['rows'],check):
            codes=categories(np,frames['can_id'],vocab);need(np.all(codes>0),'Unexpected training unknown: invalid original r2 lineage, no silent dropping')
            add_counts(np,B[cap],L[cap],0,frames,parents)
            for c in np.unique(codes):
                check();c=int(c);part=frames[codes==c];qcounts[c]+=len(part);dlcs[c]+=np.bincount(part['dlc'],minlength=9).astype(np.uint32);add_counts(np,B[cap],L[cap],c,part,parents)
                entry=entries.get((cap,c))
                if entry is None:continue
                inds=entry['rows'];lo=bisect_left(inds,start);hi=bisect_left(inds,start+len(frames))
                if hi>lo:
                    positions=np.array(inds[lo:hi],dtype=np.int64)-start;chosen=frames[positions]
                    need(np.all(categories(np,chosen['can_id'],vocab)==c),'Every selected source row query matches original FIT_ROWS')
                    add_counts(np,localS,localL,c,chosen,parents,selected_marg);entry['seen']+=len(chosen);selected_rows+=len(chosen)
                    for row,f in zip(inds[lo:hi],chosen):entry['source_digest'].update(struct.pack('<IB8s',row,int(f['dlc']),bytes(f['payload'])))
                inds=entry['global_rows'];lo=bisect_left(inds,start);hi=bisect_left(inds,start+len(frames))
                if hi>lo:
                    positions=np.array(inds[lo:hi],dtype=np.int64)-start;chosen=frames[positions];add_counts(np,localS,localL,0,chosen,parents,selected_marg);entry['global_seen']+=len(chosen);global_rows+=len(chosen)
        need(sum(int(v) for v in qcounts)==meta['rows'] and np.array_equal(qcounts,dlcs.sum(axis=1)) and np.all(localS<=B[cap]) and np.all(localL<=L[cap]),'Full/selected per-capture population and denominator subset')
        selected+=localS;full_query+=qcounts;full_dlc+=dlcs
        cap_entries=[(c,e) for (k,c),e in entries.items() if k==cap]
        need(all(e['seen']==len(e['rows']) and e['global_seen']==len(e['global_rows']) for c,e in cap_entries),'Every original selected identity consumed once')
        reports.append(dict(capture=meta['capture'],rows=meta['rows'],known_query_counts=qcounts.tolist(),DLC_counts=dlcs.sum(axis=0).tolist(),selected_rows=selected_rows,global_selected_rows=global_rows,selected_identity_sha256_by_query={str(int(vocab[c-1])):e['source_digest'].hexdigest() for c,e in cap_entries},parent_counts_sha256=hashlib.sha256(B[cap].tobytes()).hexdigest(),active_marginal_totals_sha256=hashlib.sha256(L[cap].tobytes()).hexdigest()))
    need(np.array_equal(selected,S) and np.array_equal(selected_marg,model_marginals),'ALL107 selected model parent denominators and256code marginal counts exactly reconstructed')
    need(np.array_equal(full_query[1:],bank.id_counts[1:].astype(np.uint64)) and bank.id_counts[0]==0 and np.array_equal(full_dlc[1:],bank.dlc[1:].astype(np.uint64)) and np.array_equal(full_dlc.sum(axis=0),bank.dlc[0].astype(np.uint64)),'Exact original r2 fullquery/DLC input census')
    need(sum(r['selected_rows'] for r in reports)==expected_selected and sum(r['global_selected_rows'] for r in reports)==min(expected_selected,16384) and not B[:,:,0].any(),'Known/global selected counts and explicit rootunused cells')
    return B,L,reports

def frame_causes(np,frames,vocab,parents,S,marginal_totals,fullB,fullL,check=lambda:None):
    codes=categories(np,frames['can_id'],vocab);result=np.repeat(np.where(codes==0,1,0).astype(np.uint8)[:,None],3,axis=1)
    for c in np.unique(codes):
        check();c=int(c);rows=np.flatnonzero(codes==c);dlc=frames['dlc'][rows];x=frames['payload'][rows]
        for j,i in enumerate(parents[c]):
            active=dlc>j;old_m=active&(marginal_totals[c,j]==0);new_m=active&(fullL[c,j]==0)
            result[rows,0]|=np.where(old_m,2,0).astype(np.uint8);result[rows,1]|=np.where(old_m,2,0).astype(np.uint8);result[rows,2]|=np.where(new_m,2,0).astype(np.uint8)
            if i>=0:
                use=active&(dlc>i);v=x[:,int(i)];old=use&(S[c,j,v]==0);new=use&(fullB[c,j,v]==0)
                result[rows,0]|=np.where(old,4,0).astype(np.uint8)
                result[rows,1]|=np.where(new,4,0).astype(np.uint8);result[rows,2]|=np.where(new,4,0).astype(np.uint8)
    need(np.all((result[:,2]|result[:,1])==result[:,1]) and np.all((result[:,1]|result[:,0])==result[:,0]),'Wholecause joint<=parent<=old subset; unknown cause retained')
    return result

def lookup_capture(np,meta,vocab,parents,S,marginal_totals,fullB,fullL,old_status,reference_flags=None,check=lambda:None):
    rows=meta['rows'];geometric=max(0,(rows-64)//32+1);valid=meta['valid_windows'];need(type(old_status)is bytes and len(old_status)==valid and all(x<=(7 if meta['cohort']=='calibration' else 63) for x in old_status),'Complete immutable old status payload')
    need(reference_flags is None or type(reference_flags)is bytes and len(reference_flags)==(geometric+1)//2 and (not geometric%2 or reference_flags[-1]>>4==0),'Exact original canonical packedflags')
    ttail=np.empty(0,np.float64);ctail=np.empty((0,3),np.uint8);rtail=np.empty(0,np.int64);last_t=None;last_run=0;emitted=written=0;fh=np.zeros((3,8),np.uint64);gh=np.zeros_like(fh);vh=np.zeros_like(fh);joint={};th=hashlib.sha256();validhash=hashlib.sha256()
    for start,frames in raw_blocks(np,meta['path'],rows,check):
        t=frames['timestamp'];causes=frame_causes(np,frames,vocab,parents,S,marginal_totals,fullB,fullL,check);th.update(t.tobytes())
        for a in range(3):fh[a]+=np.bincount(causes[:,a],minlength=8).astype(np.uint64)
        jumps=np.r_[bool(last_t is not None and float(t[0])-last_t>1),np.diff(t)>1];runs=last_run+np.cumsum(jumps,dtype=np.int64)
        times=np.concatenate((ttail,t));cc=np.concatenate((ctail,causes));rr=np.concatenate((rtail,runs));origin=start-len(ttail)
        for absolute in range(max(0,((start-63+31)//32)*32),start+len(frames)-63,32):
            check();lo=absolute-origin;is_valid=bool(rr[lo]==rr[lo+63]);values=np.bitwise_or.reduce(cc[lo:lo+64],axis=0)
            for a in range(3):gh[a,int(values[a])]+=1
            need(absolute==emitted*32,'Every source geometric slot exactlyonce')
            if reference_flags is not None:need(((reference_flags[emitted//2]>>(4*(emitted%2)))&9)==int(is_valid),'All rawgeometry/zero-label bits match canonical reference')
            validhash.update(bytes([is_valid]));emitted+=1
            if not is_valid:continue
            need(written<valid and int(values[0])==(old_status[written]&7),'Every old014 validwindow U cause reproduced before counterfactual')
            for a in range(3):vh[a,int(values[a])]+=1
            key=tuple(int(x) for x in values);joint[key]=joint.get(key,0)+1;written+=1
        last_t=float(t[-1]);last_run=int(runs[-1]);ttail=times[-min(63,start+len(frames)):].copy();ctail=cc[-min(63,start+len(frames)):].copy();rtail=rr[-min(63,start+len(frames)):].copy()
    need(emitted==geometric and written==valid and all(int(x)==rows for x in fh.sum(axis=1)),'Full raw/geometric/valid lookup counts')
    residual=[int(sum(vh[a,1:])) for a in range(3)];need(residual[2]<=residual[1]<=residual[0],'Window floor ordering')
    return dict(capture=meta['capture'],cohort=meta['cohort'],raw_rows=rows,geometric_windows=geometric,valid_windows=valid,frame_reason_patterns=fh.tolist(),geometric_reason_patterns=gh.tolist(),valid_reason_patterns=vh.tolist(),joint_old_parent_complete_reason_count=[list(k)+[v] for k,v in sorted(joint.items())],residual_valid_U_windows=dict(old=residual[0],parent_only=residual[1],complete_support=residual[2]),timestamp_f64_sha256=th.hexdigest(),valid_u1_sha256=validhash.hexdigest(),old_U_reproduced=True,healthy_relabel=False)

def floors(reports):
    clean=[r for r in reports if r['cohort']=='clean_test'];need(len(clean)==3,'ALL3clean required before bound')
    out={}
    for key in ('parent_only','complete_support'):
        C=sum(r['residual_valid_U_windows'][key] for r in clean)
        out[key]=dict(residual_clean_U_windows=C,cohorts={name:dict(P=P,C=C,optimistic_f1_ceiling=2*P/(2*P+C),strictly_above_70=7*(2*P+C)<20*P) for name,P in (('original19',24490),('full32',47537))})
    return dict(descriptive_support_availability_only=True,bounds=out,model_or_M_reuse_permission=False,actual_attack_performance_proven=False,goal_complete=False)
