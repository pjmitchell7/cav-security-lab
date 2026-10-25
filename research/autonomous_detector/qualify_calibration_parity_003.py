"""Owned fitting-only003 caller parity: whole/head/tail/compare, separate processes.
Stdlib import. Never produces the independent actual acceptance receipt.
"""
import os
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_k]='2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import hashlib
import json
from pathlib import Path
import re
import time

ROOT=Path(__file__).resolve().parents[2]/'outputs/detector-engineering/autonomous'
EXPERIMENT=ROOT/'experiments/003-elementary-conditional-evidence'
METHOD_SHA='f2943d0868a18de0e78f13cff93c5f5a18f9778875e5ba6afd0ef4ec5d5e4490'
FORMAT_SHA='1e7886915d3a0c1e291789b8933c9472c6397a7a369bf5168e2982b313cca349'
CACHE_SHA='fdc12e9d6b5046a8340fafcc2851d2562b1abf248452b57bba2defb867e38884'
PREFIX=4096
SPLIT=1536
LIMIT=32*1024**2
STAGES=('whole','head','tail','compare')

def need(x,message):
    if not x:raise ValueError(message)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p,guard=lambda:None):
    h=hashlib.sha256();guard()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b);guard()
    return h.hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def process_memory():
    import ctypes
    need(os.name=='nt','This qualification measures actual Windows process memory')
    class Counters(ctypes.Structure):
        _fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong)]+[(n,ctypes.c_size_t) for n in ('peak_ws','ws','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile','private')]
    value=Counters();value.cb=ctypes.sizeof(value)
    kernel=ctypes.WinDLL('kernel32',use_last_error=True);kernel.GetCurrentProcess.restype=ctypes.c_void_p
    api=ctypes.WinDLL('psapi',use_last_error=True).GetProcessMemoryInfo;api.argtypes=(ctypes.c_void_p,ctypes.c_void_p,ctypes.c_ulong);api.restype=ctypes.c_int
    need(api(kernel.GetCurrentProcess(),ctypes.byref(value),value.cb),'Process memory measurement failed')
    return dict(working_set_bytes=value.ws,peak_working_set_bytes=value.peak_ws,private_commit_bytes=value.private)

def required_sources():
    from evaluate_calibration_003 import required_sources as driver_sources
    return driver_sources()|{str(Path(__file__).resolve()),str(Path(__file__).with_name('test_qualify_calibration_parity_003.py').resolve())}

def exact_arrays(left,right,where):
    import numpy as np
    need(set(left)==set(right),where+' array keys')
    for k in left:
        a,b=left[k],right[k]
        need(a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes(),where+' exact array '+k)

def independent_windows(frame):
    """Direct original lattice oracle; no reducer/writer predicates reused."""
    import numpy as np
    n=len(frame['timestamp']);starts=np.arange(0,max(0,n-63),32,dtype=np.int64);ends=starts+63
    run=np.cumsum(np.r_[False,np.diff(frame['timestamp'])>1],dtype=np.int64)
    rows=starts[:,None]+np.arange(64);bcols=[i for i in range(21) if i%7]
    out=dict(start=starts,end=ends,score=frame['score'][rows].max(1),core_warning=frame['core_warning'][rows].any(1),
        B_no_evidence=frame['B_no_evidence'][rows].all(1),B_partial_no_evidence=frame['B_no_evidence'][rows].any(1),
        valid=run[starts]==run[ends],continuity=run[ends],label=frame['label'][rows].any(1),
        trace_source_row=np.full((len(starts),18),-1,np.int64),trace_field_code=np.full((len(starts),18),65535,np.uint16),trace_physical_bit=np.full((len(starts),18),-1,np.int8))
    for wi,(lo,hi) in enumerate(zip(starts,ends)):
        for path,col in enumerate(bcols):
            candidates=[(float(frame['score'][r,col]),r,int(frame['peak_field'][r,path]),int(frame['peak_bit'][r,path])) for r in range(int(lo),int(hi)+1) if not frame['B_no_evidence'][r,path]]
            if candidates:
                maximum=max(v[0] for v in candidates);winner=min(v[1:] for v in candidates if v[0]==maximum)
                out['trace_source_row'][wi,path],out['trace_field_code'][wi,path],out['trace_physical_bit'][wi,path]=winner
    return out

def independent_causal_state(frames,vocab,capture,end,meta,state):
    import numpy as np
    need(meta['next_row']==end and int(state['causal_next_row'])==end and str(state['causal_capture_identity'])==capture and np.array_equal(state['causal_vocab'],vocab),'Independent final causal identity')
    stamps=frames['timestamp'][:end];resets=np.flatnonzero(np.diff(stamps)>1);start=int(resets[-1])+1 if len(resets) else 0
    need(bool(state['causal_has_last_bus']) and float(state['causal_last_bus'])==float(stamps[-1]),'Independent final bus time')
    expected=np.full((len(vocab)+1,2),-1,np.int64)
    for code,ident in enumerate(vocab,1):
        rows=np.flatnonzero(frames['can_id'][start:end]==ident)+start
        for slot,ordinal in enumerate(rows[-2:][::-1]):expected[code,slot]=ordinal
    need(np.array_equal(state['causal_ref'],expected),'Independent latest/lag2 original ordinals')
    for code in range(len(vocab)+1):
        for slot,ordinal in enumerate(expected[code]):
            for key in ('payload','dlc','timestamp'):
                actual=state['causal_'+key][code,slot];wanted=frames[key][ordinal] if ordinal>=0 else np.zeros_like(actual)
                need(np.array_equal(actual,wanted),'Independent causal raw source '+key)
    need(int(state['causal_unknown_frames'])==int((~np.isin(frames['can_id'][:end],vocab)).sum()),'Independent unknown count')

def run_segment(frames,vocab,capture,start,stop,kernel,boundary=None,guard=lambda:None):
    import numpy as np
    from features_002 import CausalSnapshots,stack_snapshots
    from chunked_state_003 import empty_tail,bridge_windows,export_boundary,restore_boundary
    need(type(start) is int and type(stop) is int and 0<=start<stop<=len(frames) and start%512==0,'Original512grid segment')
    if start:
        need(boundary is not None,'Required predecessor boundary missing')
        builder,tail,trace=restore_boundary(*boundary,vocab,capture,'cal');need(builder.next_row==start,'Wrong predecessor ordinal')
    else:
        need(boundary is None,'First segment cannot inherit foreign state')
        builder=CausalSnapshots(vocab,capture);tail=empty_tail('cal');trace=None
    parts=[];windows=[]
    for lo in range(start,stop,512):
        guard();hi=min(stop,lo+512);snapshots=[]
        for ordinal in range(lo,hi):
            r=frames[ordinal];snapshots.append(builder.observe(float(r['timestamp']),int(r['can_id']),int(r['dlc']),r['payload'],ordinal,True))
        value=kernel(stack_snapshots(snapshots,len(vocab)));n=hi-lo
        field=np.full((n,18),65535,np.uint16);bit=np.full((n,18),-1,np.int8)
        for row,peaks in enumerate(value['peaks']):
            for path,peak in enumerate(peaks):
                if peak is not None:field[row,path],bit[row,path]=peak[1:]
        f=dict(score=value['score'],core_warning=value['core_warning'],B_no_evidence=value['B_no_evidence'],timestamp=np.asarray(frames['timestamp'][lo:hi],np.float64),label=np.asarray(frames['label'][lo:hi]>0,bool),source_row=np.arange(lo,hi,dtype=np.int64),peak_field=field,peak_bit=bit)
        w,tail,trace=bridge_windows(f['score'],f['core_warning'],f['B_no_evidence'],f['timestamp'],f['label'],lo,value['peaks'],'cal',tail,trace)
        parts.append(f);windows.append(w)
    frame={k:np.concatenate([p[k] for p in parts]) for k in parts[0]};win={k:np.concatenate([p[k] for p in windows]) for k in windows[0]}
    meta,state=export_boundary(builder,'cal',tail,trace)
    independent_causal_state(frames,vocab,capture,stop,meta,state)
    return frame,win,(meta,state)

def fitting_sources(release,driver,guard):
    need(release['input_hashes'].get(str(driver.CACHE))==CACHE_SHA==sha(driver.CACHE,guard),'Immutable prepared fit lineage')
    prep=read(driver.CACHE);freeze_path=driver.CACHE.parent/'FROZEN.json';freeze=read(freeze_path)
    need(release['input_hashes'].get(str(freeze_path))==sha(freeze_path,guard) and prep['source_hashes']==freeze['hashes'],'Original preparation freeze required')
    meta=driver.METADATA;need(prep['source_hashes'].get(str(meta))==release['input_hashes'].get(str(meta))==sha(meta,guard),'Original metadata lineage')
    rows=[r for r in read(meta)['segments'] if r['split']=='train']
    need(len(rows)==7 and all(r['role']=='benign' and r['rows']>=PREFIX for r in rows),'Seven original benign fitting prefixes')
    need([r['capture'] for r in rows]==freeze['capture_order']==[s['capture'] for s in prep['shards']],'Fitting capture identities/order')
    result=[]
    for row in rows:
        name=Path(row['file']);need(not name.is_absolute() and len(name.parts)==1 and re.fullmatch('[A-Za-z0-9_]+',row['capture']),'Canonical fitting source name')
        path=(meta.parent/name).resolve();need(path.parent==meta.parent,'Fitting path escaped')
        need(prep['source_hashes'].get(str(path))==release['input_hashes'].get(str(path))==sha(path,guard),'Original fitting source hash')
        result.append((row,path))
    return result

def verify_release(path,stage):
    import evaluate_calibration_003 as d
    r=read(path)
    need(r.get('passed') is True and '003-calibration-parity' in r.get('approved_phases',[]) and r.get('method_sha256')==METHOD_SHA==sha(d.METHOD) and r.get('format_sha256')==FORMAT_SHA and r.get('cache_manifest_sha256')==CACHE_SHA and r.get('chunk_rows')==92672==d.MAX_ROWS,'Exact qualification permission/method/format/chunk')
    need(r.get('device') in ('cpu','cuda:0') and required_sources()<=set(r.get('source_hashes',{})),'Exact sources/device required')
    acceptance=ROOT/'CALIBRATION_PARITY_SOURCE_ACCEPTANCE_003.json';need(r.get('review_receipts',{}).get(str(acceptance))==sha(acceptance) and read(acceptance).get('passed') is True,'Independent qualifier source acceptance required')
    need(all(read(acceptance)['source_hashes'].get(p)==r['source_hashes'][p] for p in required_sources()),'Reviewed qualifier dependencies differ')
    driver_review=ROOT/'CALIBRATION_DRIVER_SOURCE_ACCEPTANCE_003.json'
    need(r.get('review_receipts',{}).get(str(driver_review))==sha(driver_review) and read(driver_review).get('passed') is True,'Accepted actual caller source required')
    bindings={}
    for group in ('source_hashes','input_hashes','review_receipts'):
        for p,h in r.get(group,{}).items():need(Path(p).is_absolute() and (p not in bindings or bindings[p]==h),'Absolute consistent release binding');bindings[p]=h
    need(r.get('profile_receipt') in bindings and r.get('bank_audit_receipt') in bindings,'Profile and actual bank audit must be bound')
    need(all(str(p) in bindings for p in d.mandatory_models()),'Allnine exact model payloads bound')
    profile=read(r['profile_receipt']);need(profile.get('complete') is True and profile.get('planning_passed') is True and profile.get('method_sha256')==METHOD_SHA and profile.get('cache_manifest_sha256')==CACHE_SHA and profile.get('device')==r['device'],'Completed accepted matching profile required')
    for p in bindings:
        target=Path(p)
        if target.suffix.lower() in ('.npy','.npz'):
            need(target.is_relative_to(d.CACHE.parent) or target.is_relative_to(d.BANK) or target.parent==d.METADATA.parent and target.name.endswith('.train.npy'),'No calibration/test numerical input permission')
    return r,bindings

class Guard:
    def __init__(self,out,resources,budget):self.out=out;self.resources=resources;self.budget=budget;self.started=time.monotonic();self.last=-1e99
    def check(self,reserve=0,force=False):
        need(type(reserve) is int and reserve>=0 and time.monotonic()-self.started<=7200,'Qualification reservation/deadline')
        self.resources(EXPERIMENT)
        if force or reserve or time.monotonic()-self.last>5:
            self.budget(EXPERIMENT,planned_extra_bytes=reserve);used=sum(p.stat().st_size for p in self.out.rglob('*') if p.is_file()) if self.out.exists() else 0
            need(used+reserve<=LIMIT,'Whole parity attempt32MiB limit');self.last=time.monotonic()

def load_pack(p):
    import numpy as np
    with np.load(p,allow_pickle=False) as a:return {k:a[k] for k in a.files}

def prior(out,name,binding,process_live):
    path=out/name;receipt=read(path/'COMPLETE.json')
    need(receipt.get('complete') is True and receipt.get('stage')==name and receipt.get('binding')==binding,'Previous phase identity')
    need(type(receipt.get('pid')) is int and receipt['pid']!=os.getpid() and not process_live(receipt['pid']),'Fresh process predecessor required')
    need({str(p.relative_to(path)) for p in path.rglob('*') if p.is_file() and p!=path/'COMPLETE.json'}==set(receipt['files']),'Previous phase complete artifact set')
    for name,h in receipt['files'].items():need(not Path(name).is_absolute() and '..' not in Path(name).parts and sha(path/name)==h,'Predecessor phase artifact hash')
    return receipt

def execute(args):
    out=Path(args.out);rp=Path(args.review);stage=args.stage
    need(stage in STAGES and out.is_absolute() and out.resolve()==out and out.parent==EXPERIMENT and re.fullmatch('calibration-parity-attempt-[0-9]+',out.name),'Canonical fresh qualification attempt')
    need(rp.is_absolute() and rp.resolve()==rp,'Canonical qualification release')
    release,bindings=verify_release(rp,stage);release_sha=sha(rp);binding=digest(dict(release=release_sha,bindings=bindings,rows=PREFIX,split=SPLIT,batch=512))
    from run_owned_audit import numerical_lease,resources,process_live
    from resource_budget_003 import check_budget
    def owner_free():need(read(ROOT/'EXPERIMENT_LEDGER.json').get('owned_serial_queue') is None,'Serial owner blocks direct qualification')
    owner_free()
    with numerical_lease(ROOT,'003-calibration-parity-'+stage,out=out):
        guard=Guard(out,resources,check_budget);guard.check(force=True);owner_free();directory=out/stage
        need(not directory.exists(),'Never overwrite completed/failed qualification phase')
        for p,h in bindings.items():need(sha(p,guard.check)==h,'Released source/input changed')
        import evaluate_calibration_003 as driver
        sources=fitting_sources(release,driver,guard.check)
        if not out.exists():need(stage=='whole','Whole initializes attempt');out.mkdir()
        owner=dict(release=str(rp),release_sha256=release_sha,binding=binding)
        if stage=='whole':need(not (out/'OWNER.json').exists(),'Never adopt existing attempt')
        else:need(read(out/'OWNER.json')==owner,'Same immutable release required')
        directory.mkdir()
        def json_write(p,x):
            data=(json.dumps(x,indent=2,allow_nan=False)+'\n').encode();guard.check(len(data),True)
            with p.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        def pack_write(p,x):
            import numpy as np
            guard.check(int(sum(v.nbytes for v in x.values())+len(x)*2048+4096),True)
            with p.open('xb') as f:np.savez(f,**x);f.flush();os.fsync(f.fileno())
        if stage=='whole':json_write(out/'OWNER.json',owner)
        predecessors={}
        try:
            for name in STAGES[:STAGES.index(stage)]:predecessors[name]=prior(out,name,binding,process_live)
            json_write(directory/'FROZEN.json',dict(owner=owner,stage=stage,predecessors={n:sha(out/n/'COMPLETE.json',guard.check) for n in predecessors},bindings=bindings))
            summaries=[];evidence=None
            if stage!='compare':
                import numpy as np
                dataset,models,A_norm,B_norm=driver.context(release,guard,process_live)
                kernel=lambda p:driver.score_batch(p,dataset,models,A_norm,B_norm,guard.check)
                for row,path in sources:
                    guard.check(force=True);frames=np.load(path,mmap_mode='r',allow_pickle=False)
                    need(len(frames)==row['rows'] and np.all(frames['label'][:PREFIX]==0),'Exact full source shape/benign prefix')
                    lo,hi=(0,PREFIX) if stage=='whole' else (0,SPLIT) if stage=='head' else (SPLIT,PREFIX)
                    name=row['capture'];boundary=None
                    if stage=='tail':boundary=(read(out/'head'/(name+'-STATE.json')),load_pack(out/'head'/(name+'-STATE.npz')))
                    tick=time.monotonic();f,w,(meta,state)=run_segment(frames,dataset.vocab,name,lo,hi,kernel,boundary,guard.check)
                    pack_write(directory/(name+'-FRAME.npz'),f);pack_write(directory/(name+'-WINDOW.npz'),w);pack_write(directory/(name+'-STATE.npz'),state);json_write(directory/(name+'-STATE.json'),meta)
                    need(sum(v.nbytes for v in f.values())+sum(v.nbytes for v in w.values())+sum(v.nbytes for v in state.values())<=2*1024**3,'Working parity array bound')
                    summaries.append(dict(capture=name,start=lo,stop=hi,frames=hi-lo,windows=len(w['start']),source_to_score_seconds=time.monotonic()-tick,process_memory=process_memory()));del frames,f,w,state
            else:
                import numpy as np
                for row,path in sources:
                    guard.check();name=row['capture'];whole=out/'whole';head=out/'head';tail=out/'tail'
                    f=load_pack(whole/(name+'-FRAME.npz'));left=load_pack(head/(name+'-FRAME.npz'));right=load_pack(tail/(name+'-FRAME.npz'));joined={k:np.concatenate((left[k],right[k])) for k in left};exact_arrays(f,joined,'Frame')
                    need(np.array_equal(f['source_row'],np.arange(PREFIX,dtype=np.int64)) and np.all(f['label']==0),'Exact4096benign source rows')
                    w=load_pack(whole/(name+'-WINDOW.npz'));a=load_pack(head/(name+'-WINDOW.npz'));b=load_pack(tail/(name+'-WINDOW.npz'));exact_arrays(w,{k:np.concatenate((a[k],b[k])) for k in a},'Split windows');exact_arrays(w,independent_windows(f),'Independent windows/traces')
                    need(read(whole/(name+'-STATE.json'))==read(tail/(name+'-STATE.json')),'Final typed metadata differs');exact_arrays(load_pack(whole/(name+'-STATE.npz')),load_pack(tail/(name+'-STATE.npz')),'Final boundary')
                    summaries.append(dict(capture=name,frames=PREFIX,windows=len(w['start']),all_exact=True))
                refs=[driver.CACHE,driver.A_PRETEST,driver.BANK/'FROZEN.json',driver.BANK/'BANK.json',driver.BANK/'REFERENCE.json',driver.BANK/'NORMALIZERS.json']+[driver.OLD/'references'/f'seed-{seed}'/n for seed in driver.SEEDS for n in ('NORMALIZERS.json','REFERENCE.json')]
                refs.append(Path(release['bank_audit_receipt']))
                evidence=dict(schema='calibration003-fitting-parity-result-v1',scope='ACTUAL_FITTING_ONLY_PARITY',passed=True,independent_actual_acceptance=False,method_sha256=METHOD_SHA,format_sha256=FORMAT_SHA,cache_manifest_sha256=CACHE_SHA,device=release['device'],chunk_rows=92672,protocol=dict(fitting_only=True,batch_rows=512,source_rows=PREFIX,split_rows=SPLIT,captures=7),source_hashes={p:release['source_hashes'][p] for p in required_sources()},model_hashes={str(p):bindings[str(p)] for p in driver.mandatory_models()},reference_hashes={str(p):bindings[str(p)] for p in refs},input_hashes=release['input_hashes'],qualification_release_path=str(rp),qualification_release_sha256=release_sha,binding=binding,captures=summaries,frame_scores_exact=True,frame_support_exact=True,window_arrays_exact=True,boundary_state_exact=True,window_traces_exact=True,fresh_process_resume_exact=True,source_to_score_resource_passed=True,actual_acceptance_still_required=True)
                json_write(directory/'COMPARISON.json',dict(captures=summaries,all_exact=True,scope='Independent original-lattice/tie/gap/window and exact split-state comparison'))
            for p,h in bindings.items():need(sha(p,guard.check)==h,'Input changed during phase')
            need(sha(rp,guard.check)==release_sha,'Immutable root release changed');owner_free();guard.check(force=True)
            files={str(p.relative_to(directory)):sha(p,guard.check) for p in directory.rglob('*') if p.is_file()}
            json_write(directory/'COMPLETE.json',dict(complete=True,stage=stage,pid=os.getpid(),binding=binding,files=files,captures=summaries,wall_seconds=time.monotonic()-guard.started,scope='Fitting-only parity; no cutoffs/calibration/test/accuracy or independent actual acceptance'))
            if evidence is not None:
                evidence['stage_receipts']={str(out/n/'COMPLETE.json'):sha(out/n/'COMPLETE.json',guard.check) for n in STAGES}
                evidence['actual_stage_identities']={n:{k:read(out/n/'COMPLETE.json')[k] for k in ('stage','pid','binding')} for n in STAGES}
                need(len({v['pid'] for v in evidence['actual_stage_identities'].values()})==4,'All four stages require distinct actual processes')
                json_write(out/'PARITY_RESULT.json',evidence)
        except BaseException as e:
            try:json_write(directory/'FAILURE.json',dict(complete=False,error=repr(e),preserve_attempt=True))
            except BaseException:pass
            raise

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=STAGES,required=True);p.add_argument('--out',required=True);p.add_argument('--review',required=True);execute(p.parse_args())
