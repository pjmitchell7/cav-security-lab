"""Independent artifact-only003 calibration lattice/trace/cutoff audit.
Stdlib import; future owned execution reads only original TWO benign cal captures.
No neural query/model replay, fitting, test data or attack metrics.
"""
import os
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_k]='2'
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import time

ROOT=Path(__file__).resolve().parents[2]/'outputs/detector-engineering/autonomous'
EXPERIMENT=ROOT/'experiments/003-elementary-conditional-evidence'
CAL=EXPERIMENT/'calibration-v1'
OLD=ROOT/'experiments/002-change-and-conditional-evidence'
CACHE=OLD/'preparation/PREPARATION.json'
METHOD=ROOT/'EXPERIMENT_BRIEF_003_EFFECTIVE.json'
METHOD_SHA='f2943d0868a18de0e78f13cff93c5f5a18f9778875e5ba6afd0ef4ec5d5e4490'
FORMAT_SHA='1e7886915d3a0c1e291789b8933c9472c6397a7a369bf5168e2982b313cca349'
CACHE_SHA='fdc12e9d6b5046a8340fafcc2851d2562b1abf248452b57bba2defb867e38884'
A_PRETEST=OLD/'evaluation-chunked-v1/PRETEST_FEASIBILITY.json'
A_SHA='cd91a5794ecebd089ef6f72a22791bf1082ce7a32a54f20e2018d6e878f10dd5'
ALLOCATION=ROOT/'experiments/001-decoded-causal-context/evaluation-v5/FROZEN.json'
ALLOCATION_SHA='e7a9f86efcc58105f8a6081038f23cc8802fc7d7f8f78efd25b190c25dbddc26'
METADATA=Path('C:/Users/mitch/Documents/cav-security-lab/data/processed/road-capture-v1/metadata.json')
SEEDS=(42,43,44)
NAMES=('A','P0S1full','P0S1metadata','P1S0full','P1S0metadata','P1S1full','P1S1metadata')
B_COLS=tuple(i for i in range(21) if i%7)
CHUNK=92672
OVERHEAD=128*1024
LIMIT=32*1024**2
np=None

def need(x,message):
    if not x:raise ValueError(message)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p,guard=lambda:None):
    h=hashlib.sha256();guard()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b);guard()
    return h.hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def load_numpy():
    global np
    if np is None:import numpy;np=numpy
def equal(a,b,where):
    need(a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes(),where+' exact dtype/shape/value')
def same(a,b,where='summary'):
    need(type(a) is type(b),where+' type')
    if isinstance(b,dict):
        need(set(a)==set(b),where+' keys')
        for k in b:same(a[k],b[k],where+'/'+str(k))
    elif isinstance(b,list):
        need(len(a)==len(b),where+' count')
        for i,(x,y) in enumerate(zip(a,b)):same(x,y,where+'/'+str(i))
    else:need(a==b,where+' exact value')

def npy(path,dtype,shape,guard=lambda:None):
    guard();path=Path(path);need(path.resolve()==path and path.is_file() and not path.is_symlink(),'Canonical array path')
    with path.open('rb') as f:
        version=np.lib.format.read_magic(f);need(version in ((1,0),(2,0)),'NPY version')
        sh,fort,dt=(np.lib.format.read_array_header_1_0(f) if version==(1,0) else np.lib.format.read_array_header_2_0(f));header=f.tell()
    need(sh==shape and dt==np.dtype(dtype) and not dt.hasobject and not fort and header<=256 and path.stat().st_size==header+math.prod(shape)*dt.itemsize,'Array exact typed header/extent')
    return np.load(path,mmap_mode='r',allow_pickle=False)
def pack(path):
    import zipfile
    with zipfile.ZipFile(path) as archive:
        members=archive.infolist();need(len(members)<=64 and len({v.filename for v in members})==len(members) and sum(v.file_size for v in members)<=4*1024**2,'Bounded uncompressed typed NPZ members')
        for member in members:
            need(Path(member.filename).name==member.filename and member.filename.endswith('.npy'),'Canonical NPZ array member')
            with archive.open(member) as f:
                version=np.lib.format.read_magic(f);need(version in ((1,0),(2,0)),'NPZ NPY version')
                shape,fort,dtype=(np.lib.format.read_array_header_1_0(f) if version==(1,0) else np.lib.format.read_array_header_2_0(f));header=f.tell()
            need(not dtype.hasobject and not fort and header<=256 and header+math.prod(shape)*dtype.itemsize==member.file_size,'NPZ header/physical member extent')
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}

def window_schema(n):
    return dict(score=(np.float32,(n,21)),core_warning=(np.bool_,(n,3)),B_no_evidence=(np.bool_,(n,18)),B_partial_no_evidence=(np.bool_,(n,18)),start=(np.int64,(n,)),end=(np.int64,(n,)),valid=(np.bool_,(n,)),continuity=(np.int64,(n,)),label=(np.bool_,(n,)),trace_source_row=(np.int64,(n,18)),trace_field_code=(np.uint16,(n,18)),trace_physical_bit=(np.int8,(n,18)))
def typed_windows(w,starts):
    schema=window_schema(len(starts));need(set(w)==set(schema),'Window keys')
    for k,(dtype,shape) in schema.items():need(w[k].dtype==np.dtype(dtype) and w[k].shape==shape,'Window typed '+k)
    equal(w['start'],starts,'Start');equal(w['end'],starts+63,'End')
    need(sum(x.nbytes for x in w.values())==len(starts)*347,'347byte window payload')

def oracle_windows(score,warning,none,timestamp,labels,starts):
    """Independent max/support/label/continuity oracle, bounded vector batches."""
    need(score.dtype==np.float32 and score.shape==(len(timestamp),21) and np.isfinite(score).all() and np.all(score>=0),'All21 finite nonnegative float32 frames')
    need(warning.dtype==np.bool_ and warning.shape==(len(timestamp),3) and none.dtype==np.bool_ and none.shape==(len(timestamp),18),'Frame support types')
    need(timestamp.dtype==np.float64 and np.isfinite(timestamp).all() and np.all(np.diff(timestamp)>=0),'Original ordered finite times')
    need(np.all(score[:,B_COLS][none]==0),'Absent B score identity')
    run=np.cumsum(np.r_[False,np.diff(timestamp)>1],dtype=np.int64);parts=[]
    for lo in range(0,len(starts),2048):
        s=starts[lo:lo+2048];rows=s[:,None]+np.arange(64);e=s+63
        parts.append(dict(score=score[rows].max(1),core_warning=warning[rows].any(1),B_no_evidence=none[rows].all(1),B_partial_no_evidence=none[rows].any(1),valid=run[s]==run[e],continuity=run[e],label=(labels[rows]>0).any(1)))
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}

def check_traces(w,score,none,ids,dlcs,specs,qualification,guard=lambda:None):
    """Verify earliest AVAILABLE winning frame and native membership, not query tie."""
    for wi,(lo,hi) in enumerate(zip(w['start'],w['end'])):
        if wi%512==0:guard()
        for path,col in enumerate(B_COLS):
            src=int(w['trace_source_row'][wi,path]);field=int(w['trace_field_code'][wi,path]);bit=int(w['trace_physical_bit'][wi,path])
            active=np.flatnonzero(~none[int(lo):int(hi)+1,path])+lo
            if not len(active):
                need(src==-1 and field==65535 and bit==-1 and w['score'][wi,col]==0,'Canonical absent trace');continue
            values=score[active,col];maximum=values.max();earliest=int(active[np.flatnonzero(values==maximum)[0]])
            need(src==earliest and float(w['score'][wi,col])==float(maximum),'Earliest available max trace source')
            need(1<=field<=len(specs),'Native field code');spec=specs[field-1]
            need(spec['global_index']==field-1 and spec['can_id']==int(ids[src]) and qualification[str(field-1)]['qualified'] is True and int(dlcs[src]) in spec['task_dlcs'],'Trace fitting field/ID/DLC qualification')
            need(all(p<8*int(dlcs[src]) for p in spec['positions_lsb']),'Trace target physically present')
            need(bit==-1 if col%7 in (3,4) else bit in spec['positions_lsb'],'S0/S1 physical target bit membership')

def exact_cut(values):
    need(values.ndim==1 and len(values)>0 and np.isfinite(values).all(),'Finite full valid cutoff population')
    ordered=np.sort(values);return float(ordered[((len(ordered)-1)*199+199)//200])

def cut_summary(score,warning,none,partial,A_cutoffs):
    need(score.dtype==np.float32 and score.shape[1]==21 and warning.shape==(len(score),3) and none.shape==partial.shape==(len(score),18),'Complete valid calibration arrays')
    need(np.isfinite(score).all() and np.all(score>=0),'Finite calibration scores')
    need(warning.dtype==none.dtype==partial.dtype==np.bool_ and np.all(partial|~none) and np.all(score[:,B_COLS][none]==0),'Boolean support/no-evidence identities')
    result={}
    for si,seed in enumerate(SEEDS):
        cuts=[float(A_cutoffs[str(seed)])]+[exact_cut(score[:,si*7+j]) for j in range(1,7)]
        need(all(math.isfinite(v) and v>=0 for v in cuts),'Finite nonnegative inherited/new cutoffs')
        forced=warning[:,si];stats=[(score[:,si*7]>cuts[0])&~forced]+[score[:,si*7+j]>cuts[j] for j in range(1,7)]
        channels={}
        for j,name in enumerate(NAMES):
            channels[name]=dict(cutoff=cuts[j],ties=int((score[:,si*7+j]==cuts[j]).sum()),statistical=int(stats[j].sum()))
            if j:channels[name].update(no_evidence=int(none[:,si*6+j-1].sum()),partial_no_evidence=int(partial[:,si*6+j-1].sum()))
        arms={}
        for j in range(1,7):
            statistical=stats[0]|stats[j];union=statistical|forced
            arms[NAMES[j]]=dict(windows=len(score),A_statistical=int(stats[0].sum()),B_statistical=int(stats[j].sum()),statistical=int(statistical.sum()),forced=int(forced.sum()),union=int(union.sum()),overlap=int((statistical&forced).sum()),A_B_statistical_overlap=int((stats[0]&stats[j]).sum()),A_cutoff_ties=int((score[:,si*7]==cuts[0]).sum()),B_cutoff_ties=int((score[:,si*7+j]==cuts[j]).sum()),B_no_evidence=int(none[:,si*6+j-1].sum()),B_partial_no_evidence=int(partial[:,si*6+j-1].sum()),empirical_union_fraction=float(union.mean()),empirical_union_at_most_one_percent=bool(union.mean()<=.01))
        result[str(seed)]=dict(windows=len(score),A_forced=int(forced.sum()),channels=channels,arms=arms)
    return result

def finalizer_contract(summary):
    names={'P0S1full':'P0S1_full','P0S1metadata':'P0S1_metadata','P1S0full':'P1S0_full','P1S0metadata':'P1S0_metadata','P1S1full':'P1S1_full','P1S1metadata':'P1S1_metadata'}
    cuts={};counts={}
    for seed,v in summary.items():
        cuts[seed]={'A':v['channels']['A']['cutoff']};counts[seed]={}
        for name,key in names.items():cuts[seed][key]=v['channels'][name]['cutoff'];counts[seed][key]=v['arms'][name]
    n=next(iter(summary.values()))['windows']
    return dict(cutoffs=cuts,counts=counts,windows=n,quantile=dict(numerator=199,denominator=200,method='higher',rank_zero_based=math.ceil((n-1)*199/200)),comparison='strict_greater')

def inherited_acceptance(value):
    need(value.get('schema')=='independent-calibration-pretest-actual-acceptance-002-v1' and value.get('passed') is True and value.get('complete') is True and value.get('scientific_pretest_passed') is False and value.get('pretest_sha256')==A_SHA,'Exact complete independent FAILED002 pretest acceptance')

def root_inventory(root,release,guard):
    need(all((root/n).exists() for n in ('OWNER.json','FROZEN.json','captures')),'Required calibration root entries')
    for entry in root.iterdir():
        need(entry.resolve()==entry and not entry.is_symlink(),'Canonical root calibration entry')
        if entry.name=='captures':need(entry.is_dir(),'Captures directory');continue
        if entry.name in ('OWNER.json','FROZEN.json'):need(entry.is_file(),'Root metadata regular files');continue
        files=[entry] if entry.is_file() else [p for p in entry.rglob('*') if p.is_file()]
        need(files,'Unlisted empty top-level calibration directory')
        for p in files:need(p.resolve()==p and release.get('preserved_partial_hashes',{}).get(str(p))==release['input_hashes'].get(str(p))==sha(p,guard),'Unlisted root artifact must be explicitly preserved/root-bound')
    need(sum(p.stat().st_size for p in root.iterdir() if p.is_file())<=1024**2,'1MiB calibration root metadata allocation')

def merged_maps(value):
    result={}
    for group in ('source_hashes','input_hashes','review_receipts'):
        need(type(value.get(group)) is dict,'Complete transitive binding maps')
        for p,h in value[group].items():
            path=Path(p);need(path.is_absolute() and path.resolve()==path and (p not in result or result[p]==h),'Canonical conflict-free transitive bindings');result[p]=h
    return result

def finalizer_sources():
    names=('finalize_calibration_003.py','test_finalize_calibration_003.py','evaluate_calibration_003.py','test_evaluate_calibration_003.py','chunked_state_003.py','window_trace_003.py','chunked_state_002.py','bank_003.py','reference_bank_003.py','features_002.py','native_fields_002.py','decoder.py','network_002.py','network_003.py','inference_003.py','scoring_002.py','scoring_003.py','run_owned_audit.py','resource_budget_003.py')
    return {str(Path(__file__).with_name(n).resolve()) for n in names}

def finalizer_provenance(ff,fr,release,guard):
    """Independent exact accepted finalizer source and transitive phase closure."""
    rootmap=merged_maps(release);transitive=merged_maps(fr);same(ff['bindings'],transitive,'Finalizer exact source/input maps')
    need(fr.get('passed') is True and fr.get('approved_phases')==['003-calibration-finalize'] and fr.get('method_sha256')==METHOD_SHA and fr.get('format_sha256')==FORMAT_SHA and fr.get('cache_manifest_sha256')==CACHE_SHA,'Exact finalizer phase/method/cache/format')
    phase_path=Path(release['calibration_release']);phase=read(phase_path)
    need(fr.get('device')==phase.get('device') and fr.get('device') in ('cpu','cuda:0'),'Finalizer exact original device context')
    acceptance=ROOT/'CALIBRATION_FINALIZER_SOURCE_ACCEPTANCE_003.json';accepted=read(acceptance)
    need(accepted.get('schema')=='can-calibration-finalizer-source-acceptance-003-v1' and accepted.get('passed') is True and type(accepted.get('source_hashes')) is dict,'Canonical independent finalizer SOURCE acceptance')
    need(fr['review_receipts'].get(str(acceptance))==rootmap.get(str(acceptance))==sha(acceptance,guard),'Finalizer exact source acceptance hash')
    need(finalizer_sources()<=set(accepted['source_hashes']) and finalizer_sources()<=set(fr['source_hashes']),'All19 finalizer/test/dependency identities mandatory')
    for p,h in accepted['source_hashes'].items():need(fr['source_hashes'].get(p)==rootmap.get(p)==h==sha(p,guard),'Accepted current finalizer dependency source mismatch')
    for p,h in transitive.items():need(rootmap.get(p)==h==sha(p,guard),'Every transitive finalizer input/source/review must match audit root')
    terminal_path=Path(fr['calibration_terminal_receipt']);need(transitive.get(str(terminal_path))==sha(terminal_path,guard),'Original finalizer terminal context bound');t=read(terminal_path)
    need(t.get('schema')=='calibration003-root-terminal-v1' and t.get('complete') is True and t.get('verified_dead') is True and t.get('calibration_directory')==str(CAL) and t.get('calibration_release_path')==str(phase_path) and t.get('calibration_release_sha256')==transitive.get(str(phase_path))==rootmap.get(str(phase_path))==sha(phase_path,guard),'Original finalizer exact calibration context')
    need(type(t.get('worker_pids')) is list and len(t['worker_pids'])>0 and all(type(p) is int and p in release['terminal_workers'] for p in t['worker_pids']),'Finalizer prior workers explicitly terminal-bound')
    need(all(p in fr['input_hashes'] for p in (str(CAL/'OWNER.json'),str(CAL/'FROZEN.json'),str(ROOT/'CALIBRATION_PRETEST_ACTUAL_ACCEPTANCE_002.json'))),'Mandatory original finalizer context inputs')
    return transitive

def boundary_schema(meta,state,ordinal,vocab,capture):
    count=min(63,ordinal);k=len(vocab)+1
    fields=dict(causal_vocab=(np.int64,(len(vocab),)),causal_capture_identity=(np.asarray(capture).dtype,()),causal_payload=(np.uint8,(k,2,8)),causal_dlc=(np.uint8,(k,2)),causal_timestamp=(np.float64,(k,2)),causal_ref=(np.int64,(k,2)),causal_has_last_bus=(np.bool_,()),causal_last_bus=(np.float64,()),causal_next_row=(np.int64,()),causal_unknown_frames=(np.int64,()),tail_score=(np.float32,(count,21)),tail_core_warning=(np.bool_,(count,3)),tail_B_no_evidence=(np.bool_,(count,18)),tail_timestamp=(np.float64,(count,)),tail_label=(np.bool_,(count,)),tail_run=(np.int64,(count,)),tail_source_row=(np.int64,(count,)),trace_score=(np.float32,(count,18)),trace_field_code=(np.uint16,(count,18)),trace_physical_bit=(np.int8,(count,18)))
    need(set(state)==set(fields),'Exact complete typed boundary keys')
    for name,(dtype,shape) in fields.items():need(state[name].dtype==np.dtype(dtype) and state[name].shape==shape,'Boundary exact dtype/shape '+name)
    need(set(meta)=={'schema','phase','next_row','trace_paths','continuity'} and meta['schema']=='can003-boundary-v1' and meta['phase']=='cal' and type(meta['next_row']) is int and meta['next_row']==ordinal and type(meta['trace_paths']) is int and meta['trace_paths']==18 and type(meta['continuity']) is int,'Exact boundary scalar metadata')
    equal(state['causal_vocab'],np.asarray(vocab,np.int64),'Boundary vocabulary');need(str(state['causal_capture_identity'])==capture and int(state['causal_next_row'])==ordinal,'Boundary capture/ordinal')

def audit_boundaries(chunks,raw,vocab,capture,score,warning,none,specs,qualification,guard):
    """Raw-source checkpoint oracle; grouped positions built once, no forward pass."""
    need(raw['payload'].dtype==np.uint8 and raw['payload'].shape==(len(raw),8) and raw['dlc'].dtype==np.uint8 and np.all(raw['dlc']<=8),'Original raw payload/DLC schema')
    ids=raw['can_id'];times=raw['timestamp'];positions={int(ident):np.flatnonzero(ids==ident) for ident in vocab}
    gaps=np.flatnonzero(np.diff(times)>1)+1;run=np.cumsum(np.r_[False,np.diff(times)>1],dtype=np.int64)
    unknown_prefix=np.r_[0,np.cumsum(~np.isin(ids,vocab),dtype=np.int64)]
    for directory,start,stop,_,_ in chunks:
        for role,ordinal in (('BEFORE',start),('AFTER',stop)):
            guard();meta=read(directory/(role+'.json'));state=pack(directory/(role+'.npz'));boundary_schema(meta,state,ordinal,vocab,capture)
            k=len(vocab)+1;expected=dict(payload=np.zeros((k,2,8),np.uint8),dlc=np.zeros((k,2),np.uint8),timestamp=np.zeros((k,2),np.float64),ref=np.full((k,2),-1,np.int64))
            cut=int(gaps[np.searchsorted(gaps,ordinal,side='left')-1]) if np.searchsorted(gaps,ordinal,side='left') else 0
            for code,ident in enumerate(vocab,1):
                p=positions[int(ident)];at=np.searchsorted(p,ordinal,side='left');prior=p[max(0,at-2):at][::-1];prior=prior[prior>=cut]
                for slot,index in enumerate(prior):
                    expected['ref'][code,slot]=index
                    for key in ('payload','dlc','timestamp'):expected[key][code,slot]=raw[key][index]
            for key,value in expected.items():equal(state['causal_'+key],value,'Raw original causal '+key)
            need(bool(state['causal_has_last_bus'])==(ordinal>0) and float(state['causal_last_bus'])==(float(times[ordinal-1]) if ordinal else 0.) and int(state['causal_unknown_frames'])==int(unknown_prefix[ordinal]),'Raw causal bus/unknown count')
            lo=max(0,ordinal-63);tail=dict(score=score[lo:ordinal],core_warning=warning[lo:ordinal],B_no_evidence=none[lo:ordinal],timestamp=np.asarray(times[lo:ordinal]),label=np.asarray(raw['label'][lo:ordinal]>0,bool),run=run[lo:ordinal],source_row=np.arange(lo,ordinal,dtype=np.int64))
            for key,value in tail.items():equal(state['tail_'+key],value,'Original exact63tail '+key)
            need(meta['continuity']==(int(run[ordinal-1]) if ordinal else 0),'Boundary original gap continuity')
            for local,source in enumerate(range(lo,ordinal)):
                for path,col in enumerate(B_COLS):
                    field=int(state['trace_field_code'][local,path]);bit=int(state['trace_physical_bit'][local,path]);value=float(state['trace_score'][local,path])
                    if none[source,path]:need(field==65535 and bit==-1 and value==0,'Tail canonical absent trace')
                    else:
                        need(1<=field<=len(specs) and value==float(score[source,col]),'Tail available score/field')
                        spec=specs[field-1];need(spec['can_id']==int(ids[source]) and qualification[str(field-1)]['qualified'] is True and int(raw['dlc'][source]) in spec['task_dlcs'] and all(p<8*int(raw['dlc'][source]) for p in spec['positions_lsb']) and (bit==-1 if col%7 in (3,4) else bit in spec['positions_lsb']),'Tail native target membership')

def committed_chunks(root,row,binding,guard,vocab=None):
    count=(row['rows']+CHUNK-1)//CHUNK;entries=[];previous=None;expected=set()
    capture_root=root/'captures'/row['capture'];need(capture_root.is_dir() and {p.name for p in capture_root.iterdir()}=={f'chunk-{i:04d}' for i in range(count)},'Exact original chunk namespace')
    for chunk in range(count):
        guard();parent=root/'captures'/row['capture']/f'chunk-{chunk:04d}'
        need(all(p.is_dir() and p.resolve()==p and re.fullmatch('attempt-[0-9]+',p.name) for p in parent.iterdir()),'Canonical attempt namespaces only')
        found=list(parent.glob('attempt-*/COMPLETE.json'));need(len(found)==1,'Exactly one complete attempt per original chunk')
        path=found[0];need(path.resolve()==path and re.fullmatch('attempt-[0-9]+',path.parent.name),'Canonical committed chunk')
        r=read(path);start=chunk*CHUNK;stop=min(row['rows'],start+CHUNK)
        want=dict(schema='can003-calibration-chunk-v1',complete=True,capture=row['capture'],chunk=chunk,start_row=start,stop_row=stop,input_binding_sha256=binding,previous_complete_sha256=previous)
        need(all(r.get(k)==v for k,v in want.items()),'Chunk source/range/freeze/hash chain')
        names={'BEFORE.json','BEFORE.npz','AFTER.json','AFTER.npz','FRAME_SCORES.npy','A_WARNING.npy','B_NO_EVIDENCE.npy','WINDOWS.npz','PROGRESS.json','THROUGHPUT.json'}
        need(set(r['files'])==names and {p.name for p in path.parent.iterdir()}==names|{'COMPLETE.json'},'Exact committed file inventory')
        for name,h in r['files'].items():need(sha(path.parent/name,guard)==h,'Chunk artifact hash')
        first=((max(0,start-63)+31)//32)*32;n=max(0,(stop-64-first)//32+1);payload=(stop-start)*105+n*347;actual=sum(p.stat().st_size for p in path.parent.iterdir())
        need(path.stat().st_size<=4096 and actual==r['actual_bytes'] and r['frame_payload_bytes']==(stop-start)*105 and r['window_payload_bytes']==n*347 and actual-payload<=OVERHEAD,'105/347payload plus128KiB chunk storage')
        if entries:
            same(read(path.parent/'BEFORE.json'),read(entries[-1][0]/'AFTER.json'),'State chain metadata')
            before=pack(path.parent/'BEFORE.npz');after=pack(entries[-1][0]/'AFTER.npz');need(set(before)==set(after),'Typed state chain keys')
            for key in before:equal(before[key],after[key],'State chain '+key)
        for role,ordinal in (('BEFORE',start),('AFTER',stop)):
            meta=read(path.parent/(role+'.json'));state=pack(path.parent/(role+'.npz'))
            need(meta.get('schema')=='can003-boundary-v1' and meta.get('phase')=='cal' and meta.get('next_row')==ordinal and meta.get('trace_paths')==18 and int(state['causal_next_row'])==ordinal and str(state['causal_capture_identity'])==row['capture'],'Typed state source identity')
            refs=state['causal_ref'];need(refs.dtype==np.int64 and np.all((refs>=-1)&(refs<ordinal)),'Strict past state references')
            if vocab is not None:equal(state['causal_vocab'],vocab,'Boundary frozen vocabulary')
            need(state['tail_source_row'].dtype==np.int64 and np.array_equal(state['tail_source_row'],np.arange(max(0,ordinal-63),ordinal,dtype=np.int64)),'Boundary exact last63 source ordinals')
        entries.append((path.parent,start,stop,first,n));expected.add(path);previous=sha(path,guard)
    actual=set((root/'captures'/row['capture']).rglob('COMPLETE.json'));need(actual==expected,'No duplicate/unlisted committed chunk')
    return entries

def audit_capture(root,row,binding,source,specs,qualification,guard,vocab=None):
    chunks=committed_chunks(root,row,binding,guard,vocab);raw=np.load(source,mmap_mode='r',allow_pickle=False)
    need(len(raw)==row['rows'] and raw.dtype.names and {'timestamp','label','can_id','dlc'}<=set(raw.dtype.names) and raw['timestamp'].dtype==np.float64 and not np.any(raw['label']),'Immutable original benign cal metadata frames')
    scores=[];warnings=[];absence=[];wins=[];hashes={}
    for directory,start,stop,first,n in chunks:
        guard();scores.append(npy(directory/'FRAME_SCORES.npy','<f4',(stop-start,21),guard));warnings.append(npy(directory/'A_WARNING.npy','?',(stop-start,3),guard));absence.append(npy(directory/'B_NO_EVIDENCE.npy','?',(stop-start,18),guard))
        w=pack(directory/'WINDOWS.npz');typed_windows(w,first+np.arange(n,dtype=np.int64)*32);wins.append(w);hashes[str(directory/'COMPLETE.json')]=sha(directory/'COMPLETE.json',guard)
    score=np.concatenate(scores);warning=np.concatenate(warnings);none=np.concatenate(absence);w={k:np.concatenate([p[k] for p in wins]) for k in wins[0]}
    starts=np.arange(0,row['rows']-63,32,dtype=np.int64);typed_windows(w,starts)
    need(score.nbytes+warning.nbytes+none.nbytes+sum(v.nbytes for v in w.values())+256*1024**2<=2*1024**3,'Full capture audit working bound')
    expected=oracle_windows(score,warning,none,raw['timestamp'],raw['label'],starts)
    for key,v in expected.items():equal(w[key],v,'Independent window '+key)
    check_traces(w,score,none,raw['can_id'],raw['dlc'],specs,qualification,guard)
    if vocab is None:vocab=pack(chunks[0][0]/'BEFORE.npz')['causal_vocab']
    audit_boundaries(chunks,raw,vocab,row['capture'],score,warning,none,specs,qualification,guard)
    return w,dict(capture=row['capture'],frames=row['rows'],geometric_windows=len(starts),valid_windows=int(w['valid'].sum()),invalid_windows=int((~w['valid']).sum()),label_positive_windows=int(w['label'].sum()),forced_A=w['core_warning'][w['valid']].sum(0).tolist(),chunks=len(chunks),chunk_receipts=hashes,worker_pids=[read(d/'PROGRESS.json').get('pid') for d,*_ in chunks])

class Guard:
    def __init__(self,out,resources,budget):self.out=out;self.resources=resources;self.budget=budget;self.start=time.monotonic();self.last=-1e99
    def check(self,reserve=0,force=False):
        need(type(reserve) is int and reserve>=0 and time.monotonic()-self.start<=7200,'Audit deadline/reservation')
        self.resources(EXPERIMENT)
        if force or reserve or time.monotonic()-self.last>5:
            self.budget(EXPERIMENT,planned_extra_bytes=reserve);size=sum(p.stat().st_size for p in self.out.rglob('*') if p.is_file()) if self.out.exists() else 0
            need(size+reserve<=LIMIT,'32MiB audit output');self.last=time.monotonic()

def audit_all(release,guard):
    frozen=read(CAL/'FROZEN.json');owner=read(CAL/'OWNER.json');need(frozen.get('schema')=='calibration003-input-freeze-v1' and frozen.get('method_sha256')==METHOD_SHA and frozen.get('format_sha256')==FORMAT_SHA and frozen.get('chunk_rows')==CHUNK,'Calibration frozen method/format/chunk')
    phase_path=Path(release['calibration_release']);need(release['input_hashes'].get(str(phase_path))==owner.get('root_release_sha256')==sha(phase_path,guard),'Original calibration phase hash')
    phase=read(phase_path);need(phase.get('passed') is True and phase.get('approved_phases')==['003-calibration-chunk'] and phase.get('method_sha256')==METHOD_SHA and phase.get('format_sha256')==FORMAT_SHA and phase.get('chunk_rows')==CHUNK,'Original calibration phase scope')
    same(owner,dict(schema='owned-calibration003-v1',experiment=str(EXPERIMENT),root_release_sha256=sha(phase_path,guard),method_sha256=METHOD_SHA,format_sha256=FORMAT_SHA),'Exact calibration owner')
    merged={}
    for group in ('source_hashes','input_hashes','review_receipts'):
        for p,h in phase[group].items():need(p not in merged or merged[p]==h,'Conflicting calibration phase maps');merged[p]=h
    same(frozen['hashes'],merged,'Exact original phase/freeze bindings')
    for seed in SEEDS:
        for folder,cp in ((OLD/'models/A'/f'seed-{seed}','model.pt'),(OLD/'models/B'/f'seed-{seed}','model.pt'),(EXPERIMENT/'models/P1'/f'seed{seed}','checkpoint.pt')):
            need(all(str(folder/n) in phase['input_hashes'] for n in (cp,'config.json','status.json')),'Allnine final model/config/status identities')
            cfg=read(folder/'config.json');st=read(folder/'status.json');channel='A' if '/models/A/' in folder.as_posix() else 'B'
            need(cfg.get('seed')==seed and cfg.get('channel')==channel and cfg.get('epochs')==20 and cfg.get('pilot_steps')==0 and cfg.get('cache_manifest_sha256')==CACHE_SHA and st.get('status')=='complete' and st.get('formal_model') is True and st.get('epoch')==20 and st.get('seed')==seed and st.get('checkpoint_sha256')==phase['input_hashes'][str(folder/cp)] and st.get('config_sha256')==phase['input_hashes'][str(folder/'config.json')],'Final model smallJSON provenance')
            need(st.get('pid') in release['terminal_workers'],'All final model workers explicitly terminal-bound')
    for p,h in merged.items():need((release.get('source_hashes',{}).get(p) or release.get('input_hashes',{}).get(p) or release.get('review_receipts',{}).get(p))==h and sha(p,guard)==h,'Exact original source/model/reference/parity lineage')
    need(sha(CACHE,guard)==CACHE_SHA and sha(ALLOCATION,guard)==ALLOCATION_SHA and sha(A_PRETEST,guard)==A_SHA,'Pinned prepared/original allocation/Afailed pretest')
    pretest=read(A_PRETEST);need(pretest.get('passed') is False,'Inherited A from failed002 only')
    a_acceptance=ROOT/'CALIBRATION_PRETEST_ACTUAL_ACCEPTANCE_002.json'
    need((release['review_receipts'].get(str(a_acceptance)) or release['input_hashes'].get(str(a_acceptance)))==sha(a_acceptance,guard),'Inherited independent failed002 acceptance root-bound');inherited_acceptance(read(a_acceptance))
    prep=read(CACHE);metadata=read(METADATA);allocation=read(ALLOCATION)['hashes']
    need(allocation.get(str(METADATA))==prep['source_hashes'].get(str(METADATA))==merged.get(str(METADATA)),'Original metadata identity')
    rows=[r for r in metadata['segments'] if r['split']=='cal'];need(len(rows)==2 and all(r['role']=='benign' for r in rows),'Exactlytwo original benign calibration captures')
    layout=read(prep['native_layout']['path'])['specs'];qualification=read(prep['qualification']['path'])
    for key in ('native_layout','qualification'):need(sha(prep[key]['path'],guard)==prep[key]['sha256'],'Pinned native descriptors/qualification')
    bank_audit=read(phase['bank_audit_receipt']);need(bank_audit.get('passed') is True and bank_audit.get('complete') is True and bank_audit.get('method_sha256')==METHOD_SHA and bank_audit.get('cache_manifest_sha256')==CACHE_SHA,'Actual bank audit lineage')
    parity=ROOT/'CALIBRATION_PARITY_ACTUAL_ACCEPTANCE_003.json';g=read(parity);need(g.get('schema')=='calibration003-fitting-parity-actual-acceptance-v1' and g.get('scope')=='ACTUAL_FITTING_ONLY_PARITY' and g.get('passed') is True and g.get('method_sha256')==METHOD_SHA and g.get('format_sha256')==FORMAT_SHA and g.get('device')==phase['device'],'Actual fitting parity, not generic source review')
    review_path=Path(g['independent_review_receipt']);result_path=Path(g['result_path']);review=read(review_path);result=read(result_path)
    need(phase['review_receipts'].get(str(review_path))==sha(review_path,guard) and phase['review_receipts'].get(str(result_path))==g['result_sha256']==sha(result_path,guard),'Exact actual parity result/review hashes')
    need(review.get('schema')=='calibration003-fitting-parity-actual-review-v1' and review.get('scope')=='ACTUAL_FITTING_ONLY_PARITY' and review.get('passed') is True and review.get('result_path')==str(result_path) and review.get('result_sha256')==g['result_sha256'],'Actual independent parity acceptance, not SOURCEONLY')
    for key in ('method_sha256','format_sha256','cache_manifest_sha256','device','chunk_rows','protocol','source_hashes','model_hashes','reference_hashes','input_hashes','qualification_release_path','qualification_release_sha256','binding','stage_receipts','actual_stage_identities','captures'):
        same(g[key],result[key],'Parity result '+key);same(g[key],review[key],'Parity actual review '+key)
    for key in ('frame_scores_exact','frame_support_exact','window_arrays_exact','boundary_state_exact','window_traces_exact','fresh_process_resume_exact','source_to_score_resource_passed'):need(g.get(key) is True and review.get(key) is True and result.get(key) is True,'Actual exact parity flags')
    need(all(phase['source_hashes'].get(p)==h for p,h in g['source_hashes'].items()),'Parity exact inference source identity')
    need(set((CAL/'captures').iterdir())=={CAL/'captures'/r['capture'] for r in rows},'No foreign calibration capture namespace')
    root_inventory(CAL,release,guard)
    nframes=sum(r['rows'] for r in rows);nwin=sum(max(0,(r['rows']-64)//32+1) for r in rows);nchunks=sum((r['rows']+CHUNK-1)//CHUNK for r in rows)
    plan=frozen['storage_plan'];need(plan['chunk_rows']==CHUNK and plan['batch_rows']==512 and plan['frame_payload_bytes']==nframes*105 and plan['window_payload_bytes']==nwin*347 and plan['chunk_overhead_bytes']==OVERHEAD and plan['chunks']==nchunks and plan['total_calibration_bound']==nframes*105+nwin*347+nchunks*OVERHEAD+1024**2 and frozen['storage_plan_sha256']==digest(plan)==phase['calibration_storage_plan_sha256'],'Independent storage allocation arithmetic')
    summaries=[];valid=[];binding=digest(frozen)
    for row in rows:
        name=Path(row['file']);need(not name.is_absolute() and len(name.parts)==1,'Canonical original cal file')
        source=(METADATA.parent/name).resolve();need(source.parent==METADATA.parent and merged.get(str(source))==allocation.get(str(source)),'Original two source digests')
        w,s=audit_capture(CAL,row,binding,source,layout,qualification,guard,np.asarray(prep['vocabulary'],np.int64));need(all(type(p) is int and p in release['terminal_workers'] for p in s['worker_pids']),'Every scoring chunk PID explicitly terminal-bound');need(all(release['input_hashes'].get(p)==h for p,h in s['chunk_receipts'].items()),'All committed chunks independently root-bound')
        committed={Path(p).parent for p in s['chunk_receipts']}
        for attempt in (CAL/'captures'/row['capture']).glob('chunk-*/attempt-*'):
            if attempt in committed:continue
            for p in attempt.rglob('*'):
                if p.is_file():need(release.get('preserved_partial_hashes',{}).get(str(p))==release['input_hashes'].get(str(p))==sha(p,guard),'Preserved partial attempts explicitly root-bound')
        summaries.append(s);valid.append({k:v[w['valid']] for k,v in w.items() if k in ('score','core_warning','B_no_evidence','B_partial_no_evidence')})
    need([s['valid_windows'] for s in summaries]==[33237,29150] and sum(s['valid_windows'] for s in summaries)==62387,'Original complete62387valid window conservation')
    joint={k:np.concatenate([v[k] for v in valid]) for k in valid[0]};need(np.all(joint['core_warning'].sum(0)==89),'89forced windows eachseed')
    cuts={str(seed):pretest['calibration'][str(seed)]['cutoffs'][0] for seed in SEEDS}
    summary=cut_summary(joint['score'],joint['core_warning'],joint['B_no_evidence'],joint['B_partial_no_evidence'],cuts)
    return summary,summaries

def execute(args):
    out=Path(args.out);rp=Path(args.review);need(out.is_absolute() and out.resolve()==out and out.parent==EXPERIMENT and re.fullmatch('calibration-audit-attempt-[0-9]+',out.name) and not out.exists(),'Fresh canonical calibration audit')
    release=read(rp);initial=sha(rp);need(release.get('passed') is True and '003-calibration-audit' in release.get('approved_phases',[]) and release.get('method_sha256')==METHOD_SHA==sha(METHOD) and release.get('format_sha256')==FORMAT_SHA,'Exact audit source phase')
    sources=[Path(__file__).resolve(),Path(__file__).with_name('test_audit_calibration_003.py').resolve(),Path(__file__).with_name('run_owned_audit.py').resolve(),Path(__file__).with_name('resource_budget_003.py').resolve()]
    acceptance=ROOT/'CALIBRATION_AUDITOR_SOURCE_ACCEPTANCE_003.json';need(release.get('review_receipts',{}).get(str(acceptance))==sha(acceptance) and read(acceptance).get('passed') is True,'Independent auditor source acceptance')
    need(all(read(acceptance)['source_hashes'].get(str(p))==release['source_hashes'].get(str(p))==sha(p) for p in sources),'Exact audited source identities')
    bindings={}
    for group in ('source_hashes','input_hashes','review_receipts'):
        for p,h in release[group].items():need(Path(p).is_absolute() and (p not in bindings or bindings[p]==h),'Absolute consistent root bindings');bindings[p]=h
    rows=[r for r in read(METADATA)['segments'] if r['split']=='cal'];allowed={(METADATA.parent/r['file']).resolve() for r in rows}
    for p in release['input_hashes']:
        path=Path(p)
        if path.suffix.lower() in ('.npy','.npz'):need(path in allowed or path.is_relative_to(CAL) or path.is_relative_to(CACHE.parent) or path.is_relative_to(EXPERIMENT/'bank-v1'),'No test/other raw numerical inputs')
    from run_owned_audit import numerical_lease,resources,process_live
    from resource_budget_003 import check_budget
    def terminal():
        need(read(ROOT/'EXPERIMENT_LEDGER.json').get('owned_serial_queue') is None,'Serial owner blocks audit')
        workers=release.get('terminal_workers');need(type(workers) is list and len(workers)>0 and all(type(p) is int and p>0 and not process_live(p) for p in workers),'All prior owners explicitly terminal')
    terminal()
    with numerical_lease(ROOT,'003-independent-calibration-audit',out=out):
        guard=Guard(out,resources,check_budget);guard.check(force=True);terminal();out.mkdir()
        def write(name,value):
            data=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode();guard.check(len(data),True)
            with (out/name).open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        try:
            for p,h in bindings.items():need(sha(p,guard.check)==h,'Root-bound source/artifact changed')
            write('FROZEN.json',dict(release_path=str(rp),release_sha256=initial,bindings=bindings));load_numpy();summary,captures=audit_all(release,guard.check)
            # Finalizer's exact public summary contract is bound separately below.
            final_path=Path(release['finalizer_result']);need(bindings.get(str(final_path))==sha(final_path,guard.check),'Finalizer actual result bound')
            need(final_path.parent.parent==EXPERIMENT and re.fullmatch('calibration-finalize-attempt-[0-9]+',final_path.parent.name) and final_path.name=='CALIBRATION_FROZEN.json','Canonical frozen finalizer result')
            final=read(final_path);need(final.get('schema')=='calibration003-benign-frozen-v1' and final.get('scope')=='BENIGN_CALIBRATION_ONLY' and final.get('complete') is True and final.get('method_sha256')==METHOD_SHA and final.get('format_sha256')==FORMAT_SHA and final.get('cache_manifest_sha256')==CACHE_SHA and final.get('test_permission') is False and final.get('candidate_accepted') is False,'Finalizer exact benign-only identity')
            for key,value in finalizer_contract(summary).items():same(final[key],value,'Independent finalizer '+key)
            same(final['captures'],[{k:s[k] for k in ('capture','valid_windows','forced_A','chunks')} for s in captures],'Finalizer capture population')
            same(final['chunk_receipts'],{p:h for s in captures for p,h in s['chunk_receipts'].items()},'Finalizer exact chunk inventory')
            need(final['calibration_directory']==str(CAL) and final['calibration_freeze_sha256']==sha(CAL/'FROZEN.json',guard.check) and final['calibration_owner_sha256']==sha(CAL/'OWNER.json',guard.check) and final['calibration_release_sha256']==sha(release['calibration_release'],guard.check),'Finalizer exact source root/phase')
            completion=final_path.with_name('COMPLETE.json');need(bindings.get(str(completion))==sha(completion,guard.check),'Finalizer COMPLETE bound');done=read(completion)
            need(done.get('schema')=='calibration003-finalization-complete-v1' and done.get('complete') is True and done.get('pid') in release['terminal_workers'] and done['files'].get(final_path.name)==sha(final_path,guard.check),'Finalizer terminal/completion result binding')
            ffreeze=final_path.with_name('FROZEN.json');need(done['files'].get('FROZEN.json')==bindings.get(str(ffreeze))==sha(ffreeze,guard.check),'Finalizer original input freeze bound');ff=read(ffreeze)
            final_release=Path(ff['release_path']);need(bindings.get(str(final_release))==ff['release_sha256']==sha(final_release,guard.check),'Original finalizer phase bound')
            fr=read(final_release);transitive=finalizer_provenance(ff,fr,release,guard.check)
            aprovenance=final['A_cutoff_provenance'];need(aprovenance.get('path')==str(A_PRETEST) and aprovenance.get('sha256')==A_SHA and aprovenance.get('scientific_pretest_passed') is False,'Finalizer inheritedA provenance')
            for p,h in bindings.items():need(sha(p,guard.check)==h,'Input changed during audit')
            for p,h in transitive.items():need(bindings.get(p)==h==sha(p,guard.check),'Transitive finalizer input changed before audit completion')
            need(sha(rp,guard.check)==initial,'Root release changed');terminal();guard.check(force=True)
            write('AUDIT.json',dict(schema='independent-calibration-artifact-003-audit-v1',passed=True,complete=True,method_sha256=METHOD_SHA,format_sha256=FORMAT_SHA,cache_manifest_sha256=CACHE_SHA,calibration=summary,captures=captures,finalizer_result=str(final_path),finalizer_result_sha256=sha(final_path,guard.check),wall_seconds=time.monotonic()-guard.start,limits=['Saved-frame independent window/source/trace membership and cutoff accounting only. Does not independently prove each neural query field/bit tie without replay; accepted source and actual fitting-only caller parity cover that declared dependency.','No neural forward/checkpoint loading/fitting, attack/test data, postcal capability witness, accuracy, representation qualification or goal completion.'],goal_complete=False))
        except BaseException as e:
            try:write('FAILURE.json',dict(passed=False,complete=False,error=repr(e),preserve_attempt=True))
            except BaseException:pass
            raise

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--review',required=True);execute(p.parse_args())
