"""003 benign calibration finalizer. No candidate acceptance or test permission."""
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_k]='2'
import argparse
import json
import math
from pathlib import Path
import re
import time
import hashlib
ROOT=Path(__file__).resolve().parents[2]/'outputs/detector-engineering/autonomous'
EXPERIMENT=ROOT/'experiments/003-elementary-conditional-evidence'
LIMIT=32*1024**2

def need(v,m):
    if not v:raise ValueError(m)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p,guard=lambda:None):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for data in iter(lambda:f.read(4*1024**2),b''):guard();h.update(data)
    guard();return h.hexdigest()
def higher(values):
    import numpy as np
    a=np.asarray(values)
    need(a.ndim==1 and len(a)>0 and np.isfinite(a).all() and (a>=0).all(),'Empty/nonfinite/negative calibration population')
    rank=((len(a)-1)*199+199)//200
    return float(np.partition(a,rank)[rank])
def burden(a,b,forced,none,partial,acut,bcut):
    import numpy as np
    n=len(a);need(n>0 and all(len(x)==n for x in (b,forced,none,partial)),'Full valid denominator required')
    astat=(a>acut)&~forced;bstat=b>bcut
    need(not (bstat&none).any(),'No-evidence score crossed cutoff')
    stat=astat|bstat;union=stat|forced
    return dict(windows=n,A_statistical=int(astat.sum()),B_statistical=int(bstat.sum()),statistical=int(stat.sum()),forced=int(forced.sum()),union=int(union.sum()),overlap=int((stat&forced).sum()),A_B_statistical_overlap=int((astat&bstat).sum()),A_cutoff_ties=int((a==acut).sum()),B_cutoff_ties=int((b==bcut).sum()),B_no_evidence=int(none.sum()),B_partial_no_evidence=int(partial.sum()),empirical_union_fraction=float(union.sum()/n),empirical_union_at_most_one_percent=bool(union.sum()/n<=.01))
def calculate(score,warning,none,partial,a_cuts):
    import numpy as np
    need(score.dtype==np.float32 and score.ndim==2 and score.shape[1]==21 and len(score)>0 and np.isfinite(score).all() and (score>=0).all(),'Full finite 21-channel scores required')
    need(warning.dtype==bool and warning.shape==(len(score),3) and none.dtype==bool and none.shape==partial.shape==(len(score),18) and partial.dtype==bool,'Support typed schema')
    need(np.all(partial|~none),'All-absent implies partial absence')
    cuts={};reports={};arms=('P0S1_full','P0S1_metadata','P1S0_full','P1S0_metadata','P1S1_full','P1S1_metadata')
    for s,seed in enumerate((42,43,44)):
        acut=a_cuts[str(seed)];need(type(acut) in (float,int) and math.isfinite(acut) and acut>=0,'Finite inherited A cutoff required')
        cuts[str(seed)]={'A':float(acut)};reports[str(seed)]={}
        for j,arm in enumerate(arms):
            col=s*7+j+1;k=s*6+j;need(np.all(score[:,col][none[:,k]]==0),'Absent B score must be zero')
            cut=higher(score[:,col]);cuts[str(seed)][arm]=cut
            reports[str(seed)][arm]=burden(score[:,s*7],score[:,col],warning[:,s],none[:,k],partial[:,k],acut,cut)
    return dict(cutoffs=cuts,counts=reports,windows=len(score),quantile=dict(numerator=199,denominator=200,method='higher',rank_zero_based=((len(score)-1)*199+199)//200),comparison='strict_greater')
def replay_windows(raw_time,raw_label,run,w,score,warning,none,base,guard=lambda:None):
    import numpy as np
    for j,left in enumerate(w['start']):
        if j%2048==0:guard()
        left=int(left);right=left+64;local=left-base
        need(0<=left and right<=len(raw_time) and 0<=local and local+64<=len(score),'Window source coverage/order differs')
        valid=bool(np.all(np.diff(raw_time[left:right])<=1.))
        need(bool(w['valid'][j])==valid and int(w['continuity'][j])==int(run[right-1]) and bool(w['label'][j])==bool(np.any(raw_label[left:right]!=0)) and not w['label'][j],'Original continuity/gap/benign labels differ')
        need(np.array_equal(w['score'][j],np.max(score[local:local+64],axis=0)) and np.array_equal(w['core_warning'][j],np.any(warning[local:local+64],axis=0)) and np.array_equal(w['B_no_evidence'][j],np.all(none[local:local+64],axis=0)) and np.array_equal(w['B_partial_no_evidence'][j],np.any(none[local:local+64],axis=0)),'Frame-to-window maxima/support differs')
        # Accepted source/parity proves field/bit attribution. Here verify each saved
        # winner is the earliest available frame attaining that persisted B maximum.
        bcols=[i for i in range(21) if i not in (0,7,14)]
        for k,col in enumerate(bcols):
            available=~none[local:local+64,k]
            if not available.any():continue
            target=float(w['score'][j,col]);eligible=available&(score[local:local+64,col]==target)
            need(eligible.any() and int(w['trace_source_row'][j,k])==left+int(np.flatnonzero(eligible)[0]),'Window winner source/tie differs')

def chunk_inventory(parent):
    need(parent.is_dir(),'Missing chunk directory')
    for p in parent.iterdir():need(p.is_dir() and p.resolve()==p and re.fullmatch('attempt-[1-9][0-9]*',p.name),'Foreign chunk attempt/file forbidden')

def audited_A_acceptance(receipt,pretest_sha):
    need(receipt.get('schema')=='independent-calibration-pretest-actual-acceptance-002-v1' and receipt.get('passed') is True and receipt.get('complete') is True and receipt.get('scientific_pretest_passed') is False and receipt.get('pretest_sha256')==pretest_sha,'Exact complete failed002 acceptance and audited cutoff digest required')

def source_inventory(source):
    need(source.is_dir() and {p.name for p in source.iterdir()}=={'OWNER.json','FROZEN.json','captures'},'Exact calibration root inventory required; preserve unlisted files for reconciliation')
    need((source/'OWNER.json').is_file() and (source/'FROZEN.json').is_file() and (source/'captures').is_dir(),'Calibration root artifact kinds differ')
    for p in [source,*source.rglob('*')]:
        need(p.resolve()==p and not p.is_symlink() and not p.is_junction() and not (getattr(p.stat(follow_symlinks=False),'st_file_attributes',0)&0x400),'Reparse/link/noncanonical calibration entries forbidden')

def preserved_partial(directory,release,guard):
    files=[p for p in directory.rglob('*') if p.is_file()]
    need(files,'Empty uncommitted attempt requires explicit operator reconciliation')
    for p in files:need(release.get('preserved_partial_hashes',{}).get(str(p))==release['input_hashes'].get(str(p))==sha(p,guard),'Uncommitted preserved file must be explicitly root bound')
    for p in directory.rglob('*'):
        if p.is_dir():need(any(f.is_relative_to(p) for f in files),'Unlisted empty partial subdirectory forbidden')

def required_sources():
    import evaluate_calibration_003 as d
    return d.required_sources()|{str(Path(__file__).resolve()),str(Path(__file__).with_name('test_finalize_calibration_003.py').resolve())}
def terminal(release,source,process_live,guard):
    path=Path(release['calibration_terminal_receipt']);need(release['input_hashes'].get(str(path))==sha(path,guard),'Terminal receipt not bound')
    t=read(path);pids=t.get('worker_pids',[])
    need(t.get('schema')=='calibration003-root-terminal-v1' and t.get('complete') is True and t.get('verified_dead') is True and t.get('calibration_directory')==str(source),'Exact terminal source identity required')
    need(type(pids) is list and len(pids)>0 and len(set(pids))==len(pids) and all(type(p) is int and p>0 and not process_live(p) for p in pids),'All owned calibration workers must be terminal')
    return t

def collect(source,release,guard,process_live):
    import numpy as np
    import evaluate_calibration_003 as d
    from chunked_state_003 import channel_layout
    t=terminal(release,source,process_live,guard.check);cp=Path(t['calibration_release_path']);ch=t['calibration_release_sha256']
    need(release['input_hashes'].get(str(cp))==ch==sha(cp,guard.check),'Original calibration phase release must be bound')
    original=read(cp);need(original.get('passed') is True and original.get('approved_phases')==['003-calibration-chunk'] and original.get('method_sha256')==d.METHOD_SHA and original.get('format_sha256')==d.FORMAT_SHA and original.get('chunk_rows')==d.MAX_ROWS,'Original calibration-only release differs')
    need(required_sources()-{str(Path(__file__).resolve()),str(Path(__file__).with_name('test_finalize_calibration_003.py').resolve())}<=set(original['source_hashes']),'Original accepted sources incomplete')
    source_inventory(source)
    frozen=read(source/'FROZEN.json');owner=read(source/'OWNER.json');binding=d.digest(frozen)
    need(owner==dict(schema='owned-calibration003-v1',experiment=str(EXPERIMENT),root_release_sha256=ch,method_sha256=d.METHOD_SHA,format_sha256=d.FORMAT_SHA),'Calibration OWNER identity differs')
    merged={}
    for group in (original['source_hashes'],original['input_hashes'],original['review_receipts']):
        for p,h in group.items():need(p not in merged or merged[p]==h,'Conflicting original bindings');merged[p]=h
    need(frozen['hashes']==merged and frozen['method_sha256']==d.METHOD_SHA and frozen['format_sha256']==d.FORMAT_SHA and frozen['chunk_rows']==d.MAX_ROWS,'Immutable calibration input freeze differs')
    for p,h in merged.items():need(release['input_hashes'].get(p)==h or release.get('source_hashes',{}).get(p)==h or release.get('review_receipts',{}).get(p)==h,'Finalizer release omitted original binding');need(sha(p,guard.check)==h,'Original source/model/reference/input changed')
    d.require_parity(original,guard.check)
    acceptance=d.ROOT/'CALIBRATION_DRIVER_SOURCE_ACCEPTANCE_003.json';accepted=read(acceptance)
    need(original['review_receipts'].get(str(acceptance))==sha(acceptance,guard.check) and accepted.get('passed') is True and all(accepted['source_hashes'].get(p)==original['source_hashes'][p] for p in d.required_sources()),'Accepted driver source receipt differs')
    audit_path=Path(original['bank_audit_receipt']);audit=read(audit_path)
    need(original['input_hashes'].get(str(audit_path))==sha(audit_path,guard.check) and audit.get('passed') is True and audit.get('complete') is True and audit.get('schema')=='independent-bank-artifact-003-audit-v1' and audit.get('format_sha256')==d.FORMAT_SHA and audit.get('cache_manifest_sha256')==d.CACHE_SHA and audit.get('bank_directory')==str(d.BANK) and audit.get('bank_sha256')==sha(d.BANK/'BANK.json',guard.check) and audit.get('reference_sha256')==sha(d.BANK/'REFERENCE.json',guard.check) and audit.get('normalizers_sha256')==sha(d.BANK/'NORMALIZERS.json',guard.check) and audit.get('method_sha256')==d.METHOD_SHA and audit.get('source_rows')==174602 and audit.get('total_queries')==693944 and audit.get('total_target_bits')==3673222,'Full fitting bank audit required')
    expected_B={str(p) for p in d.mandatory_models() if '/models/A/' not in str(p).replace('\\','/')}
    need(len(audit.get('final_model_provenance',[]))==6 and {r['checkpoint_path'] for r in audit['final_model_provenance']}==expected_B,'Audited six B model identities required')
    for record in audit['final_model_provenance']:
        for pk,hk in (('checkpoint_path','checkpoint_sha256'),('config_path','config_sha256'),('status_path','status_sha256')):need(original['input_hashes'].get(record[pk])==record[hk],'Audited bank model provenance differs')
    for checkpoint in d.mandatory_models():
        config=checkpoint.parent/'config.json';status=checkpoint.parent/'status.json'
        need(all(str(p) in original['input_hashes'] for p in (checkpoint,config,status)),'Mandatory all-nine model/config/status binding')
        cfg=read(config);st=read(status)
        need(st.get('status')=='complete' and st.get('formal_model') is True and st.get('epoch')==20 and st.get('checkpoint_sha256')==original['input_hashes'][str(checkpoint)] and st.get('config_sha256')==original['input_hashes'][str(config)] and cfg.get('epochs')==20 and cfg.get('pilot_steps')==0,'Final20epoch model provenance required')
    metadata=read(d.METADATA);rows=d.calibration_rows(metadata);allocation=read(d.ALLOCATION)['hashes'];prep=read(d.CACHE);vocab=np.asarray(prep['vocabulary'],np.int64)
    need(original['input_hashes'][str(d.METADATA)]==allocation[str(d.METADATA)]==prep['source_hashes'][str(d.METADATA)] and original['input_hashes'][str(d.ALLOCATION)]==d.ALLOCATION_SHA and original['input_hashes'][str(d.CACHE)]==d.CACHE_SHA,'Original metadata/cache/allocation identities differ')
    need(frozen['storage_plan']==d.storage_plan(metadata) and frozen['storage_plan_sha256']==original['calibration_storage_plan_sha256']==d.digest(frozen['storage_plan']),'Storage/chunk policy differs')
    need({p.name for p in (source/'captures').iterdir()}=={r['capture'] for r in rows},'Foreign/missing calibration capture')
    pieces=[];capture_counts=[];receipts={};B=list(channel_layout('cal')['B_indices'])
    for row in rows:
        guard.check(force=True);rawpath=(d.METADATA.parent/row['file']).resolve();need(original['input_hashes'].get(str(rawpath))==allocation.get(str(rawpath))==sha(rawpath,guard.check),'Original raw calibration hash differs')
        raw=np.load(rawpath,mmap_mode='r',allow_pickle=False);need(len(raw)==row['rows'] and raw.dtype.names and {'timestamp','label'}<=set(raw.dtype.names) and raw['timestamp'].dtype==np.float64,'Raw cal timestamp/label schema')
        guard.check(force=True);need(row['rows']*256<=2*1024**3,'Conservative raw replay working bound2GiB')
        need(np.isfinite(raw['timestamp']).all() and np.all(np.diff(raw['timestamp'])>=0) and not np.any(raw['label']!=0),'Finite nondecreasing benign calibration source required')
        guard.check(force=True);runs=np.r_[0,np.cumsum(np.diff(raw['timestamp'])>1.,dtype=np.int64)]
        root=source/'captures'/row['capture'];nchunks=(row['rows']+d.MAX_ROWS-1)//d.MAX_ROWS
        need({p.name for p in root.iterdir()}=={f'chunk-{i:04d}' for i in range(nchunks)},'Missing/foreign chunk geometry')
        prev=None;prior=None;tail_score=np.empty((0,21),np.float32);tail_warn=np.empty((0,3),bool);tail_none=np.empty((0,18),bool);count=0;forced=np.zeros(3,np.int64)
        for i in range(nchunks):
            guard.check();chunk_inventory(root/f'chunk-{i:04d}');directory=d.verify_complete(root/f'chunk-{i:04d}',row,i,binding,prev,vocab,guard,prior);need(directory is not None,'Missing completed chunk')
            receipt=directory/'COMPLETE.json';prev=sha(receipt,guard.check);receipts[str(receipt)]=prev;prior=directory
            for partial in directory.parent.iterdir():
                if partial==directory:continue
                preserved_partial(partial,release,guard.check)
            need(release['input_hashes'].get(str(receipt))==prev,'All selected chunk completions must be release bound')
            start,stop=d.chunk_bounds(row,i);w=d.read_npz(directory/'WINDOWS.npz');score=np.load(directory/'FRAME_SCORES.npy',mmap_mode='r',allow_pickle=False);warn=np.load(directory/'A_WARNING.npy',mmap_mode='r',allow_pickle=False);none=np.load(directory/'B_NO_EVIDENCE.npy',mmap_mode='r',allow_pickle=False)
            ss=np.concatenate((tail_score,score));aa=np.concatenate((tail_warn,warn));nn=np.concatenate((tail_none,none));base=start-len(tail_score)
            replay_windows(raw['timestamp'],raw['label'],runs,w,ss,aa,nn,base,guard.check)
            take=w['valid'];count+=int(take.sum());forced+=w['core_warning'][take].sum(0)
            pieces.append((w['score'][take],w['core_warning'][take],w['B_no_evidence'][take],w['B_partial_no_evidence'][take]));tail_score=np.array(ss[-63:]);tail_warn=np.array(aa[-63:]);tail_none=np.array(nn[-63:])
        capture_counts.append(dict(capture=row['capture'],valid_windows=count,forced_A=forced.tolist(),chunks=nchunks));del raw,runs
    need([x['valid_windows'] for x in capture_counts]==[33237,29150] and sum(x['valid_windows'] for x in capture_counts)==62387,'Fixed original valid calibration populations differ')
    arrays=[np.concatenate([p[k] for p in pieces]) for k in range(4)]
    need(np.array_equal(arrays[1].sum(0),[89,89,89]),'Original A forced warning population differs')
    pretest=read(d.A_PRETEST);need(sha(d.A_PRETEST,guard.check)==d.A_PRETEST_SHA and pretest.get('passed') is False,'A cutoffs must retain audited FAILED002 provenance')
    actual=read(d.ROOT/'CALIBRATION_PRETEST_ACTUAL_ACCEPTANCE_002.json');audited_A_acceptance(actual,d.A_PRETEST_SHA)
    cuts={str(s):pretest['calibration'][str(s)]['cutoffs'][0] for s in d.SEEDS};result=calculate(*arrays,cuts)
    return dict(schema='calibration003-benign-frozen-v1',complete=True,scope='BENIGN_CALIBRATION_ONLY',method_sha256=d.METHOD_SHA,format_sha256=d.FORMAT_SHA,cache_manifest_sha256=d.CACHE_SHA,calibration_directory=str(source),calibration_freeze_sha256=sha(source/'FROZEN.json',guard.check),calibration_owner_sha256=sha(source/'OWNER.json',guard.check),calibration_release_sha256=ch,chunk_receipts=receipts,captures=capture_counts,A_cutoff_provenance=dict(path=str(d.A_PRETEST),sha256=d.A_PRETEST_SHA,scientific_pretest_passed=False,interpretation='Inherited unchanged A half-budget cutoff from independently audited failed002 pretest; not joint feasibility success'),candidate_accepted=False,test_permission=False,goal_complete=False,**result)

def execute(args):
    source=Path(args.calibration);out=Path(args.out);rp=Path(args.review)
    need(source.is_absolute() and source.resolve()==source and source==EXPERIMENT/'calibration-v1','Fixed canonical calibration source')
    need(out.is_absolute() and out.resolve()==out and out.parent==EXPERIMENT and re.fullmatch('calibration-finalize-attempt-[1-9][0-9]*',out.name) and not out.exists(),'Fresh fixed finalization output required')
    need(rp.is_absolute() and rp.resolve()==rp,'Canonical root release required')
    release=read(rp);rh=sha(rp)
    import evaluate_calibration_003 as d
    need(release.get('passed') is True and release.get('approved_phases')==['003-calibration-finalize'] and release.get('method_sha256')==d.METHOD_SHA==sha(d.METHOD) and release.get('format_sha256')==d.FORMAT_SHA and release.get('cache_manifest_sha256')==d.CACHE_SHA,'Exact benign finalization release required')
    need(required_sources()<=set(release.get('source_hashes',{})),'All calculator and accepted driver sources required')
    ap=ROOT/'CALIBRATION_FINALIZER_SOURCE_ACCEPTANCE_003.json';accepted=read(ap)
    need(release['review_receipts'].get(str(ap))==sha(ap) and accepted.get('passed') is True and all(accepted['source_hashes'].get(p)==release['source_hashes'][p] for p in required_sources()),'Exact independent finalizer source acceptance required')
    bindings={}
    for group in (release['source_hashes'],release['input_hashes'],release['review_receipts']):
        for p,h in group.items():need(Path(p).is_absolute() and Path(p).resolve()==Path(p) and (p not in bindings or bindings[p]==h),'Canonical conflict-free release bindings');bindings[p]=h
    for p in (source/'OWNER.json',source/'FROZEN.json',d.ROOT/'CALIBRATION_PRETEST_ACTUAL_ACCEPTANCE_002.json'):need(str(p) in release['input_hashes'],'Mandatory owner/freeze/failed002 acceptance binding')
    # Raw array permission is restricted to exactly the two original calibration files.
    rows=d.calibration_rows(read(d.METADATA));allowed={(d.METADATA.parent/r['file']).resolve() for r in rows}
    for p in bindings:
        path=Path(p)
        if path.suffix=='.npy' and path.is_relative_to(d.METADATA.parent):need(path in allowed,'Other raw capture input forbidden')
    from run_owned_audit import numerical_lease,resources,process_live
    from resource_budget_003 import check_budget
    def serial():need(read(ROOT/'EXPERIMENT_LEDGER.json').get('owned_serial_queue') is None,'Serial owner blocks finalization')
    serial();terminal(release,source,process_live,lambda:None)
    with numerical_lease(ROOT,'003-calibration-finalize',out=out):
        guard=d.Guard(resources,check_budget);guard.check(force=True);serial();terminal(release,source,process_live,guard.check)
        used=0
        def write(name,value):
            nonlocal used
            data=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode();need(used+len(data)<=LIMIT,'32MiB metadata allocation exceeded');guard.check(len(data),force=True)
            with (out/name).open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
            used+=len(data)
        for p,h in bindings.items():need(sha(p,guard.check)==h,'Release source/input changed '+p)
        guard.check(LIMIT,force=True);out.mkdir()
        try:
            write('FROZEN.json',dict(schema='calibration003-finalizer-inputs-v1',release_path=str(rp),release_sha256=rh,bindings=bindings))
            fh=sha(out/'FROZEN.json',guard.check);result=collect(source,release,guard,process_live)
            for p,h in bindings.items():need(sha(p,guard.check)==h,'Frozen source/input changed before completion')
            need(sha(rp,guard.check)==rh and sha(out/'FROZEN.json',guard.check)==fh,'Release or own freeze changed');serial();terminal(release,source,process_live,guard.check);guard.check(force=True)
            result.update(finalizer_sha256=sha(__file__,guard.check),root_release_sha256=rh,finalizer_freeze_sha256=fh,wall_seconds=time.monotonic()-guard.started)
            write('CALIBRATION_FROZEN.json',result)
            write('COMPLETE.json',dict(schema='calibration003-finalization-complete-v1',complete=True,pid=os.getpid(),scope='BENIGN_CALIBRATION_ONLY',files={n:sha(out/n,guard.check) for n in ('FROZEN.json','CALIBRATION_FROZEN.json')},candidate_accepted=False,test_permission=False,goal_complete=False))
            return dict(complete=True,scope=result['scope'],windows=result['windows'],candidate_accepted=False,test_permission=False)
        except BaseException as error:
            try:write('FAILURE.json',dict(complete=False,error=repr(error),preserve_attempt=True,pid=os.getpid()))
            except BaseException:pass
            raise
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--calibration',required=True);parser.add_argument('--out',required=True);parser.add_argument('--review',required=True)
    print(json.dumps(execute(parser.parse_args())))
