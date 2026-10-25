"""Early NECESSARY subpredicate of unchanged003 postcal learning support.

For a candidate to pass the frozen gate it must, for every seed, have a binary
task whose BOTH outcomes have full-vs-metadata mean proper NLL advantage >1e-6
in at least two fitting captures each, with a task common to all three seeds.
Dropping witness/cutoff requirements can only enlarge that passing task set.
Thus an independently audited EMPTY P1 intersection rules out003, irrespective
of future cutoffs. A nonempty intersection proves neither a witness nor detector
performance. This module NEVER grants candidate acceptance or test permission.

Import is stdlib only. Future execution is owned, complete-bank/fitting-cache
only: no neural inference, model parser, Pm, calibration, test, or raw recordings.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_key]='2'
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import time

ROOT=Path(__file__).resolve().parents[2]/'outputs/detector-engineering/autonomous'
EXPERIMENT=ROOT/'experiments/003-elementary-conditional-evidence'
OLD=ROOT/'experiments/002-change-and-conditional-evidence'
BANK=EXPERIMENT/'bank-v1'
CACHE=OLD/'preparation/PREPARATION.json'
METADATA=Path('C:/Users/mitch/Documents/cav-security-lab/data/processed/road-capture-v1/metadata.json')
METHOD=ROOT/'EXPERIMENT_BRIEF_003_EFFECTIVE.json'
METHOD_SHA='f2943d0868a18de0e78f13cff93c5f5a18f9778875e5ba6afd0ef4ec5d5e4490'
FORMAT_SHA='1e7886915d3a0c1e291789b8933c9472c6397a7a369bf5168e2982b313cca349'
CACHE_SHA='fdc12e9d6b5046a8340fafcc2851d2562b1abf248452b57bba2defb867e38884'
BRIEF=ROOT/'EARLY_LEARNING_SCREEN_003_BRIEF.json'
REGISTRY=ROOT/'ROOT_PHASE_SCHEMAS_003.json'
BRIEF_SHA='485815a730c50e197138d652e22e67d462e50baf2c6c4a56fe1f56888f29dc77'
REGISTRY_SHA='95a627f9db61e2d8cc856a379e7e823d5ff64ab38243c109e02ab1d4d615f2a4'
SEEDS=(42,43,44)
ROWS,QUERIES,BITS=174602,693944,3673222
LIMIT=8*1024**2
MARGIN=1e-6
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
def canonical(p):
    p=Path(p);need(p.is_absolute() and p.resolve()==p and '..' not in p.parts,'Canonical absolute path required');return p
def maps(r):
    result={}
    for name in ('source_hashes','input_hashes','review_receipts'):
        need(type(r.get(name)) is dict,'All immutable binding maps required')
        for p,h in r[name].items():
            canonical(p);need(type(h) is str and re.fullmatch('[0-9a-f]{64}',h) and (p not in result or result[p]==h),'Conflicting or invalid binding');result[p]=h
    return result

def immutable_freeze(path,initial,guard=lambda:None):
    need(sha(path,guard)==initial,'Initial own FROZEN changed; cannot seal a pass')

def phase_context(phase,device):
    need(phase.get('input_hashes',{}).get(str(CACHE))==CACHE_SHA,'Original phase requires exact cache input, not only present-map closure')
    need(phase.get('device')==device and device in ('cpu','cuda:0'),'Original phase device must match bank context')

def profile_context(phase,rootmap,device,guard):
    """Original reference verifier's mandatory actual resource/profile identity."""
    path=canonical(phase['profile_receipt']);review_path=canonical(phase['profile_review_receipt']);format_path=ROOT/'PROFILE_FORMAT_SOURCE_BINDING_003.json'
    need(path.is_relative_to(EXPERIMENT) and phase['input_hashes'].get(str(path))==rootmap.get(str(path))==sha(path,guard),'Original actual profile input binding')
    p=read(path)
    need(p.get('complete') is True and p.get('planning_passed') is True and p.get('device')==device and p.get('method_sha256')==METHOD_SHA and p.get('cache_manifest_sha256')==CACHE_SHA and p.get('format_sha256')==FORMAT_SHA and p.get('total_selected_rows')==ROWS and p.get('total_qualified_active_queries')==QUERIES and p.get('total_target_bit_observations')==BITS,'Original actual profile identity/population/resource result')
    need(phase['review_receipts'].get(str(review_path))==rootmap.get(str(review_path))==sha(review_path,guard),'Original independent profile review binding');r=read(review_path)
    need(r.get('passed') is True and r.get('method_sha256')==METHOD_SHA and r.get('cache_manifest_sha256')==CACHE_SHA and r.get('device')==device and r.get('profile_path')==str(path) and r.get('profile_sha256')==phase['input_hashes'][str(path)],'Original actual profile review identity')
    need(phase['review_receipts'].get(str(format_path))==rootmap.get(str(format_path))==sha(format_path,guard),'Original accepted format binding');f=read(format_path)
    need(f.get('passed') is True and f.get('format_sha256')==FORMAT_SHA,'Original accepted format identity')

def proper_nll(logits,outcomes):
    need(logits.dtype==np.float32 and outcomes.dtype==np.bool_ and logits.shape==outcomes.shape and np.isfinite(logits).all(),'Exact saved finite float32 logits and boolean target required')
    z=logits.astype(np.float64)
    return np.logaddexp(0.,np.where(outcomes,-z,z))

class LearningScreen:
    """Complete declared Cartesian denominators; no favorable row selection."""
    def __init__(self,tasks,captures):
        need(type(tasks) is list and len(set(tasks))==len(tasks) and all(type(t) is int and 1<=t<=65534 for t in tasks),'Fixed unique binary tasks')
        need(type(captures) is list and len(captures)==7 and len(set(captures))==7 and all(type(c) is str and c for c in captures),'ALL seven fitting captures required')
        self.tasks=tasks;self.captures=captures;self.seen=set();self.cells={};self.query_count=0
        for task in tasks:
            for outcome in (0,1):
                for capture in captures:
                    self.cells[task,outcome,capture]=dict(total=0,available=0,identity=hashlib.sha256(),rows=[],loss={s:{a:[[],[]] for a in ('P0','P1')} for s in SEEDS})
    def add(self,captures,global_rows,raw_rows,fields,outcomes,available,logits):
        n=len(fields)
        need(global_rows.dtype==raw_rows.dtype==fields.dtype==np.int64 and all(x.shape==(n,) for x in (global_rows,raw_rows,fields,outcomes,available)),'Exact aligned query identities')
        need(outcomes.dtype==available.dtype==np.bool_ and len(captures)==n and np.all(global_rows>=0) and np.all(raw_rows>=0),'Explicit binary outcomes/support/source rows')
        need(set(logits)==set(SEEDS) and all(x.dtype==np.float32 and x.shape==(4,n) and np.isfinite(x).all() for x in logits.values()),'All three saved float32 full/meta paths required')
        selected={}
        for i in range(n):
            field=int(fields[i]);capture=captures[i];identity=(int(global_rows[i]),field)
            need(field in self.tasks and capture in self.captures and identity not in self.seen,'Unknown cohort or duplicate query')
            self.seen.add(identity);cell=self.cells[field,int(outcomes[i]),capture];cell['total']+=1
            cell['identity'].update(struct.pack('<qqq??',int(global_rows[i]),int(raw_rows[i]),field,bool(outcomes[i]),bool(available[i])))
            if available[i]:cell['available']+=1;selected.setdefault((field,int(outcomes[i]),capture),[]).append(i)
        for key,use in selected.items():self.cells[key]['rows'].append(global_rows[use].copy())
        for seed in SEEDS:
            nll=proper_nll(logits[seed],np.broadcast_to(outcomes,(4,n)))
            for key,use in selected.items():
                cell=self.cells[key]
                for arm,offset in (('P0',0),('P1',2)):
                    for mode in (0,1):cell['loss'][seed][arm][mode].append(nll[offset+mode,use].copy())
        self.query_count+=n
        need(sum(v.nbytes for c in self.cells.values() for losses in c['loss'].values() for pair in losses.values() for parts in pair for v in parts)+len(self.seen)*256<=2*1024**3,'Screen accumulated working arrays bound')
    def finish(self):
        # Exact accepted core reduction, in its canonical global-source order.
        # Per-observation logaddexp is pointwise and thus independent of chunks.
        from witness_gate_003 import _stable_mean
        rows=[];passed={a:{s:set() for s in SEEDS} for a in ('P0','P1')};competent={}
        for arm in ('P0','P1'):
            for seed in SEEDS:
                for task in self.tasks:
                    for outcome in (0,1):
                        competent[arm,seed,task,outcome]=[]
                        for capture in self.captures:
                            c=self.cells[task,outcome,capture];n=c['available'];means=[]
                            order=np.argsort(np.concatenate(c['rows']),kind='stable') if n else None
                            for parts in c['loss'][seed][arm]:
                                need(sum(len(x) for x in parts)==n,'All common contexts conserved')
                                means.append(_stable_mean(np.concatenate(parts)[order]) if n else None)
                            advantage=means[1]-means[0] if n else None;ok=n>0 and advantage>MARGIN
                            if ok:competent[arm,seed,task,outcome].append(capture)
                            rows.append(dict(arm=arm,seed=seed,task=task,outcome=outcome,capture=capture,contexts=c['total'],common_available_contexts=n,unavailable_contexts=c['total']-n,context_identity_sha256=c['identity'].hexdigest(),full_mean_nll=means[0],metadata_mean_nll=means[1],advantage=advantage,competent=ok,reasons=[] if ok else ['absent_outcome_or_inactive_task'] if not c['total'] else ['no_common_available_context'] if not n else ['full_NLL_advantage_not_strictly_above_1e-6']))
                    if all(len(competent[arm,seed,task,o])>=2 for o in (0,1)):passed[arm][seed].add(task)
        result={}
        for arm in ('P0','P1'):
            common=sorted(set.intersection(*(passed[arm][s] for s in SEEDS)))
            result[arm]=dict(tasks_by_seed={str(s):sorted(passed[arm][s]) for s in SEEDS},common_tasks=common,necessary_condition_passed=bool(common))
        return dict(schema='learning003-necessary-screen-v1',complete=True,method_sha256=METHOD_SHA,scope='FULL_FITTING_NECESSARY_LEARNING_SUBPREDICATE',tasks=self.tasks,captures=self.captures,seeds=list(SEEDS),margin=MARGIN,binary_queries=self.query_count,strata=rows,declared_strata=len(self.tasks)*2*7*3*2,arms=result,P1_necessary_condition_passed=result['P1']['necessary_condition_passed'],early_failure_requires_independent_actual_review=True,candidate_accepted=False,test_permission=False,goal_complete=False,proof='The unchanged postcal gate requires the same per-task/outcome/capture NLL competence PLUS witnesses. Removing witnesses enlarges each seed task set. An empty three-seed P1 intersection is therefore necessary failure, irrespective of cutoffs; a nonempty intersection is not sufficient.')

def required_sources():
    return {str(Path(__file__).with_name(n).resolve()) for n in ('screen_learning_003.py','test_screen_learning_003.py','audit_bank_003.py','test_audit_bank_003.py','witness_gate_003.py','test_witness_gate_003.py','run_owned_audit.py','resource_budget_003.py')}

def accepted_phase_sources(kind):
    names=('audit_bank_003.py','test_audit_bank_003.py','run_owned_audit.py','resource_budget_003.py') if kind=='auditor' else ('bank_003.py','reference_bank_003.py','test_bank_003.py','test_reference_bank_003.py','features_002.py','native_fields_002.py','decoder.py','network_002.py','network_003.py','inference_003.py','scoring_002.py','scoring_003.py','run_owned_audit.py','resource_budget_003.py','qualify_learning_003.py','pilot_profile_003.py')
    return {str(Path(__file__).with_name(n).resolve()) for n in names}

def verify_audit(audit,release):
    need(audit.get('schema')=='independent-bank-artifact-003-audit-v1' and audit.get('passed') is True and audit.get('complete') is True and audit.get('method_sha256')==METHOD_SHA and audit.get('format_sha256')==FORMAT_SHA and audit.get('cache_manifest_sha256')==CACHE_SHA and audit.get('bank_directory')==str(BANK) and (audit.get('source_rows'),audit.get('total_queries'),audit.get('total_target_bits'))==(ROWS,QUERIES,BITS),'Exact independent ACTUAL complete full bank audit required')
    rootmap=maps(release)
    for key,name in (('bank_sha256','BANK.json'),('bank_freeze_sha256','FROZEN.json'),('reference_sha256','REFERENCE.json'),('normalizers_sha256','NORMALIZERS.json')):need(audit.get(key)==rootmap.get(str(BANK/name)),'Audited bank/reference identity missing or changed')
    records=audit.get('final_model_provenance');need(type(records) is list and {(r.get('seed'),r.get('kind')) for r in records}=={(s,k) for s in SEEDS for k in ('P0','P1')} and len(records)==6,'Six exact audited final model identities')
    for r in records:
        folder=OLD/'models/B'/f"seed-{r['seed']}" if r['kind']=='P0' else EXPERIMENT/'models/P1'/f"seed{r['seed']}"
        need(r.get('epoch')==20,'Final models only')
        for role,name in (('checkpoint','model.pt' if r['kind']=='P0' else 'checkpoint.pt'),('config','config.json'),('status','status.json')):need(r.get(role+'_path')==str(folder/name) and rootmap.get(r[role+'_path'])==r.get(role+'_sha256'),'Exact audited model lineage')

def byte_only_payload(path):
    p=Path(path)
    return p.suffix.lower() in ('.pt','.pth') or p.suffix.lower()=='.npy' and not p.is_relative_to(CACHE.parent) and not p.is_relative_to(BANK)

def provenance(release,guard):
    rootmap=maps(release);audit_path=canonical(release['bank_audit_receipt']);audit_freeze=audit_path.with_name('FROZEN.json')
    need(audit_path.parent.parent==EXPERIMENT and re.fullmatch('bank-audit-attempt-[0-9]+',audit_path.parent.name) and audit_path.name=='AUDIT.json','Canonical actual bank audit')
    need(rootmap.get(str(audit_path))==sha(audit_path,guard) and rootmap.get(str(audit_freeze))==sha(audit_freeze,guard),'Actual audit/freeze must be root bound')
    audit=read(audit_path);verify_audit(audit,release);af=read(audit_freeze);ap=canonical(af['root_release'])
    tp=canonical(release['bank_audit_terminal_receipt']);need(rootmap.get(str(tp))==sha(tp,guard),'Actual audit terminal receipt root-bound');terminal=read(tp)
    need(terminal.get('schema')=='bank003-audit-terminal-v1' and terminal.get('complete') is True and terminal.get('verified_dead') is True and terminal.get('audit_path')==str(audit_path) and terminal.get('audit_sha256')==rootmap[str(audit_path)] and type(terminal.get('worker_pid')) is int and terminal['worker_pid']>0 and terminal['worker_pid'] in release['terminal_workers'],'Exact actual audit worker terminal proof')
    need(rootmap.get(str(ap))==af['root_release_sha256']==audit['root_release_sha256']==sha(ap,guard),'Original audit release binding')
    ar=read(ap);am=maps(ar);need(af['bindings']==am and ar.get('schema')=='can003-owned-bank-audit-release-v1' and ar.get('passed') is True and ar.get('approved_phases')==['003-bank-audit'] and ar.get('method_sha256')==METHOD_SHA and ar.get('format_sha256')==FORMAT_SHA,'Exact original audit source/input maps')
    auditor=str(Path(__file__).with_name('audit_bank_003.py').resolve());need(audit.get('auditor_sha256')==ar['source_hashes'].get(auditor)==rootmap.get(auditor),'Actual independent audit code identity')
    releases=[ar];br=canonical(audit['bank_release_path']);need(rootmap.get(str(br))==audit['bank_release_sha256']==sha(br,guard),'Original bank release binding');bp=read(br);releases.append(bp)
    frozen=read(BANK/'FROZEN.json');reference=read(BANK/'REFERENCE.json')
    phase_context(ar,frozen['device'])
    need(bp.get('schema')=='can003-owned-fitting-bank-release-v1' and bp.get('passed') is True and bp.get('approved_phases')==['003-bank'] and bp.get('method_sha256')==METHOD_SHA and bp.get('format_sha256')==FORMAT_SHA and bp['input_hashes'].get(str(CACHE))==CACHE_SHA and bp.get('device')==frozen['device'] and all(bp[k]==frozen[k] for k in ('source_hashes','input_hashes','review_receipts')),'Original exact bank phase/freeze maps')
    refpaths=[canonical(p) for p,h in ar['phase_releases'].items() if h==reference['release_sha256']];need(len(refpaths)==1,'Unique original reference release')
    rp=refpaths[0];need(rootmap.get(str(rp))==reference['release_sha256']==sha(rp,guard),'Original reference release root binding');rr=read(rp);releases.append(rr)
    need(rr.get('schema')=='can003-owned-fitting-reference-release-v1' and rr.get('passed') is True and rr.get('approved_phases')==['003-reference'] and rr.get('method_sha256')==METHOD_SHA and rr.get('format_sha256')==FORMAT_SHA and rr['input_hashes'].get(str(BANK/'BANK.json'))==audit['bank_sha256'] and rr['input_hashes'].get(str(BANK/'FROZEN.json'))==audit['bank_freeze_sha256'],'Exact reference phase/bank identity')
    phase_context(rr,frozen['device']);profile_context(rr,rootmap,frozen['device'],guard)
    for receipt,phase in (('BANK_AUDITOR_SOURCE_ACCEPTANCE_003.json',ar),('BANK_SOURCE_ACCEPTANCE_003.json',bp),('BANK_SOURCE_ACCEPTANCE_003.json',rr)):
        p=ROOT/receipt;v=read(p);schema='independent-bank-auditor-source-review-003-v2' if receipt.startswith('BANK_AUDITOR') else 'can-bank-source-acceptance-003-v1'
        need(v.get('schema')==schema and v.get('passed') is True and v.get('source_hashes') and phase['review_receipts'].get(str(p))==rootmap.get(str(p))==sha(p,guard),'Original accepted phase sources required')
        need(accepted_phase_sources('auditor' if receipt.startswith('BANK_AUDITOR') else 'writer')<=set(v['source_hashes']),'Every mandatory reviewed phase source required')
        need(all(phase['source_hashes'].get(s)==rootmap.get(s)==h for s,h in v['source_hashes'].items()),'Reviewed source identity differs')
    for phase in releases:
        for p,h in maps(phase).items():need(rootmap.get(p)==h,'All original transitive maps must match root')
    for record in audit['final_model_provenance']:
        status=read(record['status_path']);config=read(record['config_path'])
        need(status.get('status')=='complete' and status.get('formal_model') is True and status.get('epoch')==20 and status.get('seed')==record['seed'] and status.get('checkpoint_sha256')==record['checkpoint_sha256'] and status.get('config_sha256')==record['config_sha256'] and type(status.get('pid')) is int and status['pid'] in release['terminal_workers'] and config.get('epochs')==20 and config.get('pilot_steps')==0 and config.get('seed')==record['seed'],'Audited final-model small JSON/terminal lineage')
    fitfiles={(METADATA.parent/r['file']).resolve() for r in read(METADATA)['segments'] if r['split']=='train'}
    for p,h in rootmap.items():
        path=Path(p);need(not path.name.endswith(('.cal.npy','.test.npy')) and (path.parent!=METADATA.parent or path.suffix not in ('.npy','.npz') or path in fitfiles),'Calibration/test numerical payload is forbidden')
        need(sha(p,guard)==h,'Consumed source/bank/cache/transitive artifact changed')
    return audit,rootmap

class FittingCache:
    """Minimal selected cache reader, deliberately no count/base/Pm parser."""
    def __init__(self,bindings,guard):
        need(bindings.get(str(CACHE))==CACHE_SHA==sha(CACHE,guard),'Exact selected fit cache')
        self.manifest=read(CACHE);m=self.manifest
        need(m['schema']=='packed-causal-features-002-v1' and m['complete'] is True and m['selected_rows']==ROWS and len(m['shards'])==7,'Complete fixed fitting cache')
        freeze=CACHE.parent/'FROZEN.json';need(bindings.get(str(freeze))==sha(freeze,guard),'Preparation freeze root-bound');f=read(freeze)
        need(f['hashes']==m['source_hashes'] and f['selected_rows']==ROWS and f['vocabulary']==m['vocabulary'] and f['capture_order']==[s['capture'] for s in m['shards']],'Preparation capture/source lineage')
        need(bindings.get(str(METADATA))==m['source_hashes'].get(str(METADATA))==sha(METADATA,guard),'Original metadata fit-role lineage');fit=[r for r in read(METADATA)['segments'] if r['split']=='train']
        need(len(fit)==7 and [r['capture'] for r in fit]==f['capture_order'] and all(r['role']=='benign' for r in fit),'All seven original benign fitting captures')
        self.vocab=np.asarray(m['vocabulary'],np.int64);self.captures=f['capture_order'];self.groups=[];self.ends=[];offset=0;self.artifacts={str(CACHE):CACHE_SHA,str(freeze):sha(freeze,guard)}
        keys=('can_id','id_code','dlc','payload','timestamp','source_row','history_ref','history_timestamp','history_dlc','lag_ref','lag_timestamp')
        for number,shard in enumerate(m['shards']):
            guard();directory=canonical(shard['directory']);need(directory.is_relative_to(CACHE.parent) and shard['selected_offset']==offset,'Cache shard path/offset');receipt=directory/'COMPLETE.json';need(sha(receipt,guard)==shard['completion_sha256'],'Immutable shard completion');self.artifacts[str(receipt)]=shard['completion_sha256'];c=read(receipt)
            need(c.get('complete') is True and c.get('capture')==shard['capture'] and c.get('rows')==shard['rows'],'Cache shard population')
            arrays={}
            for key in keys:
                path=directory/(key+'.npy');need(bindings.get(str(path))==c['files'][path.name]==sha(path,guard),'Root-bound selected fitting array');self.artifacts[str(path)]=c['files'][path.name];arrays[key]=np.load(path,mmap_mode='r',allow_pickle=False)
                need(len(arrays[key])==shard['rows'] and not arrays[key].dtype.hasobject,'Selected cache extent/type')
            n=shard['rows'];h=len(self.vocab);schema=dict(can_id=('u4',(n,)),id_code=('u2',(n,)),dlc=('u1',(n,)),payload=('u1',(n,8)),timestamp=('f8',(n,)),source_row=('i8',(n,)),history_ref=('i8',(n,h)),history_timestamp=('f8',(n,h)),history_dlc=('u1',(n,h)),lag_ref=('i8',(n,2)),lag_timestamp=('f8',(n,2)))
            need(all(arrays[k].dtype==np.dtype(dtype) and arrays[k].shape==shape for k,(dtype,shape) in schema.items()),'Exact packed causal input schemas')
            need(n>0 and arrays['source_row'][0]>=0 and arrays['source_row'][-1]<fit[number]['rows'] and np.all(np.diff(arrays['source_row'])>0),'Unique ordered original raw ordinal mapping')
            self.groups.append(arrays);offset+=shard['rows'];self.ends.append(offset)
        self.bytes=sum(v.nbytes for d in self.groups for v in d.values());need(offset==ROWS and self.bytes<=1024**3,'Exact fitting row count/reused cache memory')
        for key in ('native_layout','qualification'):
            entry=m[key];need(bindings.get(entry['path'])==entry['sha256']==sha(entry['path'],guard),'Root-bound task definitions');self.artifacts[entry['path']]=entry['sha256']
        self.specs=read(m['native_layout']['path'])['specs'];self.qualification=read(m['qualification']['path'])
        self.tasks=[s['global_index']+1 for s in self.specs if self.qualification[str(s['global_index'])]['qualified'] and len(s['positions_lsb'])==1]
    def batch(self,lo,hi):
        need(0<=lo<hi<=ROWS and hi-lo<=512,'Fixed fitting source row batch');offset=0;parts={k:[] for k in self.groups[0]};names=[]
        for capture,end,arrays in zip(self.captures,self.ends,self.groups):
            a=max(lo,offset);b=min(hi,end)
            if a<b:
                for k in parts:parts[k].append(arrays[k][a-offset:b-offset])
                names.extend([capture]*(b-a))
            offset=end
        return {k:np.concatenate(v) for k,v in parts.items()},names

class Guard:
    def __init__(self,out,resources,budget):self.out=out;self.resources=resources;self.budget=budget;self.start=time.monotonic();self.last=-math.inf
    def check(self,reserve=0,force=False):
        need(type(reserve) is int and reserve>=0 and time.monotonic()-self.start<=7200,'Screen deadline/reservation');self.resources(EXPERIMENT)
        if force or reserve or time.monotonic()-self.last>=5:
            self.budget(EXPERIMENT,planned_extra_bytes=reserve);size=sum(p.stat().st_size for p in self.out.rglob('*') if p.is_file()) if self.out.exists() else 0;need(size+reserve<=LIMIT,'Screen8MiB private artifact cap');self.last=time.monotonic()

def run(args):
    out=canonical(args.out);rp=canonical(args.review);need(out.parent==EXPERIMENT and re.fullmatch('learning-screen-attempt-[0-9]+',out.name) and not out.exists(),'Fresh fixed003 screen output')
    release=read(rp);initial=sha(rp);need(release.get('schema')=='can003-owned-learning-screen-release-v1' and release.get('passed') is True and release.get('approved_phases')==['003-learning-screen'] and release.get('method_sha256')==METHOD_SHA==sha(METHOD) and release.get('format_sha256')==FORMAT_SHA and release.get('cache_manifest_sha256')==CACHE_SHA,'Exact necessary-screen phase only')
    acceptance=ROOT/'LEARNING_SCREEN_SOURCE_ACCEPTANCE_003.json';accepted=read(acceptance);bindings=maps(release)
    need(accepted.get('passed') is True and release['review_receipts'].get(str(acceptance))==sha(acceptance) and all(accepted['source_hashes'].get(p)==release['source_hashes'].get(p)==sha(p) for p in required_sources()),'Exact independent screen source acceptance')
    core_review=ROOT/'WITNESS_CORE_SOURCE_ACCEPTANCE_003.json';core=read(core_review)
    need(core.get('schema')=='can-witness-core-source-acceptance-003-v1' and core.get('passed') is True and release['review_receipts'].get(str(core_review))==sha(core_review) and {str(Path(__file__).with_name(n).resolve()) for n in ('witness_gate_003.py','test_witness_gate_003.py','network_002.py','network_003.py','inference_003.py','scoring_003.py')}<=set(core['source_hashes']) and all(release['source_hashes'].get(p)==h for p,h in core['source_hashes'].items()),'Exact independently accepted witness NLL reduction dependency')
    need(all(release['input_hashes'].get(str(p))==h==sha(p) for p,h in ((BRIEF,BRIEF_SHA),(REGISTRY,REGISTRY_SHA))) and read(BRIEF).get('method_sha256')==METHOD_SHA,'Frozen necessary implication brief/phase registry must be root bound')
    from run_owned_audit import numerical_lease,resources,process_live
    from resource_budget_003 import check_budget
    def terminal():
        need(read(ROOT/'EXPERIMENT_LEDGER.json').get('owned_serial_queue') is None,'Serial queue blocks screen');workers=release.get('terminal_workers');need(type(workers) is list and workers and all(type(p) is int and p>0 and not process_live(p) for p in workers),'Explicit terminal prior workers')
    terminal()
    with numerical_lease(ROOT,'003-learning-screen',out=out):
        guard=Guard(out,resources,check_budget);guard.check(force=True);terminal();audit,bindings=provenance(release,guard.check)
        out.mkdir()
        def write(name,value):
            data=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode();guard.check(len(data),True)
            with (out/name).open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        try:
            write('FROZEN.json',dict(schema='learning003-screen-freeze-v1',release_path=str(rp),release_sha256=initial,bindings=bindings,proof=__doc__))
            own_freeze=sha(out/'FROZEN.json',guard.check)
            load_numpy();import audit_bank_003 as codecs;codecs.load_numpy()
            cache=FittingCache(bindings,guard.check);codecs.check_descriptor(cache.specs,cache.qualification,cache.vocab)
            need(cache.bytes+QUERIES*(12*8+256)+64*1024**2<=2*1024**3,'Cache plus conservative full binary-loss/identity working plan exceeds2GiB');screen=LearningScreen(cache.tasks,cache.captures)
            bank=read(BANK/'BANK.json');freeze_sha=sha(BANK/'FROZEN.json',guard.check);need(bank['complete'] is True and bank['seed_order']==list(SEEDS) and bank['logit_paths']==['P0full','P0metadata','P1full','P1metadata'] and len(bank['batches'])==342,'Complete fixed bank path geometry')
            qtotal=btotal=0;artifacts={};rowtotal=0
            for number,entry in enumerate(bank['batches']):
                guard.check();lo=number*512;hi=min(ROWS,lo+512);directory=canonical(BANK/entry['directory']);need(directory.parent==BANK/'batches'/f'batch-{number:04d}' and re.fullmatch('attempt-[0-9]+',directory.name),'Fixed bank batch namespace')
                receipt_path=directory/'COMPLETE.json';need(sha(receipt_path,guard.check)==entry['completion_sha256'],'Audited complete bank receipt changed');r=read(receipt_path)
                need(r['schema']=='can003-bank-batch-v1' and r['batch']==number and r['lo']==lo and r['hi']==hi and r['source_rows']==hi-lo and r['freeze_sha256']==freeze_sha,'Full exact once source batch range')
                packed,captures=cache.batch(lo,hi);expected,positions,query_rows,bits=codecs.geometry(packed,np.arange(lo,hi,dtype=np.int64),cache.specs,cache.qualification,cache.vocab)
                index,meta=codecs.npy(directory/'INDEX.npy',codecs.index_dtype(),(len(expected),),guard.check);codecs.same(r['files']['INDEX.npy'],meta);codecs.validate_index(index,expected,bits)
                need(r['queries']==len(index) and r['target_bits']==bits,'Full query geometry conservation');artifacts[str(receipt_path)]=entry['completion_sha256'];artifacts[str(directory/'INDEX.npy')]=meta['sha256']
                binary=np.asarray([len(p)==1 for p in positions],bool);which=np.flatnonzero(binary);offsets=index['bit_offset'][which];qr=query_rows[which];fields=index['field_code'][which]
                outcomes=np.asarray([(int(packed['payload'][row,positions[q][0]//8])>>(positions[q][0]%8))&1 for q,row in zip(which,qr)],bool)
                logits={}
                for seed in SEEDS:
                    path=directory/f'seed{seed}-LOGITS.npy';array,meta=codecs.npy(path,'<f4',(4,bits),guard.check);codecs.same(r['files'][path.name],meta);need(np.isfinite(array).all(),'All saved logits finite');logits[seed]=np.asarray(array[:,offsets]);artifacts[str(path)]=meta['sha256']
                screen.add([captures[int(row)] for row in qr],index['global_row'][which].copy(),packed['source_row'][qr].astype(np.int64),fields.copy(),outcomes,index['available'][which].copy(),logits)
                qtotal+=len(index);btotal+=bits;rowtotal+=hi-lo
            need((rowtotal,qtotal,btotal)==(ROWS,QUERIES,BITS),'Complete full fitting population required')
            result=screen.finish();result.update(format_sha256=FORMAT_SHA,cache_manifest_sha256=CACHE_SHA,bank_audit_receipt=release['bank_audit_receipt'],bank_audit_sha256=bindings[release['bank_audit_receipt']],source_rows=rowtotal,total_queries=qtotal,total_target_bits=btotal,source_hashes=release['source_hashes'],fitting_capture_identities=cache.captures,byte_only_verified_original_raw_or_weight_payload_provenance={p:h for p,h in bindings.items() if byte_only_payload(p)},wall_seconds=time.monotonic()-guard.start)
            for p,h in {**bindings,**cache.artifacts,**artifacts}.items():need(sha(p,guard.check)==h,'Source/cache/bank changed during screen')
            need(sha(rp,guard.check)==initial,'Initial screen release changed');terminal();guard.check(force=True);immutable_freeze(out/'FROZEN.json',own_freeze,guard.check);write('SCREEN.json',result)
            need(sha(rp,guard.check)==initial,'Initial screen release changed before completion');immutable_freeze(out/'FROZEN.json',own_freeze,guard.check)
            write('COMPLETE.json',dict(schema='learning003-screen-complete-v1',complete=True,pid=os.getpid(),screen_sha256=sha(out/'SCREEN.json',guard.check),freeze_sha256=own_freeze,candidate_accepted=False,test_permission=False))
        except BaseException as e:
            try:write('FAILURE.json',dict(complete=False,error=repr(e),preserve_attempt=True))
            except BaseException:pass
            raise

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--review',required=True);run(p.parse_args())
