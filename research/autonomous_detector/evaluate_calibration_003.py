"""Calibration-chunk ONLY003. No training, cutoffs or test data permission.
Stdlib import; actual use requires independent source/parity/bank/resource gates.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_key]='2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import re
import time
ROOT=Path(__file__).resolve().parents[2]/'outputs/detector-engineering/autonomous'
EXPERIMENT=ROOT/'experiments/003-elementary-conditional-evidence'
OLD=ROOT/'experiments/002-change-and-conditional-evidence'
CACHE=OLD/'preparation/PREPARATION.json'
CACHE_SHA='fdc12e9d6b5046a8340fafcc2851d2562b1abf248452b57bba2defb867e38884'
METHOD=ROOT/'EXPERIMENT_BRIEF_003_EFFECTIVE.json'
METHOD_SHA='f2943d0868a18de0e78f13cff93c5f5a18f9778875e5ba6afd0ef4ec5d5e4490'
FORMAT_SHA='1e7886915d3a0c1e291789b8933c9472c6397a7a369bf5168e2982b313cca349'
A_PRETEST=OLD/'evaluation-chunked-v1/PRETEST_FEASIBILITY.json'
A_PRETEST_SHA='cd91a5794ecebd089ef6f72a22791bf1082ce7a32a54f20e2018d6e878f10dd5'
METADATA=Path('C:/Users/mitch/Documents/cav-security-lab/data/processed/road-capture-v1/metadata.json')
ALLOCATION=ROOT/'experiments/001-decoded-causal-context/evaluation-v5/FROZEN.json'
ALLOCATION_SHA='e7a9f86efcc58105f8a6081038f23cc8802fc7d7f8f78efd25b190c25dbddc26'
OUT=EXPERIMENT/'calibration-v1'
BANK=EXPERIMENT/'bank-v1'
SEEDS=(42,43,44)
MAX_ROWS=92672
OVERHEAD=128*1024

def need(value,message):
    if not value:raise ValueError(message)
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path,guard=lambda:None):
    h=hashlib.sha256();guard()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(4*1024**2),b''):h.update(b);guard()
    return h.hexdigest()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def calibration_rows(metadata):
    rows=[r for r in metadata['segments'] if r['split']=='cal']
    need(len(rows)==2 and len({r['capture'] for r in rows})==2 and all(r['role']=='benign' and type(r['rows']) is int and r['rows']>0 and re.fullmatch('[A-Za-z0-9_]+',r['capture']) for r in rows),'Exact original two benign calibration captures required')
    return rows

def chunk_bounds(row,chunk):
    need(type(chunk) is int and chunk>=0,'Nonnegative exact chunk index')
    start=chunk*MAX_ROWS;stop=min(row['rows'],start+MAX_ROWS)
    need(start<stop and start%512==0,'Chunk range/global512 batch grid')
    return start,stop

def storage_plan(metadata):
    rows=calibration_rows(metadata);chunks=sum((r['rows']+MAX_ROWS-1)//MAX_ROWS for r in rows)
    old_chunks=sum((r['rows']+93056-1)//93056 for r in rows)
    frames=sum(r['rows'] for r in rows);windows=sum(max(0,(r['rows']-64)//32+1) for r in rows)
    return dict(schema='calibration003-storage-amendment-v1',chunk_rows=MAX_ROWS,batch_rows=512,captures=[dict(capture=r['capture'],rows=r['rows'],chunks=(r['rows']+MAX_ROWS-1)//MAX_ROWS) for r in rows],frame_payload_bytes=frames*105,window_payload_bytes=windows*347,chunk_overhead_bytes=OVERHEAD,chunks=chunks,total_calibration_bound=frames*105+windows*347+chunks*OVERHEAD+1024**2,old_profile_chunk_upper_rows=93056,old_profile_chunks=old_chunks,old_profile_state_bytes_per_chunk=98304,explicit_extra_overhead_vs_profile=max(0,chunks*OVERHEAD-old_chunks*98304),global_owner_freeze_receipt_allowance=1024**2,interpretation='105/347 payload unchanged;128KiB aggregate per chunk reserves uncompressed state/window NPZ wrappers, frame headers and JSON. Positive delta is explicit and root-release-bound; original profile untouched.')

def window_geometry(start,stop):
    first=((max(0,start-63)+31)//32)*32
    return first,max(0,(stop-64-first)//32+1)

def check_private_reservation(path,size,attempt,allocation):
    if attempt is not None and path.is_relative_to(attempt):
        used=sum(p.stat().st_size for p in attempt.rglob('*') if p.is_file())
        need(used+size<=allocation,'Exact private chunk allocation exceeded before write')

def npz_bound(values):return sum(v.nbytes for v in values.values())+len(values)*1024+4096

class Guard:
    def __init__(self,resources,budget):self.resources=resources;self.budget=budget;self.started=time.monotonic();self.last=-math.inf
    def check(self,reserve=0,force=False):
        need(type(reserve) is int and reserve>=0,'Exact nonnegative planned bytes')
        need(time.monotonic()-self.started<=7200,'7200second calibration phase deadline');self.resources(EXPERIMENT)
        if force or reserve or time.monotonic()-self.last>=5:self.budget(EXPERIMENT,planned_extra_bytes=reserve);self.last=time.monotonic()

def query_peaks(value,row_count,elementary,normalizers=None):
    """Cast every bit/query BEFORE FORMAT field/bit ties; no diagnostic tie reuse."""
    import numpy as np
    from chunked_state_003 import persisted_frame_peak
    from scoring_002 import normalize
    rows=value['query_row'];fields=value['field_code'];available=value['query_available'];groups=[[] for _ in range(row_count)];missing_count=0
    for q,row in enumerate(rows):groups[int(row)].append(q)
    if not elementary:
        excess,missing=normalize(value['S0']['score'],fields,normalizers,available);missing_count=int(missing.sum())
    def candidates(row):
        for q in groups[row]:
            if not available[q]:continue
            if elementary:
                for bit in np.flatnonzero(value['S1']['bit_available'][q]):yield value['S1']['bit_score'][q,bit],int(fields[q]),int(bit)
            elif not missing[q]:yield excess[q],int(fields[q]),-1
    peaks=[persisted_frame_peak(candidates(row)) for row in range(row_count)]
    return np.asarray([0. if p is None else p[0] for p in peaks],np.float32),np.asarray([p is None for p in peaks],bool),peaks,missing_count

def score_batch(packed,dataset,models,A_normalizers,B_normalizers,guard=lambda:None):
    """Pure numerical API for future owned fitting-only parity; no I/O/cutoffs."""
    import numpy as np
    import scoring_002 as scoring
    from inference_003 import infer_b_dual
    n=len(packed['id_code']);need(1<=n<=512,'Bounded global-grid inference batch')
    query_rows,_=scoring.query_indices(packed,dataset.layout,dataset.qualification)
    working=len(query_rows)*64*64+512*len(dataset.vocab)*64*8+512*len(dataset.vocab)*32*4*16+256*1024**2+getattr(dataset,'driver_model_resident_bytes',0)+8*1024**2
    need(working<=2*1024**3,'Dual scoring plus resident models exceeds2GiB working bound')
    scores=np.zeros((n,21),np.float32);warning=np.zeros((n,3),bool);none=np.ones((n,18),bool);peaks=[[None]*18 for _ in range(n)];triage={};timings={}
    for si,seed in enumerate(SEEDS):
        guard();a=scoring.infer_a(models[seed]['A'],packed);ar=scoring.a_row_scores(a['raw'],a['available'],a['id_codes'],A_normalizers[seed],a['warnings']['core_unavailable'])
        scores[:,si*7]=ar['score'];warning[:,si]=ar['core_warning'];triage[str(seed)+'_A_warning_rows']=int(ar['core_warning'].sum())
        for kind in ('P0','P1'):
            for mi,mode in enumerate(('full','metadata')):
                guard();value=infer_b_dual(models[seed][kind],packed,dataset.layout,dataset.qualification,mode=='metadata',guard);timings[f'{seed}_{kind}_{mode}']=value['timings']
                paths=[(si*7+1+mi,si*6+mi,True,None)] if kind=='P0' else [(si*7+3+mi,si*6+2+mi,False,B_normalizers[str(seed)][mode]),(si*7+5+mi,si*6+4+mi,True,None)]
                for channel,bpath,elementary,table in paths:
                    result,no_evidence,values,missing=query_peaks(value,n,elementary,table);scores[:,channel]=result;none[:,bpath]=no_evidence
                    for row,peak in enumerate(values):peaks[row][bpath]=peak
                    triage[f'{seed}_{channel}_missing_reference_queries']=missing
                # P0 mixed arithmetic incidental to dual adapter is discarded:
                # no P0S0 channel, reference, threshold or result is published.
                del value
    need(np.isfinite(scores).all() and np.all(scores>=0),'Persisted all21 scores finite/nonnegative')
    return dict(score=scores,core_warning=warning,B_no_evidence=none,peaks=[tuple(p) for p in peaks],triage=triage,timings=timings)

def required_sources():
    return {str(Path(__file__).with_name(n).resolve()) for n in ('evaluate_calibration_003.py','test_evaluate_calibration_003.py','chunked_state_003.py','window_trace_003.py','chunked_state_002.py','bank_003.py','reference_bank_003.py','features_002.py','native_fields_002.py','decoder.py','network_002.py','network_003.py','inference_003.py','scoring_002.py','scoring_003.py','run_owned_audit.py','resource_budget_003.py')}

def mandatory_models():
    return [p for seed in SEEDS for p in (OLD/'models/A'/f'seed-{seed}'/'model.pt',OLD/'models/B'/f'seed-{seed}'/'model.pt',EXPERIMENT/'models/P1'/f'seed{seed}'/'checkpoint.pt')]

PARITY_FLAGS=('frame_scores_exact','frame_support_exact','window_arrays_exact','boundary_state_exact','window_traces_exact','fresh_process_resume_exact','source_to_score_resource_passed')
PARITY_COMMON=('method_sha256','format_sha256','cache_manifest_sha256','device','chunk_rows','protocol','source_hashes','model_hashes','reference_hashes','input_hashes','qualification_release_path','qualification_release_sha256','binding','stage_receipts','actual_stage_identities','captures')+PARITY_FLAGS

def parity_sources():
    return required_sources()|{str(Path(__file__).with_name(n).resolve()) for n in ('qualify_calibration_parity_003.py','test_qualify_calibration_parity_003.py')}

def parity_references(release):
    paths=[CACHE,A_PRETEST,BANK/'FROZEN.json',BANK/'BANK.json',BANK/'REFERENCE.json',BANK/'NORMALIZERS.json']+[OLD/'references'/f'seed-{seed}'/name for seed in SEEDS for name in ('NORMALIZERS.json','REFERENCE.json')]
    audit=release.get('bank_audit_receipt');need(audit in release['input_hashes'],'Actual bank audit must be release-bound')
    values={str(p):release['input_hashes'][str(p)] for p in paths};values[audit]=release['input_hashes'][audit]
    return values

def root_metadata_bound(owner,frozen,plan):
    total=sum(len((json.dumps(v,indent=2,allow_nan=False)+'\n').encode()) for v in (owner,frozen))
    need(plan['global_owner_freeze_receipt_allowance']==1024**2 and total<=plan['global_owner_freeze_receipt_allowance'],'Combined OWNER/FROZEN exceeds declared1MiB before writes')
    return total

def require_parity(release,guard):
    gate_path=ROOT/'CALIBRATION_PARITY_ACTUAL_ACCEPTANCE_003.json';reviews=release['review_receipts']
    need(reviews.get(str(gate_path))==sha(gate_path,guard),'Actual fitting-only calibration parity receipt required')
    gate=read(gate_path)
    need(gate.get('schema')=='calibration003-fitting-parity-actual-acceptance-v1' and gate.get('scope')=='ACTUAL_FITTING_ONLY_PARITY' and gate.get('passed') is True,'Exact ACTUAL parity coordinator gate required')
    result_path=Path(gate.get('result_path',''));review_path=Path(gate.get('independent_review_receipt',''))
    need(result_path.is_absolute() and result_path.resolve()==result_path and result_path.name=='PARITY_RESULT.json' and result_path.parent.parent==EXPERIMENT and re.fullmatch('calibration-parity-attempt-[0-9]+',result_path.parent.name),'Immutable actual parity result path required')
    need(review_path.is_absolute() and review_path.resolve()==review_path and review_path!=gate_path and review_path!=result_path,'Distinct actual independent review required')
    need(reviews.get(str(result_path))==gate.get('result_sha256')==sha(result_path,guard) and reviews.get(str(review_path))==sha(review_path,guard),'Actual result/review root hash bindings')
    result=read(result_path);review=read(review_path)
    need(result.get('schema')=='calibration003-fitting-parity-result-v1' and result.get('scope')=='ACTUAL_FITTING_ONLY_PARITY' and result.get('passed') is True and result.get('independent_actual_acceptance') is False and result.get('actual_acceptance_still_required') is True,'Producer result is actual evidence, not self-acceptance')
    need(review.get('schema')=='calibration003-fitting-parity-actual-review-v1' and review.get('scope')=='ACTUAL_FITTING_ONLY_PARITY' and review.get('passed') is True and review.get('result_path')==str(result_path) and review.get('result_sha256')==gate['result_sha256'],'Independent review must accept this exact ACTUAL result')
    for field in PARITY_COMMON:need(field in result and field in gate and field in review and digest(result[field])==digest(gate[field])==digest(review[field]),'Actual review/gate/result identity differs '+field)
    need(result['method_sha256']==METHOD_SHA and result['format_sha256']==FORMAT_SHA and result['cache_manifest_sha256']==CACHE_SHA and result['device']==release['device'] and result['chunk_rows']==MAX_ROWS,'Actual parity method/device/chunk differs')
    protocol=dict(fitting_only=True,batch_rows=512,source_rows=4096,split_rows=1536,captures=7)
    need(digest(result['protocol'])==digest(protocol) and all(result[k] is True for k in PARITY_FLAGS),'Exact seven-capture4096/1536 global512 parity/resource proof')
    captures=result['captures'];need(type(captures) is list and len(captures)==7 and len({v['capture'] for v in captures})==7 and all(re.fullmatch('[A-Za-z0-9_]+',v['capture']) and type(v.get('frames')) is int and v['frames']==4096 and type(v.get('windows')) is int and v['windows']==127 and v.get('all_exact') is True for v in captures),'Complete seven-capture actual COMPARE summaries required')
    need(parity_sources()<=set(result['source_hashes']) and all(release['source_hashes'].get(p)==h for p,h in result['source_hashes'].items()),'All actual parity execution sources must match current release')
    need(result['model_hashes']=={str(p):release['input_hashes'][str(p)] for p in mandatory_models()} and result['reference_hashes']==parity_references(release),'Exact model/reference parity identity differs')
    qp=Path(result['qualification_release_path']);qh=result['qualification_release_sha256']
    need(qp.is_absolute() and release['input_hashes'].get(str(qp))==qh==sha(qp,guard),'Original fitting-only qualification release must be root bound')
    original=read(qp)
    need(original.get('passed') is True and '003-calibration-parity' in original.get('approved_phases',[]) and original.get('method_sha256')==METHOD_SHA and original.get('format_sha256')==FORMAT_SHA and original.get('cache_manifest_sha256')==CACHE_SHA and original.get('device')==release['device'] and original.get('chunk_rows')==MAX_ROWS,'Actual qualification phase/method/device permission differs')
    need(result['input_hashes']==original.get('input_hashes') and all(original['source_hashes'].get(p)==h for p,h in result['source_hashes'].items()),'Actual qualification input/source maps differ')
    for filename,needed_sources in [('CALIBRATION_PARITY_SOURCE_ACCEPTANCE_003.json',parity_sources()),('CALIBRATION_DRIVER_SOURCE_ACCEPTANCE_003.json',required_sources())]:
        source_review=ROOT/filename;h=original['review_receipts'].get(str(source_review))
        need(h is not None and reviews.get(str(source_review))==h==sha(source_review,guard),'Actual qualification source acceptance not conserved')
        accepted=read(source_review);need(accepted.get('passed') is True and all(accepted.get('source_hashes',{}).get(p)==original['source_hashes'][p] for p in needed_sources),'Original qualification reviewed sources differ')
    need(all(p not in release['input_hashes'] or release['input_hashes'][p]==h for p,h in result['input_hashes'].items()),'Current overlapping parity input identity changed')
    merged={}
    for group in ('source_hashes','input_hashes','review_receipts'):
        for p,h in original[group].items():need(Path(p).is_absolute() and (p not in merged or merged[p]==h),'Conflicting original qualification binding');merged[p]=h
    need(result['binding']==digest(dict(release=qh,bindings=merged,rows=4096,split=1536,batch=512)),'Original qualification binding proof differs')
    stages=('whole','head','tail','compare');receipts=result['stage_receipts'];identities=result['actual_stage_identities'];base=result_path.parent
    expected_paths={str(base/name/'COMPLETE.json') for name in stages}
    need(set(receipts)==expected_paths and set(identities)==set(stages),'Four exact immutable stage receipts required')
    pids=[]
    for position,name in enumerate(stages):
        path=base/name/'COMPLETE.json';h=receipts[str(path)]
        need(reviews.get(str(path))==h==sha(path,guard),'Actual stage completion hash differs')
        complete=read(path);identity=identities[name]
        need(complete.get('complete') is True and complete.get('stage')==name and complete.get('binding')==result['binding'] and type(complete.get('pid')) is int and complete['pid']>0 and identity=={k:complete[k] for k in ('stage','pid','binding')},'Actual stage process/identity differs');pids.append(complete['pid'])
        files=complete.get('files',{});need(type(files) is dict and 'FROZEN.json' in files,'Stage input freeze is mandatory')
        expected_files={'FROZEN.json','COMPARISON.json'} if name=='compare' else {'FROZEN.json'}|{v['capture']+suffix for v in captures for suffix in ('-FRAME.npz','-WINDOW.npz','-STATE.npz','-STATE.json')}
        need(set(files)==expected_files,'Actual stage arrays/state evidence must be complete')
        if name=='compare':
            need('COMPARISON.json' in files and complete.get('captures')==captures,'Actual compare receipt differs from result')
            comparison=read(path.parent/'COMPARISON.json');need(comparison.get('all_exact') is True and comparison.get('captures')==captures,'Actual COMPARE report differs from result')
        else:
            lo,hi=(0,4096) if name=='whole' else (0,1536) if name=='head' else (1536,4096)
            summaries=complete.get('captures',[])
            need(len(summaries)==7 and [v['capture'] for v in summaries]==[v['capture'] for v in captures] and all(v.get('start')==lo and v.get('stop')==hi and v.get('frames')==hi-lo for v in summaries),'Actual stage source ranges/captures differ')
        actual={str(p.relative_to(path.parent)) for p in path.parent.rglob('*') if p.is_file() and p!=path}
        need(actual==set(files),'Actual stage complete artifact inventory differs')
        for relative,value in files.items():
            target=path.parent/relative;need(not Path(relative).is_absolute() and '..' not in Path(relative).parts and target.resolve().is_relative_to(path.parent) and sha(target,guard)==value,'Stage artifact changed/escaped')
        frozen=read(path.parent/'FROZEN.json');owner=dict(release=str(qp),release_sha256=qh,binding=result['binding'])
        need(frozen.get('owner')==owner and frozen.get('stage')==name and frozen.get('bindings')==merged and frozen.get('predecessors')=={n:receipts[str(base/n/'COMPLETE.json')] for n in stages[:position]},'Actual stage release/predecessor proof differs')
    need(len(set(pids))==4,'Four fresh actual processes required')
    mandatory_receipts={str(result_path):gate['result_sha256'],str(review_path):reviews[str(review_path)],**receipts}
    need(all(gate.get('receipt_hashes',{}).get(p)==h for p,h in mandatory_receipts.items()) and str(gate_path) not in gate['receipt_hashes'],'Acyclic root gate must hash actual result/review/four stages')
    for p,h in gate['receipt_hashes'].items():need(reviews.get(p)==h==sha(p,guard),'Actual parity evidence hash differs')


def read_npz(path):
    import numpy as np
    with np.load(path,allow_pickle=False) as pack:return {k:pack[k] for k in pack.files}


def context(release,guard,process_live):
    import numpy as np
    import torch
    from features_002 import PackedDataset
    from bank_003 import load_final_models
    from network_002 import ChangeNetwork,jeffreys_bit_logits
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);device=torch.device(release['device']);guard.check(force=True)
    if device.type=='cuda':need(torch.cuda.is_available(),'Released CUDA0 unavailable');torch.cuda.set_device(0)
    dataset=PackedDataset(CACHE,verify=True);need(dataset.rows==174602 and len(dataset.vocab)==106 and dataset.layout.width<=65534,'Exact selected fitting layout/population')
    need(sum(a.nbytes for group in dataset._arrays for a in group.values())<=1024**3,'Reused selected cache bound1GiB')
    models,resident=load_final_models(dataset,release,guard)
    formal=read(BANK/'NORMALIZERS.json');need(formal.get('schema')=='can003-P1S0-normalizers-v1' and formal.get('population')=='ALL174602 selected fitting source rows; every available qualified task-active query','Full-fitting P1S0 references required, not performance sample')
    refs=read(BANK/'REFERENCE.json');need(refs.get('complete') is True and refs.get('normalizers_sha256')==sha(BANK/'NORMALIZERS.json',guard.check) and refs.get('bank_sha256')==sha(BANK/'BANK.json',guard.check),'Formal bank/reference identity')
    audit_path=Path(release.get('bank_audit_receipt',''));need(audit_path.is_absolute() and release['input_hashes'].get(str(audit_path))==sha(audit_path,guard.check),'Actual independent full-bank audit required')
    audit=read(audit_path);need(audit.get('schema')=='independent-bank-artifact-003-audit-v1' and audit.get('source_rows')==174602 and audit.get('total_queries')==693944 and audit.get('total_target_bits')==3673222 and audit.get('bank_directory')==str(BANK) and audit.get('passed') is True and audit.get('complete') is True and audit.get('method_sha256')==METHOD_SHA and audit.get('format_sha256')==FORMAT_SHA and audit.get('cache_manifest_sha256')==CACHE_SHA and audit.get('bank_sha256')==sha(BANK/'BANK.json',guard.check) and audit.get('reference_sha256')==sha(BANK/'REFERENCE.json',guard.check) and audit.get('normalizers_sha256')==sha(BANK/'NORMALIZERS.json',guard.check),'Actual bank audit identity differs')
    expected_B={str(p) for p in mandatory_models() if '/models/A/' not in str(p).replace('\\','/')}
    need(len(audit.get('final_model_provenance',[]))==6 and {r['checkpoint_path'] for r in audit['final_model_provenance']}==expected_B,'All six exact full-bank B model identities required')
    for record in audit['final_model_provenance']:
        for pathkey,hashkey in (('checkpoint_path','checkpoint_sha256'),('config_path','config_sha256'),('status_path','status_sha256')):need(release['input_hashes'].get(record[pathkey])==record[hashkey],'Cal weights differ from audited fitting bank')
    pretest=read(A_PRETEST);need(sha(A_PRETEST,guard.check)==A_PRETEST_SHA and pretest.get('passed') is False,'Inherited A cutoffs came from failed002 pretest, not joint success')
    A_norm={}
    for seed in SEEDS:
        for kind in ('P0','P1'):
            folder=OLD/'models/B'/f'seed-{seed}' if kind=='P0' else EXPERIMENT/'models/P1'/f'seed{seed}'
            need(not process_live(read(folder/'status.json')['pid']),'B model worker live/uncertain')
        folder=OLD/'models/A'/f'seed-{seed}';cfg=read(folder/'config.json');status=read(folder/'status.json');path=folder/'model.pt'
        need(not process_live(status['pid']) and status.get('status')=='complete' and status.get('formal_model') is True and status.get('epoch')==20 and status.get('channel')=='A' and status.get('seed')==seed and cfg.get('channel')=='A' and cfg.get('seed')==seed and cfg.get('epochs')==20 and cfg.get('pilot_steps')==0,'Unchanged final oldA required')
        need(pretest['hashes'].get(str(path))==release['input_hashes'].get(str(path))==status.get('checkpoint_sha256') and status.get('config_sha256')==sha(folder/'config.json',guard.check),'A checkpoint/pretest identity')
        guard.check(force=True);saved=torch.load(path,map_location='cpu',weights_only=False);guard.check(force=True)
        need(saved.get('channel')=='A' and saved.get('seed')==seed and saved.get('epoch')==20 and saved.get('config_sha256')==status['config_sha256'] and saved.get('source_hashes')==cfg['source_hashes'] and saved.get('cache_manifest_sha256')==CACHE_SHA,'OldA checkpoint identity')
        count=dataset.counts['a_observed'];ones=dataset.counts['a_changed'];base=jeffreys_bit_logits(torch.as_tensor(ones.copy()),torch.as_tensor(count.copy()));model=ChangeNetwork(base,torch.as_tensor(count.copy()))
        expected=model.state_dict();need(set(saved['model'])==set(expected) and all(saved['model'][k].dtype==v.dtype and saved['model'][k].shape==v.shape and saved['model'][k].device.type=='cpu' and (not v.is_floating_point() or torch.isfinite(saved['model'][k]).all().item()) for k,v in expected.items()),'A state keys/type/shape/CPU/finite')
        model.load_state_dict(saved['model']);need(torch.equal(model.base_logits,base) and torch.equal(model.fitting_counts,torch.as_tensor(count)),'Frozen A count/marginal buffer')
        model.to(device).eval();models[seed]['A']=model;resident+=sum(v.numel()*v.element_size() for v in model.state_dict().values());del saved
        norm_path=OLD/'references'/f'seed-{seed}'/'NORMALIZERS.json';ref_path=norm_path.with_name('REFERENCE.json')
        for path in (norm_path,ref_path):need(pretest['hashes'].get(str(path))==release['input_hashes'].get(str(path))==sha(path,guard.check),'A full-fitting reference provenance differs')
        A_norm[seed]=read(norm_path)['A']
    need(resident+1024**3<=2*1024**3,'Nine-model resident plus working allowance exceeds2GiB');dataset.driver_model_resident_bytes=resident
    return dataset,models,A_norm,formal['tables']


def validate_windows(windows,starts):
    import numpy as np
    from chunked_state_003 import channel_layout
    n=len(starts)
    shapes={'score':(np.float32,(n,21)),'core_warning':(np.bool_,(n,3)),'B_no_evidence':(np.bool_,(n,18)),'B_partial_no_evidence':(np.bool_,(n,18)),'start':(np.int64,(n,)),'end':(np.int64,(n,)),'valid':(np.bool_,(n,)),'continuity':(np.int64,(n,)),'label':(np.bool_,(n,)),'trace_source_row':(np.int64,(n,18)),'trace_field_code':(np.uint16,(n,18)),'trace_physical_bit':(np.int8,(n,18))}
    need(set(windows)==set(shapes) and all(windows[k].dtype==np.dtype(dtype) and windows[k].shape==shape for k,(dtype,shape) in shapes.items()),'Exact window typed schema required')
    need(np.array_equal(windows['start'],starts) and np.array_equal(windows['end'],starts+63) and np.isfinite(windows['score']).all() and np.all(windows['score']>=0) and not windows['label'].any(),'Window lattice/finite scores/benign labels')
    need(np.all(windows['continuity']>=0) and np.all(windows['continuity']<=windows['end']),'Window continuity cannot exceed source ordinal')
    absent=windows['B_no_evidence'];source=windows['trace_source_row'];field=windows['trace_field_code'];bit=windows['trace_physical_bit'];b=channel_layout('cal')['B_indices']
    need(np.all(windows['score'][:,b][absent]==0) and np.all(source[absent]==-1) and np.all(field[absent]==65535) and np.all(bit[absent]==-1),'Unavailable window trace sentinel/score')
    active=~absent
    need(np.all((source>=starts[:,None])[active]) and np.all((source<=(starts+63)[:,None])[active]) and np.all((field[active]>=1)&(field[active]<=65534)),'Available trace source/field identity')
    for path,s0 in enumerate(channel_layout('cal')['S0_paths']):
        values=bit[:,path][active[:,path]]
        need(np.all(values==-1) if s0 else np.all((values>=0)&(values<64)),'S0/S1 trace physical bit domain')


def verify_complete(parent,row,chunk,binding,previous,vocab,guard,previous_directory=None):
    import numpy as np
    from chunked_state_003 import restore_boundary,channel_layout
    start,stop=chunk_bounds(row,chunk);candidates=[]
    if not parent.exists():return None
    for directory in parent.iterdir():
        if not directory.is_dir() or not (directory/'COMPLETE.json').exists():continue
        need(re.fullmatch('attempt-[0-9]+',directory.name) and directory.resolve()==directory,'Canonical committed attempt required')
        receipt=read(directory/'COMPLETE.json');need((directory/'COMPLETE.json').stat().st_size<=4096,'Completion exceeds4KiB')
        wanted=dict(schema='can003-calibration-chunk-v1',complete=True,capture=row['capture'],chunk=chunk,start_row=start,stop_row=stop,input_binding_sha256=binding,previous_complete_sha256=previous)
        need(all(receipt.get(k)==v for k,v in wanted.items()),'Completed source range/freeze/predecessor differs')
        mandatory={'BEFORE.json','BEFORE.npz','AFTER.json','AFTER.npz','FRAME_SCORES.npy','A_WARNING.npy','B_NO_EVIDENCE.npy','WINDOWS.npz','PROGRESS.json','THROUGHPUT.json'}
        need(set(receipt['files'])==mandatory and {p.name for p in directory.iterdir()}==mandatory|{'COMPLETE.json'},'Complete artifact inventory differs')
        for name,h in receipt['files'].items():need(Path(name).name==name and sha(directory/name,guard.check)==h,'Completed chunk artifact changed')
        for role,nextrow in (('BEFORE',start),('AFTER',stop)):
            builder,tail,trace=restore_boundary(read(directory/(role+'.json')),read_npz(directory/(role+'.npz')),vocab,row['capture'],'cal');need(builder.next_row==nextrow,'Boundary source extent differs')
        if previous_directory is not None:
            need(read(directory/'BEFORE.json')==read(previous_directory/'AFTER.json'),'Predecessor boundary metadata differs')
            before=read_npz(directory/'BEFORE.npz');prior=read_npz(previous_directory/'AFTER.npz')
            need(set(before)==set(prior) and all(before[k].dtype==prior[k].dtype and before[k].shape==prior[k].shape and np.array_equal(before[k],prior[k]) for k in before),'Predecessor boundary values differ')
        frames=np.load(directory/'FRAME_SCORES.npy',mmap_mode='r',allow_pickle=False);warning=np.load(directory/'A_WARNING.npy',mmap_mode='r',allow_pickle=False);none=np.load(directory/'B_NO_EVIDENCE.npy',mmap_mode='r',allow_pickle=False)
        need(frames.dtype==np.float32 and frames.shape==(stop-start,21) and np.isfinite(frames).all() and np.all(frames>=0) and warning.dtype==bool and warning.shape==(stop-start,3) and none.dtype==bool and none.shape==(stop-start,18),'Frame score/support artifact schema')
        need(np.all(frames[:,channel_layout('cal')['B_indices']][none]==0),'Absent B frame identity not0')
        windows=read_npz(directory/'WINDOWS.npz');first,count=window_geometry(start,stop);starts=first+np.arange(count,dtype=np.int64)*32
        validate_windows(windows,starts)
        need(np.array_equal(windows['start'],starts) and np.array_equal(windows['end'],starts+63) and sum(v.nbytes for v in windows.values())==len(starts)*347,'Original window lattice/format differs')
        payload=(stop-start)*105+len(starts)*347;actual=sum(p.stat().st_size for p in directory.iterdir())
        need(actual-payload<=OVERHEAD and receipt.get('actual_bytes')==actual and receipt.get('frame_payload_bytes')==(stop-start)*105 and receipt.get('window_payload_bytes')==len(starts)*347,'Actual chunk bytes exceed payload/overhead plan')
        candidates.append(directory)
    need(len(candidates)<=1,'Duplicate completed attempts require reconciliation')
    return candidates[0] if candidates else None


def execute(args):
    out=Path(args.out);rp=Path(args.review)
    need(out.is_absolute() and out.resolve()==out and out==OUT and rp.is_absolute() and rp.resolve()==rp,'Fixed canonical calibration output/release paths');need(type(args.attempt) is int and args.attempt>0,'Explicit positive attempt number')
    release=read(rp);release_sha=sha(rp)
    need(release.get('passed') is True and '003-calibration-chunk' in release.get('approved_phases',[]) and release.get('method_sha256')==METHOD_SHA==sha(METHOD) and release.get('format_sha256')==FORMAT_SHA and release.get('device') in ('cpu','cuda:0'),'Exact calibration-only phase/method/device release')
    need(required_sources()<=set(release.get('source_hashes',{})),'Required driver/dependency source binding')
    reviewed_path=ROOT/'CALIBRATION_DRIVER_SOURCE_ACCEPTANCE_003.json';need(release.get('review_receipts',{}).get(str(reviewed_path))==sha(reviewed_path),'Independent driver source acceptance required')
    reviewed=read(reviewed_path);need(reviewed.get('passed') is True and all(reviewed.get('source_hashes',{}).get(p)==release['source_hashes'][p] for p in required_sources()),'Exact source acceptance differs')
    bindings={}
    for group in (release['source_hashes'],release['input_hashes'],release['review_receipts']):
        for p,h in group.items():need(p not in bindings or bindings[p]==h,'Conflicting immutable release binding');bindings[p]=h
    mandatory=[CACHE,METADATA,ALLOCATION,A_PRETEST,BANK/'FROZEN.json',BANK/'BANK.json',BANK/'REFERENCE.json',BANK/'NORMALIZERS.json']
    for checkpoint in mandatory_models():mandatory.extend([checkpoint,checkpoint.parent/'config.json',checkpoint.parent/'status.json'])
    for seed in SEEDS:mandatory.extend([OLD/'references'/f'seed-{seed}'/'NORMALIZERS.json',OLD/'references'/f'seed-{seed}'/'REFERENCE.json'])
    need(set(map(str,mandatory))<=set(release['input_hashes']) and release['input_hashes'][str(CACHE)]==CACHE_SHA and release['input_hashes'][str(ALLOCATION)]==ALLOCATION_SHA,'Mandatory exact models/cache/allocation/bank/reference inputs')
    metadata=read(METADATA);rows=calibration_rows(metadata);chosen=[r for r in rows if r['capture']==args.capture];need(len(chosen)==1,'Only original benign cal capture permitted')
    row=chosen[0];start,stop=chunk_bounds(row,args.chunk);plan=storage_plan(metadata)
    need(release.get('calibration_storage_plan_sha256')==digest(plan) and release.get('chunk_rows')==MAX_ROWS,'Explicit128KiB/global512-grid storage amendment required')
    allocation=read(ALLOCATION)['hashes'];prep=read(CACHE);need(allocation.get(str(METADATA))==prep['source_hashes'].get(str(METADATA))==release['input_hashes'].get(str(METADATA)),'Original metadata allocation differs')
    allowed={(METADATA.parent/r['file']).resolve() for r in rows}
    for p in release['input_hashes']:
        path=Path(p)
        if path.suffix=='.npy':need(path in allowed or path.is_relative_to(CACHE.parent) or path.is_relative_to(BANK),'No test/other raw recording array inputs permitted')
    for r in rows:
        path=(METADATA.parent/r['file']).resolve();need(path.is_relative_to(METADATA.parent.resolve()) and release['input_hashes'].get(str(path))==allocation.get(str(path)),'Original cal source hash must be bound')
    from run_owned_audit import numerical_lease,resources,process_live
    from resource_budget_003 import check_budget
    def no_serial():need(read(ROOT/'EXPERIMENT_LEDGER.json').get('owned_serial_queue') is None,'Serial owner blocks direct phase')
    no_serial()
    with numerical_lease(ROOT,'003-calibration-chunk',out=out):
        guard=Guard(resources,check_budget);guard.check(force=True);no_serial();attempt=None
        _,expected_window_count=window_geometry(start,stop);private_allocation=(stop-start)*105+expected_window_count*347+OVERHEAD
        def write_json(path,value,limit=16384,replace=False):
            data=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode();need(len(data)<=limit,'Bounded chunk JSON size');check_private_reservation(path,len(data),attempt,private_allocation);guard.check(len(data),force=True)
            if not replace:
                with path.open('xb') as handle:handle.write(data);handle.flush();os.fsync(handle.fileno())
            else:
                temporary=path.with_name(path.name+f'.tmp-{os.getpid()}')
                with temporary.open('xb') as handle:handle.write(data);handle.flush();os.fsync(handle.fileno())
                os.replace(temporary,path)
        def write_npz(path,values):
            import numpy as np
            guard.check(int(npz_bound(values)),force=True);buffer=io.BytesIO();np.savez(buffer,**values);data=buffer.getbuffer();need(len(data)<=npz_bound(values),'Uncompressed NPZ bound exceeded');check_private_reservation(path,len(data),attempt,private_allocation);guard.check(len(data),force=True)
            with path.open('xb') as handle:handle.write(data);handle.flush();os.fsync(handle.fileno())
        try:
            for p,h in bindings.items():need(Path(p).is_absolute() and sha(p,guard.check)==h,'Released input/source changed '+p)
            require_parity(release,guard.check)
            import numpy as np
            from features_002 import CausalSnapshots,stack_snapshots
            from chunked_state_003 import empty_tail,bridge_windows,export_boundary,restore_boundary
            dataset,models,A_norm,B_norm=context(release,guard,process_live)
            owner=dict(schema='owned-calibration003-v1',experiment=str(EXPERIMENT),root_release_sha256=release_sha,method_sha256=METHOD_SHA,format_sha256=FORMAT_SHA)
            frozen=dict(schema='calibration003-input-freeze-v1',hashes=bindings,method_sha256=METHOD_SHA,format_sha256=FORMAT_SHA,chunk_rows=MAX_ROWS,storage_plan=plan,storage_plan_sha256=digest(plan),A_cutoff_receipt=str(A_PRETEST),scope='Calibration score/state/window artifacts only; no thresholds/candidate gate/test permission')
            root_metadata_bound(owner,frozen,plan)
            if out.exists():need(read(out/'OWNER.json')==owner and read(out/'FROZEN.json')==frozen,'Foreign or changed calibration OWNER/freeze')
            else:need(args.chunk==0,'First chunk requires source start0');check_budget(EXPERIMENT,planned_extra_bytes=plan['total_calibration_bound']);out.mkdir();write_json(out/'OWNER.json',owner);write_json(out/'FROZEN.json',frozen,1024**2)
            input_binding=digest(frozen);previous=None;previous_path=None;parent_base=out/'captures'/row['capture']
            for index in range(args.chunk):
                path=verify_complete(parent_base/f'chunk-{index:04d}',row,index,input_binding,previous,dataset.vocab,guard,previous_path);need(path is not None,'Every previous source chunk must be complete')
                previous=sha(path/'COMPLETE.json',guard.check);previous_path=path
            parent=parent_base/f'chunk-{args.chunk:04d}';existing=verify_complete(parent,row,args.chunk,input_binding,previous,dataset.vocab,guard,previous_path)
            if existing is not None:return dict(complete=True,reused_complete=str(existing),goal_complete=False)
            parent.mkdir(parents=True,exist_ok=True);attempt=parent/f'attempt-{args.attempt}';need(not attempt.exists(),'Attempt exists; preserve and reconcile, no automatic retry')
            guard.check(private_allocation,force=True);attempt.mkdir()
            if previous_path:builder,tail,trace=restore_boundary(read(previous_path/'AFTER.json'),read_npz(previous_path/'AFTER.npz'),dataset.vocab,row['capture'],'cal')
            else:builder=CausalSnapshots(dataset.vocab,row['capture'],fit_counts=False);tail=empty_tail('cal');trace=None
            need(builder.next_row==start,'Restored source ordinal differs')
            meta,values=export_boundary(builder,'cal',tail,trace);write_json(attempt/'BEFORE.json',meta);write_npz(attempt/'BEFORE.npz',values)
            frame_arrays={}
            for name,dtype,shape in [('FRAME_SCORES.npy',np.float32,(stop-start,21)),('A_WARNING.npy',np.bool_,(stop-start,3)),('B_NO_EVIDENCE.npy',np.bool_,(stop-start,18))]:
                check_private_reservation(attempt/name,math.prod(shape)*np.dtype(dtype).itemsize+256,attempt,private_allocation);guard.check(math.prod(shape)*np.dtype(dtype).itemsize+256,force=True);need(not (attempt/name).exists(),'No frame overwrite');frame_arrays[name]=np.lib.format.open_memmap(attempt/name,mode='w+',dtype=dtype,shape=shape)
            source=(METADATA.parent/row['file']).resolve();frames=np.load(source,mmap_mode='r',allow_pickle=False)
            need(len(frames)==row['rows'] and frames.dtype.names and {'timestamp','can_id','dlc','payload','label'}<=set(frames.dtype.names) and frames['timestamp'].dtype==np.float64 and frames['payload'].dtype==np.uint8,'Immutable raw calibration schema')
            windows=[];pending=[];triage={};timing_totals={};batches=0;began=time.monotonic();processed=start
            for ordinal in range(start,stop):
                frame=frames[ordinal];need(frame['label']==0,'Benign cal label changed');pending.append(builder.observe(frame['timestamp'],frame['can_id'],frame['dlc'],frame['payload'],ordinal,emit=True))
                if len(pending)<512 and ordinal+1<stop:continue
                packed=stack_snapshots(pending,len(dataset.vocab));result=score_batch(packed,dataset,models,A_norm,B_norm,guard.check);lo=ordinal+1-len(pending);a=lo-start;b=ordinal+1-start
                guard.check(force=True)
                frame_arrays['FRAME_SCORES.npy'][a:b]=result['score'];frame_arrays['A_WARNING.npy'][a:b]=result['core_warning'];frame_arrays['B_NO_EVIDENCE.npy'][a:b]=result['B_no_evidence']
                w,tail,trace=bridge_windows(result['score'],result['core_warning'],result['B_no_evidence'],np.asarray(packed['timestamp'],np.float64),np.zeros(len(pending),bool),int(lo),result['peaks'],'cal',tail,trace);windows.append(w)
                for key,value in result['triage'].items():triage[key]=triage.get(key,0)+value
                for key,values in result['timings'].items():
                    target=timing_totals.setdefault(key,{})
                    for metric,value in values.items():
                        if type(value) in (int,float):target[metric]=target.get(metric,0)+value
                batches+=1;processed=ordinal+1;pending=[]
                if batches%16==0:write_json(attempt/'PROGRESS.json',dict(capture=row['capture'],chunk=args.chunk,start_row=start,processed_until=processed,stop_row=stop,pid=os.getpid()),replace=True)
            need(processed==stop and not pending,'Full source chunk must finish')
            for name,array in frame_arrays.items():
                array.flush()
                with (attempt/name).open('r+b') as writable:os.fsync(writable.fileno())
                array._mmap.close()
            del frame_arrays,frames
            merged={key:np.concatenate([part[key] for part in windows]) for key in windows[0]};write_npz(attempt/'WINDOWS.npz',merged)
            meta,values=export_boundary(builder,'cal',tail,trace);write_json(attempt/'AFTER.json',meta);write_npz(attempt/'AFTER.npz',values)
            write_json(attempt/'PROGRESS.json',dict(capture=row['capture'],chunk=args.chunk,start_row=start,processed_until=stop,stop_row=stop,pid=os.getpid(),complete_source_range=True),replace=True)
            write_json(attempt/'THROUGHPUT.json',dict(frames=stop-start,batches=batches,wall_seconds=time.monotonic()-began,device=release['device'],triage=triage,timing_totals=timing_totals,scope='Calibration throughput only, not isolated-frame latency/accuracy'))
            for p,h in bindings.items():need(sha(p,guard.check)==h,'Source/input changed before completion')
            need(sha(rp,guard.check)==release_sha and read(out/'OWNER.json')==owner and read(out/'FROZEN.json')==frozen,'Initial source/OWNER/freeze changed');no_serial();guard.check(force=True)
            files={p.name:sha(p,guard.check) for p in attempt.iterdir() if p.is_file()};window_payload=sum(v.nbytes for v in merged.values());frame_payload=(stop-start)*105
            record=dict(schema='can003-calibration-chunk-v1',complete=True,capture=row['capture'],chunk=args.chunk,start_row=start,stop_row=stop,input_binding_sha256=input_binding,previous_complete_sha256=previous,files=files,frame_payload_bytes=frame_payload,window_payload_bytes=window_payload,actual_bytes=0,goal_complete=False)
            for _ in range(8):
                length=len((json.dumps(record,indent=2,allow_nan=False)+'\n').encode());total=sum(p.stat().st_size for p in attempt.iterdir())+length
                if record['actual_bytes']==total:break
                record['actual_bytes']=total
            need(record['actual_bytes']-frame_payload-window_payload<=OVERHEAD,'Actual overhead exceeds explicit128KiB amendment')
            write_json(attempt/'COMPLETE.json',record,4096)
            need(sum(p.stat().st_size for p in attempt.iterdir())==record['actual_bytes'],'Committed actual byte conservation')
            verify_complete(parent,row,args.chunk,input_binding,previous,dataset.vocab,guard,previous_path)
            return dict(complete=True,completion=str(attempt/'COMPLETE.json'),sha256=sha(attempt/'COMPLETE.json',guard.check),goal_complete=False)
        except BaseException as error:
            if attempt is not None and attempt.exists() and not (attempt/'COMPLETE.json').exists():
                try:write_json(attempt/'FAILURE.json',dict(complete=False,error=repr(error),pid=os.getpid(),preserve_attempt=True))
                except BaseException:pass
            raise

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',required=True);parser.add_argument('--review',required=True);parser.add_argument('--capture',required=True);parser.add_argument('--chunk',required=True,type=int);parser.add_argument('--attempt',type=int,default=1)
    print(json.dumps(execute(parser.parse_args())))
