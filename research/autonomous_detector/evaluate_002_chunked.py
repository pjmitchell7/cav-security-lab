"""Execution-only002 revision: owned <=524288-row immutable source chunks.

All accepted likelihood, support, fitting-reference, calibration and cohort
policies remain unchanged. Typed causal state and63-frame boundary tails are
hash-chained. No completed/failed chunk is overwritten; no full score copy is
assembled. A new root phase release and train-only parity acceptance are required
before numerical use, independently of scientific-method acceptance.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_key]='2'
import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback
from reference_002 import ROOT,DEFAULT,read,write,check_review,Budget,validate_locations,npz_write_bound
from run_owned_audit import numerical_lease

MAX_ROWS=524288
AMENDMENT=ROOT/'EXECUTION_PHASE_AMENDMENT_002_v3.json'
AMENDMENT_SHA='b747994f8d892406e793586a168e0706c09660f7b0a48b62db50609554d0f591'
SEEDS=(42,43,44)


PARITY_GATE=ROOT/'CHUNKED_PARITY_ACTUAL_ACCEPTANCE_002.json'
ORIGINAL_EVALUATION_SHA='e7a9f86efcc58105f8a6081038f23cc8802fc7d7f8f78efd25b190c25dbddc26'
PREPARATION_SHA='fdc12e9d6b5046a8340fafcc2851d2562b1abf248452b57bba2defb867e38884'

def sha(path,guard=None):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while True:
            if guard:guard()
            block=stream.read(4*1024**2)
            if not block:break
            digest.update(block)
    return digest.hexdigest()

def conserve(hashes,budget):
    for path,expected in hashes.items():
        if sha(path,budget.check)!=expected:raise ValueError('Bound input changed: '+path)
    budget.check()

def output_preflight(experiment,out,review,stage):
    if out!=experiment/'evaluation-chunked-v1':raise ValueError('Fixed dedicated chunked evaluation output required')
    owner=dict(schema='owned-chunked-evaluation-002-v1',experiment=str(experiment),release_sha256=sha(review))
    if out.exists():
        if not (out/'OWNER.json').is_file() or read(out/'OWNER.json')!=owner:raise ValueError('Occupied foreign or differently owned output rejected before writes')
    elif stage!='calibration-chunk':raise ValueError('Existing owned output required')
    return owner

def accepted_allocation(experiment,release,budget):
    from evaluate_002 import DATA
    cache=experiment/'preparation/PREPARATION.json'
    if release.get('input_hashes',{}).get(str(cache))!=PREPARATION_SHA or sha(cache,budget.check)!=PREPARATION_SHA:raise ValueError('Exact accepted preparation required')
    manifest=read(cache);original=manifest['source_hashes'];metadata=DATA/'metadata.json'
    if str(metadata) not in original or sha(metadata,budget.check)!=original[str(metadata)]:raise ValueError('Original accepted allocation metadata changed')
    frozen=experiment.parent/'001-decoded-causal-context/evaluation-v5/FROZEN.json'
    if release.get('input_hashes',{}).get(str(frozen))!=ORIGINAL_EVALUATION_SHA or sha(frozen,budget.check)!=ORIGINAL_EVALUATION_SHA:raise ValueError('Original evaluation source allocation receipt must be release-bound')
    allocation=read(frozen)['hashes']
    if allocation.get(str(metadata))!=original[str(metadata)]:raise ValueError('Original evaluation allocation metadata differs')
    for row in read(metadata)['segments']:
        if row['split'] not in ('cal','test'):continue
        path=DATA/row['file']
        if str(path) not in allocation or sha(path,budget.check)!=allocation[str(path)]:raise ValueError('Original calibration/test source allocation changed')
    budget.check()

def require_actual_parity(experiment,release,budget):
    receipts=release.get('review_receipts',{})
    if receipts.get(str(PARITY_GATE))!=sha(PARITY_GATE,budget.check):raise ValueError('Actual parity acceptance must be release-bound')
    gate=read(PARITY_GATE)
    if gate.get('schema')!='can-chunked-parity-actual-acceptance-002-v1' or gate.get('passed') is not True:raise ValueError('Independent actual parity acceptance required')
    if gate.get('cache_manifest_sha256')!=PREPARATION_SHA or gate.get('method_sha256')!=sha(ROOT/'EXPERIMENT_BRIEF_002_EFFECTIVE.json',budget.check):raise ValueError('Parity method/cache differs')
    required=[Path(__file__).resolve(),Path(__file__).with_name('chunked_state_002.py').resolve(),Path(__file__).with_name('qualify_chunked_parity_002.py').resolve()]
    if not set(map(str,required)).issubset(gate.get('source_hashes',{})):raise ValueError('Parity source coverage missing')
    models=[experiment/'models'/channel/f'seed-{seed}'/'model.pt' for channel in ('A','B') for seed in SEEDS]
    if not set(map(str,models)).issubset(gate.get('model_hashes',{})):raise ValueError('Parity must bind all six final models')
    for path,digest in {**gate['source_hashes'],**gate['model_hashes'],**gate.get('receipt_hashes',{})}.items():
        if not Path(path).is_absolute() or sha(path,budget.check)!=digest:raise ValueError('Actual parity evidence changed')
    independent=gate.get('independent_review_receipt')
    if independent not in gate.get('receipt_hashes',{}) or read(independent).get('passed') is not True:raise ValueError('Independent parity review absent')
    for device in ('cpu','cuda'):
        path=gate.get('device_receipts',{}).get(device)
        if path not in gate.get('receipt_hashes',{}) or receipts.get(path)!=gate['receipt_hashes'][path]:raise ValueError('Both device receipts must be release-bound')
        report=read(path)
        if report.get('passed') is not True or report.get('device')!=device or any(report.get('protocol',{}).get(k)!=v for k,v in dict(source_rows=1024,split_rows=257,fitting_only=True,score_atol=1e-6,score_rtol=1e-6,fixed_cutoff=.5).items()):raise ValueError('Actual fitting-only fixed-prefix device parity required')
        if report.get('method_sha256')!=gate['method_sha256'] or report.get('cache_manifest_sha256')!=gate['cache_manifest_sha256']:raise ValueError('Device parity method/cache evidence is stale')
        if report.get('model_hashes')!={str(path):gate['model_hashes'][str(path)] for path in models}:raise ValueError('Device parity model evidence is stale')
        report_sources=report.get('source_hashes',{})
        if any(report_sources.get(str(path))!=gate['source_hashes'][str(path)] for path in required):raise ValueError('Device parity source evidence is stale')
        for source,digest in report_sources.items():
            if not Path(source).is_absolute() or sha(source,budget.check)!=digest:raise ValueError('Device parity source evidence changed')
        if any(report.get(key) is not True for key in ('frame_flags_exact','window_flags_exact','support_masks_exact','window_identities_exact')):raise ValueError('Exact device parity flags/masks/window identities required')

    budget.check()


def binding(hashes):return hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()


def chunk_bounds(row,chunk):
    if type(chunk) is not int or chunk<0:raise ValueError('Nonnegative exact chunk index required')
    start=chunk*MAX_ROWS;stop=min(start+MAX_ROWS,row['rows'])
    if start>=stop:raise ValueError('Chunk is outside immutable source row count')
    return start,stop


def read_npz(path):
    import numpy as np
    with np.load(path,allow_pickle=False) as values:return {key:values[key] for key in values.files}


def chunk_parent(out,phase,row,chunk):return out/phase/row['capture']/f'chunk-{chunk:05d}'


def completed_chunk(parent,row,chunk,hashes,previous,guard=None):
    if not parent.exists():return None
    start,stop=chunk_bounds(row,chunk)
    for path in sorted(parent.glob('attempt-*')):
        if guard:guard()
        if not (path/'COMPLETE.json').exists():continue
        receipt=read(path/'COMPLETE.json')
        expected=dict(schema='can-evaluation-chunk-002-v1',complete=True,capture=row['capture'],chunk=chunk,start_row=start,stop_row=stop,input_binding_sha256=binding(hashes),previous_complete_sha256=previous)
        if any(receipt.get(k)!=v for k,v in expected.items()):raise ValueError('Completed chunk identity/hash chain differs')
        mandatory={'STATE_BEFORE.npz','STATE_AFTER.npz','TAIL_BEFORE.npz','TAIL_AFTER.npz','FRAME_SCORES.npy','CORE_WARNING.npy','B_NO_EVIDENCE.npy','WINDOWS.npz','CONTRIBUTIONS.json','THROUGHPUT.json'}
        if not mandatory.issubset(receipt['files']):raise ValueError('Completed chunk omits mandatory artifacts')
        for name,digest in receipt['files'].items():
            if Path(name).name!=name:raise ValueError('Completed chunk artifact path escapes its directory')
            if sha(path/name,guard)!=digest:raise ValueError('Completed chunk artifact changed: '+name)
        for role in ('state_before','state_after','tail_before','tail_after'):
            if receipt.get(role+'_sha256')!=receipt['files'][role.upper()+'.npz']:raise ValueError('Completed chunk state/tail receipt differs')
        return path
    return None


def preceding_chain(out,phase,row,chunk,hashes,guard=None):
    previous=None;paths=[]
    for index in range(chunk):
        path=completed_chunk(chunk_parent(out,phase,row,index),row,index,hashes,previous,guard)
        if path is None:raise ValueError('Every preceding source chunk requires a verified completion receipt')
        paths.append(path);previous=sha(path/'COMPLETE.json',guard)
    return previous,paths


def chunk_plan(rows):
    windows=(rows+63+31)//32
    return rows*45+3*4096+2*77*windows+((rows+511)//512)*3*2048+16*1024**2


def score_chunk(row,chunk,path,dataset,models,normalizers,budget,state_before=None,tail_before=None):
    """Build each packed minibatch once for all seeds. Exact original scoring."""
    import numpy as np
    from features_002 import CausalSnapshots,stack_snapshots
    from chunked_state_002 import export_state,restore_state,empty_tail,bridge_windows
    import scoring_002 as scoring
    from evaluate_002 import DATA
    start,stop=chunk_bounds(row,chunk);count=stop-start
    budget.check(planned_extra_bytes=chunk_plan(count))
    builder=CausalSnapshots(dataset.vocab,row['capture']) if state_before is None else restore_state(state_before,dataset.vocab,row['capture'])
    tail=empty_tail() if tail_before is None else tail_before
    if builder.next_row!=start:raise ValueError('Restored state does not precede this exact source chunk')
    np.savez_compressed(path/'STATE_BEFORE.npz',**export_state(builder));np.savez_compressed(path/'TAIL_BEFORE.npz',**tail)
    frame=np.lib.format.open_memmap(path/'FRAME_SCORES.npy',mode='w+',dtype=np.float32,shape=(count,9))
    warning=np.lib.format.open_memmap(path/'CORE_WARNING.npy',mode='w+',dtype=bool,shape=(count,3))
    no_evidence=np.lib.format.open_memmap(path/'B_NO_EVIDENCE.npy',mode='w+',dtype=bool,shape=(count,6))
    frames=np.load(DATA/row['file'],mmap_mode='r',allow_pickle=False)
    if len(frames)!=row['rows']:raise ValueError('Prepared source row count differs')
    contributions={str(seed):dict(Awarnings={},Bfull={},Bmetadata={}) for seed in SEEDS};timings=[]
    def consume(snapshots,lo):
        packed=stack_snapshots(snapshots,len(dataset.vocab));hi=lo+len(snapshots)
        for si,seed in enumerate(SEEDS):
            tick=time.perf_counter();ar=scoring.infer_a(models[seed]['A'],packed,measure_forward=True)
            a=scoring.a_row_scores(ar['raw'],ar['available'],ar['id_codes'],normalizers[seed]['A'],ar['warnings']['core_unavailable'])
            frame[lo:hi,3*si]=a['score'];warning[lo:hi,si]=a['core_warning']
            for key,value in ar['warnings'].items():contributions[str(seed)]['Awarnings'][key]=contributions[str(seed)]['Awarnings'].get(key,0)+int(value.sum())
            key='missing_reference_bits';contributions[str(seed)]['Awarnings'][key]=contributions[str(seed)]['Awarnings'].get(key,0)+int(a['missing_reference_bits'].sum())
            forward={'A':ar['forward_seconds']}
            for mi,(name,metadata) in enumerate((('Bfull',False),('Bmetadata',True))):
                br=scoring.infer_b(models[seed]['B'],packed,dataset.layout,dataset.qualification,metadata,measure_forward=True);forward[name]=br['forward_seconds']
                b=scoring.b_row_scores(br['score'],br['available'],br['query_row'],br['field_code'],normalizers[seed][name],len(snapshots))
                frame[lo:hi,3*si+1+mi]=b['score'];no_evidence[lo:hi,2*si+mi]=b['no_evidence']
                summary=contributions[str(seed)][name]
                for key,value in (('queries',len(br['score'])),('available',int(br['available'].sum())),('prior_dominated',int(br['both_prior_dominated'].sum())),('no_evidence_frames',int(b['no_evidence'].sum()))):summary[key]=summary.get(key,0)+value
                for key,value in br['diagnostics'].items():summary['diagnostic_'+key]=summary.get('diagnostic_'+key,0)+int(value.sum())
            timings.append(dict(seed=seed,rows=len(snapshots),source_to_score_seconds=time.perf_counter()-tick,forward_only_seconds=forward,device=str(models[seed]['A'].base_logits.device)))
        if hi==count or (hi//512)%16==0:
            for values in (frame,warning,no_evidence):values.flush()
            budget.check();write(path/'PROGRESS.json',dict(capture=row['capture'],chunk=chunk,start_row=start,next_row=start+hi,stop_row=stop,pid=os.getpid()))
    snapshots=[];lo=0
    for ordinal in range(start,stop):
        record=frames[ordinal];snapshots.append(builder.observe(record['timestamp'],record['can_id'],record['dlc'],record['payload'],ordinal,True))
        if len(snapshots)==512:consume(snapshots,lo);lo+=len(snapshots);snapshots=[]
    if snapshots:consume(snapshots,lo)
    for values in (frame,warning,no_evidence):values.flush()
    w,next_tail=bridge_windows(frame,warning,no_evidence,frames['timestamp'][start:stop],frames['label'][start:stop],start,tail)
    budget.check(planned_extra_bytes=npz_write_bound(w)+npz_write_bound(next_tail)+npz_write_bound(export_state(builder)))
    np.savez_compressed(path/'WINDOWS.npz',**w);np.savez_compressed(path/'STATE_AFTER.npz',**export_state(builder));np.savez_compressed(path/'TAIL_AFTER.npz',**next_tail)
    write(path/'CONTRIBUTIONS.json',contributions);write(path/'THROUGHPUT.json',timings)
    return w


def run_chunk(out,phase,row,chunk,dataset,models,normalizers,hashes,budget,conservation=None):
    from evaluate_002 import attempt_path
    previous,paths=preceding_chain(out,phase,row,chunk,hashes,budget.check)
    parent=chunk_parent(out,phase,row,chunk);existing=completed_chunk(parent,row,chunk,hashes,previous,budget.check)
    if existing is not None:return existing
    state=read_npz(paths[-1]/'STATE_AFTER.npz') if paths else None
    tail=read_npz(paths[-1]/'TAIL_AFTER.npz') if paths else None
    path=attempt_path(parent)
    try:
        score_chunk(row,chunk,path,dataset,models,normalizers,budget,state,tail)
        if state is not None and sha(path/'STATE_BEFORE.npz')!=sha(paths[-1]/'STATE_AFTER.npz'):
            # NPZ timestamps/zip metadata need not be byte-identical: compare all
            # typed values, while receipts bind both exact serialized artifacts.
            import numpy as np
            actual=read_npz(path/'STATE_BEFORE.npz')
            if any(not np.array_equal(actual[key],value) for key,value in state.items()):raise ValueError('Typed predecessor state changed')
        start,stop=chunk_bounds(row,chunk)
        files={p.name:sha(p,budget.check) for p in path.iterdir() if p.is_file()}
        if conservation:conservation()
        budget.check()
        write(path/'COMPLETE.json',dict(schema='can-evaluation-chunk-002-v1',complete=True,capture=row['capture'],chunk=chunk,start_row=start,stop_row=stop,input_binding_sha256=binding(hashes),previous_complete_sha256=previous,
            state_before_sha256=files['STATE_BEFORE.npz'],state_after_sha256=files['STATE_AFTER.npz'],tail_before_sha256=files['TAIL_BEFORE.npz'],tail_after_sha256=files['TAIL_AFTER.npz'],files=files))
        return path
    except BaseException:
        write(path/'FAILURE.json',dict(complete=False,capture=row['capture'],chunk=chunk,traceback=traceback.format_exc(),preservation='Keep partial attempt; retry only into a fresh attempt, no deletion/overwrite'))
        raise


def capture_windows(out,phase,row,hashes,guard=None):
    import numpy as np
    chunks=(row['rows']+MAX_ROWS-1)//MAX_ROWS;previous,paths=preceding_chain(out,phase,row,chunks,hashes,guard)
    parts=[]
    for path in paths:
        if guard:guard()
        parts.append(read_npz(path/'WINDOWS.npz'))
    result={key:np.concatenate([part[key] for part in parts]) for key in parts[0]}
    expected=np.arange(max(0,(row['rows']-64)//32+1),dtype=np.int64)*32
    if not np.array_equal(result['start'],expected) or not np.array_equal(result['end'],expected+63):raise ValueError('Chunked source windows do not conserve original64/hop32 lattice')
    return result,paths


def aggregate_capture(out,phase,row,hashes,budget,intervals=None,cuts=None,conservation=None):
    """One capture per owned stage; receipt-bound resumable aggregation cursor."""
    import numpy as np
    from evaluate_002 import DATA,attempt_path,decision_windows
    from evaluate_runner import burden
    parent=out/'aggregation'/phase/row['capture'];identity=dict(schema='can-capture-aggregation-002-v1',capture=row['capture'],phase=phase,input_binding_sha256=binding(hashes),cutoffs=cuts,intervals=intervals)
    _,paths=preceding_chain(out,phase,row,(row['rows']+MAX_ROWS-1)//MAX_ROWS,hashes,budget.check)
    chain=[sha(path/'COMPLETE.json',budget.check) for path in paths];identity['chunk_receipts']=chain
    for path in sorted(parent.glob('attempt-*')):
        budget.check()
        if not (path/'COMPLETE.json').exists():continue
        receipt=read(path/'COMPLETE.json')
        if receipt.get('identity')!=identity:raise ValueError('Aggregation cursor input identity differs')
        for name,digest in receipt['files'].items():
            if Path(name).name!=name or sha(path/name,budget.check)!=digest:raise ValueError('Aggregation cursor artifact changed')
        return path
    count=max(0,(row['rows']-64)//32+1)
    budget.check(planned_extra_bytes=count*160+32*1024**2)
    path=attempt_path(parent)
    try:
        w,_=capture_windows(out,phase,row,hashes,budget.check)
        np.savez_compressed(path/'WINDOWS.npz',**w)
        details={}
        if phase=='test':
            frames=np.load(DATA/row['file'],mmap_mode='r',allow_pickle=False)
            decision=decision_windows(w,cuts)
            events=streamed_events(dict(row,_intervals=intervals),frames,w,decision,paths,cuts,budget.check)
            counts={};timings=[]
            for source in paths:
                budget.check();merge_counts(counts,read(source/'CONTRIBUTIONS.json'));timings.extend(read(source/'THROUGHPUT.json'))
            clean={}
            if row['role']=='benign':
                for column,name in enumerate(decision['names']):
                    budget.check();clean[name]=burden(frames['timestamp'],w,decision['flag'][:,column])
            details=dict(events=events,timings=timings,clean=clean,triage=dict(core_warning_windows=w['core_warning'][w['valid']].sum(0).tolist(),B_no_evidence_windows=w['B_no_evidence'][w['valid']].sum(0).tolist(),B_partial_no_evidence_windows=w['B_partial_no_evidence'][w['valid']].sum(0).tolist(),source_contributions=counts,chunks=len(paths)))
        write(path/'DETAILS.json',details)
        files={name:sha(path/name,budget.check) for name in ('WINDOWS.npz','DETAILS.json')}
        if conservation:conservation()
        budget.check();write(path/'COMPLETE.json',dict(complete=True,identity=identity,files=files))
        write(out/'AGGREGATION_CURSOR.json',dict(last_capture=row['capture'],phase=phase,complete_receipt=str(path/'COMPLETE.json'),sha256=sha(path/'COMPLETE.json',budget.check)))
        return path
    except BaseException:
        write(path/'FAILURE.json',dict(complete=False,traceback=traceback.format_exc()));raise

def require_aggregation(out,phase,row,hashes,budget,intervals=None,cuts=None):
    # Existing receipt only: final merge must not restart capture computation.
    parent=out/'aggregation'/phase/row['capture']
    if not any(parent.glob('attempt-*/COMPLETE.json')):raise ValueError('Run bounded aggregate-capture stage for '+row['capture'])
    return aggregate_capture(out,phase,row,hashes,budget,intervals,cuts)


def finalize_calibration(out,dataset,models,references,rows,hashes,budget,conservation=None):
    """Original full-cal q99.5 and theoretical/binary screen, unchanged."""
    import numpy as np
    import scoring_002 as scoring
    from evaluate_002 import json_safe
    if (out/'CALIBRATION_FROZEN.json').exists():raise ValueError('Completed calibration is immutable')
    collected=[]
    for row in rows:
        path=aggregate_capture(out,'calibration',row,hashes,budget,conservation=conservation)
        collected.append(read_npz(path/'WINDOWS.npz'));budget.check()
    cuts={};reports={};caps={};passed=True
    for si,seed in enumerate(SEEDS):
        scores=np.concatenate([w['score'][w['valid'],si*3:si*3+3] for w in collected]);warning=np.concatenate([w['core_warning'][w['valid'],si] for w in collected]);none=np.concatenate([w['B_no_evidence'][w['valid'],si*2:si*2+2] for w in collected])
        report=scoring.calibration(np.where(warning,np.inf,scores[:,0]),scores[:,1],scores[:,2],warning,none[:,0],none[:,1]);reports[str(seed)]=report
        if not report['passed']:passed=False;continue
        cuts[str(seed)]=report['cutoffs'].tolist();raw=references[seed]['raw_normalizers'];basea=models[seed]['A'].base_logits.detach().cpu().numpy();baseb=models[seed]['B'].base_logits.detach().cpu().numpy()
        taskcaps=dict(A=scoring.a_caps(basea,raw['A']),Bfull=[],Bmetadata=[])
        if references[seed]['receipt']['missing_A_reference_tasks']:passed=False
        for name,cut in (('Bfull',report['cutoffs'][1]),('Bmetadata',report['cutoffs'][2])):
            for spec in dataset.layout.specs:
                budget.check()
                key=str(spec['global_index']+1)
                if not dataset.qualification[str(spec['global_index'])]['qualified']:continue
                if key not in raw[name]:taskcaps[name].append(dict(field_code=int(key),missing_optional_reference=True));continue
                code=int(np.searchsorted(dataset.vocab,spec['can_id']))+1;cap=scoring.b_caps(baseb[code],spec['positions_lsb'],raw[name][key],cut);cap.update(field_code=int(key),can_id=spec['can_id']);taskcaps[name].append(cap)
                if name=='Bfull' and cap['width']==1 and not cap['binary_can_cross_strict_cutoff']:passed=False
        caps[str(seed)]=taskcaps;budget.check()
    positive=float(scoring.shared_ratio(np.log(.1),np.log(.9),1)['score']);passed&=positive>0
    counts=[dict(capture=row['capture'],full_windows=len(w['valid']),valid_windows=int(w['valid'].sum()),invalid_windows=int((~w['valid']).sum())) for row,w in zip(rows,collected)]
    receipt=dict(schema='can-pretest-feasibility-002-v1',passed=bool(passed),calibration=reports,capture_counts=counts,caps=caps,synthetic_relational_positive_raw_nats=positive,hashes=hashes,interpretation='Unchanged method; bounds necessary not learned-accuracy proof; no cutoff/prior/floor search')
    if conservation:conservation()
    budget.check()
    write(out/'PRETEST_FEASIBILITY.json',json_safe(receipt))
    if not passed:raise ValueError('Pretest feasibility failed; no002test access permitted')
    write(out/'CALIBRATION_FROZEN.json',dict(schema='can-calibration-002-v1',cutoffs=cuts,counts=json_safe(reports),hashes=hashes,feasibility_sha256=sha(out/'PRETEST_FEASIBILITY.json')))


def require_pretest(out,hashes):
    calibration=read(out/'CALIBRATION_FROZEN.json')
    if calibration['hashes']!=hashes or calibration['feasibility_sha256']!=sha(out/'PRETEST_FEASIBILITY.json') or read(out/'PRETEST_FEASIBILITY.json')['passed'] is not True:raise ValueError('Pretest release/source binding differs')
    return calibration['cutoffs']


def streamed_events(row,frames,w,decision,paths,cuts,guard=None):
    """Window/event convention plus target evidence, never full frame-score copy."""
    import numpy as np
    from evaluate_002 import decision_windows
    names=decision['names'];ts=frames['timestamp'];elapsed=ts-ts[0];events=[]
    for number,(a,b) in enumerate(row['_intervals']):
        if guard:guard()
        positive=np.flatnonzero((frames['label']==1)&(elapsed>=a)&(elapsed<=b));eligible=np.zeros(len(w['start']),bool)
        if len(positive):
            k=np.searchsorted(positive,w['start']);eligible=(k<len(positive))&(positive[np.minimum(k,len(positive)-1)]<=w['end'])&w['valid']
        events.append(dict(number=number,positive=positive,eligible=eligible,start_time=float(ts[positive[0]]) if len(positive) else None,
            crossings=np.zeros(9,np.int64),forced=np.zeros(9,np.int64),after=np.zeros(9,np.int64),first=[None]*9))
    for path in paths:
        if guard:guard()
        receipt=read(path/'COMPLETE.json');lo,hi=receipt['start_row'],receipt['stop_row']
        local=np.flatnonzero(frames['label'][lo:hi]==1)
        if not len(local):continue
        score=np.load(path/'FRAME_SCORES.npy',mmap_mode='r',allow_pickle=False);warning=np.load(path/'CORE_WARNING.npy',mmap_mode='r',allow_pickle=False)
        d=decision_windows(dict(score=score[local],core_warning=warning[local]),cuts);global_rows=local+lo
        for event,(a,b) in zip(events,row['_intervals']):
            take=(elapsed[global_rows]>=a)&(elapsed[global_rows]<=b)
            if not take.any():continue
            selected=global_rows[take];cross=d['flag'][take];forced=d['forced'][take]
            event['crossings']+=cross.sum(0);event['forced']+=forced.sum(0)
            after=ts[selected]>=event['start_time']+1;event['after']+=(cross&after[:,None]).sum(0)
            for column in range(9):
                hit=np.flatnonzero(cross[:,column])
                if len(hit) and event['first'][column] is None:event['first'][column]=float(ts[selected[hit[0]]])
    result={name:[] for name in names}
    for event in events:
        if guard:guard()
        positive=event['positive'];after=int((ts[positive]>=event['start_time']+1).sum()) if len(positive) else 0
        for column,name in enumerate(names):
            hits=np.flatnonzero(event['eligible']&decision['flag'][:,column]);cross=int(event['crossings'][column])
            result[name].append(dict(capture=row['capture'],family=row['family'],derived='_masquerade' in row['capture'],event=event['number'],
                status='hit' if len(hits) else 'miss' if event['eligible'].any() else 'unscorable',
                delay_s=float(ts[w['end'][hits[0]]]-event['start_time']) if len(hits) else None,
                positive_frames=len(positive),positive_frame_crossings=cross,unsupported_positive_frames=0,novel_positive_frames=int(event['forced'][column]),
                positive_frames_after_first_second=after,crossings_after_first_second=int(event['after'][column]),positive_frame_crossing_fraction=cross/len(positive) if len(positive) else None,
                positive_frame_delay_s=event['first'][column]-event['start_time'] if event['first'][column] is not None else None,
                interpretation='Window hit may be collateral; frame crossing is statistical surprise/mandatory warning on immutable positive frame, not authenticated attribution'))
    return result


def merge_counts(target,source):
    for key,value in source.items():
        if isinstance(value,dict):merge_counts(target.setdefault(key,{}),value)
        else:target[key]=target.get(key,0)+value


def finalize_results(out,rows,intervals,hashes,reference001,budget,conservation=None):
    import numpy as np
    from evaluate_002 import DATA,decision_windows
    from evaluate_runner import summarize,burden,primary
    if (out/'RESULTS.json').exists():raise ValueError('Completed results are immutable')
    cuts=require_pretest(out,hashes);records=[];events={};triage={};timings={seed:[] for seed in SEEDS};names=None
    # Bounded per-capture work is already durable. Only pooled window arrays are
    # retained here because exact global AP requires the complete fixed cohort.
    total_windows=sum(max(0,(r['rows']-64)//32+1) for r in rows)
    working_estimate=total_windows*1024+128*1024**2
    if working_estimate>2*1024**3:raise ValueError('Pooled aggregation exceeds fixed working-array budget')
    budget.check(planned_extra_bytes=16*1024**2)
    details_by_capture={};aggregate_hashes={}
    for row in rows:
        budget.check()
        path=require_aggregation(out,'test',row,hashes,budget,intervals[row['capture']],cuts)
        aggregate_hashes[str(path/'COMPLETE.json')]=sha(path/'COMPLETE.json',budget.check)
        w=read_npz(path/'WINDOWS.npz');details=read(path/'DETAILS.json');details_by_capture[row['capture']]=details
        decision=decision_windows(w,cuts);names=decision['names'];records.append((row,w,decision))
        for name,values in details['events'].items():events.setdefault(name,[]).extend(values)
        for entry in details['timings']:timings[entry['seed']].append(entry)
        triage[row['capture']]=details['triage']
    result_identity=dict(input_binding_sha256=binding(hashes),aggregate_hashes=aggregate_hashes,cutoffs=cuts)
    results={}
    for column,name in enumerate(names):
        budget.check()
        result_parent=out/'result-cursor'/name
        recovered=None
        for prior in sorted(result_parent.glob('attempt-*')):
            budget.check()
            if not (prior/'COMPLETE.json').exists():continue
            receipt=read(prior/'COMPLETE.json')
            if receipt.get('identity')!=result_identity or receipt.get('result_sha256')!=sha(prior/'RESULT.json',budget.check):raise ValueError('Result cursor binding differs')
            recovered=read(prior/'RESULT.json');break
        if recovered is not None:results[name]=recovered;continue
        from evaluate_002 import attempt_path
        result_path=attempt_path(result_parent)
        selected=[];si=column//3;seed=SEEDS[si];mode=column%3
        for row,w,d in records:
            budget.check()
            n=len(w['label']);record=dict(row=row,label=w['label'],valid=w['valid'],novelty=d['forced'][:,column],unsupported=np.zeros((n,1),bool),score=d['margin'][:,column:column+1],flag=d['flag'][:,column:column+1],residual_alert=d['statistical'][:,column:column+1])
            if row['role']=='benign':
                record['clean']=[details_by_capture[row['capture']]['clean'][name]]
            selected.append(record)
        result=summarize(selected,0);result['events']=events[name]
        result['channel_policy']='Common helper novelty means all mandatory A warnings; residual means fixed A/B statistical union. Distinct reasons and B triage remain visible.'
        for cohort,derived in (('original',False),('derived',True)):
            subset=[e for e in events[name] if e['derived']==derived];delays=[e['delay_s'] for e in subset if e['status']=='hit'];scorable=sum(e['status']!='unscorable' for e in subset)
            result.setdefault('event_summary',{})[cohort]=dict(hit=sum(e['status']=='hit' for e in subset),miss=sum(e['status']=='miss' for e in subset),unscorable=sum(e['status']=='unscorable' for e in subset),hit_rate=sum(e['status']=='hit' for e in subset)/scorable if scorable else None,
                median_delay_s=float(np.median(delays)) if delays else None,p95_delay_s=float(np.quantile(delays,.95)) if delays else None,positive_frames=sum(e['positive_frames'] for e in subset),positive_frame_crossings=sum(e['positive_frame_crossings'] for e in subset),positive_frames_after_first_second=sum(e['positive_frames_after_first_second'] for e in subset),crossings_after_first_second=sum(e['crossings_after_first_second'] for e in subset))
        entries=timings[seed];component='Bfull' if mode==0 else 'Bmetadata';latency=[(e['forward_only_seconds']['A']+(e['forward_only_seconds'][component] if mode!=2 else 0))/e['rows'] for e in entries]
        result['forward_latency']=dict(median_seconds_per_row=float(np.median(latency)),p95_seconds_per_row=float(np.quantile(latency,.95)),device=entries[0]['device'],scope='Unchanged synchronized A plus selected B-mode network forward batch time divided by rows; excludes feature building/transfers/probability scoring; not individual-frame latency')
        result['component_channels']={}
        for cohort in ('primary','full'):
            counts={channel:dict(tp=0,fp=0,alerted_windows=0) for channel in ('A_statistical','B_statistical','mandatory_warning','union')}
            for row,w,d in records:
                budget.check()
                if cohort=='primary' and not primary(row):continue
                a=w['score'][:,3*si]>cuts[str(seed)][0];b=np.zeros(len(a),bool) if mode==2 else w['score'][:,3*si+1+mode]>cuts[str(seed)][1+mode]
                for channel,flags in (('A_statistical',a),('B_statistical',b),('mandatory_warning',w['core_warning'][:,si]),('union',d['flag'][:,column])):
                    flag=flags&w['valid'];counts[channel]['tp']+=int((flag&w['label']).sum());counts[channel]['fp']+=int((flag&~w['label']).sum());counts[channel]['alerted_windows']+=int(flag.sum())
            result['component_channels'][cohort]=dict(counts=counts,interpretation='Overlapping channels; never sum as disjoint attribution')
        parameters=read(out/'MODEL_PARAMETERS.json')[str(seed)];result['parameters']=parameters['A']+(parameters['B'] if mode!=2 else 0);result['goal_complete']=False;results[name]=result
        if conservation:conservation()
        budget.check();write(result_path/'RESULT.json',result)
        write(result_path/'COMPLETE.json',dict(identity=result_identity,result_sha256=sha(result_path/'RESULT.json',budget.check)))
    variation={}
    for mode in ('full','metadata','Aonly'):
        values=[results[mode+'_'+str(seed)]['original_macro_recall'] for seed in SEEDS]
        variation[mode]=dict(original_macro_recall=dict(values=values,mean=float(np.mean(values)),population_std=float(np.std(values))))
        for cohort in ('primary','full'):
            variation[mode][cohort]={metric:dict(values=[results[mode+'_'+str(seed)][cohort][metric] for seed in SEEDS],mean=float(np.mean([results[mode+'_'+str(seed)][cohort][metric] for seed in SEEDS])),population_std=float(np.std([results[mode+'_'+str(seed)][cohort][metric] for seed in SEEDS]))) for metric in ('precision','recall','f1','average_precision')}
    saved={key:value for key,value in read(reference001)['results'].items() if key in ('fixed_original_combined_42','decoded_context_42','decoded_own_42','raw_context_42')}
    if conservation:conservation()
    budget.check()
    write(out/'RESULTS.json',dict(schema='can-evaluation-002-v1',execution_schema='can-chunked-evaluation-002-v1',results=results,seed_variation=variation,triage=triage,hash_bound_saved_references=saved,reference_source_sha256=sha(reference001),goal_complete=False,execution_amendment_sha256=AMENDMENT_SHA,
        limitations='External B grouping; repeatedly exposed ROAD development captures; undecided practical alert budget. Independent saved-result review required;70percent metrics cannot certify industry-grade security.'))


def guarded_context(old,features,experiment,out,review,budget):
    """Guard unchanged context and its model-loader hash globals, then restore."""
    import reference_002 as reference
    old_sha=old.sha;feature_sha=features.file_sha;reference_sha=reference.sha
    try:
        guarded=lambda path:sha(path,budget.check)
        old.sha=guarded;features.file_sha=guarded;reference.sha=guarded
        return old.context(experiment,out,review,budget)
    finally:
        old.sha=old_sha;features.file_sha=feature_sha;reference.sha=reference_sha


def execute(args):
    experiment,out=validate_locations(args.experiment,args.out)
    # Never claim or modify an existing foreign output, even on failed context.
    owner=output_preflight(experiment,out,args.review,args.stage)
    with numerical_lease(ROOT,'evaluate-002-chunked-'+args.stage,out=out):
        budget=Budget(out);budget.check()
        required=[Path(__file__).resolve(),Path(__file__).with_name('chunked_state_002.py').resolve()]
        release=read(args.review)
        if Path(args.execution_amendment).resolve()!=AMENDMENT.resolve() or sha(AMENDMENT,budget.check)!=AMENDMENT_SHA or release.get('review_receipts',{}).get(str(AMENDMENT.resolve()))!=AMENDMENT_SHA:raise ValueError('Exact execution-only amendment must be bound in phase release')
        check_review(args.review,required,'evaluate-chunked')
        require_actual_parity(experiment,release,budget)
        accepted_allocation(experiment,release,budget)
        if not out.exists():
            out.mkdir();write(out/'OWNER.json',owner)
        status=dict(status='starting',stage=args.stage,pid=os.getpid(),capture=args.capture,chunk=args.chunk)
        try:
            import evaluate_002 as old
            import features_002 as features
            # Scoped guard injection into unchanged context's hash loops. No
            # accepted source is edited; restore globals even on load failure.
            dataset,models,normalizers,references,rows,intervals,hashes,reference001=guarded_context(old,features,experiment,out,args.review,budget)
            # Add every packed artifact to end-of-phase conservation, with
            # deadline callbacks during each streaming hash.
            for shard in dataset.manifest['shards']:
                directory=Path(shard['directory']);receipt=directory/'COMPLETE.json'
                hashes[str(receipt)]=shard['completion_sha256']
                for name,digest in read(receipt)['files'].items():hashes[str(directory/name)]=digest
            for key in ('qualification','base_counts','native_layout'):
                entry=dataset.manifest[key];hashes[entry['path']]=entry['sha256']
            conservation=lambda:conserve(hashes,budget)
            layout=dict(schema='can-chunked-evaluation-002-v1',max_source_rows_per_chunk=MAX_ROWS,boundary_tail_rows=63,
                typed_state='Exact uint8 payload/DLC, float64 timestamps, int64 ordinal refs/nextrow; hash-chained before/after state and tail',
                window_policy='Original globally anchored64/hop32 including cross-chunk windows; original immutable labels/gap validity; no fullscore copy',execution_amendment_sha256=AMENDMENT_SHA)
            if (out/'EXECUTION_LAYOUT.json').exists():
                if read(out/'EXECUTION_LAYOUT.json')!=layout:raise ValueError('Immutable chunk execution layout differs')
            else:write(out/'EXECUTION_LAYOUT.json',layout)
            if args.stage in ('calibration-chunk','test-chunk','aggregate-capture'):
                phase='calibration' if args.stage=='calibration-chunk' else 'test'
                cuts=require_pretest(out,hashes) if phase=='test' else None
                row=next((row for row in rows['cal' if phase=='calibration' else 'test'] if row['capture']==args.capture),None)
                if row is None:raise ValueError('Exact source capture required')
                if args.stage=='aggregate-capture':path=aggregate_capture(out,phase,row,hashes,budget,intervals[row['capture']],cuts,conservation)
                else:
                    if args.chunk is None:raise ValueError('Exact chunk index required')
                    path=run_chunk(out,phase,row,args.chunk,dataset,models,normalizers,hashes,budget,conservation)
                status['completed_artifact']=str(path)
            elif args.stage=='finalize-calibration':finalize_calibration(out,dataset,models,references,rows['cal'],hashes,budget,conservation)
            else:finalize_results(out,rows['test'],intervals,hashes,reference001,budget,conservation)
            conservation();status.update(status='complete',wall_seconds=time.monotonic()-budget.started)
            if args.stage=='finalize':write(out/'EVALUATION_COMPLETE.json',dict(complete=True,results_sha256=sha(out/'RESULTS.json',budget.check),frozen_sha256=sha(out/'FROZEN.json',budget.check),calibration_sha256=sha(out/'CALIBRATION_FROZEN.json',budget.check),execution_layout_sha256=sha(out/'EXECUTION_LAYOUT.json',budget.check),execution_amendment_sha256=AMENDMENT_SHA,independent_acceptance_pending=True,goal_complete=False))
            return status
        except BaseException:
            status.update(status='failed',traceback=traceback.format_exc());write(out/('FAILURE-'+str(time.time_ns())+'.json'),status);raise
        finally:write(out/'status.json',status)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--experiment',default=str(DEFAULT));parser.add_argument('--out',required=True);parser.add_argument('--review',required=True);parser.add_argument('--execution-amendment',default=str(AMENDMENT));parser.add_argument('--stage',choices=('calibration-chunk','finalize-calibration','test-chunk','aggregate-capture','finalize'),required=True);parser.add_argument('--capture');parser.add_argument('--chunk',type=int)
    print(json.dumps(execute(parser.parse_args())))
