"""Sparse frozen-model case accounting; never fitting or an accuracy benchmark.

Importing this module does not import Torch, open captures, or acquire a GPU.
Real execution requires completed v5 scoring, both hash-bound independent
audits, a free owned numerical lease, and explicit --execute.
"""
import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import contextlib
import csv
import hashlib
import json
import shutil
import time
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parents[2]
ROOT = BASE/'outputs/detector-engineering/autonomous'
BRIEF = ROOT/'CASE_DIAGNOSTIC_BRIEF_001.json'
CONFIGS = ('raw_context', 'decoded_own', 'decoded_context')
NAMES = tuple(c+'_'+str(s) for c in CONFIGS for s in (42, 43, 44))
# Predeclared before case execution. Units: standardized squared row residual.
# Batch size can change float32 GEMM order. This permits small rounding only;
# every saved alarm remains exact, including observations close to a cutoff.
ATOL, RTOL = 1e-5, 1e-5


def require(condition, message):
    if not condition: raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')


def digest(path, guard=lambda: None):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4*1024**2), b''):
            guard(); h.update(chunk)
    return h.hexdigest()


def finite(value):
    return float(value) if np.isfinite(value) else None


def choose_cases(brief, published, metadata):
    published = {r['id']: r for r in published['captures']}
    prepared = {r['capture']: r for r in metadata['segments']}
    cases = []
    for definition in brief['case_selection']['original_captures']:
        original = definition['capture']
        for name in (original, original+'_masquerade'):
            if name not in prepared:
                require(name != original, 'Missing fixed original: '+name)
                continue
            row, source = prepared[name], published[name]
            require(row['split']=='test' and row['role']=='attack', 'Case must belong to immutable test population')
            require(row['family']==source['family']==definition['family'], 'Case family differs')
            require(source['interval_timebase']=='capture_elapsed', 'Wrong interval timebase')
            require(source['attack_intervals']==[definition['published_interval_elapsed_s']], 'Published interval definition changed')
            patterns = source['attack_patterns']
            require(len(patterns)==1, 'Unexpected attack-pattern count')
            expected_id = definition['target_ID']
            actual_id = patterns[0]['id']
            require((expected_id=='*' and actual_id.upper() in ('XXX','*')) or actual_id.lower()==expected_id.lower(), 'Published target ID differs')
            require(patterns[0]['data'].upper()==definition['label_pattern'], 'Published label pattern differs')
            cases.append(dict(row=row, definition=definition, intervals=source['attack_intervals'], source_definition=source))
    require(len(cases)==11 and len({c['row']['family'] for c in cases})==6, 'Expected six originals and five existing derived cases')
    return cases


def earliest_window(row, count):
    # First hop32 window whose end>=row. Do not shift invalid/tail anchors.
    index = max(0, (int(row)-63+31)//32)
    return index if index*32+63<count and index*32<=row else None


def select_anchors(frames, interval, target):
    start, end = interval
    elapsed = frames['timestamp']-frames['timestamp'][0]
    match = (frames['label']==1) & (elapsed>=start) & (elapsed<=end)
    if target != '*': match &= frames['can_id']==int(target, 16)
    positive = np.flatnonzero(match)
    requested = [('onset', start), ('quarter_second', start+.25), ('one_second', start+1), ('midpoint', (start+end)/2), ('last', end)]
    anchors, seen = [], set()
    def geometry_status(window):
        if window is None:return 'incomplete_or_unavailable'
        times=frames['timestamp'][window*32:window*32+64]
        if not np.isfinite(times).all() or np.any(np.diff(times)<0):return 'invalid_timestamp'
        return 'invalid_bus_gap' if np.any(np.diff(times)>1) else 'valid'
    for name, when in requested:
        available = positive[elapsed[positive]<=when] if name=='last' else positive[elapsed[positive]>=when]
        row = int(available[-1 if name=='last' else 0]) if len(available) else None
        window=earliest_window(row,len(frames)) if row is not None else None
        if row is not None and row in seen:
            anchors.append(dict(anchor=name,requested_elapsed=when,status='duplicate',row=row,window=window,window_status=geometry_status(window)));continue
        if row is not None: seen.add(row)
        anchors.append(dict(anchor=name, requested_elapsed=when, status='selected' if row is not None else 'unavailable', row=row,
                            window=window,window_status=geometry_status(window)))
    first = int(positive[0]) if len(positive) else None
    pre_window = (first-64)//32 if first is not None and first>=64 else None
    before=np.flatnonzero((elapsed<start)&(frames['can_id']==int(target,16))) if target!='*' else np.empty(0,np.int64)
    return dict(anchors=anchors,pre_event_window=pre_window,pre_event_window_status=geometry_status(pre_window),
                pre_event_target_row=int(before[-1]) if len(before) else None,
                pre_event_target_status='available' if len(before) else 'wildcard_no_single_target_ID' if target=='*' else 'no_earlier_target',
                first_positive_row=first, interval=list(interval))


def bit_mapping(layout, ident, pattern, dlc):
    require(len(pattern)==16, 'Pattern must describe eight bytes')
    supported = {8*b+k for b in range(min(int(dlc),8)) if pattern[2*b:2*b+2]!='XX' for k in range(8)}
    result = []; covered=set()
    for spec in layout.specs:
        if spec['can_id']!=int(ident): continue
        bits = set(spec['positions']) if spec['kind']=='signal' else {8*spec['byte']+k for k in range(8) if spec['mask']&(1<<k)}
        intersection = sorted(bits & supported)
        field_active=all(bit//8<int(dlc) for bit in bits)
        if intersection:
            result.append(dict(slot=spec['slot'],bits=intersection,active=field_active,
                               unavailable_reason=None if field_active else 'Complete field extends beyond DLC'))
            if field_active:covered.update(intersection)
    return dict(pattern_active_bits=sorted(supported), candidate_fields=result, unsupported_bits=sorted(supported-covered),
                interpretation='Conservative pattern-byte labeling support, not proof all bits changed or physical semantics.',
                reverse_pattern_contrast_bit=19 if pattern[4:6] in ('04','0C') else None,
                contrast_provenance='04 XOR 0C =08 in byte2; arithmetic contrast only; not independently verified physical field.')


def row_account(prediction, target, active, codes):
    error = (np.asarray(prediction, np.float32)-np.asarray(target,np.float32))**2
    active = np.asarray(active,bool)
    require(np.isfinite(error[active]).all(), 'Nonfinite active field error')
    counts = active.sum(1)
    score = np.divide(np.where(active,error,0).sum(1), counts,
                      out=np.full(len(error),np.nan,np.float32), where=(codes>0)&(counts>0))
    contribution = np.divide(np.where(active,error,0), counts[:,None], out=np.zeros_like(error), where=counts[:,None]>0)
    return score, error, counts, contribution


def window_account(score, novelty, unsupported, threshold, valid):
    supported=np.isfinite(score)
    maximum=float(np.max(score[supported])) if supported.any() else np.nan
    peak=int(np.flatnonzero(supported & (score==maximum))[0]) if supported.any() else None
    novel, unavailable=bool(np.any(novelty)), bool(np.any(unsupported))
    require(np.all(supported|novelty|unsupported), 'Unaccounted unavailable row')
    residual=bool(maximum>threshold)
    return dict(score=finite(maximum), peak=peak, tied_peaks=np.flatnonzero(supported&(score==maximum)).tolist(),
                novelty=novel, unsupported=unavailable, residual_alert=residual,
                raw_flag=residual or novel or unavailable, valid=bool(valid),
                eligible_alert=bool(valid and (residual or novel or unavailable)))


class SparseContinuity:
    def __init__(self, runs): self.runs=runs
    def __getitem__(self, rows): return np.array([self.runs[int(i)] for i in np.asarray(rows).reshape(-1)]).reshape(np.asarray(rows).shape)


def sparse_capture(frames, layout, selected, guard=lambda: None):
    """One sequential state pass; retain only required latest2/context sources.

    Selection and immutable SHA verification are separate documented reads.
    No decoded capture cache or global feature matrix is constructed.
    """
    from inference_features import StreamingCapture
    wanted=set(map(int,selected)); need=set(wanted); runs={}; latest={}; epoch=0; previous=None
    tracked=set(layout.groups)|set(map(int,frames['can_id'][np.asarray(sorted(wanted),np.int64)]))
    # Unknown IDs unrelated to any query never affect requested own-history or
    # known-ID context. Do not accumulate their state across the full capture.
    def state_bytes():return 200*len(need)+96*len(runs)+200*len(latest)
    require((len(wanted)*(len(layout.groups)+3)*296+400*len(tracked))<=128*1024**2,
            'Conservative sparse Python-state bound exceeds128MiB')
    maximum_tracked=0;maximum_state_bytes=0
    for row in range(max(wanted,default=-1)+1):
        if row%32768==0:
            guard();require(state_bytes()<=128*1024**2,'Sparse Python-state budget exceeded')
        timestamp=float(frames['timestamp'][row]); ident=int(frames['can_id'][row])
        require(np.isfinite(timestamp) and (previous is None or timestamp>=previous), 'Malformed timestamp order')
        if previous is not None and timestamp-previous>1:
            epoch+=1
            for history in latest.values():
                for old in history:
                    if old not in need:runs.pop(old,None)
            latest.clear()
        if ident not in tracked:
            previous=timestamp
            continue
        if row in wanted:
            for source_id, history in latest.items():
                if source_id in layout.groups: need.add(history[-1])
            need.update(latest.get(ident, []))
        # Runs can be kept for all rows until final pruning: bounded integer dict
        # would scale poorly, so only preserve rows currently retained/latest.
        runs[row]=epoch
        history=latest.setdefault(ident,[]); history.append(row)
        if len(history)>2:
            old=history.pop(0)
            if old not in need: runs.pop(old,None)
        maximum_tracked=max(maximum_tracked,len(latest));maximum_state_bytes=max(maximum_state_bytes,state_bytes())
        previous=timestamp
    source={int(i):[] for i in np.unique(frames['can_id'][np.array(sorted(need),np.int64)])}
    for row in sorted(need): source[int(frames['can_id'][row])].append(row)
    cap=StreamingCapture.__new__(StreamingCapture);cap.frames=frames;cap.layout=layout
    cap.indexes={i:np.asarray(rows,np.int64) for i,rows in source.items()};cap.continuity=SparseContinuity({i:runs[i] for i in need})
    cap.diagnostic_state=dict(tracked_id_bound=len(tracked),maximum_tracked_ids=maximum_tracked,
                              maximum_estimated_python_bytes=maximum_state_bytes,retained_source_rows=len(need))
    return cap


class Budget:
    def __init__(self, out): self.out=Path(out);self.started=time.monotonic()
    def check(self):
        require(time.monotonic()-self.started<=1200, 'Twenty-minute diagnostic deadline reached; preserve partial outputs')
        require(shutil.disk_usage(self.out if self.out.exists() else self.out.parent).free>=8*1024**3, 'Requires eight GiB free disk')
        require(sum(p.stat().st_size for p in self.out.glob('*') if p.is_file())<=128*1024**2, 'Output budget exceeded')
        if os.name=='nt':
            import ctypes
            class Memory(ctypes.Structure):
                _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('totalPhys','availPhys','totalPageFile','availPageFile','totalVirtual','availVirtual','availExtendedVirtual')]
            state=Memory();state.length=ctypes.sizeof(state)
            require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)), 'RAM inspection failed')
            require(state.availPhys>=1.5*1024**3, 'Requires1.5GiB free RAM')
    def arrays(self,*arrays): require(sum(a.nbytes for a in arrays)<=512*1024**2, 'Working array budget exceeded')


@contextlib.contextmanager
def lease(root):
    lock=Path(root)/'COORDINATOR.lock';ledger_path=Path(root)/'EXPERIMENT_LEDGER.json'
    ledger=read(ledger_path);require(ledger.get('owned_numerical_job') is None, 'Numerical owner remains active/unreconciled')
    with lock.open('x') as stream: json.dump(dict(pid=os.getpid(),kind='case-diagnostic-001'),stream)
    try:
        ledger=read(ledger_path);require(ledger.get('owned_numerical_job') is None, 'Numerical lease raced with coordinator')
        ledger['owned_numerical_job']=dict(pid=os.getpid(),kind='case-diagnostic-001')
        temp=ledger_path.with_suffix('.diagnostic.tmp');temp.write_text(json.dumps(ledger,indent=2));os.replace(temp,ledger_path)
        yield
    finally:
        ledger=read(ledger_path)
        if (ledger.get('owned_numerical_job') or {}).get('pid')==os.getpid():
            ledger['owned_numerical_job']=None
            temp=ledger_path.with_suffix('.diagnostic.tmp');temp.write_text(json.dumps(ledger,indent=2));os.replace(temp,ledger_path)
        if read(lock).get('pid')==os.getpid():lock.unlink()


def prerequisites(evaluation, core_path, events_path, guard):
    evaluation=Path(evaluation).resolve(); frozen=read(evaluation/'FROZEN.json')
    require(frozen.get('schema')=='causal-evaluation-v5', 'Requires completed reviewed v5, never failed v4')
    require(read(evaluation/'status.json').get('status')=='complete' and not (evaluation/'FAILURE.json').exists(), 'Evaluation not completed cleanly')
    require(read(evaluation/'RESULTS.json').get('schema')=='causal-evaluation-v5', 'Result schema differs')
    bindings=dict(results_sha256=digest(evaluation/'RESULTS.json',guard),calibration_sha256=digest(evaluation/'CALIBRATION_FROZEN.json',guard),frozen_sha256=digest(evaluation/'FROZEN.json',guard),reviewed_release_sha256=digest(ROOT/'EVALUATOR_READY.json',guard))
    all_hashes=dict(frozen['hashes'])
    def bind(paths):
        for path,value in paths.items():
            require(path not in all_hashes or all_hashes[path].lower()==value.lower(), 'Conflicting hash chain: '+path)
            all_hashes[path]=value
    bind({str(evaluation/name):digest(evaluation/name,guard) for name in ('RESULTS.json','FROZEN.json','CALIBRATION_FROZEN.json','status.json')})
    audits=[]
    for path,schema,module in ((core_path,'independent-saved-evaluation-audit-v1','audit_results'),(events_path,'independent-events-targets-seeds-audit-v1','audit_events')):
        receipt=read(path)
        require(receipt.get('passed') is True and receipt.get('schema')==schema, 'Independent audit absent/failed')
        require(Path(receipt['evaluation']).resolve()==evaluation, 'Audit refers to another evaluation')
        for key,value in bindings.items(): require(receipt.get(key)==value, 'Audit hash binding differs: '+key)
        for key,file in (('auditor_sha256',module+'.py'),('fixture_sha256','test_'+module+'.py')):
            require(receipt.get(key)==digest(Path(__file__).with_name(file),guard), 'Auditor source/fixture changed')
        for capture in receipt['capture_receipts']:
            for name,value in capture.get('artifacts',capture.get('artifact_hashes',{})).items():
                bind({str(evaluation/name):value})
        all_hashes[str(Path(path).resolve())]=digest(path,guard);audits.append(receipt)
    experiment=evaluation.parent
    for config in CONFIGS:
        manifest=read(experiment/config/'manifest.json');bind(manifest['source_hashes'])
        for seed in (42,43,44): bind(read(experiment/'models'/config/f'seed-{seed}'/'config.json')['hashes'])
    for path,value in all_hashes.items(): require(digest(path,guard).lower()==value.lower(),'Hash-chain mismatch: '+path)
    for name in ('GOAL_CONTRACT.json','EXPERIMENT_BRIEF_001.json','INTERPRETATION_GUARDS_001.json','CASE_DIAGNOSTIC_BRIEF_001.json'):
        all_hashes[str(ROOT/name)]=digest(ROOT/name,guard);read(ROOT/name)
    all_hashes[str(Path(__file__))]=digest(__file__,guard)
    all_hashes[str(Path(__file__).with_name('test_case_diagnostic_001.py'))]=digest(Path(__file__).with_name('test_case_diagnostic_001.py'),guard)
    return all_hashes


class CurrentMutation:
    """Read-only overlay: mutate exactly one current payload, never its past."""
    def __init__(self,frames,row): self.frames,self.row=frames,int(row)
    def __len__(self): return len(self.frames)
    def __getitem__(self,key):
        if isinstance(key,str):return self.frames[key]
        out=self.frames[key].copy();ordinals=np.arange(len(self.frames))[key] if isinstance(key,slice) else np.asarray(key)
        out['payload'][ordinals==self.row]^=np.uint8(255)
        return out


def fields_record(layout,ident,actual,prediction,y,active,error,contribution,normalization):
    norm=normalization.get(int(ident));records=[]
    for spec in layout.specs:
        if spec['can_id']!=int(ident):continue
        slot=spec['slot']; observed=bool(active[slot])
        scale=float(norm['scale'][slot]);mean=float(norm['mean'][slot])
        fitting_count=int(norm['count'][slot]) if 'count' in norm else None
        raw_std_status=('unavailable_fitting_count_unknown' if fitting_count is None else
                        'unavailable_no_observations' if fitting_count==0 else
                        'exact_scale_above_floor' if scale>1 else 'unavailable_bounded_zero_to_one')
        records.append(dict(definition=spec,active=observed,current=float(actual[slot]) if observed else None,
            prediction=float(prediction[slot])*scale+mean,standardized_target=float(y[slot]),
            standardized_prediction=float(prediction[slot]),squared_standardized_error=float(error[slot]) if observed else None,
            exact_row_contribution=float(contribution[slot]) if observed else 0.,training_mean=mean,training_scale=scale,
            training_raw_std=scale if fitting_count is not None and fitting_count>0 and scale>1 else None,
            raw_std_status=raw_std_status,scale_floor=1.,training_count=fitting_count,
            fitting_field_observed=fitting_count>0 if fitting_count is not None else None))
    return records


def execute(args):
    evaluation=Path(args.evaluation).resolve();experiment=evaluation.parent;out=Path(args.out).resolve()
    valid_name=out.name=='case-diagnostic-001' or (out.name.startswith('case-diagnostic-001-attempt-') and out.name.rsplit('-',1)[-1].isdigit())
    require(out.parent==experiment and valid_name, 'Use fresh case-diagnostic-001 or case-diagnostic-001-attempt-N child')
    with lease(ROOT):
        budget=Budget(out);created=False
        try:
            budget.check();hashes=prerequisites(evaluation,args.core_audit,args.events_audit,budget.check)
            brief=read(BRIEF);data=Path(brief['immutable_sources']['prepared_root']);metadata=read(data/'metadata.json')
            published_path=Path(brief['immutable_sources']['attack_manifest']);published=read(published_path)
            cases=choose_cases(brief,published,metadata)
            out.mkdir(exist_ok=False);created=True
            selections=[]
            # Selection is score-blind; only published definitions and immutable
            # source identity/labels/timestamps determine rows and windows.
            for case in cases:
                frames=np.load(data/case['row']['file'],mmap_mode='r',allow_pickle=False)
                case['events']=[select_anchors(frames,pair,case['definition']['target_ID']) for pair in case['intervals']]
                selections.append(case);budget.check()
            write(out/'CASE_SELECTION.json',dict(cases=selections,hashes=hashes,tolerance=dict(atol=ATOL,rtol=RTOL,units='standardized squared row residual',flag_parity='exact',predeclared=True),
                state_pass='One sequential causal-state scan per selected capture. Source hashing and score-blind label/anchor selection are separate read-only passes.',physical_mapping='External anonymous definitions; candidate support only.'))
            # Only now may frozen-model inference libraries initialize.
            import torch
            from network import Predictor
            from decoder import parse
            from packed_layout import PackedLayout
            from coordinator import process_live
            budget.check()
            torch.set_num_threads(2)
            require(not process_live(read(evaluation/'status.json')['pid']), 'Completed scorer PID still live; reconcile before replay')
            device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            messages=parse((ROOT/'external_reference/anonymized.dbc').read_text());vocab=np.load(data/'vocabulary.npy',allow_pickle=False)
            layouts={mode:PackedLayout(messages,vocab,mode) for mode in ('raw','decoded')}
            norms={mode:{int(k):v for k,v in read(experiment/(mode+'-normalization.json')).items()} for mode in layouts}
            thresholds=read(evaluation/'CALIBRATION_FROZEN.json')['thresholds'];models={}
            for config in CONFIGS:
                for seed in (42,43,44):
                    folder=experiment/'models'/config/f'seed-{seed}';cfg=read(folder/'config.json')
                    require(cfg.get('epochs')==20 and cfg.get('pilot_steps')==0, 'Unexpected training length/pilot')
                    model=Predictor(cfg['input_dim'],cfg['slots'],cfg['vocab_size']).to(device)
                    checkpoint=torch.load(folder/'model.pt',map_location=device,weights_only=False)
                    require(checkpoint['epoch']==20, 'Incomplete frozen checkpoint')
                    model.load_state_dict(checkpoint['model']);model.eval();models[config+'_'+str(seed)]=model
                    budget.check()
            conservation=[];evidence=[]
            with (out/'CASE_ACCOUNTING.jsonl').open('x',encoding='utf-8') as accounting,(out/'TARGET_TRAJECTORY.csv').open('x',newline='',encoding='utf-8') as trajectory:
                columns=['capture','event','anchor','row','configuration','seed','field_slot','record_json'];writer=csv.DictWriter(trajectory,fieldnames=columns);writer.writeheader()
                for case in cases:
                    capture=case['row']['capture'];frames=np.load(data/case['row']['file'],mmap_mode='r',allow_pickle=False)
                    saved=np.load(evaluation/(capture+'-frame.npy'),mmap_mode='r',allow_pickle=False)
                    saved_novel=np.load(evaluation/(capture+'-novelty.npy'),mmap_mode='r',allow_pickle=False)
                    saved_unsupported=np.load(evaluation/(capture+'-unsupported.npy'),mmap_mode='r',allow_pickle=False)
                    with np.load(evaluation/(capture+'-windows.npz'),allow_pickle=False) as z: windows={key:z[key] for key in ('score','flag','start','end','valid','novelty','unsupported')}
                    window_ids=set();extra=set()
                    for event in case['events']:
                        if event['pre_event_window'] is not None:window_ids.add(event['pre_event_window'])
                        if event['pre_event_target_row'] is not None:extra.add(event['pre_event_target_row'])
                        for anchor in event['anchors']:
                            if anchor.get('window') is not None:window_ids.add(anchor['window'])
                            if anchor.get('row') is not None:extra.add(anchor['row'])
                    requested=np.unique(np.r_[list(extra),np.concatenate([np.arange(w*32,w*32+64) for w in sorted(window_ids)]) if window_ids else np.empty(0,np.int64)]).astype(np.int64)
                    require(len(requested)<=8192, 'Sparse diagnostic exceeds8192rows/capture')
                    # A single state scan uses raw layout ID groups (identical
                    # vocabulary across modes), then shares sparse row indexes.
                    shared=sparse_capture(frames,layouts['raw'],requested,budget.check)
                    budget.arrays(requested,*windows.values())
                    for ci,config in enumerate(CONFIGS):
                        mode='raw' if config=='raw_context' else 'decoded';layout=layouts[mode];normalization=norms[mode]
                        shared.layout=layout;context=config!='decoded_own';count=len(requested)
                        target=np.zeros((count,layout.slots),np.float32);active=np.zeros_like(target,bool);codes=np.zeros(count,np.int64)
                        predictions=np.zeros((count,3,layout.slots),np.float32)
                        # Conservative working-array/state estimate, NOT a
                        # process-RSS or GPU/framework-memory measurement:
                        # live predictions/targets,
                        # selected windows, float64 batch cache plus temporary
                        # normalization/packing arrays and 128MiB framework room.
                        dimension=4*layout.slots+4+(2*layout.width+2*len(vocab) if context else 0)
                        cache_rows=min(len(frames),512*(len(vocab)+3))
                        memory_bound=predictions.nbytes+target.nbytes+active.nbytes+codes.nbytes+sum(v.nbytes for v in windows.values())+4*cache_rows*(9*layout.slots+8)+512*dimension*16+256*1024**2
                        require(memory_bound<=512*1024**2,'Conservative transient working-array bound exceeds512MiB')
                        for lo in range(0,count,512):
                            rows=requested[lo:lo+512];x,y,a,c=shared.build(rows,normalization,context)
                            budget.arrays(x,y,a,c,predictions,target,active,codes,*windows.values());budget.check()
                            target[lo:lo+len(rows)]=y;active[lo:lo+len(rows)]=a;codes[lo:lo+len(rows)]=c
                            with torch.no_grad():
                                tx=torch.from_numpy(x).to(device);tc=torch.from_numpy(c).to(device)
                                for si,seed in enumerate((42,43,44)):predictions[lo:lo+len(rows),si]=models[config+'_'+str(seed)](tx,tc).cpu().numpy()
                        for si,seed in enumerate((42,43,44)):
                            column=3*ci+si;name=config+'_'+str(seed);score,error,counts,contribution=row_account(predictions[:,si],target,active,codes)
                            require(np.array_equal(saved_novel[requested],codes==0), 'Unknown-ID source support differs')
                            require(np.array_equal(saved_unsupported[requested,ci],(codes>0)&(counts==0)), 'Known no-active source support differs')
                            require(np.allclose(contribution.sum(1)[np.isfinite(score)],score[np.isfinite(score)],atol=ATOL,rtol=RTOL), 'Field contributions do not conserve actual row mean')
                            expected=saved[requested,column]
                            require(np.array_equal(np.isnan(score),np.isnan(expected)) and np.allclose(score,expected,atol=ATOL,rtol=RTOL,equal_nan=True), 'Replay row-residual parity failed: '+capture+'/'+name)
                            require(np.array_equal(score>thresholds[name],expected>thresholds[name]), 'Near-cutoff row alarm parity failed')
                            for wi in sorted(window_ids):
                                rows=np.arange(wi*32,wi*32+64);positions=np.searchsorted(requested,rows)
                                require(windows['start'][wi]==rows[0] and windows['end'][wi]==rows[-1], 'Original lattice identity differs')
                                require(np.array_equal(requested[positions],rows), 'Sparse source-row loss')
                                replay_result=window_account(score[positions],saved_novel[rows],saved_unsupported[rows,ci],thresholds[name],windows['valid'][wi])
                                result=window_account(saved[rows,column],saved_novel[rows],saved_unsupported[rows,ci],thresholds[name],windows['valid'][wi])
                                require((result['score'] is None and np.isnan(windows['score'][wi,column])) or result['score']==float(windows['score'][wi,column]), 'Saved exact window maximum differs')
                                require(np.isclose(replay_result['score'] if replay_result['score'] is not None else np.nan,windows['score'][wi,column],atol=ATOL,rtol=RTOL,equal_nan=True), 'Replay window maximum differs')
                                require(replay_result['raw_flag']==bool(windows['flag'][wi,column]),'Replay window alarm differs')
                                require(result['raw_flag']==bool(windows['flag'][wi,column]) and result['novelty']==bool(windows['novelty'][wi]) and result['unsupported']==bool(windows['unsupported'][wi,column]), 'Saved OR alarm differs')
                                peakrow=int(rows[result['peak']]) if result['peak'] is not None else None;peakfields=[]
                                if peakrow is not None:
                                    pos=int(np.searchsorted(requested,peakrow));actual=layout.decode(frames[np.array([peakrow])])[0][0]
                                    peakfields=fields_record(layout,frames['can_id'][peakrow],actual,predictions[pos,si],target[pos],active[pos],error[pos],contribution[pos],normalization)
                                record=dict(capture=capture,configuration=config,seed=seed,window=wi,source_start=int(rows[0]),source_end=int(rows[-1]),prediction_available_at=float(frames['timestamp'][rows[-1]]),cutoff=thresholds[name],saved_score=finite(windows['score'][wi,column]),maximum_source_row=peakrow,tied_maximum_source_rows=rows[np.asarray(result['tied_peaks'],np.int64)].tolist(),replay_maximum_source_row=int(rows[replay_result['peak']]) if replay_result['peak'] is not None else None,replay_window_score=replay_result['score'],maximum_CAN_ID=int(frames['can_id'][peakrow]) if peakrow is not None else None,maximum_active_field_count=int(counts[np.searchsorted(requested,peakrow)]) if peakrow is not None else 0,maximum_fields=peakfields,**result)
                                accounting.write(json.dumps(record,allow_nan=False)+'\n')
                            for ei,event in enumerate(case['events']):
                                trajectory_anchors=list(event['anchors'])
                                if event['pre_event_target_row'] is not None:
                                    trajectory_anchors.append(dict(anchor='pre_event_target_reference',status='selected',row=event['pre_event_target_row'],window=None))
                                for anchor in trajectory_anchors:
                                    if anchor['status']!='selected':continue
                                    row=anchor['row'];pos=int(np.searchsorted(requested,row));ident=int(frames['can_id'][row]);actual=layout.decode(frames[np.array([row])])[0][0]
                                    x,y,a,c=shared.build(np.array([row]),normalization,context)
                                    overlay=CurrentMutation(frames,row);original_frames=shared.frames
                                    try:
                                        shared.frames=overlay;mutated=shared.build(np.array([row]),normalization,context)
                                    finally:shared.frames=original_frames
                                    require(np.array_equal(x,mutated[0]) and np.array_equal(a,mutated[2]) and np.array_equal(c,mutated[3]), 'Current payload leaked into features/support')
                                    mapping=bit_mapping(layout,ident,case['definition']['label_pattern'],frames['dlc'][row])
                                    records=fields_record(layout,ident,actual,predictions[pos,si],target[pos],active[pos],error[pos],contribution[pos],normalization)
                                    for field in records:
                                        slot=field['definition']['slot'];history=[]
                                        for lag in (1,2):
                                            offset=(lag-1)*(2*layout.slots+2);prior=int(shared._previous(np.array([row]),ident,lag)[0])
                                            prior_position=int(np.searchsorted(requested,prior)) if prior>=0 else count
                                            replayed=prior_position<count and requested[prior_position]==prior
                                            history.append(dict(row=prior if prior>=0 else None,strictly_earlier=prior<row if prior>=0 else None,same_continuity=bool(shared.continuity[np.array([prior])][0]==shared.continuity[np.array([row])][0]) if prior>=0 else None,active=bool(x[0,offset+layout.slots+slot]),value_standardized=float(x[0,offset+slot]),age_seconds=float(frames['timestamp'][row]-frames['timestamp'][prior]) if prior>=0 else None,age_encoded=float(x[0,offset+2*layout.slots]),presence=bool(x[0,offset+2*layout.slots+1]),earlier_prediction_standardized=float(predictions[prior_position,si,slot]) if replayed else None,earlier_prediction_status='frozen_replay_selected_row' if replayed else 'outside_selected_replay_no_prediction_claim'))
                                        field.update(history=history,candidate_pattern_support=any(v['slot']==slot for v in mapping['candidate_fields']),mapping=mapping)
                                        writer.writerow(dict(capture=capture,event=ei,anchor=anchor['anchor'],row=row,configuration=config,seed=seed,field_slot=slot,record_json=json.dumps(field,allow_nan=False)))
                                    wi=anchor['window'];is_maximum=bool(saved[row,column]==windows['score'][wi,column]) if wi is not None and np.isfinite(saved[row,column]) else None
                                    accounting.write(json.dumps(dict(kind='target_anchor',capture=capture,event=ei,anchor=anchor['anchor'],row=row,window=wi,is_saved_window_maximum=is_maximum,configuration=config,seed=seed,row_score=finite(score[pos]),saved_row_score=finite(saved[row,column]),active_count=int(counts[pos]),candidate_field_contribution_sum=sum(f['exact_row_contribution'] for f in records if f['candidate_pattern_support']),novelty=bool(saved_novel[row]),unsupported=bool(saved_unsupported[row,ci]),mapping=mapping,fields=records),allow_nan=False)+'\n')
                            conservation.append(dict(capture=capture,model=name,rows=count,windows=len(window_ids),sparse_state=shared.diagnostic_state,conservative_working_bytes=memory_bound,row_scores_close=True,row_flags_exact=True,window_scores_close=True,window_flags_exact=True,causal_input_probe_exact=True))
                            evidence.append(dict(capture=capture,model=name,hypotheses=[dict(name=h['name'],status='undetermined',reason='Requires coordinator review of cited target trajectories, onset/sustained contrast and any missing benign/companion controls.',evidence='CASE_ACCOUNTING.jsonl and TARGET_TRAJECTORY.csv records keyed by capture/model/window/source row',falsification=h.get('falsification')) for h in brief['hypothesis_tests']]))
                        del predictions,target,active,codes
                    accounting.flush();trajectory.flush();budget.check()
            write(out/'CONSERVATION_CHECKS.json',dict(passed=True,checks=conservation,tolerance=dict(atol=ATOL,rtol=RTOL),selected_rows_never_population=True))
            write(out/'CASE_EVIDENCE.json',dict(status='arithmetic_complete_mechanism_review_pending',cases=evidence,no_accuracy_claim=True))
            for path,expected in hashes.items():require(digest(path,budget.check).lower()==expected.lower(),'Input changed during diagnostic: '+path)
            outputs={p.name:digest(p,budget.check) for p in out.iterdir() if p.is_file()}
            write(out/'HASHES.json',dict(inputs=hashes,outputs=outputs,python=os.sys.version,numpy=np.__version__,torch=torch.__version__,device=str(device),pid=os.getpid(),wall_seconds=time.monotonic()-budget.started,all_inputs_unchanged=True,memory_guard='512MiB conservative working-array/state estimate including128MiB framework planning allowance; not measured total processRSS/GPU bound. Actual free RAM>=1.5GiB checked after Torch initialization, model loads, and each batch.'))
            write(out/'status.json',dict(status='complete',mechanism_review='pending',pid=os.getpid(),wall_seconds=time.monotonic()-budget.started))
        except BaseException as error:
            if created:write(out/'FAILURE.json',dict(status='incomplete',error=repr(error),pid=os.getpid(),wall_seconds=time.monotonic()-budget.started,remaining='Reconcile explicit failure; preserve partial cases; use a new attempt-N directory for a justified retry.'))
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation',required=True);parser.add_argument('--core-audit',required=True);parser.add_argument('--events-audit',required=True);parser.add_argument('--out',required=True);parser.add_argument('--execute',action='store_true')
    arguments=parser.parse_args();require(arguments.execute,'Real sparse replay requires explicit --execute after independent code review')
    execute(arguments)
