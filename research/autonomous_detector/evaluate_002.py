"""Owned staged002 calibration, per-capture scoring and final assembly.

Every numerical invocation owns the shared lease before importing Torch. Stages
are explicit: calibration -> test-capture (all32, serially) -> finalize. Failed
capture attempts remain immutable; a fresh attempt recomputes that capture only.
No source/model/reference fitting occurs here. Exposed ROAD is development data.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_key]='2'
import argparse
import json
from pathlib import Path
import time
import traceback
from run_owned_audit import numerical_lease
from reference_002 import ROOT,DEFAULT,read,sha,write,check_review,Budget,load_models,validate_locations,npz_write_bound

DATA=Path('C:/Users/mitch/Documents/cav-security-lab/data/processed/road-capture-v1')
SEEDS=(42,43,44)


def json_safe(value):
    import numpy as np
    if isinstance(value,dict):return {str(k):json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [json_safe(v) for v in value]
    if isinstance(value,np.ndarray):return json_safe(value.tolist())
    if isinstance(value,np.generic):return json_safe(value.item())
    if isinstance(value,float) and not np.isfinite(value):return 'positive_infinity' if value==np.inf else 'negative_infinity' if value==-np.inf else 'unavailable'
    return value


def aggregate_windows(frame,warning,no_evidence,timestamp,labels):
    import numpy as np
    from evaluate_runner import geometry
    starts,ends,valid,continuity=geometry(timestamp)
    scores=np.zeros((len(starts),9),np.float32);forced=np.zeros((len(starts),3),bool)
    bnone=np.ones((len(starts),6),bool);bpartial=np.zeros((len(starts),6),bool)
    for lo in range(0,len(starts),8192):
        ids=starts[lo:lo+8192,None]+np.arange(64);count=len(ids)
        scores[lo:lo+count]=frame[ids].max(1);forced[lo:lo+count]=warning[ids].any(1)
        bnone[lo:lo+count]=no_evidence[ids].all(1);bpartial[lo:lo+count]=no_evidence[ids].any(1)
    prefix=np.r_[0,np.cumsum(labels,dtype=np.int64)]
    return dict(score=scores,core_warning=forced,B_no_evidence=bnone,B_partial_no_evidence=bpartial,
        start=starts,end=ends,valid=valid,continuity=continuity,label=prefix[ends+1]>prefix[starts])


def decision_windows(w,cuts):
    import numpy as np
    margins=[];statistical=[];forced=[];names=[]
    for si,seed in enumerate(SEEDS):
        a=w['score'][:,3*si];bf=w['score'][:,3*si+1];bm=w['score'][:,3*si+2];ca,cf,cm=cuts[str(seed)]
        for mode,margin in (('full',np.maximum(a-ca,bf-cf)),('metadata',np.maximum(a-ca,bm-cm)),('Aonly',a-ca)):
            names.append(mode+'_'+str(seed));margins.append(margin);statistical.append(margin>0);forced.append(w['core_warning'][:,si])
    margin=np.column_stack(margins);stats=np.column_stack(statistical);warn=np.column_stack(forced)
    return dict(names=names,margin=margin,statistical=stats,forced=warn,flag=stats|warn)


def attempt_path(parent):
    parent.mkdir(parents=True,exist_ok=True)
    for index in range(1,10000):
        path=parent/f'attempt-{index:04d}'
        try:path.mkdir();return path
        except FileExistsError:continue
    raise ValueError('Too many preserved attempts')


def context(experiment,out,review,budget):
    required=[Path(__file__).resolve()]+[Path(__file__).with_name(name).resolve() for name in ('scoring_002.py','features_002.py','native_fields_002.py','network_002.py','reference_002.py','run_owned_audit.py','resource_budget_002.py','evaluate_runner.py','packed_layout.py','inference_features.py','network.py','train_runner.py','decoder.py','features.py')]
    review_hashes=check_review(review,required,'evaluate')
    import features_002 as features
    import scoring_002 as scoring
    from evaluate_runner import manifest_intervals,primary
    dataset=features.PackedDataset(experiment/'preparation/PREPARATION.json',verify=True)
    metadata=read(DATA/'metadata.json');rows={phase:[r for r in metadata['segments'] if r['split']==phase] for phase in ('cal','test')}
    if len(rows['cal'])!=2 or len(rows['test'])!=32 or sum(primary(r) for r in rows['test'])!=19:raise ValueError('Original2cal/32test/19primary cohort contract differs')
    published=Path('C:/Users/mitch/Documents/cav-security-lab/examples/road_manifest.json')
    intervals=manifest_intervals(rows['cal']+rows['test'],read(published))
    hashes=dict(review_hashes);models={};normalizers={};references={}
    for seed in SEEDS:
        directory=experiment/'references'/f'seed-{seed}';receipt=read(directory/'REFERENCE.json')
        if receipt.get('complete') is not True or receipt.get('seed')!=seed or receipt.get('schema')!='can-reference-002-v1':raise ValueError('Completed seed reference required')
        for path,expected in receipt['source_hashes'].items():
            if sha(path)!=expected:raise ValueError('Reference source/model changed: '+path)
        for relative,expected in receipt['files'].items():
            if sha(directory/relative)!=expected:raise ValueError('Reference artifact changed: '+relative)
        raw=read(directory/'NORMALIZERS.json')
        normalizers[seed]={key:scoring.compile_normalizers(value) for key,value in raw.items()}
        references[seed]=dict(raw_normalizers=raw,receipt=receipt)
        models[seed],source=load_models(experiment,dataset,seed);hashes.update(source)
        for path in (directory/'REFERENCE.json',directory/'NORMALIZERS.json'):hashes[str(path)]=sha(path)
        budget.check()
    reference001=DEFAULT.parent/'001-decoded-causal-context/evaluation-v5/RESULTS.json'
    paths=[dataset.path,DATA/'metadata.json',published,ROOT/'EXPERIMENT_BRIEF_002_EFFECTIVE.json',reference001,
        ROOT/'EXPERIMENT_BRIEF_002.json',ROOT/'METHOD_REVIEW_AMENDMENT_002.json',Path(__file__).with_name('evaluate_runner.py')]
    paths.extend(DATA/r['file'] for phase in rows.values() for r in phase)
    for path in paths:hashes[str(path)]=sha(path);budget.check()
    frozen=dict(schema='can-evaluation-002-v1',hashes=hashes,seed_order=list(SEEDS),query_chunk_size=1024,frame_columns=[f'{channel}_{seed}' for seed in SEEDS for channel in ('A','Bfull','Bmetadata')],
        method='Fixed full candidate, paired metadata control, A-only diagnostic; shared weights; all rows and original64/hop32; no task/seed/threshold selection',
        B_unavailable='Raw unavailable and aggregate identity0 with separate no-evidence counts, never verified health',
        support='Any mandatory A warning forces alarm/rank; all valid calibration windows retained including infinite A risks',
        ranking='max fixed component-cutoff margin; forced warnings tied above finite margins for ranking only, never likelihood',
        external_decoder='B native groups use external ROAD decoder; exposed ROAD is diagnostic development evidence; cannot alone complete goal',
        references=str(reference001),cache_manifest_sha256=sha(dataset.path))
    if (out/'FROZEN.json').exists():
        if read(out/'FROZEN.json')!=frozen:raise ValueError('Frozen evaluation input/source binding differs')
    else:write(out/'FROZEN.json',frozen)
    counts={str(seed):{channel:sum(p.numel() for p in model.parameters()) for channel,model in value.items()} for seed,value in models.items()}
    if (out/'MODEL_PARAMETERS.json').exists():
        if read(out/'MODEL_PARAMETERS.json')!=counts:raise ValueError('Model parameter accounting differs')
    else:write(out/'MODEL_PARAMETERS.json',counts)
    return dataset,models,normalizers,references,rows,intervals,hashes,reference001


def score_capture(row,path,dataset,models,normalizers,budget):
    import numpy as np
    from features_002 import CausalSnapshots,stack_snapshots
    import scoring_002 as scoring
    frames=np.load(DATA/row['file'],mmap_mode='r',allow_pickle=False);n=len(frames)
    nw=max(0,(n-64)//32+1)
    # Complete preallocation covers three mmap headers,45 bytes/source frame,
    # worst-case window NPZ, all throughput entries and atomic JSON overlap.
    estimated=n*45+3*4096+2*77*nw+((n+511)//512)*3*2048+16*1024**2
    storage=budget.check(planned_extra_bytes=estimated)
    write(path/'STORAGE_PREALLOCATION.json',dict(planned_extra_bytes=estimated,source_frames=n,source_windows=nw,cumulative_before_allocation=storage))
    frame=np.lib.format.open_memmap(path/'FRAME_SCORES.npy',mode='w+',dtype=np.float32,shape=(n,9))
    warning=np.lib.format.open_memmap(path/'CORE_WARNING.npy',mode='w+',dtype=bool,shape=(n,3))
    bnone=np.lib.format.open_memmap(path/'B_NO_EVIDENCE.npy',mode='w+',dtype=bool,shape=(n,6))
    builder=CausalSnapshots(dataset.vocab,row['capture']);snapshots=[];start=0;contributions={str(seed):dict(Awarnings={},Bfull={},Bmetadata={}) for seed in SEEDS}
    forward=[]
    def consume(batch,start):
        packed=stack_snapshots(batch,len(dataset.vocab));end=start+len(batch)
        for si,seed in enumerate(SEEDS):
            tick=time.perf_counter();ar=scoring.infer_a(models[seed]['A'],packed,measure_forward=True)
            a=scoring.a_row_scores(ar['raw'],ar['available'],ar['id_codes'],normalizers[seed]['A'],ar['warnings']['core_unavailable'])
            frame[start:end,3*si]=a['score'];warning[start:end,si]=a['core_warning']
            for key,value in ar['warnings'].items():contributions[str(seed)]['Awarnings'][key]=contributions[str(seed)]['Awarnings'].get(key,0)+int(value.sum())
            contributions[str(seed)]['Awarnings']['missing_reference_bits']=contributions[str(seed)]['Awarnings'].get('missing_reference_bits',0)+int(a['missing_reference_bits'].sum())
            forward_only={'A':ar['forward_seconds']}
            for mi,(name,metadata) in enumerate((('Bfull',False),('Bmetadata',True))):
                br=scoring.infer_b(models[seed]['B'],packed,dataset.layout,dataset.qualification,metadata,measure_forward=True)
                forward_only[name]=br['forward_seconds']
                b=scoring.b_row_scores(br['score'],br['available'],br['query_row'],br['field_code'],normalizers[seed][name],len(batch))
                frame[start:end,3*si+1+mi]=b['score'];bnone[start:end,2*si+mi]=b['no_evidence']
                summary=contributions[str(seed)][name]
                for key,value in (('queries',len(br['score'])),('available',int(br['available'].sum())),('prior_dominated',int(br['both_prior_dominated'].sum())),('no_evidence_frames',int(b['no_evidence'].sum()))):summary[key]=summary.get(key,0)+value
                for key,value in br['diagnostics'].items():summary['diagnostic_'+key]=summary.get('diagnostic_'+key,0)+int(value.sum())
            forward.append(dict(seed=seed,rows=len(batch),source_to_score_seconds=time.perf_counter()-tick,forward_only_seconds=forward_only,device=str(models[seed]['A'].base_logits.device)))
        for value in (frame,warning,bnone):value.flush()
        if end==n or (end//512)%16==0:
            budget.check();write(path/'PROGRESS.json',dict(capture=row['capture'],rows_complete=end,source_rows=n,pid=os.getpid()))
    for ordinal,record in enumerate(frames):
        snapshots.append(builder.observe(record['timestamp'],record['can_id'],record['dlc'],record['payload'],ordinal,True))
        if len(snapshots)==512:consume(snapshots,start);start+=len(snapshots);snapshots=[]
    if snapshots:consume(snapshots,start)
    w=aggregate_windows(frame,warning,bnone,frames['timestamp'],frames['label'])
    budget.check(planned_extra_bytes=npz_write_bound(w))
    np.savez_compressed(path/'WINDOWS.npz',**w)
    write(path/'CONTRIBUTIONS.json',contributions);write(path/'THROUGHPUT.json',forward)
    return frames,frame,warning,bnone,w


def finish_capture(path,row,hashes):
    import hashlib
    files={p.name:sha(p) for p in path.iterdir() if p.is_file() and p.name!='COMPLETE.json'}
    binding=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    write(path/'COMPLETE.json',dict(complete=True,capture=row['capture'],source_sha256=hashes[str(DATA/row['file'])],input_binding_sha256=binding,files=files))


def find_complete(parent,row,hashes):
    import hashlib
    if not parent.exists():return None
    for path in sorted(parent.glob('attempt-*')):
        if not (path/'COMPLETE.json').exists():continue
        receipt=read(path/'COMPLETE.json')
        if receipt.get('complete') is not True or receipt.get('capture')!=row['capture'] or receipt.get('source_sha256')!=hashes[str(DATA/row['file'])]:raise ValueError('Completed capture identity differs')
        if receipt.get('input_binding_sha256')!=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest():raise ValueError('Completed capture method/model/reference binding differs')
        for name,expected in receipt['files'].items():
            if sha(path/name)!=expected:raise ValueError('Completed capture changed: '+name)
        return path
    return None


def calibration_stage(out,dataset,models,normalizers,references,rows,hashes,budget):
    import numpy as np
    import scoring_002 as scoring
    collected=[]
    for row in rows:
        parent=out/'calibration'/row['capture'];path=find_complete(parent,row,hashes)
        if path is None:
            path=attempt_path(parent);_,_,_,_,w=score_capture(row,path,dataset,models,normalizers,budget);finish_capture(path,row,hashes)
        else:
            with np.load(path/'WINDOWS.npz',allow_pickle=False) as archive:w={key:archive[key] for key in archive.files}
        collected.append(w)
    cuts={};reports={};caps={};passed=True
    for si,seed in enumerate(SEEDS):
        scores=np.concatenate([w['score'][w['valid'],si*3:si*3+3] for w in collected]);warning=np.concatenate([w['core_warning'][w['valid'],si] for w in collected]);none=np.concatenate([w['B_no_evidence'][w['valid'],si*2:si*2+2] for w in collected])
        arisk=np.where(warning,np.inf,scores[:,0]);report=scoring.calibration(arisk,scores[:,1],scores[:,2],warning,none[:,0],none[:,1]);reports[str(seed)]=report
        if not report['passed']:passed=False;continue
        cuts[str(seed)]=report['cutoffs'].tolist();raw=references[seed]['raw_normalizers'];basea=models[seed]['A'].base_logits.detach().cpu().numpy();baseb=models[seed]['B'].base_logits.detach().cpu().numpy()
        taskcaps=dict(A=scoring.a_caps(basea,raw['A']),Bfull=[],Bmetadata=[])
        if references[seed]['receipt']['missing_A_reference_tasks']:passed=False
        for name,cut in (('Bfull',report['cutoffs'][1]),('Bmetadata',report['cutoffs'][2])):
            for spec in dataset.layout.specs:
                key=str(spec['global_index']+1)
                if not dataset.qualification[str(spec['global_index'])]['qualified']:continue
                if key not in raw[name]:taskcaps[name].append(dict(field_code=int(key),missing_optional_reference=True));continue
                code=int(np.searchsorted(dataset.vocab,spec['can_id']))+1
                cap=scoring.b_caps(baseb[code],spec['positions_lsb'],raw[name][key],cut);cap.update(field_code=int(key),can_id=spec['can_id'])
                taskcaps[name].append(cap)
                if name=='Bfull' and cap['width']==1 and not cap['binary_can_cross_strict_cutoff']:passed=False
        caps[str(seed)]=taskcaps
    positive=float(scoring.shared_ratio(np.log(.1),np.log(.9),1)['score'])
    if positive<=0:passed=False
    counts=[dict(capture=row['capture'],full_windows=len(w['valid']),valid_windows=int(w['valid'].sum()),invalid_windows=int((~w['valid']).sum())) for row,w in zip(rows,collected)]
    receipt=dict(schema='can-pretest-feasibility-002-v1',passed=passed,calibration=reports,capture_counts=counts,caps=caps,synthetic_relational_positive_raw_nats=positive,hashes=hashes,
        interpretation='Bounds are necessary ceilings, not proof of learned contextual accuracy; missing optional B is triage. No cutoff/prior/floor search.')
    write(out/'PRETEST_FEASIBILITY.json',json_safe(receipt))
    if not passed:raise ValueError('Pretest feasibility failed; preserve evidence and do not open002test arrays')
    write(out/'CALIBRATION_FROZEN.json',dict(schema='can-calibration-002-v1',cutoffs=cuts,counts=json_safe(reports),hashes=hashes,feasibility_sha256=sha(out/'PRETEST_FEASIBILITY.json')))


def finalize(out,rows,intervals,hashes,reference001,budget):
    import numpy as np
    from evaluate_runner import summarize,burden,event_evidence
    calibration=read(out/'CALIBRATION_FROZEN.json');cuts=calibration['cutoffs'];records=[];events={};names=None;triage={};latencies={seed:[] for seed in SEEDS}
    for row in rows:
        path=find_complete(out/'test'/row['capture'],row,hashes)
        if path is None:raise ValueError('All32 completed test capture receipts required before finalization')
        frames=np.load(DATA/row['file'],mmap_mode='r',allow_pickle=False)
        with np.load(path/'WINDOWS.npz',allow_pickle=False) as archive:w={key:archive[key] for key in archive.files}
        decision=decision_windows(w,cuts);names=decision['names'];score=decision['margin'];novel=decision['forced'];flag=decision['flag']
        # summarize has a shared novelty column. Each method gets its own record
        # set below, so mandatory warnings cannot be copied across seed models.
        records.append((row,path,w,decision))
        frame=np.load(path/'FRAME_SCORES.npy',mmap_mode='r',allow_pickle=False);warning=np.load(path/'CORE_WARNING.npy',mmap_mode='r',allow_pickle=False)
        for column,name in enumerate(names):
            si=column//3;seed=SEEDS[si];mode=column%3;ca,cf,cm=cuts[str(seed)];a=frame[:,3*si]-ca
            fmargin=np.maximum(a,frame[:,3*si+1]-cf) if mode==0 else np.maximum(a,frame[:,3*si+2]-cm) if mode==1 else a
            events.setdefault(name,[]).extend(event_evidence(row,frames,w,flag[:,column],fmargin,warning[:,si],0.,intervals[row['capture']]))
        triage[row['capture']]=dict(core_warning_windows=w['core_warning'][w['valid']].sum(0).tolist(),B_no_evidence_windows=w['B_no_evidence'][w['valid']].sum(0).tolist(),B_partial_no_evidence_windows=w['B_partial_no_evidence'][w['valid']].sum(0).tolist(),source_contributions=read(path/'CONTRIBUTIONS.json'))
        for entry in read(path/'THROUGHPUT.json'):latencies[entry['seed']].append(entry)
        budget.check()
    results={}
    for column,name in enumerate(names):
        selected=[]
        for row,path,w,decision in records:
            n=len(w['label']);rec=dict(row=row,label=w['label'],valid=w['valid'],novelty=decision['forced'][:,column],unsupported=np.zeros((n,1),bool),score=decision['margin'][:,column:column+1],flag=decision['flag'][:,column:column+1],residual_alert=decision['statistical'][:,column:column+1])
            if row['role']=='benign':
                frames=np.load(DATA/row['file'],mmap_mode='r',allow_pickle=False);rec['clean']=[burden(frames['timestamp'],w,rec['flag'][:,0])]
            selected.append(rec)
        result=summarize(selected,0);result['events']=events[name];result['channel_policy']='Novelty channel in common metric helper means all mandatory A warnings; actual warning reasons retained separately; residual channel means fixed A/B statistical union.'
        for cohort,derived in (('original',False),('derived',True)):
            selected_events=[e for e in events[name] if e['derived']==derived];delays=[e['delay_s'] for e in selected_events if e['status']=='hit'];scorable=sum(e['status']!='unscorable' for e in selected_events)
            result.setdefault('event_summary',{})[cohort]=dict(hit=sum(e['status']=='hit' for e in selected_events),miss=sum(e['status']=='miss' for e in selected_events),unscorable=sum(e['status']=='unscorable' for e in selected_events),hit_rate=sum(e['status']=='hit' for e in selected_events)/scorable if scorable else None,
                median_delay_s=float(np.median(delays)) if delays else None,p95_delay_s=float(np.quantile(delays,.95)) if delays else None,
                positive_frames=sum(e['positive_frames'] for e in selected_events),positive_frame_crossings=sum(e['positive_frame_crossings'] for e in selected_events),
                positive_frames_after_first_second=sum(e['positive_frames_after_first_second'] for e in selected_events),crossings_after_first_second=sum(e['crossings_after_first_second'] for e in selected_events))
        si=column//3;seed=SEEDS[si];mode=column%3;entries=latencies[seed];component='Bfull' if mode==0 else 'Bmetadata'
        elapsed=[(e['forward_only_seconds']['A']+(e['forward_only_seconds'][component] if mode!=2 else 0))/e['rows'] for e in entries]
        result['forward_latency']=dict(median_seconds_per_row=float(np.median(elapsed)),p95_seconds_per_row=float(np.quantile(elapsed,.95)),device=entries[0]['device'],scope='Synchronized forward-only A plus selected B mode batch time divided by rows; includes network checks/shared history, excludes feature build/transfers/probability scoring. Not individual-frame latency.')
        result['component_channels']={}
        for cohort in ('primary','full'):
            counts={channel:dict(tp=0,fp=0,alerted_windows=0) for channel in ('A_statistical','B_statistical','mandatory_warning','union')}
            for row,path,w,decision in records:
                from evaluate_runner import primary
                if cohort=='primary' and not primary(row):continue
                a=w['score'][:,3*si]>cuts[str(seed)][0];b=np.zeros(len(a),bool) if mode==2 else w['score'][:,3*si+1+mode]>cuts[str(seed)][1+mode]
                for channel,flags in (('A_statistical',a),('B_statistical',b),('mandatory_warning',w['core_warning'][:,si]),('union',decision['flag'][:,column])):
                    flag=flags&w['valid'];counts[channel]['tp']+=int((flag&w['label']).sum());counts[channel]['fp']+=int((flag&~w['label']).sum());counts[channel]['alerted_windows']+=int(flag.sum())
            result['component_channels'][cohort]=dict(counts=counts,interpretation='Overlapping channel counts, never sum as disjoint attribution')
        parameter_counts=read(out/'MODEL_PARAMETERS.json')[str(seed)]
        result['parameters']=parameter_counts['A']+(parameter_counts['B'] if mode!=2 else 0)
        result['goal_complete']=False;results[name]=result
    references=read(reference001)['results'];saved={key:value for key,value in references.items() if key in ('fixed_original_combined_42','decoded_context_42','decoded_own_42','raw_context_42')}
    variation={}
    for mode in ('full','metadata','Aonly'):
        values=[results[mode+'_'+str(seed)]['original_macro_recall'] for seed in SEEDS]
        variation[mode]=dict(original_macro_recall=dict(values=values,mean=float(np.mean(values)),population_std=float(np.std(values))))
        for cohort in ('primary','full'):
            variation[mode][cohort]={metric:dict(values=[results[mode+'_'+str(seed)][cohort][metric] for seed in SEEDS],mean=float(np.mean([results[mode+'_'+str(seed)][cohort][metric] for seed in SEEDS])),population_std=float(np.std([results[mode+'_'+str(seed)][cohort][metric] for seed in SEEDS]))) for metric in ('precision','recall','f1','average_precision')}
    write(out/'RESULTS.json',dict(schema='can-evaluation-002-v1',results=results,seed_variation=variation,triage=triage,hash_bound_saved_references=saved,reference_source_sha256=sha(reference001),goal_complete=False,
        limitations='External B grouping, repeated exposed ROAD, undecided practical alert budget. >70percent development metrics do not certify industry-grade security. Independent saved-result acceptance required.'))


def execute(args):
    experiment,out=validate_locations(args.experiment,args.out)
    with numerical_lease(ROOT,'evaluate-002-'+args.stage,out=out):
        budget=Budget(out);budget.check()
        if args.stage=='calibration':
            if out.exists() and not args.resume:raise ValueError('Fresh/versioned output or explicit unchanged-input resume required')
            out.mkdir(parents=True,exist_ok=args.resume)
        elif not out.is_dir():raise ValueError('Existing calibrated evaluation required')
        status=dict(status='starting',stage=args.stage,pid=os.getpid(),capture=args.capture)
        failure=out/('FAILURE-'+str(time.time_ns())+'.json')
        try:
            dataset,models,normalizers,references,rows,intervals,hashes,reference001=context(experiment,out,args.review,budget)
            if args.stage=='calibration':
                if (out/'CALIBRATION_FROZEN.json').exists():
                    existing=read(out/'CALIBRATION_FROZEN.json')
                    if existing['hashes']!=hashes or existing['feasibility_sha256']!=sha(out/'PRETEST_FEASIBILITY.json'):raise ValueError('Completed calibration binding changed')
                else:calibration_stage(out,dataset,models,normalizers,references,rows['cal'],hashes,budget)
            else:
                calibration=read(out/'CALIBRATION_FROZEN.json')
                if calibration['hashes']!=hashes or calibration['feasibility_sha256']!=sha(out/'PRETEST_FEASIBILITY.json') or read(out/'PRETEST_FEASIBILITY.json')['passed'] is not True:raise ValueError('Pretest release/source binding differs')
                if args.stage=='test-capture':
                    row=next((r for r in rows['test'] if r['capture']==args.capture),None)
                    if row is None:raise ValueError('Named original test capture required')
                    parent=out/'test'/row['capture'];path=find_complete(parent,row,hashes)
                    if path is None:
                        path=attempt_path(parent);score_capture(row,path,dataset,models,normalizers,budget);finish_capture(path,row,hashes)
                else:
                    if (out/'RESULTS.json').exists():raise ValueError('Final results already exist; preserve scientific artifact')
                    finalize(out,rows['test'],intervals,hashes,reference001,budget)
            for path,expected in hashes.items():
                if sha(path)!=expected:raise ValueError('Source/model/reference changed: '+path)
            from features_002 import PackedDataset
            PackedDataset(dataset.path,verify=True)
            if args.stage=='finalize':write(out/'EVALUATION_COMPLETE.json',dict(complete=True,results_sha256=sha(out/'RESULTS.json'),frozen_sha256=sha(out/'FROZEN.json'),calibration_sha256=sha(out/'CALIBRATION_FROZEN.json'),independent_acceptance_pending=True,goal_complete=False))
            budget.check();status.update(status='complete',wall_seconds=time.monotonic()-budget.started);return status
        except BaseException:
            status.update(status='failed',traceback=traceback.format_exc());write(failure,status);raise
        finally:write(out/'status.json',status)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--experiment',default=str(DEFAULT));parser.add_argument('--out',required=True);parser.add_argument('--review',required=True);parser.add_argument('--stage',choices=('calibration','test-capture','finalize'),required=True);parser.add_argument('--capture');parser.add_argument('--resume',action='store_true')
    print(json.dumps(execute(parser.parse_args())))
