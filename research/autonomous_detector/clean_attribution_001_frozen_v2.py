"""Frozen fifteen-window calibration/clean diagnostic; no detector changes."""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_key]='2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import json
from pathlib import Path
import time
import numpy as np
from run_owned_audit import numerical_lease,resources
import case_diagnostic_001 as accepted

ROOT=accepted.ROOT
BRIEF=ROOT/'CLEAN_ATTRIBUTION_BRIEF_001.json'
CASE_SHA='091aba8e679191c03b9ec2bdacebcde81780e2ee09e97469950f8a5a04026228'
NAMES=accepted.NAMES
require=accepted.require
read=accepted.read
write=accepted.write


def select_windows(frames,fractions):
    """Source timestamps/geometry only; no scores or labels are inspected."""
    count=max(0,(len(frames)-64)//32+1);ends=np.arange(count,dtype=np.int64)*32+63
    first,last=float(frames['timestamp'][0]),float(frames['timestamp'][-1])
    require(np.isfinite([first,last]).all() and last>=first,'Invalid capture time extent')
    end_times=frames['timestamp'][ends];selected=[];seen={}
    for fraction in fractions:
        point=first+fraction*(last-first);wi=int(np.searchsorted(end_times,point,side='left'))
        record=dict(fraction=fraction,target_timestamp=point,window=None,status='unavailable',geometry_status='no_complete_window_ending_at_or_after_target')
        if wi<count:
            start=wi*32;times=frames['timestamp'][start:start+64]
            geometry='invalid_timestamp' if not np.isfinite(times).all() or np.any(np.diff(times)<0) else 'invalid_bus_gap' if np.any(np.diff(times)>1) else 'valid'
            record.update(window=wi,source_start=start,source_end=start+63,status='duplicate' if wi in seen else 'selected',geometry_status=geometry,duplicate_of_fraction=seen.get(wi))
            seen.setdefault(wi,fraction)
        selected.append(record)
    return selected


def codec_bounds(spec):
    if spec['kind']=='byte':return 0.,float(spec['mask'])
    width=len(spec['positions']);signed=spec['signed']
    lo=-(2**(width-1)) if signed else 0;hi=2**(width-1)-1 if signed else 2**width-1
    ends=[float(x)*spec['factor']+spec['offset'] for x in (lo,hi)]
    require(np.isfinite(ends).all(),'Nonfinite codec bounds')
    return min(ends),max(ends)


def codec_prediction_scope(prediction,spec):
    lo,hi=codec_bounds(spec);overshoot=max(lo-prediction,prediction-hi,0.)
    # Report rounding scope without clipping or changing any model output.
    span=max(abs(lo),abs(hi),1.)
    rounding=float(abs(np.spacing(np.float32(span)))) if span<=np.finfo(np.float32).max else None
    return dict(codec_minimum=lo,codec_maximum=hi,prediction_outside_codec=bool(overshoot>0),prediction_overshoot=overshoot,float32_codec_endpoint_spacing=rounding,
                overshoot_interpretation='Raw unmodified overshoot; float32 normalization/output rounding can explain tiny excursions. No physical/fitting range claim.')


class CurrentFutureMutation:
    def __init__(self,frames,row):self.frames,self.row=frames,int(row)
    def __len__(self):return len(self.frames)
    def __getitem__(self,key):
        if isinstance(key,str):return self.frames[key]
        require(not isinstance(key,slice),'Mutation probe accepts bounded explicit row arrays only')
        output=self.frames[key].copy();output['payload'][np.asarray(key)>=self.row]^=np.uint8(255)
        return output


def persistence_trace(x,y,active,slot,slots):
    current=bool(active[slot]);histories=[]
    for lag in (0,1):
        offset=lag*(2*slots+2)
        histories.append(dict(active=bool(x[offset+slots+slot]),presence=bool(x[offset+2*slots+1]),value_standardized=float(x[offset+slot]),age_encoded=float(x[offset+2*slots])))
    valid=current and histories[0]['active'] and histories[0]['presence']
    error=float((np.float32(y[slot])-np.float32(histories[0]['value_standardized']))**2) if valid else None
    return dict(history=histories,persistence_available=valid,persistence_squared_standardized_error=error,
                interpretation='Causal explanatory lag1 control on a common active field, not a calibrated detector')


def assert_causal_history(cap,rows,context):
    references=0;ids=cap.frames['can_id'][rows]
    queries=[]
    for ident in np.unique(ids):
        take=rows[ids==ident]
        queries.extend((take,ident,lag) for lag in (1,2))
    if context:queries.extend((rows,ident,1) for ident in cap.layout.vocab)
    for targets,ident,lag in queries:
        previous=cap._previous(targets,ident,lag);present=previous>=0
        require(np.all(previous[present]<targets[present]),'Current/future ordinal in history lookup')
        require(np.array_equal(cap.continuity[previous[present]],cap.continuity[targets[present]]),'History crosses continuity reset')
        references+=int(present.sum())
    return references


def increment(counter,values):
    ids,counts=np.unique(np.asarray(values),return_counts=True)
    for ident,count in zip(ids,counts):counter[str(int(ident))]=counter.get(str(int(ident)),0)+int(count)


def validate_structural_totals(totals):
    require(totals.get('raw_all_present_bits_structurally_represented_frames')==totals.get('decoded_all_present_bits_structurally_represented_frames')==27414978 and totals.get('decoded_unknown_id_separate_novelty_frames')==totals.get('raw_unknown_id_separate_novelty_frames')==1005,'Structural observed population differs')
    for mode in ('raw','decoded'):
        for suffix in ('untrained_active_frames','normalization_count_unavailable_frames','zero_payload_no_active_field_frames','known_gap_frames'):
            require(totals.get(mode+'_'+suffix,0)==0,'Structural fitting/field support prerequisite differs: '+mode+'/'+suffix)


def unique_id_incidence(counter,row_positions,within_positions,source_rows,source_ids):
    if not len(row_positions):return
    ids=source_ids[source_rows[row_positions,within_positions]].astype(np.uint64)
    keys=np.asarray(row_positions,np.uint64)*np.uint64(1<<29)+ids
    increment(counter,np.unique(keys)%np.uint64(1<<29))


def population_attribution(frames,residual,novel,unsupported,windows,thresholds,guard=lambda:None):
    """Saved arrays only, bounded chunks. All model/ID counts are retained."""
    require(residual.shape==(len(frames),9) and unsupported.shape==(len(frames),3),'Saved frame schema mismatch')
    require(novel.shape==(len(frames),),'Novelty shape differs')
    output={name:dict(valid_windows=int(windows['valid'].sum()),finite_scored_valid_windows=0,unscored_valid_windows=0,
        residual_alert_windows=0,novelty_valid_windows=0,unsupported_valid_windows=0,or_alert_valid_windows=0,
        representative_ID_counts={},representative_residual_alert_ID_counts={},tied_maximum_ID_incidences={},crossing_ID_window_incidences={},crossing_frame_ID_counts={}) for name in NAMES}
    frame_ids=frames['can_id'];source_counts={}
    for lo in range(0,len(frames),65536):
        guard();sl=slice(lo,lo+65536);ids=frame_ids[sl];increment(source_counts,ids)
        require(np.all(frames['label'][sl]==0),'Nonbenign source in clean/cal attribution')
        for column,name in enumerate(NAMES):increment(output[name]['crossing_frame_ID_counts'],ids[residual[sl,column]>thresholds[name]])
    for lo in range(0,len(windows['start']),512):
        guard();stop=min(lo+512,len(windows['start']));indices=np.arange(lo,stop)
        starts=windows['start'][lo:stop];ends=windows['end'][lo:stop]
        require(np.array_equal(starts,indices*32) and np.array_equal(ends,indices*32+63),'Original window lattice differs')
        rows=starts[:,None]+np.arange(64);values=residual[rows];valid=windows['valid'][lo:stop]
        for column,name in enumerate(NAMES):
            score=values[:,:,column];finite=np.isfinite(score);maximum=np.where(finite,score,-np.inf).max(1);supported=finite.any(1)
            maximum[~supported]=np.nan;expected=windows['score'][lo:stop,column]
            require(np.array_equal(maximum,expected,equal_nan=True),'Saved exact window maxima differ')
            novelty=novel[rows].any(1);unavailable=unsupported[rows,column//3].any(1)
            require(np.array_equal(novelty,windows['novelty'][lo:stop]) and np.array_equal(unavailable,windows['unsupported'][lo:stop,column]),'Saved support window differs')
            flag=(maximum>thresholds[name])|novelty|unavailable
            if 'flag' in windows:require(np.array_equal(flag,windows['flag'][lo:stop,column]),'Saved test alarm differs')
            require(np.all(supported|novelty|unavailable),'Unexplained unavailable population window')
            take=valid&supported;record=output[name]
            for key,mask in [('finite_scored_valid_windows',take),('unscored_valid_windows',valid&~supported),('residual_alert_windows',valid&(maximum>thresholds[name])),('novelty_valid_windows',valid&novelty),('unsupported_valid_windows',valid&unavailable),('or_alert_valid_windows',valid&flag)]:record[key]+=int(mask.sum())
            winner=np.argmax(np.where(finite,score,-np.inf),axis=1);representative=frame_ids[rows[np.arange(len(rows)),winner]]
            increment(record['representative_ID_counts'],representative[take]);increment(record['representative_residual_alert_ID_counts'],representative[take&(maximum>thresholds[name])])
            r,p=np.nonzero(finite&(score==maximum[:,None])&valid[:,None]);unique_id_incidence(record['tied_maximum_ID_incidences'],r,p,rows,frame_ids)
            r,p=np.nonzero((score>thresholds[name])&valid[:,None]);unique_id_incidence(record['crossing_ID_window_incidences'],r,p,rows,frame_ids)
    for record in output.values():
        require(sum(record['representative_ID_counts'].values())==record['finite_scored_valid_windows'],'Representative conservation failed')
        require(record['finite_scored_valid_windows']+record['unscored_valid_windows']==record['valid_windows'],'Window support denominator differs')
        for key,value in record.items():
            if isinstance(value,dict):
                for ident in source_counts:value.setdefault(ident,0)
        record.update(source_frame_count=len(frames),flag_source='saved_test_flags_exact' if 'flag' in windows else 'derived_frozen_cutoff',tie_policy='Earliest maximum row is representative; each tied ID counts once/window; incidences overlap and are not disjoint',crossing_frame_scope='All source frames, not window counts or geometry-filtered frame population')
    return dict(source_ID_counts=source_counts,models=output,population_field_attribution=False)


def frozen_inputs(evaluation,core,events,budget):
    require(accepted.digest(Path(accepted.__file__),budget.check)==CASE_SHA,'Accepted case helper changed')
    frozen=read(ROOT/'CLEAN_ATTRIBUTION_BRIEF_001_FREEZE.json')
    require(accepted.digest(BRIEF,budget.check)==frozen['sha256'],'Builder brief changed')
    hashes=accepted.prerequisites(evaluation,core,events,budget.check)
    case=evaluation.parent/'case-diagnostic-001';require(read(case/'status.json')['status']=='complete' and not (case/'FAILURE.json').exists(),'Attack case run incomplete')
    require(read(case/'CONSERVATION_CHECKS.json')['passed'] is True,'Attack case conservation failed')
    receipt=read(case/'HASHES.json')
    require(receipt.get('all_inputs_unchanged') is True,'Attack case input preservation unverified')
    for path,expected in receipt['inputs'].items():
        require(path not in hashes or hashes[path].lower()==expected.lower(),'Attack case binds another source/evaluation: '+path)
        require(accepted.digest(path,budget.check).lower()==expected.lower(),'Attack case bound input changed: '+path)
    for name,expected in receipt['outputs'].items():require(accepted.digest(case/name,budget.check)==expected,'Attack case output changed: '+name)
    structure=ROOT/'STRUCTURAL_BIT_COVERAGE_AUDIT_001'
    result=read(structure/'RESULT.json');plan=read(structure/'FROZEN_PLAN.json')
    require(read(structure/'STATUS.json')['status']=='complete' and result['completed_captures']==41 and result.get('observed_decoded_gaps') is False,'Structural audit incomplete/observed gap')
    require(result['fixed_hashes_after']==plan['fixed_hashes'],'Structural source preservation differs')
    validate_structural_totals(result['observed_totals'])
    require(str(evaluation/'FROZEN.json') in result['fixed_hashes_after'],'Structural audit does not bind selected evaluation')
    for path,expected in result['fixed_hashes_after'].items():
        require(path not in hashes or hashes[path].lower()==expected.lower(),'Structural audit binds another source: '+path)
        require(accepted.digest(path,budget.check).lower()==expected.lower(),'Structural source changed: '+path)
    for path in (BRIEF,ROOT/'CLEAN_ATTRIBUTION_BRIEF_001_FREEZE.json',Path(__file__),Path(__file__).with_name('test_clean_attribution_001.py'),Path(accepted.__file__),Path(__file__).with_name('run_owned_audit.py'),case/'status.json',case/'HASHES.json',case/'CONSERVATION_CHECKS.json',structure/'RESULT.json',structure/'STATUS.json',structure/'FROZEN_PLAN.json'):
        hashes[str(path)]=accepted.digest(path,budget.check)
    return hashes


def load_windows(path,split):
    keys=('score','start','end','valid','novelty','unsupported')+ (('flag',) if split=='test' else ())
    with np.load(path,allow_pickle=False) as archive:return {key:archive[key] for key in keys}


def execute(args):
    evaluation=Path(args.evaluation).resolve();experiment=evaluation.parent;out=Path(args.out).resolve()
    require(out.parent==experiment and (out.name=='clean-attribution-001' or (out.name.startswith('clean-attribution-001-attempt-') and out.name.rsplit('-',1)[-1].isdigit())),'Use fresh clean-attribution-001 child or attempt-N')
    with numerical_lease(ROOT,'clean-attribution-001',evaluation,out):
        budget=accepted.Budget(out);created=False;progress=dict(phase='preflight');completed_keys=set();expected_keys=[]
        try:
            require(not out.exists(),'Output already exists; preserve it and choose fresh attempt')
            resources(out.parent);hashes=frozen_inputs(evaluation,args.core_audit,args.events_audit,budget);brief=read(BRIEF)
            data=Path('C:/Users/mitch/Documents/cav-security-lab/data/processed/road-capture-v1');metadata=read(data/'metadata.json')
            rows={r['capture']:r for r in metadata['segments']};selected=[]
            for index,capture in enumerate(brief['selection']['captures']):
                row=rows[capture];require(row['role']=='benign' and row['split']==('cal' if index<2 else 'test'),'Fixed capture role/split differs')
                frames=np.load(data/row['file'],mmap_mode='r',allow_pickle=False)
                selected.append(dict(row=row,selections=select_windows(frames,brief['selection']['elapsed_fractions'])))
            out.mkdir(exist_ok=False);created=True
            expected_keys=[(c['row']['capture'],s['fraction'],name) for c in selected for s in c['selections'] if s['status']!='duplicate' for name in NAMES]
            write(out/'CLEAN_SELECTION.json',dict(captures=selected,models=list(NAMES),input_hashes=hashes,expected_pre_dedup_window_model_records=135,score_blind=True))
            selection_hash=accepted.digest(out/'CLEAN_SELECTION.json',budget.check);write(out/'CLEAN_SELECTION_FREEZE.json',dict(sha256=selection_hash,path=str(out/'CLEAN_SELECTION.json')))
            hashes[str(out/'CLEAN_SELECTION.json')]=selection_hash
            # No Torch, model or GPU access occurs before all gates and selection.
            import torch
            from network import Predictor
            from decoder import parse
            from packed_layout import PackedLayout
            from run_owned_audit import process_live
            require(not process_live(read(evaluation/'status.json')['pid']),'Evaluation worker still live/uncertain')
            resources(out);budget.check();torch.set_num_threads(2);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            vocab=np.load(data/'vocabulary.npy',allow_pickle=False);messages=parse((ROOT/'external_reference/anonymized.dbc').read_text())
            layouts={mode:PackedLayout(messages,vocab,mode) for mode in ('raw','decoded')}
            norms={mode:{int(k):v for k,v in read(experiment/(mode+'-normalization.json')).items()} for mode in layouts}
            thresholds=read(evaluation/'CALIBRATION_FROZEN.json')['thresholds'];models={}
            for config in accepted.CONFIGS:
                for seed in (42,43,44):
                    folder=experiment/'models'/config/f'seed-{seed}';cfg=read(folder/'config.json');require(cfg.get('epochs')==20 and cfg.get('pilot_steps')==0,'Unexpected checkpoint configuration')
                    checkpoint=torch.load(folder/'model.pt',map_location=device,weights_only=False);require(checkpoint['epoch']==20,'Incomplete checkpoint')
                    model=Predictor(cfg['input_dim'],cfg['slots'],cfg['vocab_size']).to(device);model.load_state_dict(checkpoint['model']);model.eval();models[config+'_'+str(seed)]=model;resources(out);budget.check()
            winners={};checks=[];bounds={};record_count=0
            with (out/'CLEAN_ACCOUNTING.jsonl').open('x',encoding='utf-8') as accounting,(out/'CLEAN_FIELD_TRACES.jsonl').open('x',encoding='utf-8') as traces:
                for case in selected:
                    row=case['row'];capture=row['capture'];frames=np.load(data/row['file'],mmap_mode='r',allow_pickle=False)
                    progress=dict(phase='saved_score_population',capture=capture)
                    saved=np.load(evaluation/(capture+'-frame.npy'),mmap_mode='r',allow_pickle=False);novel=np.load(evaluation/(capture+'-novelty.npy'),mmap_mode='r',allow_pickle=False);unsupported=np.load(evaluation/(capture+'-unsupported.npy'),mmap_mode='r',allow_pickle=False)
                    windows=load_windows(evaluation/(capture+'-windows.npz'),row['split'])
                    winners[capture]=population_attribution(frames,saved,novel,unsupported,windows,thresholds,budget.check)
                    picked=[s for s in case['selections'] if s['status']=='selected'];window_ids=[s['window'] for s in picked]
                    requested=np.unique(np.concatenate([np.arange(wi*32,wi*32+64) for wi in window_ids])) if window_ids else np.empty(0,np.int64)
                    require(len(requested)<=192,'Inference extends beyond three fixed windows')
                    shared=accepted.sparse_capture(frames,layouts['raw'],requested,budget.check)
                    for ci,config in enumerate(accepted.CONFIGS):
                        progress=dict(phase='sparse_replay',capture=capture,configuration=config)
                        mode='raw' if config=='raw_context' else 'decoded';layout=layouts[mode];shared.layout=layout;normalization=norms[mode];context=config!='decoded_own'
                        x,y,active,codes=shared.build(requested,normalization,context)
                        reference_count=assert_causal_history(shared,requested,context);proven_exclusion=set()
                        working=sum(a.nbytes for a in (x,y,active,codes))+sum(a.nbytes for a in windows.values())+4*min(len(frames),512*(len(vocab)+3))*(9*layout.slots+8)+256*1024**2
                        require(working<=512*1024**2,'Conservative working-array/state estimate exceeds512MiB');resources(out);budget.check()
                        with torch.no_grad():
                            tx=torch.from_numpy(x).to(device);tc=torch.from_numpy(codes).to(device)
                            predictions=[models[config+'_'+str(seed)](tx,tc).cpu().numpy() for seed in (42,43,44)] if len(requested) else [np.empty_like(y) for _ in range(3)]
                        for si,seed in enumerate((42,43,44)):
                            progress.update(seed=seed)
                            column=ci*3+si;name=config+'_'+str(seed);score,error,counts,contribution=accepted.row_account(predictions[si],y,active,codes)
                            require(np.allclose(score,saved[requested,column],rtol=accepted.RTOL,atol=accepted.ATOL,equal_nan=True),'Sparse row residual differs')
                            require(np.array_equal(score>thresholds[name],saved[requested,column]>thresholds[name]),'Sparse row cutoff parity differs')
                            require(np.array_equal(novel[requested],codes==0) and np.array_equal(unsupported[requested,ci],(codes>0)&(counts==0)),'Sparse support masks differ')
                            for selection in case['selections']:
                                if selection['status']=='duplicate':continue
                                if selection['status']=='unavailable':
                                    accounting.write(json.dumps(dict(capture=capture,model=name,selection=selection,status='unavailable'),allow_nan=False)+'\n');record_count+=1;completed_keys.add((capture,selection['fraction'],name));continue
                                wi=selection['window'];source=np.arange(wi*32,wi*32+64);positions=np.searchsorted(requested,source)
                                exact=accepted.window_account(saved[source,column],novel[source],unsupported[source,ci],thresholds[name],windows['valid'][wi]);replay=accepted.window_account(score[positions],novel[source],unsupported[source,ci],thresholds[name],windows['valid'][wi])
                                expected_flag=bool(windows['flag'][wi,column]) if row['split']=='test' else bool((windows['score'][wi,column]>thresholds[name]) or windows['novelty'][wi] or windows['unsupported'][wi,column])
                                require(exact['raw_flag']==replay['raw_flag']==expected_flag,'Selected window alarm differs')
                                require(np.isclose(np.nan if replay['score'] is None else replay['score'],windows['score'][wi,column],atol=accepted.ATOL,rtol=accepted.RTOL,equal_nan=True),'Selected replay maximum differs')
                                finite=np.isfinite(saved[source,column]);ranking=np.argsort(-np.where(finite,saved[source,column],-np.inf),kind='stable');top=source[ranking[finite[ranking]][:4]]
                                peak=int(source[exact['peak']]) if exact['peak'] is not None else None;peak_fields=[]
                                if peak is not None:
                                    pos=int(np.searchsorted(requested,peak));ident=int(frames['can_id'][peak]);actual=layout.decode(frames[np.array([peak])])[0][0]
                                    peak_fields=accepted.fields_record(layout,ident,actual,predictions[si][pos],y[pos],active[pos],error[pos],contribution[pos],normalization)
                                    prior_rows=[int(shared._previous(np.array([peak]),ident,lag)[0]) for lag in (1,2)]
                                    prior_values={prior:layout.decode(frames[np.array([prior])]) for prior in prior_rows if prior>=0}
                                    for field in peak_fields:
                                        slot=field['definition']['slot'];control=persistence_trace(x[pos],y[pos],active[pos],slot,layout.slots)
                                        for lag,history in enumerate(control['history'],1):
                                            prior=prior_rows[lag-1];history.update(row=prior if prior>=0 else None,strictly_earlier=prior<peak if prior>=0 else None,age_seconds=float(frames['timestamp'][peak]-frames['timestamp'][prior]) if prior>=0 else None,
                                                value_codec_exact=float(prior_values[prior][0][0,slot]) if prior>=0 and prior_values[prior][1][0,slot] else None,
                                                value_codec_from_float32_input=history['value_standardized']*field['training_scale']+field['training_mean'] if history['active'] else None)
                                            if prior>=0:require(prior<peak and shared.continuity[np.array([prior])][0]==shared.continuity[np.array([peak])][0],'History causality/continuity differs')
                                        lo,hi=codec_bounds(field['definition']);bound_key=mode+'/'+str(ident)+'/'+str(slot)
                                        bounds[bound_key]=dict(definition=field['definition'],minimum=lo,maximum=hi,kind='codec_representational_not_physical_or_fitting_range')
                                        field.update(control,**codec_prediction_scope(field['prediction'],field['definition']))
                                        traces.write(json.dumps(dict(capture=capture,window=wi,model=name,peak_source_row=peak,field=field),allow_nan=False)+'\n')
                                    require(np.isclose(sum(f['exact_row_contribution'] for f in peak_fields),score[pos],atol=accepted.ATOL,rtol=accepted.RTOL),'Field mean conservation differs')
                                # Bound probes to first+actual peak row; mutate
                                # current AND every future payload view, no past.
                                for probe in sorted({int(source[0]),peak} - {None}):
                                    if probe in proven_exclusion:continue
                                    baseline=shared.build(np.array([probe]),normalization,context);original_frames=shared.frames
                                    try:
                                        shared.frames=CurrentFutureMutation(frames,probe);mutated=shared.build(np.array([probe]),normalization,context)
                                    finally:shared.frames=original_frames
                                    require(np.array_equal(baseline[0],mutated[0]) and np.array_equal(baseline[2],mutated[2]) and np.array_equal(baseline[3],mutated[3]),'Current/future payload enters features/support')
                                    proven_exclusion.add(probe)
                                accounting.write(json.dumps(dict(capture=capture,model=name,selection=selection,flag_source='saved_test_flags_exact' if row['split']=='test' else 'derived_frozen_cutoff',saved_or_derived_flag=expected_flag,cutoff=thresholds[name],peak_source_row=peak,peak_CAN_ID=int(frames['can_id'][peak]) if peak is not None else None,mean_field_denominator=int(counts[np.searchsorted(requested,peak)]) if peak is not None else 0,peak_fields=peak_fields,other_rows=[dict(row=int(r),CAN_ID=int(frames['can_id'][r]),saved_row_score=float(saved[r,column]),replay_row_score=float(score[np.searchsorted(requested,r)])) for r in top if r!=peak],**exact),allow_nan=False)+'\n');record_count+=1;completed_keys.add((capture,selection['fraction'],name))
                            checks.append(dict(capture=capture,model=name,inferred_rows=len(requested),allowed_window_union_rows=len(requested),row_score_parity=True,flags_exact_or_calibration_derived=True,field_mean_conservation=True,current_future_exclusion=True,strict_history_references_checked=reference_count,mutation_probe_scope='First selected row and saved peak rows, once/config/source row'))
                    accounting.flush();traces.flush();budget.check()
            write(out/'WINNING_IDS.json',winners);write(out/'DOMAIN_BOUNDS.json',dict(fields=bounds,physical_or_learned_ranges=False))
            expected_count=sum(sum(s['status']!='duplicate' for s in c['selections']) for c in selected)*9;require(record_count==expected_count,'Selected record conservation differs')
            write(out/'CLEAN_CONSERVATION.json',dict(passed=True,records=record_count,expected_records=expected_count,checks=checks,tolerance=dict(atol=accepted.ATOL,rtol=accepted.RTOL),inference_only_selected_window_rows=True))
            write(out/'CLEAN_MECHANISM_DECISION.json',dict(status='root_and_Franklin_decision_pending',evidence=['CLEAN_ACCOUNTING.jsonl','CLEAN_FIELD_TRACES.jsonl','WINNING_IDS.json','DOMAIN_BOUNDS.json'],no_model_change=True,no_accuracy_claim=True,required_next_action='Choose one supported mechanism with cited records, strongest alternative and falsification, then freeze experiment002; do not extend this diagnostic automatically'))
            for path,expected in hashes.items():require(accepted.digest(path,budget.check)==expected,'Prior input changed: '+path)
            output_hashes={p.name:accepted.digest(p,budget.check) for p in out.iterdir() if p.is_file()}
            write(out/'HASHES.json',dict(inputs=hashes,outputs=output_hashes,pid=os.getpid(),wall_seconds=time.monotonic()-budget.started,numpy=np.__version__,torch=torch.__version__,device=str(device),resources=resources(out),working_guard='Conservative512MiB working-array/state estimate, not measured totalRSS/GPU memory',unchanged_prior_inputs=True))
            write(out/'status.json',dict(status='complete',pid=os.getpid(),records=record_count,mechanism_decision='pending',wall_seconds=time.monotonic()-budget.started))
        except BaseException as error:
            if created:write(out/'FAILURE.json',dict(status='incomplete',error=repr(error),pid=os.getpid(),wall_seconds=time.monotonic()-budget.started,progress=progress,completed_records=len(completed_keys),pending_record_keys=[key for key in expected_keys if key not in completed_keys],pending='Preserve completed records; root reconciles unfinished keys before bounded extension'))
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('evaluation','core-audit','events-audit','out'):parser.add_argument('--'+key,required=True)
    execute(parser.parse_args())
