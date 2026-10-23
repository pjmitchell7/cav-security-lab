"""Hash-bound streaming diagnostic evaluation; never a deployment certificate."""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import json
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from decoder import parse
from packed_layout import PackedLayout as Layout
from inference_features import StreamingCapture as Capture
from network import Predictor
from train_runner import sha, write_json, resources

BASE = Path(__file__).resolve().parents[2]
AUTONOMOUS = BASE / 'outputs/detector-engineering/autonomous'
DEFAULT = AUTONOMOUS / 'experiments/001-decoded-causal-context'
DATA = Path('C:/Users/mitch/Documents/cav-security-lab/data/processed/road-capture-v1')
CONFIGURATIONS = ('raw_context', 'decoded_own', 'decoded_context')
SEEDS = (42, 43, 44)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def manifest_intervals(rows, published):
    """Resolve benign/attack event semantics before loading any frame or model."""
    captures=published['captures'];lookup={entry['id']:entry for entry in captures}
    if len(lookup)!=len(captures):raise ValueError('Duplicate published capture identity')
    result={}
    for row in rows:
        name=row['capture']
        if name not in lookup:raise ValueError('Missing published capture: '+name)
        entry=lookup[name]
        if row['role'] not in ('benign','attack') or any(entry.get(key)!=row[key] for key in ('role','family','split')):
            raise ValueError('Prepared/published role/family/split mismatch: '+name)
        if row['role']=='benign':
            if entry.get('attack_intervals',[])!=[]:raise ValueError('Benign capture has attack intervals: '+name)
            result[name]=[];continue
        intervals=entry.get('attack_intervals')
        if entry.get('interval_timebase')!='capture_elapsed' or not isinstance(intervals,list) or not intervals:
            raise ValueError('Attack requires explicit capture-elapsed intervals: '+name)
        for pair in intervals:
            if not isinstance(pair,(list,tuple)) or len(pair)!=2 or any(isinstance(x,bool) or not isinstance(x,(int,float)) for x in pair):
                raise ValueError('Malformed attack interval: '+name)
            if not np.isfinite(pair).all() or not 0<=pair[0]<=pair[1]:raise ValueError('Invalid attack interval: '+name)
        result[name]=intervals
    return result


def geometry(ts):
    ts = np.asarray(ts)
    starts = np.arange(max(0, (len(ts)-64)//32+1), dtype=np.int64)*32
    ends = starts+63
    gap = np.r_[0, np.cumsum(np.diff(ts)>1)]
    bad = np.r_[0, np.cumsum(~np.isfinite(ts))]
    reverse = np.r_[0, np.cumsum(np.diff(ts)<0)]
    valid = (gap[ends]==gap[starts]) & (reverse[ends]==reverse[starts]) & (bad[ends+1]==bad[starts])
    return starts, ends, valid, gap[ends]


def windows(residual, novelty, timestamp, labels):
    starts, ends, valid, run = geometry(timestamp)
    result = np.full((len(starts), residual.shape[1]), np.nan, np.float32)
    unknown = np.empty(len(starts), bool)
    unsupported = np.zeros_like(result, bool)
    for lo in range(0, len(starts), 8192):
        a = starts[lo:lo+8192, None]+np.arange(64)
        values = residual[a]
        finite = np.isfinite(values)
        peak = np.where(finite, values, -np.inf).max(1)
        peak[~finite.any(1)] = np.nan
        result[lo:lo+len(a)] = peak
        unknown[lo:lo+len(a)] = novelty[a].any(1)
        unsupported[lo:lo+len(a)] = (~finite & ~novelty[a, None]).any(1)
    prefix = np.r_[0, np.cumsum(labels, dtype=np.int64)]
    return dict(score=result, novelty=unknown, unsupported=unsupported, start=starts, end=ends, valid=valid,
                continuity=run, label=prefix[ends+1]>prefix[starts])


def alert(score, novelty, threshold, unsupported=None):
    score, novelty = np.asarray(score), np.asarray(novelty, bool)
    unsupported = np.zeros(score.shape, bool) if unsupported is None else np.asarray(unsupported, bool)
    if np.any(~np.isfinite(score) & ~novelty & ~unsupported):
        raise ValueError('Unsupported non-novel observations cannot become healthy negatives')
    return novelty | unsupported | (score>threshold)


def average_precision(label, score, novelty=None, unsupported=None):
    """Grouped-tie AP; novelty OR unsupported tied above finite residuals, ranking only."""
    y, rank = np.asarray(label, bool), np.asarray(score, float).copy()
    novel = np.zeros(len(y), bool) if novelty is None else np.asarray(novelty, bool)
    unavailable = np.zeros(len(y), bool) if unsupported is None else np.asarray(unsupported, bool)
    if np.any(~np.isfinite(rank) & ~novel & ~unavailable):
        raise ValueError('AP requires supported residual or explicit novelty')
    rank[novel | unavailable] = np.inf  # ranking only, never a model residual
    if not y.sum():
        return None
    order = np.argsort(-rank, kind='stable'); ranked = rank[order]; y = y[order]
    ends = np.r_[np.flatnonzero(ranked[:-1] != ranked[1:]), len(y)-1]
    tp = np.cumsum(y)[ends]; previous = np.r_[0, tp[:-1]]
    return float(np.sum((tp-previous) * tp/(ends+1))/y.sum())


def metrics(label, flag, score, novelty, unsupported=None):
    label, flag = np.asarray(label, bool), np.asarray(flag, bool)
    tp, fp = int((label&flag).sum()), int((~label&flag).sum())
    tn, fn = int((~label&~flag).sum()), int((label&~flag).sum())
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, windows=len(label),
                precision=tp/(tp+fp) if tp+fp else 0., recall=tp/(tp+fn) if tp+fn else 0.,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                fpr=fp/(fp+tn) if fp+tn else None,
                novelty_windows=int(np.count_nonzero(novelty)),
                unsupported_windows=int(np.count_nonzero(unsupported)) if unsupported is not None else 0,
                average_precision=average_precision(label, score, novelty, unsupported))


def calibrate(windows_by_capture):
    counts=[dict(full_windows=len(w['valid']),valid_windows=int(w['valid'].sum()),
        invalid_windows=int((~w['valid']).sum()),novelty_valid_windows=int((w['novelty']&w['valid']).sum()),
        unsupported_valid_windows=w['unsupported'][w['valid']].sum(0).tolist()) for w in windows_by_capture]
    supported=[w['score'][w['valid']] for w in windows_by_capture]
    if any(w['unsupported'][w['valid']].any() for w in windows_by_capture) or any(not np.isfinite(a).all() for a in supported):
        raise ValueError('Calibration contains unsupported/unavailable valid windows; threshold estimation blocked')
    values=np.concatenate(supported)
    if not len(values):raise ValueError('No geometry-valid calibration windows')
    return np.quantile(values,.99,axis=0,method='higher'),counts


def support_seconds(start, end):
    if not len(start):
        return 0.
    total, left, right = 0., float(start[0]), float(end[0])
    for a, b in zip(start[1:], end[1:]):
        if a > right:
            total += right-left; left, right = float(a), float(b)
        else:
            right = max(right, float(b))
    return total+right-left


def burden(ts, w, flags):
    valid = w['valid']; selected = valid & flags; idx = np.flatnonzero(selected)
    en, st, run = ts[w['end']], ts[w['start']], w['continuity']
    episodes = int(bool(len(idx))) + int(np.count_nonzero(
        (en[idx[1:]]-en[idx[:-1]]>1) | (run[idx[1:]]!=run[idx[:-1]])))
    seconds = support_seconds(st[valid], en[valid])
    occupied = support_seconds(st[selected], en[selected])
    return dict(valid_windows=int(valid.sum()), invalid_windows=int((~valid).sum()),
                fpr=float(selected.sum()/valid.sum()) if valid.any() else None,
                episodes=episodes, valid_seconds=seconds, occupied_seconds=occupied,
                episodes_per_hour=episodes*3600/seconds if seconds else None,
                occupied_fraction=occupied/seconds if seconds else None)


def primary(row):
    return row['role']=='benign' or '_masquerade' not in row['capture']


def validate_completed_checkpoint(config, checkpoint):
    if config.get('epochs')!=20 or config.get('pilot_steps')!=0:
        raise ValueError('Evaluation requires frozen twenty-epoch nonpilot training')
    history=checkpoint.get('history',[])
    if checkpoint.get('epoch')!=20 or [entry.get('epoch') for entry in history]!=list(range(1,21)):
        raise ValueError('Checkpoint training completion/history is not verified')
    if any(not np.isfinite(entry.get('masked_mse',np.nan)) for entry in history):
        raise ValueError('Checkpoint training history contains unavailable/nonfinite loss')


def event_evidence(row, frames, w, flags, frame_score, novelty, threshold, intervals, unsupported=None):
    result=[]; ts=frames['timestamp']; elapsed=ts-ts[0]
    for number, (a,b) in enumerate(intervals):
        positive=np.flatnonzero((frames['label']==1)&(elapsed>=a)&(elapsed<=b))
        eligible=np.zeros(len(w['start']),bool)
        if len(positive):
            k=np.searchsorted(positive,w['start'])
            eligible=(k<len(positive))&(positive[np.minimum(k,len(positive)-1)]<=w['end'])&w['valid']
        hits=np.flatnonzero(eligible&flags)
        unavailable=np.zeros(len(positive),bool) if unsupported is None else unsupported[positive]
        crossing=(novelty[positive]|unavailable|(frame_score[positive]>threshold)) if len(positive) else np.empty(0,bool)
        after=(ts[positive]>=ts[positive[0]]+1) if len(positive) else np.empty(0,bool)
        result.append(dict(capture=row['capture'], family=row['family'], event=number,
            derived='_masquerade' in row['capture'], status='hit' if len(hits) else 'miss' if eligible.any() else 'unscorable',
            delay_s=float(ts[w['end'][hits[0]]]-ts[positive[0]]) if len(hits) else None,
            positive_frames=len(positive), positive_frame_crossings=int(crossing.sum()),
            unsupported_positive_frames=int(unavailable.sum()),novel_positive_frames=int(novelty[positive].sum()),
            positive_frames_after_first_second=int(after.sum()), crossings_after_first_second=int((crossing&after).sum()),
            positive_frame_crossing_fraction=float(crossing.mean()) if len(crossing) else None,
            positive_frame_delay_s=float(ts[positive[np.flatnonzero(crossing)[0]]]-ts[positive[0]]) if crossing.any() else None,
            interpretation='Window hit may be collateral. Frame crossing is statistical surprise on an immutable positive frame, not authenticated causal attribution.'))
    return result


def summarize(records, column):
    result={}
    for cohort in ('primary', 'full'):
        selected=[r for r in records if cohort=='full' or primary(r['row'])]
        arrays={k:np.concatenate([r[k] if k in ('label','novelty','valid') else r[k][:,column] for r in selected])
                for k in ('label','novelty','valid','score','flag','unsupported')}
        valid=arrays['valid']; result[cohort]=metrics(arrays['label'][valid],arrays['flag'][valid],arrays['score'][valid],arrays['novelty'][valid],arrays['unsupported'][valid])
        result[cohort]['captures']=len(selected)
        result[cohort]['channel_contributions']={}
        for channel in ('residual','novelty','unsupported'):
            masks=[]
            for r in selected:
                value=r['residual_alert'][:,column] if channel=='residual' else r['unsupported'][:,column] if channel=='unsupported' else r['novelty']
                masks.append(value)
            channel_flag=np.concatenate(masks)[valid];truth=arrays['label'][valid]
            result[cohort]['channel_contributions'][channel]=dict(tp=int((channel_flag&truth).sum()),
                fp=int((channel_flag&~truth).sum()),alerted_windows=int(channel_flag.sum()),
                interpretation='Overlapping channels; counts must not be summed as disjoint contributions')
    families={False:{}, True:{}}
    for r in records:
        if r['row']['role']=='benign':continue
        p=r['valid']&r['label']; pair=families['_masquerade' in r['row']['capture']].setdefault(r['row']['family'],[0,0])
        pair[0]+=int((r['flag'][:,column]&p).sum()); pair[1]+=int(p.sum())
    result['families']={('derived' if d else 'original'):{k:dict(detected=a,positive=b,recall=a/b if b else None) for k,(a,b) in groups.items()} for d,groups in families.items()}
    original=result['families']['original']
    result['original_macro_recall']=float(np.mean([v['recall'] for v in original.values()])) if len(original)==6 and all(v['recall'] is not None for v in original.values()) else None
    result['development_metric_gate']=bool(result['original_macro_recall'] is not None and result['original_macro_recall']>.70 and all(result[c][m]>.70 for c in ('primary','full') for m in ('recall','f1')))
    result['goal_complete']=False
    result['qualification']='Externally supplied decoder and repeatedly exposed development captures; independent acceptance and qualified feature pipeline required.'
    result['clean']=[dict(capture=r['row']['capture'],**r['clean'][column]) for r in records if r['row']['role']=='benign']
    clean=[r for r in records if r['row']['role']=='benign']
    if clean:
        valid=np.concatenate([r['valid'] for r in clean])
        result['normal_only']=metrics(np.concatenate([r['label'] for r in clean])[valid],
            np.concatenate([r['flag'][:,column] for r in clean])[valid],
            np.concatenate([r['score'][:,column] for r in clean])[valid],
            np.concatenate([r['novelty'] for r in clean])[valid],
            np.concatenate([r['unsupported'][:,column] for r in clean])[valid])
        seconds=sum(c['valid_seconds'] for c in result['clean']);episodes=sum(c['episodes'] for c in result['clean'])
        occupied=sum(c['occupied_seconds'] for c in result['clean'])
        result['normal_only'].update(valid_seconds=seconds,episodes=episodes,
            episodes_per_hour=episodes*3600/seconds if seconds else None,
            occupied_fraction=occupied/seconds if seconds else None)
    result['attack_background']={}
    for cohort in ('primary','full'):
        subset=[r for r in records if r['row']['role']!='benign' and (cohort=='full' or primary(r['row']))]
        negative=sum(int((r['valid']&~r['label']).sum()) for r in subset)
        fp=sum(int((r['valid']&~r['label']&r['flag'][:,column]).sum()) for r in subset)
        result['attack_background'][cohort]=dict(negative_windows=negative,false_positive_windows=fp,fpr=fp/negative if negative else None)
    return result


def run(args):
    torch.set_num_threads(2)
    out=Path(args.out).resolve(); out.mkdir(parents=True,exist_ok=False)
    status=dict(status='starting',pid=os.getpid(),started_unix=time.time()); started=time.monotonic()
    try:
        experiment=Path(args.experiment).resolve(); metadata=read(DATA/'metadata.json')
        rows={s:[r for r in metadata['segments'] if r['split']==s] for s in ('cal','test')}
        if len(rows['test'])!=32 or sum(primary(r) for r in rows['test'])!=19:
            raise ValueError('Frozen 32 full/19 primary capture contract violated')
        baseline_run=next(r for r in read(BASE/'outputs/can-component-study/PROTOCOL.json')['runs'] if r['dataset']=='ROAD' and r['variant']=='combined' and r['seed']==42)
        baseline=Path(baseline_run['run_path']); published_path=Path('C:/Users/mitch/Documents/cav-security-lab/examples/road_manifest.json')
        intervals=manifest_intervals([r for split in rows.values() for r in split],read(published_path))
        dbc=AUTONOMOUS/'external_reference/anonymized.dbc'
        paths=[Path(__file__),Path(__file__).with_name('features.py'),Path(__file__).with_name('decoder.py'),Path(__file__).with_name('network.py'),Path(__file__).with_name('train_runner.py'),DATA/'metadata.json',DATA/'vocabulary.npy',dbc,AUTONOMOUS/'GOAL_CONTRACT.json',published_path,baseline/'test_scores.npz',baseline/'calibration.json']
        for config in CONFIGURATIONS:
            paths.append(experiment/config/'manifest.json')
            for seed in SEEDS: paths.extend([experiment/'models'/config/f'seed-{seed}'/'config.json',experiment/'models'/config/f'seed-{seed}'/'model.pt'])
        paths.extend(experiment/(mode+'-normalization.json') for mode in ('raw','decoded'))
        paths.extend(DATA/r['file'] for split in rows.values() for r in split)
        paths.extend([Path(__file__).with_name('inference_features.py'),Path(__file__).with_name('packed_layout.py')])
        hashes={str(p):sha(p) for p in paths}
        write_json(out/'FROZEN.json',dict(schema='causal-evaluation-v5',hashes=hashes,external_decoder_provenance='Official anonymized ROAD decoder, diagnostic reference potentially informed by evaluation captures; not train-only discovered semantics.',novelty_policy='Code0 -> residual NaN and separate novelty alert',unsupported_policy='Known/no-active -> separate unavailable flag; any unavailable frame conservatively alerts entire window. Novelty and unsupported are tied lexicographically above finite residuals for ranking only (+inf risk rank is not model error).',calibration='All geometry-valid original benign cal windows; invalid counts retained; reject unavailable valid windows; q99 higher, strict >',batch=512))
        resources(out); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        vocab=np.load(DATA/'vocabulary.npy'); messages=parse(dbc.read_text())
        layouts={mode:Layout(messages,vocab,mode) for mode in ('raw','decoded')}
        norms={mode:{int(k):v for k,v in read(experiment/(mode+'-normalization.json')).items()} for mode in layouts}
        models=[]; names=[]; timings=[[] for _ in range(9)]
        for config in CONFIGURATIONS:
            manifest=read(experiment/config/'manifest.json')
            for seed in SEEDS:
                folder=experiment/'models'/config/f'seed-{seed}'; cfg=read(folder/'config.json')
                if cfg['configuration']!=config or cfg['seed']!=seed or cfg['manifest_sha256']!=sha(experiment/config/'manifest.json'):
                    raise ValueError('Training configuration/manifest identity differs')
                for p,h in cfg['hashes'].items():
                    if sha(p)!=h: raise ValueError('Training input changed: '+p)
                model=Predictor(cfg['input_dim'],cfg['slots'],cfg['vocab_size']).to(device)
                checkpoint=torch.load(folder/'model.pt',map_location=device,weights_only=False)
                validate_completed_checkpoint(cfg,checkpoint)
                model.load_state_dict(checkpoint['model']);model.eval()
                models.append(model);names.append(config+'_'+str(seed))
        write_json(out/'MODEL_PARAMETERS.json',{name:sum(p.numel() for p in model.parameters()) for name,model in zip(names,models)})
        records=[]; calibration=[]; thresholds=None; events={n:[] for n in names}
        for phase in ('cal','test'):
            for number,row in enumerate(rows[phase]):
                cap_started=time.monotonic(); status.update(status='scoring',phase=phase,capture=row['capture'],capture_number=number+1);write_json(out/'status.json',status)
                resources(out)
                frames=np.load(DATA/row['file'],mmap_mode='r'); n=len(frames)
                if sum(p.stat().st_size for p in out.rglob('*') if p.is_file())+n*40>1024**3:
                    raise RuntimeError('One GiB score artifact budget exceeded')
                residual=np.lib.format.open_memmap(out/(row['capture']+'-frame.npy'),mode='w+',dtype=np.float32,shape=(n,9));residual[:]=np.nan
                novelty=layouts['raw'].codes(frames['can_id'])==0
                unavailable_frame=np.zeros((n,3),bool)
                contributions={}; unsupported={}
                for ci,config in enumerate(CONFIGURATIONS):
                    mode='raw' if config=='raw_context' else 'decoded'; layout=layouts[mode]; cap=Capture(frames,layout)
                    sums=np.zeros((3,layout.width),np.float64); counts=np.zeros(layout.width,np.int64); noactive=0
                    for lo in range(0,n,512):
                        ids=np.arange(lo,min(lo+512,n));x,y,active,codes=cap.build(ids,norms[mode],config!='decoded_own')
                        known=(codes>0)&active.any(1);noactive+=int(((codes>0)&~active.any(1)).sum())
                        unavailable_frame[ids,ci]=(codes>0)&~active.any(1)
                        tx=torch.from_numpy(x).to(device);tc=torch.from_numpy(codes).to(device)
                        errors=[]
                        for si in range(3):
                            column=ci*3+si
                            if device.type=='cuda':torch.cuda.synchronize()
                            tick=time.perf_counter()
                            with torch.no_grad(): pred=models[column](tx,tc)
                            if device.type=='cuda':torch.cuda.synchronize()
                            timings[column].append((time.perf_counter()-tick)/len(ids))
                            error=(pred.cpu().numpy()-y)**2
                            if not np.isfinite(error[active]).all():raise ValueError('Nonfinite active field residual')
                            score=np.divide(np.where(active,error,0).sum(1),active.sum(1),out=np.full(len(ids),np.nan,np.float32),where=known)
                            residual[ids,column]=score;errors.append(error)
                        for ident in np.unique(frames['can_id'][ids]):
                            if int(ident) not in layout.groups:continue
                            take=frames['can_id'][ids]==ident;group=layout.groups[int(ident)];mask=active[take,:len(group)]
                            counts[group]+=mask.sum(0)
                            for si in range(3):sums[si,group]+=np.where(mask,errors[si][take,:len(group)],0).sum(0)
                        if time.monotonic()-cap_started>7200:raise RuntimeError('Two hour per-capture runtime guard')
                        if lo%(512*128)==0:
                            resources(out);status.update(configuration=config,rows_complete=lo+len(ids),rows=n,elapsed_seconds=time.monotonic()-started);write_json(out/'status.json',status)
                    contributions[config]=dict(squared_error_sum=sums.tolist(),observed_counts=counts.tolist(),fields=layout.specs)
                    unsupported[config]=dict(unknown_id_frames=int(novelty.sum()),known_id_no_active_field_frames=noactive)
                    del cap
                residual.flush();np.save(out/(row['capture']+'-novelty.npy'),novelty)
                np.save(out/(row['capture']+'-unsupported.npy'),unavailable_frame)
                w=windows(residual,novelty,frames['timestamp'],frames['label'])
                write_json(out/(row['capture']+'-contributions.json'),dict(configurations=contributions,unsupported=unsupported))
                if phase=='cal':
                    calibration.append(w)
                    np.savez_compressed(out/(row['capture']+'-windows.npz'),**w)
                else:
                    flags=np.column_stack([alert(w['score'][:,i],w['novelty'],thresholds[i],w['unsupported'][:,i]) for i in range(9)])
                    residual_alert=w['score']>thresholds[None,:]
                    np.savez_compressed(out/(row['capture']+'-windows.npz'),**w,flag=flags,residual_alert=residual_alert)
                    rec=dict(row=row,**w,flag=flags,residual_alert=residual_alert)
                    if row['role']=='benign':rec['clean']=[burden(frames['timestamp'],w,flags[:,i]) for i in range(9)]
                    records.append(rec)
                    for i,name in enumerate(names):events[name].extend(event_evidence(row,frames,w,flags[:,i],residual[:,i],novelty,thresholds[i],intervals[row['capture']],unavailable_frame[:,i//3]))
                write_json(out/(row['capture']+'-complete.json'),dict(rows=n,windows=len(w['start']),wall_seconds=time.monotonic()-cap_started,phase=phase))
                if sum(p.stat().st_size for p in out.rglob('*') if p.is_file())>1024**3:
                    raise RuntimeError('One GiB total evaluation artifact budget exceeded')
                del residual
            if phase=='cal':
                write_json(out/'CALIBRATION_SUPPORT.json',dict(captures=[dict(capture=row['capture'],full_windows=len(w['valid']),valid_windows=int(w['valid'].sum()),invalid_windows=int((~w['valid']).sum()),unsupported_valid_windows=w['unsupported'][w['valid']].sum(0).tolist()) for row,w in zip(rows['cal'],calibration)]))
                thresholds,cal_counts=calibrate(calibration)
                write_json(out/'CALIBRATION_FROZEN.json',dict(thresholds=dict(zip(names,thresholds.tolist())),valid_windows=sum(c['valid_windows'] for c in cal_counts),full_windows=sum(c['full_windows'] for c in cal_counts),capture_counts=cal_counts,policy='All geometry-valid cal windows; invalid counts retained; reject unavailable valid windows; higher q99; strict >; novelty OR unsupported union separately',input_hashes=hashes))
                del calibration
        results={name:summarize(records,i) for i,name in enumerate(names)}
        # Baseline alignment includes exact immutable capture/window/label identity.
        with np.load(baseline/'test_scores.npz',allow_pickle=False) as z:
            offset=0; baseline_records=[];cutoff=read(baseline/'calibration.json')['threshold']
            for r in records:
                n=len(r['label']);sl=slice(offset,offset+n);offset+=n
                expected={'capture':np.full(n,r['row']['capture']),'family':np.full(n,r['row']['family']),'label':r['label']}
                frames=np.load(DATA/r['row']['file'],mmap_mode='r');expected.update(start_s=frames['timestamp'][r['start']],end_s=frames['timestamp'][r['end']])
                for key,value in expected.items():
                    if not np.array_equal(z[key][sl],value):raise ValueError('Baseline identity mismatch '+key)
                score=z['score'][sl];flag=score>cutoff
                if not np.array_equal(flag,z['flagged'][sl]):raise ValueError('Baseline stored flags differ')
                b=dict(r,score=score[:,None],flag=flag[:,None],residual_alert=flag[:,None],novelty=np.zeros(n,bool),unsupported=np.zeros((n,1),bool))
                if r['row']['role']=='benign':b['clean']=[burden(frames['timestamp'],r,flag)]
                baseline_records.append(b)
            if offset!=len(z['score']):raise ValueError('Baseline length mismatch')
            results['fixed_original_combined_42']=summarize(baseline_records,0)
        for name in names:
            hit=[e for e in events[name] if e['status']=='hit'];delays=np.array([e['delay_s'] for e in hit])
            results[name]['events']=events[name]
            results[name]['event_summary']=dict(hit=len(hit),miss=sum(e['status']=='miss' for e in events[name]),unscorable=sum(e['status']=='unscorable' for e in events[name]),median_delay_s=float(np.median(delays)) if len(delays) else None,p95_delay_s=float(np.quantile(delays,.95)) if len(delays) else None)
            results[name]['event_cohorts']={}
            for derived in (False,True):
                selected=[e for e in events[name] if e['derived']==derived]; d=[e['delay_s'] for e in selected if e['status']=='hit']
                results[name]['event_cohorts']['derived' if derived else 'original']=dict(
                    hit=sum(e['status']=='hit' for e in selected),miss=sum(e['status']=='miss' for e in selected),
                    unscorable=sum(e['status']=='unscorable' for e in selected),
                    median_delay_s=float(np.median(d)) if d else None,p95_delay_s=float(np.quantile(d,.95)) if d else None,
                    positive_frames=sum(e['positive_frames'] for e in selected),
                    positive_frame_crossings=sum(e['positive_frame_crossings'] for e in selected),
                    positive_frames_after_first_second=sum(e['positive_frames_after_first_second'] for e in selected),
                    crossings_after_first_second=sum(e['crossings_after_first_second'] for e in selected))
            results[name]['forward_latency']=dict(median_seconds_per_row=float(np.median(timings[names.index(name)])),p95_seconds_per_row=float(np.quantile(timings[names.index(name)],.95)),device=str(device),scope='Synchronized forward-only batch512 time divided by rows; excludes feature building/transfers; not individual message latency')
        for path,expected in hashes.items():
            if sha(path)!=expected:raise ValueError('Source/model changed during evaluation: '+path)
        seed_variation={config:{metric:dict(values=[results[config+'_'+str(s)][metric] for s in SEEDS],
            mean=float(np.mean([results[config+'_'+str(s)][metric] for s in SEEDS])),
            population_std=float(np.std([results[config+'_'+str(s)][metric] for s in SEEDS])))
            for metric in ('original_macro_recall',)} for config in CONFIGURATIONS}
        write_json(out/'RESULTS.json',dict(schema='causal-evaluation-v5',results=results,seed_variation=seed_variation,source_hashes_unchanged=True,wall_seconds=time.monotonic()-started,goal_complete=False))
        status.update(status='complete',wall_seconds=time.monotonic()-started)
        return status
    except BaseException:
        status.update(status='failed',traceback=traceback.format_exc(),wall_seconds=time.monotonic()-started)
        write_json(out/'FAILURE.json',status);raise
    finally:
        write_json(out/'status.json',status)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',default=str(DEFAULT));parser.add_argument('--out',required=True)
    print(json.dumps(run(parser.parse_args()),indent=2))


