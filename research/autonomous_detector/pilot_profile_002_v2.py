"""Owned train-only 002 end-to-end resource profile; never formal model evidence.

No NumPy/Torch, dataset, checkpoint or device access occurs at module import.
The fixed fitting-row sample is geometric, not chosen using model outcomes.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import math
import platform
from pathlib import Path
import time
import traceback
from run_owned_audit import numerical_lease, resources
from reference_002 import ROOT, DEFAULT, read, sha, write, check_review
from resource_budget_002 import check_budget

SAMPLE_ROWS=8192
BATCH_ROWS=512
MAX_PROFILE_BYTES=64*1024**2
RAW_PREFIX_ROWS=4096
RAW_PROJECTION_HEADROOM=1.5


def process_memory():
    """Measured process memory, separately from the working-array plan."""
    if os.name=='nt':
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in
                ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
                 'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
        counters=Counters();counters.cb=ctypes.sizeof(counters)
        kernel=ctypes.WinDLL('kernel32',use_last_error=True);psapi=ctypes.WinDLL('psapi',use_last_error=True)
        kernel.GetCurrentProcess.restype=wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(counters),counters.cb):raise ctypes.WinError(ctypes.get_last_error())
        return dict(working_set_bytes=int(counters.WorkingSetSize),peak_working_set_bytes=int(counters.PeakWorkingSetSize),private_commit_bytes=int(counters.PagefileUsage))
    import resource
    value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(peak_working_set_bytes=int(value if platform.system()=='Darwin' else value*1024),scope='ru_maxrss; current RSS unavailable')


def sample_indices(total, count=SAMPLE_ROWS):
    """Integer endpoint-inclusive geometry; no floating rounding or outcomes."""
    if type(total) is not int or type(count) is not int or not 2<=count<=total:
        raise ValueError('At least count>=2 distinct fitting rows required')
    return [i*(total-1)//(count-1) for i in range(count)]


def validate_pilot(config, status, checkpoint, channel, cache_sha, method_sha, source_hashes, config_sha):
    expected=dict(schema='can-two-channel-training-v1',channel=channel,seed=42,
        epochs=0,pilot_steps=100,batch_rows=256,vocab_size=106,
        cache_manifest_sha256=cache_sha,method_sha256=method_sha,pilot_weights_are_not_formal=True)
    if any(config.get(k)!=v for k,v in expected.items()):raise ValueError('Pilot config identity differs')
    if status.get('status')!='complete' or status.get('phase')!='pilot' or status.get('channel')!=channel or status.get('seed')!=42 or status.get('formal_model') is not False or status.get('pilot_updates')!=100:
        raise ValueError('Complete exactly100-update pilot required')
    if checkpoint.get('channel')!=channel or checkpoint.get('seed')!=42 or checkpoint.get('epoch')!=1 or checkpoint.get('cache_manifest_sha256')!=cache_sha or checkpoint.get('config_sha256')!=config_sha or checkpoint.get('source_hashes')!=config.get('source_hashes'):
        raise ValueError('Pilot checkpoint binding differs')
    history=checkpoint.get('history',[])
    if len(history)!=1 or history[0].get('updates_this_phase')!=100 or history[0].get('epoch')!=1 or history[0].get('batches',0)<100:
        raise ValueError('One complete100-update pilot history required')
    if status.get('cache_manifest_sha256')!=cache_sha or status.get('config_sha256')!=config_sha:
        raise ValueError('Pilot status cache/config binding differs')
    if not config.get('source_hashes') or any(source_hashes.get(p)!=h for p,h in config['source_hashes'].items()):
        raise ValueError('Profile must bind every exact pilot execution source')
    return history[0]


def evaluation_storage(metadata):
    selected=[r for r in metadata['segments'] if r['split'] in ('cal','test')]
    if sum(r['split']=='cal' for r in selected)!=2 or sum(r['split']=='test' for r in selected)!=32:
        raise ValueError('Original2cal/32test metadata required')
    if any(type(r['rows']) is not int or r['rows']<1 for r in selected):raise ValueError('Exact positive metadata frame counts required')
    frames=sum(r['rows'] for r in selected)
    windows=sum(max(0,(r['rows']-64)//32+1) for r in selected)
    # Labels/validity not read: ALL geometric windows conservatively included.
    return dict(frames=frames,geometric_windows=windows,frame_bytes=45*frames,
        window_planning_bytes=80*windows,bytes=45*frames+80*windows,
        scope='Metadata only;45bytes/frame and80bytes/all geometric window. Window compression estimate is not a hard file-size guarantee.')


def storage_projection(rows, queries, sample_query_bytes, sample_queries, evaluation):
    if any(type(x) is not int or x<0 for x in (rows,queries,sample_query_bytes,sample_queries)):
        raise ValueError('Nonnegative exact counts required')
    if queries and not sample_queries:raise ValueError('Unsampled qualified queries: cannot project their storage')
    per_query=math.ceil(sample_query_bytes/sample_queries) if sample_queries else 0
    chunks=math.ceil(rows/BATCH_ROWS)
    # NPZ is permitted to grow; do not treat sampled compression as an upper bound.
    b_per_seed=2*(math.ceil(queries*per_query*1.01)+chunks*16384)
    a_per_seed=rows*320
    return dict(A_raw_available_bytes_all_seeds=3*a_per_seed,
        B_query_planning_bytes_all_seeds=3*b_per_seed,
        uncompressed_observed_bytes_per_query=per_query,
        planned_future_reference_and_evaluation_bytes=3*(a_per_seed+b_per_seed)+evaluation['bytes'],
        assumptions='All3seeds,2Bmodalities, all qualified task-active queries including unavailable. B reserves1.01x uncompressed payload plus16KiB/NPZ chunk; empirical compression is advisory. Model/checkpoint/identity/JSON future growth needs additional explicit reservation.')


def raw_prefix_plan(metadata, manifest, source_hashes):
    """Freeze the same prefix length for every fitting acquisition before reads."""
    rows=[r for r in metadata['segments'] if r['split']=='train']
    if len(rows)!=7 or len({r['capture'] for r in rows})!=7:
        raise ValueError('Seven distinct original fitting captures required')
    data=Path(manifest).resolve().parent
    result=[]
    for row in rows:
        if row.get('role')!='benign' or type(row['rows']) is not int or row['rows']<RAW_PREFIX_ROWS:
            raise ValueError('Original benign fitting role/count cannot support fixed4096 prefix')
        source=(data/row['file']).resolve()
        if not source.is_relative_to(data) or str(source) not in source_hashes:
            raise ValueError('Raw fitting source absent from accepted preparation lineage')
        result.append(dict(capture=row['capture'],path=str(source),source_sha256=source_hashes[str(source)],
            original_rows=row['rows'],split='train',role='benign',prefix_start=0,prefix_end_exclusive=RAW_PREFIX_ROWS))
    return dict(schema='can-train-only-raw-prefix-profile-v1',captures=result,total_profiled_rows=7*RAW_PREFIX_ROWS,
        batch_rows=BATCH_ROWS,history_kernel='features_002.CausalSnapshots(fit_counts=False)',
        purpose='Execution/resources only; no normalizer fitting, thresholds or retained numerical outcomes from these prefixes')


def raw_scoring_projection(prefix_results,metadata,headroom=RAW_PROJECTION_HEADROOM):
    if len(prefix_results)!=7 or headroom<1:raise ValueError('All seven fixed prefix measurements required')
    rates=[]
    for item in prefix_results:
        if item['frames']!=RAW_PREFIX_ROWS or not math.isfinite(item['wall_seconds']) or item['wall_seconds']<=0:
            raise ValueError('Complete positive-time prefix measurements required')
        rates.append(item['wall_seconds']/item['frames'])
    rate=max(rates)*headroom*3
    captures=[dict(capture=r['capture'],split=r['split'],frames=r['rows'],projected_all3seeds_seconds=r['rows']*rate)
        for r in metadata['segments'] if r['split'] in ('cal','test')]
    if len(captures)!=34:raise ValueError('Original full2cal/32test projection required')
    maximum=max(c['projected_all3seeds_seconds'] for c in captures)
    return dict(captures=captures,projected_total_seconds=sum(c['projected_all3seeds_seconds'] for c in captures),
        maximum_capture_projected_seconds=maximum,per_capture_phase_limit_seconds=7200,
        maximum_capture_fits_phase=maximum<=7200,slowest_measured_seconds_per_frame=max(rates),
        multiplier_seeds=3,headroom_multiplier=headroom,
        scope='Train-prefix-derived estimate, NOT guaranteed runtime upper bound. Slowest prefixÃ—1.5headroomÃ—3seeds conservatively repeats snapshot overhead. Includes raw loading/snapshot/stack/features/transfers/likelihood; excludes later window aggregation, disk score writes and hashing. Mixed traffic/context densities can differ.')


def profile_raw_prefixes(plan,dataset,models,scoring,np,synchronize,guard,out):
    from features_002 import CausalSnapshots,stack_snapshots
    results=[]
    # Persist prospective geometry before the first raw recording array is opened.
    write(out/'RAW_PREFIX_PLAN.json',plan)
    for item in plan['captures']:
        guard.check();synchronize();started=time.perf_counter()
        frames=np.load(item['path'],mmap_mode='r',allow_pickle=False)
        if len(frames)!=item['original_rows'] or frames.dtype.names is None or not {'timestamp','can_id','dlc','payload'}<=set(frames.dtype.names):
            raise ValueError('Raw fitting schema/count differs from original metadata')
        builder=CausalSnapshots(dataset.vocab,item['capture'],fit_counts=False)
        pending=[];summary=dict(A_warning_rows=0,A_available_bits=0,Bfull_queries=0,Bfull_available=0,Bmetadata_queries=0,Bmetadata_available=0)
        def consume():
            packed=stack_snapshots(pending,len(dataset.vocab))
            ar=scoring.infer_a(models['A'],packed)
            summary['A_warning_rows']+=int(ar['warnings']['core_unavailable'].sum())
            summary['A_available_bits']+=int(ar['available'].sum())
            for name,mode in (('Bfull',False),('Bmetadata',True)):
                br=scoring.infer_b(models['B'],packed,dataset.layout,dataset.qualification,mode)
                summary[name+'_queries']+=len(br['score']);summary[name+'_available']+=int(br['available'].sum())
            # No score/reference/normalization data escape this function.
        for ordinal in range(RAW_PREFIX_ROWS):
            record=frames[ordinal]
            pending.append(builder.observe(record['timestamp'],record['can_id'],record['dlc'],record['payload'],ordinal,emit=True))
            if len(pending)==BATCH_ROWS:
                consume();pending=[];guard.check()
        if pending:consume()
        synchronize();elapsed=time.perf_counter()-started
        result=dict(item,frames=RAW_PREFIX_ROWS,wall_seconds=elapsed,frames_per_second=RAW_PREFIX_ROWS/elapsed,
            support_counts=summary,process_memory=process_memory())
        results.append(result);write(out/'RAW_PREFIX_PROGRESS.json',dict(complete_captures=len(results),results=results))
        del frames,builder
    return results


class Guard:
    def __init__(self,experiment,out):self.experiment=experiment;self.out=out;self.started=time.monotonic()
    def check(self,reserve=0):
        parent=self.out
        while not parent.exists():parent=parent.parent
        resource=resources(parent)
        if time.monotonic()-self.started>7200:raise RuntimeError('Two-hour pilot-profile phase limit')
        own=sum(p.stat().st_size for p in self.out.rglob('*') if p.is_file()) if self.out.exists() else 0
        if own+reserve>MAX_PROFILE_BYTES:raise RuntimeError('64MiB pilot-profile artifact bound exceeded')
        return dict(resources=resource,budget=check_budget(self.experiment,planned_extra_bytes=reserve),profile_bytes=own)


def _sources():
    return [Path(__file__).resolve()]+[Path(__file__).with_name(n).resolve() for n in (
        'network_002.py','features_002.py','native_fields_002.py','decoder.py','scoring_002.py',
        'training_002.py','train_002_runner_v2.py','prepare_features_002.py','reference_002.py',
        'resource_budget_002.py','run_owned_audit.py')]


def load_pilots(experiment,dataset,release,device,torch):
    from network_002 import ChangeNetwork,ConditionNetwork,jeffreys_bit_logits
    models={};bindings={};histories={}
    for channel in ('A','B'):
        folder=experiment/'pilot-v2'/channel/'seed-42'
        paths={n:folder/n for n in ('config.json','checkpoint.pt','status.json','history.json')}
        config=read(paths['config.json']);status=read(paths['status.json'])
        for path in paths.values():bindings[str(path)]=sha(path)
        if status.get('checkpoint_sha256')!=bindings[str(paths['checkpoint.pt'])]:raise ValueError('Pilot status checkpoint hash differs')
        checkpoint=torch.load(paths['checkpoint.pt'],map_location=device,weights_only=False)
        histories[channel]=validate_pilot(config,status,checkpoint,channel,sha(dataset.path),
            sha(ROOT/'EXPERIMENT_BRIEF_002_EFFECTIVE.json'),release['source_hashes'],bindings[str(paths['config.json'])])
        if read(paths['history.json'])!=checkpoint['history']:raise ValueError('Pilot saved/checkpoint histories differ')
        if config.get('field_count')!=dataset.layout.width:raise ValueError('Pilot field layout differs')
        count=dataset.counts['a_observed' if channel=='A' else 'b_observed']
        ones=dataset.counts['a_changed' if channel=='A' else 'b_ones']
        tc=torch.as_tensor(count.copy(),device=device)
        base=jeffreys_bit_logits(torch.as_tensor(ones.copy(),device=device),tc)
        model=ChangeNetwork(base,tc) if channel=='A' else ConditionNetwork(base,tc,dataset.layout.width)
        model.to(device);model.load_state_dict(checkpoint['model']);model.eval();models[channel]=model
        del checkpoint
    return models,bindings,histories


def profile(args):
    experiment=Path(args.experiment).resolve();out=experiment/'pilot-v2/profile-seed-42'
    manifest=Path(args.cache).resolve();created=False
    if experiment!=DEFAULT.resolve():raise ValueError('Fixed002 experiment required')
    with numerical_lease(ROOT,'002-pilot-profile',out=out):
        guard=Guard(experiment,out)
        try:
            guard.check(MAX_PROFILE_BYTES)
            if out.exists():raise ValueError('Fresh profile directory required; preserve failed attempts')
            release=read(args.review)
            frozen=check_review(args.review,_sources(),'pilot-profile')
            from train_002_runner_v2 import verify_cache_binding
            verify_cache_binding(manifest,release)
            guard.check(MAX_PROFILE_BYTES)
            metadata_path=Path(args.metadata).resolve()
            if release.get('input_hashes',{}).get(str(metadata_path))!=sha(metadata_path):raise ValueError('Release must bind original metadata before storage planning')
            if read(manifest)['source_hashes'].get(str(metadata_path))!=sha(metadata_path):raise ValueError('Metadata must match original accepted preparation lineage')
            metadata=read(metadata_path);evaluation=evaluation_storage(metadata)
            prefix_plan=raw_prefix_plan(metadata,metadata_path,read(manifest)['source_hashes'])
            # Numerical imports and all actual array/model access remain owned.
            import numpy as np
            import torch
            import scoring_002 as scoring
            from features_002 import PackedDataset
            guard.check()
            torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark=False
            dataset=PackedDataset(manifest,verify=True)
            if dataset.rows!=174602 or len(dataset.vocab)!=106:raise ValueError('Fixed selected fitting population required')
            device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            models,pilot_hashes,histories=load_pilots(experiment,dataset,release,device,torch)
            frozen.update(pilot_hashes);frozen[str(manifest)]=sha(manifest);frozen[str(metadata_path)]=sha(metadata_path)
            for item in prefix_plan['captures']:
                if sha(item['path'])!=item['source_sha256']:raise ValueError('Accepted raw fitting source changed')
                frozen[item['path']]=item['source_sha256']
            out.mkdir(parents=True,exist_ok=False);created=True
            write(out/'FROZEN.json',dict(source_hashes=frozen,method_sha256=sha(ROOT/'EXPERIMENT_BRIEF_002_EFFECTIVE.json'),cache_manifest_sha256=sha(manifest),sample_rows=SAMPLE_ROWS,batch_rows=BATCH_ROWS,seed=42,scope='PILOT weights only; no accuracy or formal-normalizer claim'))
            def synchronize():
                if device.type=='cuda':torch.cuda.synchronize(device)
            if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
            initial=guard.check();initial['process_memory']=process_memory();full_queries=0
            tick=time.perf_counter()
            for number,(indices,packed) in enumerate(dataset.iter_batches(BATCH_ROWS)):
                rr,ff=scoring.query_indices(packed,dataset.layout,dataset.qualification)
                full_queries+=len(rr)
                if number%16==0:
                    guard.check();write(out/'PROGRESS.json',dict(stage='count_qualified_queries',rows_complete=int(indices[-1])+1,total=dataset.rows,queries=full_queries))
            count_seconds=time.perf_counter()-tick
            sample=np.asarray(sample_indices(dataset.rows),np.int64)
            np.save(out/'SAMPLE_GLOBAL_ROWS.npy',sample)
            a_raw=[];a_avail=[];a_keys=[];b_parts={n:[] for n in ('Bfull','Bmetadata')}
            timings=[];chunks=[];sample_query_bytes=sample_queries=0;max_working=0
            for number,lo in enumerate(range(0,len(sample),BATCH_ROWS)):
                guard.check();synchronize();tick=time.perf_counter()
                selected=sample[lo:lo+BATCH_ROWS];packed=dataset.batch(selected)
                packed_seconds=time.perf_counter()-tick
                packed_bytes=sum(v.nbytes for v in packed.values() if isinstance(v,np.ndarray))
                # Conservative temporary bound includes bounded1024-query history gathers.
                working=packed_bytes+1024*106*32*4*16+BATCH_ROWS*106*64*8+256*1024**2
                max_working=max(max_working,working)
                if working>2*1024**3:raise RuntimeError('Working-array plan exceeds2GiB')
                synchronize();start=time.perf_counter();ar=scoring.infer_a(models['A'],packed);synchronize()
                a_seconds=time.perf_counter()-start
                a_raw.append(ar['raw']);a_avail.append(ar['available']);a_keys.append(ar['id_codes'][:,None]*64+np.arange(64))
                arrays={k:v for k,v in ar.items() if isinstance(v,np.ndarray)}
                arrays.update(global_row=selected,capture_code=packed['capture_code'],can_id=packed['can_id'],timestamp=packed['timestamp'])
                arrays.update({'warning_'+k:v for k,v in ar['warnings'].items()})
                growth=sum(v.nbytes for v in arrays.values())+16384
                guard.check(growth);path=out/f'{number:03d}-A.npz';np.savez_compressed(path,**arrays)
                chunks.append(dict(path=path.name,bytes=path.stat().st_size,uncompressed_bytes=sum(v.nbytes for v in arrays.values()),sha256=sha(path)))
                entry=dict(batch=number,rows=len(selected),packed_seconds=packed_seconds,A_seconds=a_seconds)
                for name,metadata_mode in (('Bfull',False),('Bmetadata',True)):
                    synchronize();start=time.perf_counter()
                    br=scoring.infer_b(models['B'],packed,dataset.layout,dataset.qualification,metadata_mode)
                    synchronize();entry[name+'_seconds']=time.perf_counter()-start
                    arrays={k:v for k,v in br.items() if isinstance(v,np.ndarray)}
                    arrays.update(global_row=selected[br['query_row']],capture_code=packed['capture_code'][br['query_row']])
                    arrays.update({'diagnostic_'+k:v for k,v in br['diagnostics'].items()})
                    bytecount=sum(v.nbytes for v in arrays.values());growth=math.ceil(bytecount*1.01)+16384
                    guard.check(growth);path=out/f'{number:03d}-{name}.npz';np.savez_compressed(path,**arrays)
                    chunks.append(dict(path=path.name,bytes=path.stat().st_size,uncompressed_bytes=bytecount,queries=len(br['score']),sha256=sha(path)))
                    b_parts[name].append((br['score'],br['field_code'],br['available']))
                    sample_query_bytes+=bytecount;sample_queries+=len(br['score'])
                timings.append(entry);guard.check()
                write(out/'PROGRESS.json',dict(stage='sample_reference',rows_complete=lo+len(selected),total=SAMPLE_ROWS,elapsed_seconds=time.monotonic()-guard.started))
            synchronize();tick=time.perf_counter()
            normalizers={'A':scoring.fit_normalizers(np.concatenate(a_raw),np.concatenate(a_keys),np.concatenate(a_avail))}
            for name,parts in b_parts.items():
                normalizers[name]=scoring.fit_normalizers(*(np.concatenate([part[k] for part in parts]) for k in range(3)))
            normalization_seconds=time.perf_counter()-tick
            write(out/'SAMPLE_DIAGNOSTIC_NORMALIZERS.json',dict(scope='Resource exercise only; NOT formal normalizers. Formal reference must replay all174602 selected fitting rows.',normalizers=normalizers))
            raw_results=profile_raw_prefixes(prefix_plan,dataset,models,scoring,np,synchronize,guard,out)
            raw_projection=raw_scoring_projection(raw_results,metadata)
            write(out/'RAW_PIPELINE_PROJECTION.json',raw_projection)
            projection=storage_projection(dataset.rows,full_queries,sample_query_bytes,sample_queries,evaluation)
            # Future model/reference/JSON reserve is deliberately separate/explicit.
            future_fixed_reserve=256*1024**2
            try:
                future_budget=check_budget(experiment,planned_extra_bytes=projection['planned_future_reference_and_evaluation_bytes']+future_fixed_reserve)
                planning_passed=raw_projection['maximum_capture_fits_phase']
            except Exception as error:
                if not hasattr(error,'receipt'):raise
                future_budget=error.receipt;planning_passed=False
            total_sample_seconds=sum(sum(e[k] for k in ('packed_seconds','A_seconds','Bfull_seconds','Bmetadata_seconds')) for e in timings)
            training_projection={}
            for channel,h in histories.items():
                training_projection[channel]=dict(pilot_batches=h['batches'],pilot_eligible_rows=h['eligible_rows'],pilot_wall_seconds=h['wall_seconds'],
                    formal20epochs_all3seeds_seconds=h['wall_seconds']/h['batches']*math.ceil(dataset.rows/256)*20*3)
            for path,expected in frozen.items():
                if sha(path)!=expected:raise ValueError('Profile bound source/input changed: '+path)
                guard.check()
            verify_cache_binding(manifest,release);PackedDataset(manifest,verify=True)
            final=guard.check();final['process_memory']=process_memory();cuda={}
            if device.type=='cuda':
                free,total=torch.cuda.mem_get_info(device)
                cuda=dict(free_bytes=int(free),total_bytes=int(total),peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)))
            receipt=dict(schema='can-pilot-profile-002-v1',complete=True,seed=42,source_hashes=frozen,
                method_sha256=sha(ROOT/'EXPERIMENT_BRIEF_002_EFFECTIVE.json'),cache_manifest_sha256=sha(manifest),
                sample_rows=SAMPLE_ROWS,total_selected_rows=dataset.rows,total_task_active_qualified_queries=full_queries,
                sample_query_observations_both_modes=sample_queries,query_population_count_seconds=count_seconds,
                device=str(device),cuda=cuda,initial_resources=initial,final_resources=final,
                runtime=dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,platform=platform.platform(),processor=platform.processor()),
                maximum_working_array_planning_bytes=max_working,normalizer_sample_seconds=normalization_seconds,
                reference_replay_all3seeds_projected_seconds=total_sample_seconds/SAMPLE_ROWS*dataset.rows*3,
                normalizer_all3seeds_linear_projection_seconds=normalization_seconds/SAMPLE_ROWS*dataset.rows*3,
                training_projection=training_projection,timings=timings,chunks=chunks,evaluation_storage=evaluation,
                raw_prefix_measurements=raw_results,raw_pipeline_projection=raw_projection,
                amendment_reason='Independent review requires measured raw frameâ†’causal snapshotâ†’full scoring path before formal execution decision; packed-only timings omit necessary work.',
                storage_projection=projection,additional_future_fixed_reservation_bytes=future_fixed_reserve,
                future_cumulative_budget=future_budget,planning_passed=planning_passed,
                limitations=['Train-only pilot weights never reused for formal models. No cal/test arrays or formal weights opened.',
                    'Measured source-to-score path includes packed batch creation, feature building, transfers and probability computation; excludes compressed writes and is batched throughput, not single-frame latency.',
                    'Raw pipeline measured only fixed4096 fitting prefixes per capture; sample normalizers still use original8192 selected fitting geometry exclusively.',
                    'Linear timing projections assume representative sampled geometry; sorting normalizers can grow superlinearly. Whole-run upper time bound is not certified.',
                    'Compression planning uses uncompressed-byte allowance; future256MiB reserve for all formal model/checkpoint/identity/metadata artifacts is an explicit assumption requiring independent acceptance.',
                    'Projected all3seed raw scoring uses slowest fitting prefixÃ—1.5headroomÃ—3. Any capture estimate>2hours fails planning. Window aggregation and score writes remain outside measured raw stage.'],
                wall_seconds=time.monotonic()-guard.started,goal_complete=False)
            write(out/'PROFILE.json',receipt);write(out/'status.json',dict(status='complete',planning_passed=planning_passed,pid=os.getpid()))
            return receipt
        except BaseException:
            if created:write(out/'FAILURE.json',dict(status='incomplete_preserved',pid=os.getpid(),traceback=traceback.format_exc(),wall_seconds=time.monotonic()-guard.started))
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',default=str(DEFAULT));parser.add_argument('--cache',required=True)
    parser.add_argument('--review',required=True);parser.add_argument('--metadata',required=True)
    result=profile(parser.parse_args());print('Pilot profile complete; planning_passed='+str(result['planning_passed']))
