"""Owned fitting-only003 execution/storage profile. Import is stdlib-only.

No cal/test arrays, toy weights, formal P1 training or accuracy evaluation.
Source acceptance and a separate003-profile release are mandatory.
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
QUALIFICATION_SHA='c6edfe153aa2c07e6fd458a79b6d7c92a18bffae35707677c1166dde25a15f52'
METADATA=Path('C:/Users/mitch/Documents/cav-security-lab/data/processed/road-capture-v1/metadata.json')
PILOT=EXPERIMENT/'pilot-v1/P1/seed42'
LIMIT=256*1024**2


def need(value,message):
    if not value:raise ValueError(message)
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path,guard=lambda:None):
    h=hashlib.sha256();guard()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(4*1024**2),b''):h.update(b);guard()
    return h.hexdigest()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def format_contract():
    return dict(schema='can003-profile-format-v1',test=dict(scores_float32=9,support_bool=9,bytes_per_frame=45,window_bytes=143),
        calibration=dict(scores_float32=21,support_bool=21,bytes_per_frame=105,window_bytes=347),
        bank=dict(query_index_dtype=[['global_row','int64'],['field_code','int64'],['bit_offset','int64'],['available','bool']],query_index_bytes=25,
            logits='Per seed float32[4,total_target_bits], order P0full,P0metadata,P1full,P1metadata; all qualified task-active queries including unavailable',
            target_logit_bytes_per_bit_all_seeds=48,P1S0='Per seed float64[2,total_queries], full/meta original Torch mixed-mass raw score, NaN unavailable',P1S0_bytes_per_query_all_seeds=48,
            geometry='Physical positions from immutable native layout; one query index shared across seeds/modes; no copied features/history'),
        window_peak_trace=dict(granularity='Per original window per B path; NO per-frame winner arrays',
            dtype=[['source_row','int64'],['field_code','uint16'],['physical_bit','int8']],bytes_per_B_path_per_window=11,
            test_B_paths=6,calibration_B_paths=18,field_code_limit=65534,
            absent='source_row=-1,field_code=65535,physical_bit=-1; S0 joint-field physical_bit=-1',
            ties='Earliest available original source frame, then deterministic lowest field/physical-bit order; supported zero score must not select an unavailable frame',
            buffer='At most64-row winner buffer; bounded boundary-state allowance included, no bulk frame winner persistence',
            verification='Future window writer/auditor must verify peak source identity, support, tie order and original score maximum; unchanged statistic/threshold'),
        npy_header_bound=256,bank_batch_rows=512,bank_files_per_batch_all_seeds=7,bank_receipt_bytes_per_batch=4096,
        state_tail_receipt_bytes_per_evaluation_chunk=98304,window_and_frame_npy_headers_per_capture=32*256,
        future_reserve_bytes=256*1024**2,compression='None; uncompressed NPY payload+bounded headers, no cleanup assumed',
        scope='Frozen resource format only; later formal bank/scoring/witness source and independent audit remain held')


def sample_indices(total,count=8192):
    need(type(total) is int and type(count) is int and 2<=count<=total,'Sample geometry')
    return [i*(total-1)//(count-1) for i in range(count)]


def population_plan(metadata,manifest):
    groups={split:[r for r in metadata['segments'] if r['split']==split] for split in ('train','cal','test')}
    need([len(groups[x]) for x in ('train','cal','test')]==[7,2,32],'Original7fit/2cal/32test captures required')
    captures=[r['capture'] for v in groups.values() for r in v]
    need(len(set(captures))==41,'Duplicate original capture')
    for r in metadata['segments']:
        need(type(r['rows']) is int and r['rows']>0 and len(r['capture'])<=128,'Original positive source geometry')
    fit=[]
    for r in groups['train']:
        path=(METADATA.parent/r['file']).resolve()
        need(r['role']=='benign' and r['rows']>=4096 and path.is_relative_to(METADATA.parent.resolve()) and str(path) in manifest['source_hashes'],'Accepted original fitting prefix lineage')
        fit.append(dict(capture=r['capture'],path=str(path),source_sha256=manifest['source_hashes'][str(path)],original_rows=r['rows'],prefix_rows=4096,split='train'))
    return dict(fitting_prefixes=fit,calibration=groups['cal'],test=groups['test'],
        cal_frames=sum(r['rows'] for r in groups['cal']),test_frames=sum(r['rows'] for r in groups['test']),
        cal_windows=sum(max(0,(r['rows']-64)//32+1) for r in groups['cal']),test_windows=sum(max(0,(r['rows']-64)//32+1) for r in groups['test']))


def maximum_layout_queries(layout,qualification):
    maximum=0
    for ident,indices in layout.groups.items():
        for dlc in range(9):
            count=sum(1 for index in indices if qualification[str(int(index))]['qualified'] and dlc in layout.specs[int(index)]['task_dlcs'])
            maximum=max(maximum,count)
    return maximum

def projection(population,rows,queries,target_bits,field_count,checkpoint_bytes,chunk_rows):
    need(all(type(x) is int and x>=0 for x in (rows,queries,target_bits,field_count,checkpoint_bytes)) and 32<=chunk_rows<=524288 and field_count<=65534,'Exact projection counts/bounds/field-code capacity')
    fmt=format_contract();batches=(rows+511)//512
    bank=queries*(25+48)+target_bits*48+batches*(7*256+4096)
    cal=population['cal_frames']*105+population['cal_windows']*347
    test=population['test_frames']*45+population['test_windows']*143
    chunks=sum((r['rows']+chunk_rows-1)//chunk_rows for r in population['calibration']+population['test'])
    state=chunks*98304+34*32*256
    normalizers=field_count*6*1024+1024**2
    checkpoints=3*checkpoint_bytes*2 # atomic old+new overlap; no model/data copies
    reserve=fmt['future_reserve_bytes']
    values=dict(bank=bank,calibration=cal,test=test,state_tail_headers_receipts=state,P1S0_normalizer_tables=normalizers,new_model_atomic_checkpoint_overlap=checkpoints,reserve=reserve)
    return dict(format_sha256=digest(fmt),components=values,future_additional_bytes=sum(values.values()),
        cal_frames=population['cal_frames'],test_frames=population['test_frames'],cal_windows=population['cal_windows'],test_windows=population['test_windows'],
        queries_including_unavailable=queries,target_bit_observations_including_unavailable=target_bits,chunk_rows=chunk_rows,
        interpretation='Metadata geometric windows include all windows regardless later gap validity. No factorial test arms. Bank/index includes unavailable queries; reused002 artifacts not recopied. Whole003 existing+future bytes are checked separately.')


def runtime_projection(prefixes,population,max_queries_per_row,write_seconds_per_byte):
    need(len(prefixes)==7 and all(r['frames']==4096 for r in prefixes),'Seven complete raw fitting prefixes required')
    density=max(r['queries']/4096 for r in prefixes);need(density>0,'No observed query density')
    multiplier=max(1.,max_queries_per_row/density);headroom=2.
    cal_rate=max(r['cal_seconds']/4096 for r in prefixes)*3*headroom*multiplier+105*write_seconds_per_byte
    test_rate=max(r['test_upper_seconds']/4096 for r in prefixes)*3*headroom*multiplier+45*write_seconds_per_byte
    rate=max(cal_rate,test_rate);need(math.isfinite(rate) and rate>0,'Positive measured source-to-score runtime')
    # Reserve half7200seconds for source verification/window/receipt overhead.
    chunk=min(524288,int(3600/rate)//32*32)
    return dict(chunk_rows=chunk,planning_passed=chunk>=32,cal_seconds_per_frame=cal_rate,test_seconds_per_frame=test_rate,
        maximum_queries_per_row=max_queries_per_row,measured_max_queries_per_frame=density,density_multiplier=multiplier,headroom=headroom,
        projected_cal_all_seeds_seconds=cal_rate*population['cal_frames'],projected_test_all_seeds_seconds=test_rate*population['test_frames'],
        limitation='Estimates from fitting prefixes, not guaranteed runtime ceilings. Test estimate retains extra dual-S0 work and P1 pilot may not represent all formal models. Chunk granularity changes execution only, never original windows/cohorts.')


def mixed_profile_frames(raw,available,fields,rows,normalizers,row_count):
    """Performance exercise: missing sample references remain explicit triage."""
    import numpy as np
    from scoring_002 import normalize
    values,missing=normalize(raw,fields,normalizers,available)
    active=available&~missing;aggregate=np.zeros(row_count,np.float64);count=np.zeros(row_count,np.int64);unsupported=np.zeros(row_count,bool)
    np.maximum.at(aggregate,rows[active],values[active]);np.add.at(count,rows[active],1);unsupported[rows[missing]]=True
    return dict(score=aggregate,no_evidence=count==0,missing_reference_frames=unsupported,missing_reference_queries=int(missing.sum()))

class Guard:
    def __init__(self,out,resources,budget):self.out=out;self.resources=resources;self.budget=budget;self.started=time.monotonic();self.last=-math.inf;self.last_budget=None
    def check(self,reserve=0,force=False):
        need(type(reserve) is int and reserve>=0,'Exact planned bytes required');need(time.monotonic()-self.started<=7200,'7200second profile deadline')
        parent=EXPERIMENT
        while not parent.exists():parent=parent.parent
        resource=self.resources(parent)
        if force or reserve or time.monotonic()-self.last>=5:
            self.last_budget=self.budget(EXPERIMENT,planned_extra_bytes=reserve)
            own=sum(p.stat().st_size for p in self.out.rglob('*') if p.is_file()) if self.out.exists() else 0
            need(own+reserve<=LIMIT,'Profile256MiB cumulative attempt limit');self.last=time.monotonic()
        return dict(resources=resource,cumulative_budget=self.last_budget)


def required_sources():
    return {str(Path(__file__).with_name(n).resolve()) for n in ('pilot_profile_003.py','test_pilot_profile_003.py','inference_003.py','test_inference_003.py',
        'features_002.py','native_fields_002.py','decoder.py','network_002.py','network_003.py','scoring_002.py','scoring_003.py','training_002.py',
        'train_002_runner.py','train_003_runner.py','resource_budget_002.py','resource_budget_003.py','run_owned_audit.py','pilot_profile_002_v2.py')}


def validate_pilot(config,status,saved,device):
    need(config.get('method_sha256')==METHOD_SHA and config.get('cache_manifest_sha256')==CACHE_SHA,'Pilot method/cache configuration')
    need(config.get('schema')=='can-P1-training-003-v1' and config.get('kind')=='P1' and config.get('seed')==42 and config.get('pilot_steps')==100 and config.get('epochs')==0 and config.get('batch_rows')==256 and config.get('device')==device and config.get('pilot_weights_are_not_formal') is True,'Fresh P1 pilot identity/device')
    need(status.get('status')=='complete' and status.get('phase')=='003-pilot' and status.get('formal_model') is False and status.get('pilot_updates')==status.get('optimizer_updates')==100 and status.get('seed')==42 and status.get('kind')=='P1' and status.get('method_sha256')==METHOD_SHA and status.get('cache_manifest_sha256')==CACHE_SHA,'Exactly100 successful updates required')
    need(saved.get('pilot') is True and saved.get('kind')=='P1' and saved.get('seed')==42 and saved.get('optimizer_updates')==100 and saved.get('method_sha256')==METHOD_SHA and saved.get('cache_manifest_sha256')==CACHE_SHA,'Pilot checkpoint scope')
    need(saved.get('source_hashes')==config.get('source_hashes') and saved.get('config_sha256')==status.get('config_sha256'),'Pilot checkpoint config/source lineage')
    optimizer=saved.get('optimizer',{});groups=optimizer.get('param_groups',[])
    need(len(groups)==1 and groups[0]['lr']==.001 and groups[0]['weight_decay']==.00001 and optimizer.get('state'),'Pilot Adam state/config missing')
    need(all(math.isfinite(float(v['step'])) and float(v['step'])==100 for v in optimizer['state'].values()),'Pilot Adam steps not100 successful updates')
    history=saved.get('history',[])
    need(history and len(history)<=20 and sum(h['updates'] for h in history)==100 and all(h['batches']>=h['updates'] and h['eligible_rows']>0 and math.isfinite(h['wall_seconds']) and h['wall_seconds']>0 for h in history),'Pilot history must count successful updates, not attempted batches')
    need(saved.get('epoch')==history[-1]['epoch'] and [h['epoch'] for h in history]==list(range(1,len(history)+1)),'Pilot epoch identity/history')
    return history


def validate_old_formal(config,status,saved,channel,config_sha):
    need(config.get('channel')==channel and config.get('seed')==42 and config.get('epochs')==20 and config.get('pilot_steps')==0 and config.get('cache_manifest_sha256')==CACHE_SHA,'Original frozen20epoch config')
    need(status.get('status')=='complete' and status.get('formal_model') is True and status.get('epoch')==20 and status.get('channel')==channel and status.get('seed')==42,'Original formal terminal status')
    need(saved.get('channel')==channel and saved.get('seed')==42 and saved.get('epoch')==20 and saved.get('config_sha256')==config_sha and saved.get('source_hashes')==config['source_hashes'] and saved.get('cache_manifest_sha256')==CACHE_SHA,'Original checkpoint provenance')
    need([x['epoch'] for x in saved.get('history',[])]==list(range(1,21)),'Original final20epoch history')


def execute(args):
    out=Path(args.out);rp=Path(args.review)
    need(out.is_absolute() and out.resolve()==out and '..' not in out.parts and rp.is_absolute() and rp.resolve()==rp and '..' not in rp.parts,'Canonical absolute profile paths required')
    need(out.parent==EXPERIMENT and re.fullmatch('profile-attempt-[0-9]+',out.name) and not out.exists(),'Fresh fixed003 profile attempt required')
    release=read(rp);release_sha=sha(rp)
    need(release.get('passed') is True and '003-profile' in release.get('approved_phases',[]) and release.get('method_sha256')==METHOD_SHA==sha(METHOD),'Exact003-profile method release')
    need(release.get('format_sha256')==digest(format_contract()),'Prospective exact bank/evaluation format must be frozen before profiling')
    need(release.get('device') in ('cpu','cuda:0') and required_sources()<=set(release.get('source_hashes',{})),'Exact source/device release')
    acceptance=ROOT/'PROFILE_SOURCE_ACCEPTANCE_003.json'
    need(release.get('review_receipts',{}).get(str(acceptance))==sha(acceptance),'Independent profile source receipt required')
    reviewed=read(acceptance);need(reviewed.get('passed') is True and all(reviewed.get('source_hashes',{}).get(p)==release['source_hashes'][p] for p in required_sources()),'Exact profile source acceptance')
    bindings={}
    for group in (release['source_hashes'],release['review_receipts'],release.get('input_hashes',{})):
        for p,h in group.items():need(p not in bindings or bindings[p]==h,'Conflicting profile binding');bindings[p]=h
    mandatory=[CACHE,METADATA,METHOD]+[PILOT/n for n in ('config.json','status.json','checkpoint.pt','history.json')]
    for channel in ('A','B'):mandatory.extend(OLD/'models'/channel/'seed-42'/n for n in ('config.json','status.json','model.pt'))
    mandatory.extend([OLD/'references/seed-42/NORMALIZERS.json',OLD/'references/seed-42/REFERENCE.json'])
    need(set(map(str,mandatory))<=set(release.get('input_hashes',{})),'Required pilot/frozen old models/references/input bindings missing')
    need(release['input_hashes'][str(CACHE)]==CACHE_SHA,'Exact accepted cache manifest required')
    audit_path=Path(release.get('qualification_audit_receipt',''))
    need(audit_path.parent==EXPERIMENT/'qualification-audit-attempt-1' and release['input_hashes'].get(str(audit_path))==sha(audit_path),'Actual qualification replay must be bound')
    qa=read(audit_path);need(qa.get('schema')=='independent-learning-qualification-003-audit-v1' and qa.get('qualification_directory')==str(EXPERIMENT/'qualification-attempt-1') and qa.get('qualification_sha256')==QUALIFICATION_SHA and qa.get('passed') is True and qa.get('complete') is True and qa.get('scientific_qualification_passed') is True and qa.get('method_sha256')==METHOD_SHA,'Actual qualification must pass')
    qualification=EXPERIMENT/'qualification-attempt-1/QUALIFICATION.json'
    need(release['input_hashes'].get(str(qualification))==QUALIFICATION_SHA==sha(qualification),'Exact actual qualification receipt binding')
    qualified=read(qualification);need(qualified.get('passed') is True and qualified.get('complete') is True and qualified.get('method_sha256')==METHOD_SHA,'Actual synthetic qualification must pass')
    from run_owned_audit import numerical_lease,resources,process_live
    from resource_budget_003 import check_budget
    def owner_free_serial():need(read(ROOT/'EXPERIMENT_LEDGER.json').get('owned_serial_queue') is None,'Serial owner blocks profile')
    owner_free_serial()
    for folder in [PILOT,OLD/'models/A/seed-42',OLD/'models/B/seed-42']:need(not process_live(read(folder/'status.json')['pid']),'Pilot/model worker remains live')
    with numerical_lease(ROOT,'003-profile',out=out):
        guard=Guard(out,resources,check_budget);guard.check(force=True);owner_free_serial();generated={}
        def write(name,value):
            encoded=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode();guard.check(len(encoded),force=True)
            with (out/name).open('xb') as stream:stream.write(encoded);stream.flush();os.fsync(stream.fileno())
            generated[name]=sha(out/name,guard.check)
        def save(name,values):
            guard.check(int(values.nbytes)+256,force=True);buffer=io.BytesIO()
            import numpy as np
            np.save(buffer,values,allow_pickle=False);data=buffer.getbuffer();need(len(data)<=values.nbytes+256,'Frozen NPY header allowance exceeded');guard.check(len(data),force=True)
            with (out/name).open('xb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
            generated[name]=sha(out/name,guard.check)
            return dict(path=name,sha256=generated[name],bytes=len(data),payload_bytes=int(values.nbytes))
        try:
            manifest=read(CACHE);metadata=read(METADATA)
            forbidden={(METADATA.parent/r['file']).resolve() for r in metadata['segments'] if r['split'] in ('cal','test')}
            need(not any(Path(p).resolve() in forbidden for p in bindings),'Calibration/test arrays cannot be profile inputs')
            need(not any(Path(p).resolve() in forbidden for p in manifest['source_hashes']),'Preparation lineage unexpectedly requires heldout array content')
            for p,h in bindings.items():need(Path(p).is_absolute() and sha(p,guard.check)==h,'Released profile source/input changed '+p)
            need(manifest['source_hashes'].get(str(METADATA))==sha(METADATA,guard.check),'Original allocation metadata differs from prep')
            population=population_plan(metadata,manifest)
            # Raw source hashes are checked, but ONLY seven fitting arrays may be opened.
            for item in population['fitting_prefixes']:need(sha(item['path'],guard.check)==item['source_sha256'],'Fitting raw source changed')
            from train_002_runner import verify_cache_binding
            verify_cache_binding(CACHE,release)
            import numpy as np
            import torch
            import scoring_002 as scoring
            from features_002 import PackedDataset,CausalSnapshots,stack_snapshots
            from network_002 import ChangeNetwork,ConditionNetwork,jeffreys_bit_logits
            from network_003 import UnboundedConditionNetwork
            from inference_003 import infer_b_dual
            from pilot_profile_002_v2 import process_memory
            guard.check(force=True);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
            device=torch.device(release['device'])
            if device.type=='cuda':need(torch.cuda.is_available(),'Released CUDA unavailable');torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats(0)
            def sync():
                if device.type=='cuda':torch.cuda.synchronize(0)
            dataset=PackedDataset(CACHE,verify=True);need(dataset.rows==174602 and len(dataset.vocab)==106,'Immutable selected fitting population');need(dataset.layout.width<=65534,'Window trace field_code uint16 capacity exceeded')
            need(sum(v.nbytes for group in dataset._arrays for v in group.values())<=1024**3,'Reused cache exceeds1GiB')
            models={};pilot_history=None
            for name,channel,folder,filename,cls in [('A','A',OLD/'models/A/seed-42','model.pt',ChangeNetwork),('P0','B',OLD/'models/B/seed-42','model.pt',ConditionNetwork),('P1','B',PILOT,'checkpoint.pt',UnboundedConditionNetwork)]:
                guard.check(force=True);config=read(folder/'config.json');status=read(folder/'status.json');checkpoint=folder/filename
                need(status['config_sha256']==sha(folder/'config.json',guard.check) and status['checkpoint_sha256']==sha(checkpoint,guard.check),'Checkpoint terminal hashes')
                for p,h in config['source_hashes'].items():need(release['source_hashes'].get(p)==h,'Execution source changed since model/pilot')
                saved=torch.load(checkpoint,map_location='cpu',weights_only=False);guard.check(force=True)
                if name=='P1':
                    pilot_history=validate_pilot(config,status,saved,release['device']);need(saved['history']==read(folder/'history.json'),'Pilot histories disagree')
                else:validate_old_formal(config,status,saved,channel,sha(folder/'config.json',guard.check))
                count=dataset.counts['a_observed' if channel=='A' else 'b_observed'];ones=dataset.counts['a_changed' if channel=='A' else 'b_ones']
                base=jeffreys_bit_logits(torch.as_tensor(ones.copy()),torch.as_tensor(count.copy()))
                model=cls(base,torch.as_tensor(count.copy())) if name=='A' else cls(base,torch.as_tensor(count.copy()),dataset.layout.width)
                expected=model.state_dict();need(set(saved['model'])==set(expected) and all(saved['model'][k].dtype==v.dtype and saved['model'][k].shape==v.shape and saved['model'][k].device.type=='cpu' and (not v.is_floating_point() or torch.isfinite(saved['model'][k]).all().item()) for k,v in expected.items()),'Checkpoint model schema/dtype/nonfinite')
                model.load_state_dict(saved['model']);need(torch.equal(model.base_logits,base) and torch.equal(model.fitting_counts,torch.as_tensor(count)),'Frozen full-fitting base/count differs')
                model.to(device);model.eval();models[name]=model;del saved
            old_normalizers=read(OLD/'references/seed-42/NORMALIZERS.json')
            out.mkdir();write('FORMAT.json',format_contract());write('FROZEN.json',dict(release=str(rp),release_sha256=release_sha,source_hashes=bindings,method_sha256=METHOD_SHA,cache_manifest_sha256=CACHE_SHA,format_sha256=digest(format_contract()),sample_rows=8192,prefix_rows_each_fit_capture=4096,device=str(device),scope='Performance-only P1 pilot; no formal-reference or detector result'))
            frozen_digest=sha(out/'FROZEN.json',guard.check)
            # Count every active qualified query/target bit over ALL selected fitting rows using only cache ID/DLC metadata.
            counts_by_pair={};total_queries=total_bits=0;max_queries=maximum_layout_queries(dataset.layout,dataset.qualification)
            for group in dataset._arrays:
                for ident,dlc in zip(group['can_id'],group['dlc']):
                    key=(int(ident),int(dlc))
                    if key not in counts_by_pair:
                        widths=[len(dataset.layout.specs[int(i)]['positions_lsb']) for i in dataset.layout.groups.get(key[0],[]) if dataset.qualification[str(int(i))]['qualified'] and key[1] in dataset.layout.specs[int(i)]['task_dlcs']]
                        counts_by_pair[key]=(len(widths),sum(widths))
                    q,b=counts_by_pair[key];total_queries+=q;total_bits+=b;max_queries=max(max_queries,q)
                guard.check()
            selected=np.asarray(sample_indices(dataset.rows),np.int64);sample_receipt=save('SAMPLE_GLOBAL_ROWS.npy',selected)
            p1_parts={'full':[],'metadata':[]};timings=[];bank_receipts=[];bank_write_seconds=bank_bytes=0;max_working=0
            for number,lo in enumerate(range(0,8192,512)):
                guard.check();sync();tick=time.perf_counter();rows=selected[lo:lo+512];packed=dataset.batch(rows);packing=time.perf_counter()-tick
                sync();tick=time.perf_counter();a=scoring.infer_a(models['A'],packed);scoring.a_row_scores(a['raw'],a['available'],a['id_codes'],old_normalizers['A'],a['warnings']['core_unavailable']);sync();a_seconds=time.perf_counter()-tick
                results={};entry=dict(packing_seconds=packing,A_seconds=a_seconds)
                sample_query_rows,_=scoring.query_indices(packed,dataset.layout,dataset.qualification)
                planned=len(sample_query_rows)*64*64*4+512*106*32*4*16+sum(v.nbytes for v in packed.values() if isinstance(v,np.ndarray))+512*1024**2
                need(planned<=2*1024**3,'Retained four-arm dual working plan exceeds2GiB');max_working=max(max_working,planned)
                for name in ('P0','P1'):
                    for mode in ('full','metadata'):
                        sync();tick=time.perf_counter();value=infer_b_dual(models[name],packed,dataset.layout,dataset.qualification,mode=='metadata',guard.check);sync();entry[name+'_'+mode+'_seconds']=time.perf_counter()-tick
                        results[name+'_'+mode]=value;max_working=max(max_working,value['working_planning_bytes'])
                        if name=='P1':p1_parts[mode].append((value['S0']['score'],value['field_code'],value['query_available']))
                first=results['P0_full'];q=first['query_row'];offset=first['target_offsets'][:-1]
                index=np.empty(len(q),dtype=[('global_row','<i8'),('field_code','<i8'),('bit_offset','<i8'),('available','?')]);index['global_row']=rows[q];index['field_code']=first['field_code'];index['bit_offset']=offset;index['available']=first['query_available']
                for value in results.values():need(np.array_equal(value['query_row'],q) and np.array_equal(value['field_code'],index['field_code']) and np.array_equal(value['query_available'],index['available']) and np.array_equal(value['target_offsets'],first['target_offsets']),'Shared bank query/support geometry differs')
                logits=np.stack([results[k]['target_conditional_logits'] for k in ('P0_full','P0_metadata','P1_full','P1_metadata')]);raw=np.stack([results[k]['raw_S0_float64'] for k in ('P1_full','P1_metadata')])
                tick=time.perf_counter()
                for suffix,array in [('INDEX',index),('LOGITS',logits),('P1S0',raw)]:bank_receipts.append(save(f'bank-{number:03d}-{suffix}.npy',array))
                bank_write_seconds+=time.perf_counter()-tick;bank_bytes+=index.nbytes+logits.nbytes+raw.nbytes
                timings.append(entry)
            sample_norm={}
            for mode,parts in p1_parts.items():sample_norm[mode]=scoring.fit_normalizers(*(np.concatenate([p[k] for p in parts]) for k in range(3)))
            write('SAMPLE_P1S0_NORMALIZERS.json',dict(scope='8192 fitting-only sample, performance exercise only; never formal references/cutoffs',normalizers=sample_norm))
            prefix_measurements=[]
            for item in population['fitting_prefixes']:
                guard.check(force=True);sync();begin=time.perf_counter();frames=np.load(item['path'],mmap_mode='r',allow_pickle=False)
                need(len(frames)==item['original_rows'] and frames.dtype.names and {'timestamp','can_id','dlc','payload'}<=set(frames.dtype.names),'Fitting raw source schema')
                builder=CausalSnapshots(dataset.vocab,item['capture'],fit_counts=False);pending=[];pipeline=dict(A=0.,P0=0.,P1=0.);queries=0;missing_sample_references=0
                def consume():
                    nonlocal queries,missing_sample_references
                    packed=stack_snapshots(pending,len(dataset.vocab));sync();tick=time.perf_counter();ar=scoring.infer_a(models['A'],packed);scoring.a_row_scores(ar['raw'],ar['available'],ar['id_codes'],old_normalizers['A'],ar['warnings']['core_unavailable']);sync();pipeline['A']+=time.perf_counter()-tick
                    for name in ('P0','P1'):
                        sync();tick=time.perf_counter()
                        for mode in ('full','metadata'):
                            value=infer_b_dual(models[name],packed,dataset.layout,dataset.qualification,mode=='metadata',guard.check)
                            if name=='P0' and mode=='full':queries+=len(value['query_row'])
                            table=old_normalizers['Bfull' if mode=='full' else 'Bmetadata'] if name=='P0' else sample_norm[mode]
                            mixed=mixed_profile_frames(value['S0']['score'],value['query_available'],value['field_code'],value['query_row'],table,len(packed['can_id']));missing_sample_references+=mixed['missing_reference_queries'] if name=='P1' else 0
                        sync();pipeline[name]+=time.perf_counter()-tick
                for ordinal in range(4096):
                    frame=frames[ordinal];pending.append(builder.observe(frame['timestamp'],frame['can_id'],frame['dlc'],frame['payload'],ordinal,emit=True))
                    if len(pending)==512:consume();pending=[];guard.check()
                need(not pending,'Exact8 prefix batches');sync();elapsed=time.perf_counter()-begin
                prefix_measurements.append(dict(capture=item['capture'],frames=4096,queries=queries,cal_seconds=elapsed,test_upper_seconds=elapsed-pipeline['P0'],stage_seconds=pipeline,P1_sample_reference_missing_queries=missing_sample_references))
                del frames,builder
            runtime=runtime_projection(prefix_measurements,population,max_queries,bank_write_seconds/max(1,bank_bytes))
            chunk=runtime['chunk_rows'] if runtime['planning_passed'] else 32
            storage=projection(population,dataset.rows,total_queries,total_bits,dataset.layout.width,(PILOT/'checkpoint.pt').stat().st_size,chunk)
            guard.check(force=True)
            try:future=check_budget(EXPERIMENT,planned_extra_bytes=storage['future_additional_bytes']);budget_pass=True
            except Exception as error:
                if not hasattr(error,'receipt'):raise
                future=error.receipt;budget_pass=False
            training_seconds=sum(h['wall_seconds'] for h in pilot_history);attempted=sum(h['batches'] for h in pilot_history)
            training_projection=dict(pilot_successful_updates=100,pilot_attempted_batches=attempted,pilot_wall_seconds=training_seconds,formal20epoch_one_model_seconds=training_seconds/attempted*683*20,all3models_seconds=training_seconds/attempted*683*20*3)
            training_pass=training_projection['formal20epoch_one_model_seconds']<=7200
            for p,h in bindings.items():need(sha(p,guard.check)==h,'Profile source/input changed '+p)
            need(sha(rp,guard.check)==release_sha,'Profile root release changed');verify_cache_binding(CACHE,release)
            guard.check(force=True);rechecked=PackedDataset(CACHE,verify=True);need(rechecked.rows==dataset.rows and np.array_equal(rechecked.vocab,dataset.vocab),'Packed fitting population changed');del rechecked;guard.check(force=True)
            need(sha(out/'FROZEN.json',guard.check)==frozen_digest,'Initial profile FROZEN changed')
            for name,h in generated.items():need(sha(out/name,guard.check)==h,'Generated profile artifact changed '+name)
            owner_free_serial();guard.check(force=True)
            result=dict(schema='can-pilot-profile-003-v1',complete=True,planning_passed=bool(runtime['planning_passed'] and budget_pass and training_pass),method_sha256=METHOD_SHA,cache_manifest_sha256=CACHE_SHA,source_hashes=bindings,format_sha256=digest(format_contract()),
                sample_rows=8192,total_selected_rows=dataset.rows,total_qualified_active_queries=total_queries,total_target_bit_observations=total_bits,maximum_active_queries_per_row=max_queries,
                device=str(device),frozen_sha256=frozen_digest,artifact_hashes=dict(generated),sample_global_rows_receipt=sample_receipt,sample_timings=timings,shared_forward=True,bank_sample_receipts=bank_receipts,bank_payload_bytes=bank_bytes,bank_write_and_hash_seconds=bank_write_seconds,
                maximum_working_array_planning_bytes=max_working,raw_prefix_measurements=prefix_measurements,raw_runtime_projection=runtime,storage_projection=storage,future_cumulative_budget=future,
                training_projection=training_projection,process_memory=process_memory(),
                scope='Fitting-only pilot/resource evidence; no cal/test array access or detection claims; P1 pilot weights never reused',
                limitations=['S0/S1 use one query forward; S0 original Torch precision retained, target logits float32. All64 logits must be finite.',
                    'P1S0 normalizers use only8192 fitting sample rows for performance; missing sampled references are reported explicitly, never silently healthy or formal references.',
                    'Raw prefixes measured all four P0/P1 full/meta dual score paths plus inherited A. Test timing is an upper estimate retaining extra S0 work. Density/headroom projections are not certified runtime ceilings.',
                    'Bank format/source and independent witness audit, formal source releases, full fitting references/calibration and candidate test gates remain separately held. No compression or cleanup savings assumed.'],wall_seconds=time.monotonic()-guard.started,goal_complete=False)
            write('PROFILE.json',result);write('status.json',dict(status='complete',planning_passed=result['planning_passed'],pid=os.getpid(),method_sha256=METHOD_SHA));return result
        except BaseException as error:
            if out.exists():
                try:write('FAILURE.json',dict(status='incomplete_preserved',error=repr(error),pid=os.getpid(),goal_complete=False))
                except BaseException:pass
            raise

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',required=True);parser.add_argument('--review',required=True)
    result=execute(parser.parse_args());print(json.dumps(dict(complete=result['complete'],planning_passed=result['planning_passed'])))
