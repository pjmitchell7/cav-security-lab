"""Owned post-training replay of every fixed selected fitting target, one seed.

No calibration or test observations are read. Raw score/identity artifacts permit
independent reconstruction of all ordinary-median/MAD normalizers.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_key]='2'
import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback
from run_owned_audit import numerical_lease,resources
from resource_budget_002 import check_budget

ROOT=Path(__file__).resolve().parents[2]/'outputs/detector-engineering/autonomous'
DEFAULT=ROOT/'experiments/002-change-and-conditional-evidence'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024**2),b''):digest.update(chunk)
    return digest.hexdigest()


def validate_locations(experiment,out):
    experiment=Path(experiment);out=Path(out)
    fixed=DEFAULT.resolve(strict=False)
    if not experiment.is_absolute() or experiment.resolve(strict=False)!=fixed or '..' in experiment.parts or os.path.normcase(os.path.normpath(str(experiment)))!=os.path.normcase(str(fixed)):
        raise ValueError('Requires the fixed002 experiment root')
    if not out.is_absolute() or '..' in out.parts or out.resolve(strict=False)==fixed or fixed not in out.resolve(strict=False).parents:
        raise ValueError('Output must be an absolute descendant of the accounted002 experiment root')
    if os.path.normcase(os.path.normpath(str(out)))!=os.path.normcase(str(out.resolve(strict=False))):
        raise ValueError('Output path must not traverse symlinks/junctions')
    return fixed,out.resolve(strict=False)


def reserve_write(path,extra_bytes):
    """Reserve new bytes, including overlap with any existing atomic target."""
    root,path=validate_locations(DEFAULT,Path(path))
    parent=path.parent
    while not parent.exists():parent=parent.parent
    resources(parent)
    return check_budget(root,planned_extra_bytes=extra_bytes)


def npz_write_bound(values):
    """Conservative deflate/NPY-header/ZIP bound, independent of compression gains."""
    total=4096
    for value in values.values():
        size=int(value.nbytes)+1024
        total+=size+size//4096+size//16384+size//33554432+13+1024
    return total


def reference_write_plan(dataset):
    queries=sum(entry['selected_observations'] for entry in dataset.qualification.values() if entry['qualified'])
    batches=(dataset.rows+511)//512
    # Araw/availability/structured identities; Bboth modes <=96 raw bytes/query,
    # conservative deflate/header/ZIP overhead; normalizers and atomic receipts.
    return int(dataset.rows*(64*5+64)+2*queries*97+2*batches*40*4096+
        ((len(dataset.vocab)+1)*64+2*len(dataset.qualified_field_codes))*1024+8*1024**2)


def write(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    encoded=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode('utf-8')
    reserve_write(temporary,len(encoded))
    with temporary.open('wb') as stream:stream.write(encoded);stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)


def check_review(path,required,phase):
    review=read(path)
    sources=review.get('source_hashes',{});receipts=review.get('review_receipts',{})
    method=ROOT/'EXPERIMENT_BRIEF_002_EFFECTIVE.json'
    if review.get('passed') is not True or phase not in review.get('approved_phases',[]) or review.get('method_sha256')!=sha(method) or not receipts or not set(map(str,required)).issubset(sources):
        raise ValueError('Root phase release binding every used source/helper and independent receipt required')
    for source,expected in {**sources,**receipts}.items():
        if not Path(source).is_absolute():raise ValueError('Release source/receipt paths must be absolute')
        if sha(source)!=expected:raise ValueError('Reviewed source changed: '+source)
    effective=read(method);refs=effective['references']
    for name,key in (('starting_brief','starting_sha256'),('independent_amendment','amendment_sha256')):
        if sha(ROOT/refs[name])!=refs[key]:raise ValueError('Effective method reference changed')
    return {**sources,**receipts,str(Path(path).resolve()):sha(path)}


class Budget:
    def __init__(self,out):self.out=Path(out);self.started=time.monotonic()
    def check(self,planned_extra_bytes=0):
        parent=self.out
        while not parent.exists():parent=parent.parent
        observed=resources(parent)
        if time.monotonic()-self.started>7200:raise RuntimeError('Two-hour owned phase limit')
        storage=check_budget(DEFAULT,planned_extra_bytes=planned_extra_bytes)
        return dict(availability=observed,cumulative_storage=storage)


def load_models(experiment,dataset,seed):
    """Called only inside an owned phase; final checkpoint identity is strict."""
    import torch
    from network_002 import ChangeNetwork,ConditionNetwork,jeffreys_bit_logits
    manifest_sha=sha(dataset.path);models={};hashes={}
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');torch.set_num_threads(2)
    for channel in ('A','B'):
        folder=Path(experiment)/'models'/channel/f'seed-{seed}';config=read(folder/'config.json')
        required=dict(schema='can-two-channel-training-v1',channel=channel,seed=seed,epochs=20,pilot_steps=0,vocab_size=len(dataset.vocab),field_count=dataset.layout.width,cache_manifest_sha256=manifest_sha)
        if any(config.get(key)!=value for key,value in required.items()):raise ValueError('Final model training config differs: '+channel)
        if config.get('method_sha256')!=sha(ROOT/'EXPERIMENT_BRIEF_002_EFFECTIVE.json'):raise ValueError('Effective method changed')
        for path,expected in config['source_hashes'].items():
            if sha(path)!=expected:raise ValueError('Training source/input changed: '+path)
            hashes[path]=expected
        checkpoint=torch.load(folder/'model.pt',map_location=device,weights_only=False)
        if checkpoint.get('channel')!=channel or checkpoint.get('seed')!=seed or checkpoint.get('epoch')!=20 or checkpoint.get('cache_manifest_sha256')!=manifest_sha or checkpoint.get('source_hashes')!=config['source_hashes']:
            raise ValueError('Final model checkpoint identity differs')
        if [entry.get('epoch') for entry in checkpoint.get('history',[])]!=list(range(1,21)):
            raise ValueError('All twenty completed epoch history entries required')
        if channel=='A':counts=dataset.counts['a_observed'];ones=dataset.counts['a_changed']
        else:counts=dataset.counts['b_observed'];ones=dataset.counts['b_ones']
        tc=torch.as_tensor(counts.copy(),device=device);base=jeffreys_bit_logits(torch.as_tensor(ones.copy(),device=device),tc)
        model=ChangeNetwork(base,tc) if channel=='A' else ConditionNetwork(base,tc,dataset.layout.width)
        model.to(device);model.load_state_dict(checkpoint['model']);model.eval();models[channel]=model
        for name in ('config.json','model.pt'):hashes[str(folder/name)]=sha(folder/name)
    return models,hashes


def reference(args):
    experiment,out=validate_locations(args.experiment,args.out)
    with numerical_lease(ROOT,'fitting-reference-002',out=out):
        budget=Budget(out);budget.check()
        if out.exists():raise ValueError('Reference output must be fresh; preserve failed attempts')
        out.mkdir(parents=True);status=dict(status='starting',pid=os.getpid(),seed=args.seed)
        try:
            required=[Path(__file__).resolve()]+[Path(__file__).with_name(name).resolve() for name in ('scoring_002.py','features_002.py','native_fields_002.py','network_002.py','run_owned_audit.py','resource_budget_002.py')]
            review_hashes=check_review(args.review,required,'reference')
            import numpy as np
            import features_002 as features
            import scoring_002 as scoring
            dataset=features.PackedDataset(experiment/'preparation/PREPARATION.json',verify=True)
            if dataset.rows*64*56+256*1024**2>2*1024**3:raise ValueError('Reference sorting/normalization working-array plan exceeds2GiB')
            models,hashes=load_models(experiment,dataset,args.seed)
            storage_plan=reference_write_plan(dataset)
            storage_receipt=budget.check(planned_extra_bytes=storage_plan)
            hashes.update(review_hashes);hashes[str(dataset.path)]=sha(dataset.path)
            hashes[str(ROOT/'EXPERIMENT_BRIEF_002_EFFECTIVE.json')]=sha(ROOT/'EXPERIMENT_BRIEF_002_EFFECTIVE.json')
            write(out/'FROZEN.json',dict(schema='can-reference-002-v1',hashes=hashes,seed=args.seed,selected_rows=dataset.rows,query_chunk_size=1024,normalization_working_array_estimate_bytes=dataset.rows*64*56+256*1024**2,storage_preallocation_bytes=storage_plan,cumulative_storage_preallocation=storage_receipt,
                population='All fixed selected fitting rows; every available A bit and qualified input-available B query in each modality, never score-selected'))
            identities=dataset.identities
            budget.check(planned_extra_bytes=identities.nbytes+dataset.rows*64*5+3*4096)
            np.save(out/'IDENTITIES.npy',identities)
            raw=np.lib.format.open_memmap(out/'A-raw.npy',mode='w+',dtype=np.float32,shape=(dataset.rows,64));raw[:]=np.nan
            available=np.lib.format.open_memmap(out/'A-available.npy',mode='w+',dtype=bool,shape=(dataset.rows,64));available[:]=False
            bparts={name:[] for name in ('Bfull','Bmetadata')};warning_counts={};query_counts={name:dict(all=0,available=0,prior_dominated=0) for name in bparts}
            chunks=out/'B-queries';chunks.mkdir()
            for number,(indices,packed) in enumerate(dataset.iter_batches(512)):
                ar=scoring.infer_a(models['A'],packed);raw[indices]=ar['raw'];available[indices]=ar['available']
                for key,values in ar['warnings'].items():warning_counts[key]=warning_counts.get(key,0)+int(values.sum())
                for name,metadata in (('Bfull',False),('Bmetadata',True)):
                    br=scoring.infer_b(models['B'],packed,dataset.layout,dataset.qualification,metadata)
                    values={key:value for key,value in br.items() if isinstance(value,np.ndarray)}
                    values.update(global_row=indices[br['query_row']],capture_code=packed['capture_code'][br['query_row']])
                    values.update({'diagnostic_'+key:value for key,value in br['diagnostics'].items()})
                    budget.check(planned_extra_bytes=npz_write_bound(values))
                    np.savez_compressed(chunks/f'{number:05d}-{name}.npz',**values)
                    bparts[name].append((br['score'],br['field_code'],br['available']))
                    query_counts[name]['all']+=len(br['score']);query_counts[name]['available']+=int(br['available'].sum());query_counts[name]['prior_dominated']+=int(br['both_prior_dominated'].sum())
                if number%16==0:
                    budget.check();raw.flush();available.flush();status.update(status='reference_replay',rows_complete=int(indices[-1])+1,total_rows=dataset.rows);write(out/'status.json',status)
            raw.flush();available.flush();normalizers={'A':scoring.fit_normalizers(raw,identities['id_code'][:,None]*64+np.arange(64),available)}
            for name,parts in bparts.items():
                if parts:normalizers[name]=scoring.fit_normalizers(np.concatenate([p[0] for p in parts]),np.concatenate([p[1] for p in parts]),np.concatenate([p[2] for p in parts]))
                else:normalizers[name]={}
            write(out/'NORMALIZERS.json',normalizers)
            empty_a=[]
            for code,bit in np.argwhere(dataset.counts['a_observed']>0):
                if int(code)*64+int(bit) not in normalizers['A']:empty_a.append(dict(id_code=int(code),bit=int(bit),reason='No available selected fitting-reference observation'))
            empty_b={name:[int(code) for code in dataset.qualified_field_codes if int(code) not in normalizers[name]] for name in bparts}
            for path,expected in hashes.items():
                if sha(path)!=expected:raise ValueError('Reference input/model/source changed: '+path)
            features.PackedDataset(dataset.path,verify=True)
            budget.check();files={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p.name not in ('status.json','REFERENCE.json')}
            receipt=dict(schema='can-reference-002-v1',complete=True,seed=args.seed,selected_rows=dataset.rows,files=files,source_hashes=hashes,
                A_warning_counts=warning_counts,B_query_counts=query_counts,missing_A_reference_tasks=empty_a,missing_B_reference_tasks=empty_b,
                normalization='Ordinary float64 median/MAD; scale=max(1.4826MAD,.1nat); raw reference identities retained',wall_seconds=time.monotonic()-budget.started)
            write(out/'REFERENCE.json',receipt);status.update(status='complete',wall_seconds=receipt['wall_seconds']);return receipt
        except BaseException:
            status.update(status='failed',traceback=traceback.format_exc());write(out/'FAILURE.json',status);raise
        finally:write(out/'status.json',status)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--experiment',default=str(DEFAULT));parser.add_argument('--out',required=True);parser.add_argument('--seed',type=int,choices=(42,43,44),required=True);parser.add_argument('--review',required=True)
    value=reference(parser.parse_args());print(json.dumps(dict(complete=value['complete'],seed=value['seed'])))
