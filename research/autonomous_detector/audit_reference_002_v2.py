"""Independent saved fitting-reference audit, one seed per owned phase.

No scorer, normalizer, Torch or model inference imports. PackedDataset is reused
only as an immutable input loader: semantic availability and arithmetic below
are independently reconstructed. Actual execution requires a separate release.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='2'
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import time

ROOT=Path(__file__).resolve().parents[2]/'outputs/detector-engineering/autonomous'
EXPERIMENT=ROOT/'experiments/002-change-and-conditional-evidence'
METHOD=ROOT/'EXPERIMENT_BRIEF_002_EFFECTIVE.json'
np=None
FLOAT_FIELDS=('log_conditional_mixture','log_marginal_mixture','signed_log_ratio','score',
    'conditional_learned_responsibility','marginal_learned_responsibility',
    'conditional_prior_responsibility','marginal_prior_responsibility')
DIAGNOSTICS=('train_qualified','task_active_at_current_dlc','target_complete',
    'permitted_current_other_bits','permitted_other_history','context_available','relational_available')


def load_numpy():
    global np
    if np is None:
        import numpy as numeric
        np=numeric


def require(condition,message):
    if not condition: raise ValueError(message)


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path,guard=lambda:None):
    guard(); digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for number,chunk in enumerate(iter(lambda:stream.read(1024**2),b'')):
            digest.update(chunk)
            if number%64==0: guard()
    return digest.hexdigest()


def verify_inventory(directory,files,guard=lambda:None):
    directory=Path(directory).resolve()
    for relative,expected in files.items():
        path=directory/relative
        require(not Path(relative).is_absolute() and '..' not in Path(relative).parts and
            path.resolve().is_relative_to(directory),'Unsafe reference artifact path')
        require(sha(path,guard)==expected,'Reference artifact changed: '+relative)
    actual={str(p.relative_to(directory)).replace('\\','/') for p in directory.rglob('*')
        if p.is_file() and p not in (directory/'status.json',directory/'REFERENCE.json')}
    require(actual=={str(p).replace('\\','/') for p in files},'Reference artifact inventory differs')


def ordinary_median(values):
    ordered=np.sort(np.asarray(values,np.float64))
    require(len(ordered)>0 and np.isfinite(ordered).all(),'Finite nonempty median population required')
    middle=len(ordered)//2
    return float(ordered[middle]) if len(ordered)%2 else float((ordered[middle-1]+ordered[middle])/2)


def reconstruct_normalizers(raw,keys,available,guard=lambda:None):
    raw,keys,available=np.broadcast_arrays(raw,keys,available)
    require(np.issubdtype(keys.dtype,np.integer) and (keys>=0).all() and available.dtype==bool,'Normalizer key/mask schema')
    require(np.isfinite(raw[available]).all(),'Available reference score nonfinite')
    values=np.asarray(raw[available],np.float64); ids=keys[available]
    order=np.argsort(ids,kind='stable'); values=values[order]; ids=ids[order]
    starts=np.r_[0,np.flatnonzero(np.diff(ids))+1] if len(ids) else np.empty(0,np.int64)
    result={}
    for start,end in zip(starts,np.r_[starts[1:],len(ids)]):
        guard(); value=values[start:end]; center=ordinary_median(value); mad=ordinary_median(np.abs(value-center))
        result[str(int(ids[start]))]=dict(center=center,mad=mad,scale=max(1.4826*mad,.1),count=len(value),zero_mad=mad==0)
    return result


def compare_normalizers(actual,expected):
    require(set(actual)==set(expected),'Missing/extra reference normalizer task')
    for key,value in expected.items():
        observed=actual[key]; require(set(observed)==set(value),'Normalizer fields differ '+key)
        require(type(observed['count']) is int and observed['count']==value['count'] and
            type(observed['zero_mad']) is bool and observed['zero_mad']==value['zero_mad'],'Normalizer count/zeroMAD differs '+key)
        for name in ('center','mad','scale'):
            require(type(observed[name]) in (float,int) and math.isfinite(observed[name]) and
                math.isclose(observed[name],value[name],rel_tol=1e-12,abs_tol=1e-12),'Normalizer arithmetic differs '+key+'/'+name)


def expected_a(packed,counts):
    active=np.arange(64)[None,:]<8*packed['dlc'][:,None]
    previous=(np.arange(64)[None,:]<8*packed['lag_dlc'][:,0,None])&(packed['lag_ref'][:,0,None]>=0)
    codes=packed['id_code'].astype(np.int64); support=counts[codes]>0
    available=active&previous&support&(codes[:,None]>0)
    warnings=dict(unknown=codes==0,no_current_bits=~active.any(1),
        missing_prior_bits=(active&~previous).any(1),missing_fitting_support=(active&~support).any(1))
    warnings['core_unavailable']=np.logical_or.reduce(list(warnings.values()))
    return available,warnings


def check_a(raw,available,expected):
    require(raw.dtype==np.float32 and raw.shape==expected.shape and available.dtype==bool,'A raw/mask dtype/shape')
    require(np.array_equal(available,expected),'A availability differs from immutable input support')
    require(np.array_equal(np.isnan(raw),~expected),'A raw unavailable values must be exactly NaN')
    require(np.isfinite(raw[expected]).all() and (raw[expected]>=0).all(),'A available NLL must be finite/nonnegative')


def expected_b(packed,layout,qualification):
    rows=[];codes=[];width=[]; flags={key:[] for key in DIAGNOSTICS}
    for row,(ident,dlc) in enumerate(zip(packed['can_id'],packed['dlc'])):
        for index in layout.groups.get(int(ident),[]):
            spec=layout.specs[int(index)]
            if not qualification[str(int(index))]['qualified'] or int(dlc) not in spec['task_dlcs']: continue
            positions=spec['positions_lsb']; complete=bool(positions) and max(positions)<8*int(dlc)
            other_current=bool(set(range(8*int(dlc)))-set(positions))
            age=packed['timestamp'][row]-packed['history_timestamp'][row]
            other_history=bool(((packed['history_ref'][row]>=0)&(age>=0)&(age<=1)&
                (np.arange(1,packed['history_ref'].shape[1]+1)!=packed['id_code'][row])&(packed['history_dlc'][row]>0)).any())
            values=(True,True,complete,other_current,other_history,other_current or other_history,complete and (other_current or other_history))
            rows.append(row);codes.append(int(index)+1);width.append(len(positions))
            for key,value in zip(DIAGNOSTICS,values):flags[key].append(value)
    return (np.asarray(rows,np.int64),np.asarray(codes,np.int64),np.asarray(width,np.int64),
        {key:np.asarray(value,bool) for key,value in flags.items()})


def check_b(saved,indices,packed,expected):
    rows,codes,width,diagnostics=expected; n=len(rows); available=diagnostics['relational_available']
    identities=dict(query_row=rows,field_code=codes,width=width,global_row=indices[rows],
        source_row=packed['source_row'][rows],capture_code=packed['capture_code'][rows],id_code=packed['id_code'][rows],available=available)
    required=set(FLOAT_FIELDS)|set(identities)|{'both_prior_dominated'}|{'diagnostic_'+k for k in DIAGNOSTICS}
    require(set(saved)==required,'B mandatory field inventory differs')
    for key,value in identities.items():
        require(saved[key].dtype==value.dtype and np.array_equal(saved[key],value),'Missing/duplicate/reordered/wrong B query identity/support '+key)
    for key,value in diagnostics.items():
        require(saved['diagnostic_'+key].dtype==bool and np.array_equal(saved['diagnostic_'+key],value),'B eligibility diagnostic differs '+key)
    for key in FLOAT_FIELDS:
        value=saved[key];require(value.dtype==np.float32 and value.shape==(n,),'B float schema '+key)
        require(np.array_equal(np.isnan(value),~available) and np.isfinite(value[available]).all(),'B finite/NaN availability '+key)
    a=available; cm=saved['log_conditional_mixture'];mm=saved['log_marginal_mixture']
    require((cm[a]<=0).all() and (mm[a]<=0).all(),'Positive log probability mass')
    require(np.array_equal(saved['signed_log_ratio'][a],(mm-cm)[a]) and
        np.array_equal(saved['score'][a],np.maximum(0,mm-cm)[a]),'B total-nat ratio differs; no width division permitted')
    for prefix,mixture in (('conditional',cm),('marginal',mm)):
        prior=saved[prefix+'_prior_responsibility'];learned=saved[prefix+'_learned_responsibility']
        theoretical=np.exp(math.log(.05)-width[a]*math.log(2)-mixture[a].astype(np.float64))
        require(np.allclose(prior[a],theoretical,rtol=2e-5,atol=2e-6) and
            np.allclose(prior[a]+learned[a],1,rtol=2e-5,atol=2e-6) and
            ((prior[a]>=0)&(prior[a]<=1)&(learned[a]>=0)&(learned[a]<=1)).all(),'B shared-prior responsibilities differ')
    dominated=a&(saved['conditional_learned_responsibility']<=.1)&(saved['marginal_learned_responsibility']<=.1)
    require(saved['both_prior_dominated'].dtype==bool and np.array_equal(saved['both_prior_dominated'],dominated),'B prior-dominance annotation differs')
    return dict(all=n,available=int(a.sum()),prior_dominated=int(dominated.sum()))


def audit(directory,dataset,seed,guard=lambda:None):
    receipt=read(directory/'REFERENCE.json'); frozen=read(directory/'FROZEN.json');status=read(directory/'status.json')
    require(status.get('status')=='complete' and not (directory/'FAILURE.json').exists(),'Reference is not terminal success')
    require(receipt.get('complete') is True and receipt.get('schema')=='can-reference-002-v1' and receipt.get('seed')==seed and
        frozen.get('seed')==seed and frozen.get('schema')=='can-reference-002-v1','Reference seed/schema/completion differs')
    require(receipt['source_hashes']==frozen['hashes'],'Reference FROZEN/source binding differs')
    require(receipt['selected_rows']==frozen['selected_rows']==dataset.rows==174602,'All174602 selected rows required')
    require(receipt['source_hashes'].get(str(dataset.path))==sha(dataset.path,guard),'Packed preparation manifest not bound')
    for path,digest in receipt['source_hashes'].items():
        require(Path(path).is_absolute() and sha(path,guard)==digest,'Reference source/model/input changed '+path)
    for channel in ('A','B'):
        folder=EXPERIMENT/'models'/channel/f'seed-{seed}';cfg=read(folder/'config.json')
        require(cfg['schema']=='can-two-channel-training-v1' and cfg['channel']==channel and cfg['seed']==seed and cfg['epochs']==20 and cfg['pilot_steps']==0 and
            cfg['vocab_size']==len(dataset.vocab) and cfg['field_count']==dataset.layout.width and
            cfg['cache_manifest_sha256']==sha(dataset.path,guard) and cfg['method_sha256']==sha(METHOD,guard),'Final model config identity differs')
        for source,digest in cfg['source_hashes'].items():
            require(receipt['source_hashes'].get(source)==digest,'Model execution source missing/conflicting in reference receipt')
        for name in ('config.json','model.pt'):
            require(receipt['source_hashes'].get(str(folder/name))==sha(folder/name,guard),'Reference model/config unbound')
    verify_inventory(directory,receipt['files'],guard)
    batch_count=(dataset.rows+511)//512
    expected_files={'FROZEN.json','IDENTITIES.npy','A-raw.npy','A-available.npy','NORMALIZERS.json'}|{
        f'B-queries/{i:05d}-{mode}.npz' for i in range(batch_count) for mode in ('Bfull','Bmetadata')}
    require({k.replace('\\','/') for k in receipt['files']}==expected_files,'Missing/extra reference batch inventory')
    identities=np.load(directory/'IDENTITIES.npy',allow_pickle=False);expected_id=dataset.identities
    require(identities.dtype==expected_id.dtype and np.array_equal(identities,expected_id),'Reference selected identities differ')
    method=read(METHOD);fit=ROOT/method['references']['selected_fit_rows']
    require(sha(fit,guard)==method['references']['selected_fit_rows_sha256'],'Original FIT_ROWS hash changed')
    with np.load(fit,allow_pickle=False) as archive:
        require(set(archive.files)==set(dataset.capture_names),'Original selected capture identities differ')
        for code,capture in enumerate(dataset.capture_names):
            require(np.array_equal(identities['source_row'][identities['capture_code']==code],archive[capture]),'Original FIT_ROWS lineage differs '+capture)
    raw=np.load(directory/'A-raw.npy',mmap_mode='r',allow_pickle=False);active=np.load(directory/'A-available.npy',mmap_mode='r',allow_pickle=False)
    require(raw.shape==active.shape==(dataset.rows,64),'A reference row/bit count differs')
    counts=receipt['B_query_counts']
    query_bound=sum(v['selected_observations'] for v in dataset.qualification.values() if v['qualified'])
    working=dataset.rows*64*56+2*query_bound*64+256*1024**2
    require(working<=2*1024**3,'Audit working-array planning exceeds2GiB')
    warnings={}; totals={mode:dict(all=0,available=0,prior_dominated=0) for mode in ('Bfull','Bmetadata')};parts={mode:[] for mode in totals}
    for number,(indices,packed) in enumerate(dataset.iter_batches(512)):
        guard();expected,warn=expected_a(packed,dataset.counts['a_observed']);check_a(raw[indices],active[indices],expected)
        for key,value in warn.items():warnings[key]=warnings.get(key,0)+int(value.sum())
        expected_queries=expected_b(packed,dataset.layout,dataset.qualification)
        for mode in totals:
            with np.load(directory/f'B-queries/{number:05d}-{mode}.npz',allow_pickle=False) as archive:
                saved={key:archive[key] for key in archive.files}
            observed=check_b(saved,indices,packed,expected_queries)
            for key,value in observed.items():totals[mode][key]+=value
            parts[mode].append((saved['score'],saved['field_code'],saved['available']))
    require(warnings==receipt['A_warning_counts'] and totals==counts,'Reference query/warning totals differ')
    computed={'A':reconstruct_normalizers(raw,identities['id_code'][:,None].astype(np.int64)*64+np.arange(64),active,guard)}
    for mode,values in parts.items():computed[mode]=reconstruct_normalizers(*(np.concatenate([p[k] for p in values]) for k in range(3)),guard=guard)
    saved_norm=read(directory/'NORMALIZERS.json');require(set(saved_norm)==set(computed),'Reference normalizer modalities differ')
    for mode,value in computed.items():compare_normalizers(saved_norm[mode],value)
    missing_a=[dict(id_code=int(code),bit=int(bit),reason='No available selected fitting-reference observation')
        for code,bit in np.argwhere(dataset.counts['a_observed']>0) if str(int(code)*64+int(bit)) not in computed['A']]
    missing_b={mode:[int(code) for code in dataset.qualified_field_codes if str(int(code)) not in computed[mode]] for mode in parts}
    require(receipt['missing_A_reference_tasks']==missing_a and receipt['missing_B_reference_tasks']==missing_b,'Empty task support accounting differs')
    return dict(schema='independent-reference-002-audit-v1',passed=True,complete=True,seed=seed,selected_rows=dataset.rows,
        reference_receipt_sha256=sha(directory/'REFERENCE.json',guard),source_hashes=receipt['source_hashes'],
        artifact_hashes=receipt['files'],warning_counts=warnings,query_counts=totals,normalizer_tasks={k:len(v) for k,v in computed.items()},
        missing_A_reference_tasks=missing_a,missing_B_reference_tasks=missing_b,working_array_plan_bytes=working,
        independence_limits=['PackedDataset reuses immutable input loading/descriptors; query/support and normalization arithmetic are independently implemented.',
            'No model inference or checkpoint payload deserialization; saved model bytes/config/source hashes verified, learned probabilities not independently replayed.',
            'Saved mixture algebra/responsibilities audited; this does not independently establish native model likelihoods, preparation raw-count correctness or decoder provenance.',
            'B modality is identified by bound archive filename and reviewed execution source; no independent inference proves the modality flag was executed.'],goal_complete=False)



class ReadOnlyAuditGuard:
    """Check cheap limits each callback; coalesce read-only inventory to five seconds.

    Forced boundaries and write reservations deliberately bypass the interval.
    The interval starts after a successful scan, so slow scans cannot create a
    burst of recursive inventories. Failed resource/inventory checks propagate.
    """
    def __init__(self,root,started,resources,inventory,clock=time.monotonic):
        self.root=root;self.started=started;self.resources=resources
        self.inventory=inventory;self.clock=clock;self.last_inventory=None

    def __call__(self,force=False):
        now=self.clock()
        require(now-self.started<=7200,'Two-hour reference audit limit')
        self.resources(self.root)
        if force or self.last_inventory is None or now-self.last_inventory>=5:
            self.inventory(self.root)
            self.last_inventory=self.clock()


def execute(args):
    directory=(EXPERIMENT/'references'/f'seed-{args.seed}').resolve();out=Path(args.out).resolve();release_path=Path(args.review).resolve()
    require(args.seed in (42,43,44),'Declared seed required')
    require(out.parent==EXPERIMENT.resolve() and re.fullmatch(f'reference-audit-seed-{args.seed}-attempt-[0-9]+',out.name) and not out.exists(),'Fresh fixed experiment audit output required')
    release=read(release_path);release_digest=sha(release_path)
    required=[Path(__file__),Path(__file__).with_name('test_audit_reference_002_v2.py')]+[Path(__file__).with_name(n) for n in
        ('features_002.py','native_fields_002.py','decoder.py','run_owned_audit.py','resource_budget_002.py','reference_002.py','scoring_002.py')]
    require(release.get('passed') is True and 'reference_audit' in release.get('approved_phases',[]) and
        release.get('method_sha256')==sha(METHOD) and bool(release.get('review_receipts')),'Exact root audit release required')
    require({str(p.resolve()) for p in required}.issubset(release.get('source_hashes',{})),'Auditor/helper binding incomplete')
    inputs=release.get('input_hashes',{});manifest=EXPERIMENT/'preparation/PREPARATION.json'
    require(str(directory/'REFERENCE.json') in inputs and str(manifest) in inputs,'Reference/preparation input release binding missing')
    bindings={}
    for group in (release['source_hashes'],release['review_receipts'],inputs,{str(METHOD):release['method_sha256']}):
        for path,digest in group.items():
            require(path not in bindings or bindings[path]==digest,'Conflicting audit source/input binding')
            bindings[path]=digest
    for path,digest in bindings.items():require(Path(path).is_absolute() and sha(path)==digest,'Audit release binding changed '+path)
    from run_owned_audit import numerical_lease,process_live,resources
    from resource_budget_002 import check_budget
    status=read(directory/'status.json');require(status.get('status')=='complete' and type(status.get('pid')) is int and not process_live(status['pid']),'Reference owner live/uncertain/incomplete')
    with numerical_lease(ROOT,'independent-reference-002-audit',out=out):
        require(not process_live(status['pid']),'Reference worker became live/uncertain')
        resources(EXPERIMENT);check_budget(EXPERIMENT,planned_extra_bytes=2*1024**2);out.mkdir();started=time.monotonic()
        guard=ReadOnlyAuditGuard(EXPERIMENT,started,resources,check_budget)
        def write(name,value):
            encoded=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode('utf-8')
            require(len(encoded)<=2*1024**2,'Audit receipt bound exceeded');guard(force=True);check_budget(EXPERIMENT,planned_extra_bytes=len(encoded))
            with (out/name).open('xb') as stream:stream.write(encoded);stream.flush();os.fsync(stream.fileno())
        try:
            write('FROZEN.json',dict(release=str(release_path),release_sha256=release_digest,bindings=bindings))
            load_numpy()
            from features_002 import PackedDataset
            guard(force=True)
            dataset=PackedDataset(manifest,verify=True)
            guard(force=True)
            result=audit(directory,dataset,args.seed,guard)
            guard(force=True)
            PackedDataset(manifest,verify=True)
            guard(force=True)
            for path,digest in bindings.items():require(sha(path,guard)==digest,'Audit input/source changed '+path)
            require(sha(release_path,guard)==release_digest,'Root audit release changed during audit')
            require(not process_live(status['pid']),'Reference worker live at final check')
            result.update(auditor_sha256=sha(Path(__file__)),fixture_sha256=sha(Path(__file__).with_name('test_audit_reference_002_v2.py')),
                root_release_sha256=release_digest,wall_seconds=time.monotonic()-started)
            guard(force=True)
            write('AUDIT.json',result);return result
        except BaseException as error:
            write('FAILURE.json',dict(passed=False,complete=False,error=repr(error),preserve_attempt=True));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--seed',required=True,type=int,choices=(42,43,44));parser.add_argument('--out',required=True);parser.add_argument('--review',required=True)
    result=execute(parser.parse_args());print(json.dumps(dict(passed=result['passed'],seed=result['seed'],goal_complete=False)))
