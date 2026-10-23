"""Owned fitting-only1024-frame old/chunked parity and real-process resume.

Four explicit processes per device; no child launches or formal score fitting.
Identity normalizers and analytic0.5 cutoffs exist only in this qualification.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[_key]='2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, contextlib, hashlib, json, sys, time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]/'outputs/detector-engineering/autonomous'
EXPERIMENT=ROOT/'experiments/002-change-and-conditional-evidence'
OUT=EXPERIMENT/'parity-v1'
SEEDS=(42,43,44)
PREFIX_ROWS=1024
ODD_CHUNK=257
ATOL=RTOL=1e-6


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def require(condition,message):
    if not condition: raise ValueError(message)
def sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''): result.update(block)
    return result.hexdigest()
def write(path,value):
    with Path(path).open('x',encoding='utf-8') as stream: json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def check_training_row(metadata):
    rows=[r for r in metadata['segments'] if r['split']=='train']
    require(len(rows)==7 and all(r['role']=='benign' for r in rows),'Original7benign fitting captures required')
    return rows[0]


def accepted_training_source(metadata_path,data,manifest_path,hashes):
    """Prove original fitting membership before any array/model load."""
    metadata_path=Path(metadata_path).resolve();data=Path(data).resolve();manifest_path=Path(manifest_path).resolve()
    require(metadata_path==data/'metadata.json','Canonical original metadata path required')
    frozen_path=manifest_path.with_name('FROZEN.json')
    require(hashes.get(str(manifest_path))==sha(manifest_path) and hashes.get(str(frozen_path))==sha(frozen_path),'Accepted preparation manifest/FROZEN not release-bound')
    manifest=read(manifest_path);frozen=read(frozen_path)
    require(manifest.get('complete') is True and manifest.get('schema')=='packed-causal-features-002-v1' and manifest['source_hashes']==frozen['hashes'],'Preparation lineage differs')
    original=manifest['source_hashes'];digest=sha(metadata_path)
    require(original.get(str(metadata_path))==digest==hashes.get(str(metadata_path)),'Metadata differs from accepted original preparation')
    metadata=read(metadata_path);row=check_training_row(metadata)
    order=[r['capture'] for r in metadata['segments'] if r['split']=='train']
    require(order==frozen['capture_order']==[s['capture'] for s in manifest['shards']],'Original accepted fitting capture order differs')
    relative=Path(row['file']);require(not relative.is_absolute() and '..' not in relative.parts,'Original fitting file must be canonical relative source')
    source=(data/relative).resolve();require(source.parent==data,'Original fitting source escaped data root')
    require(original.get(str(source))==hashes.get(str(source))==sha(source),'First source differs from accepted original fitting preparation')
    first=read(Path(manifest['shards'][0]['directory'])/'COMPLETE.json')
    require(first.get('capture')==row['capture'] and first.get('source_sha256')==original[str(source)],'First source/capture disagrees with accepted shard')
    return row,source


def own_root(root,identity,stage):
    """Validate before writing. A foreign existing directory is never adopted."""
    if root.exists():
        require((root/'OWNER.json').is_file() and read(root/'OWNER.json')==identity,'Foreign/mismatched parity directory; unchanged')
    else:
        require(stage=='baseline','Baseline must initialize the dedicated parity root')
        root.mkdir();write(root/'OWNER.json',identity)


def previous_stage(root,device,name,process_live,expected_binding,capture):
    path=root/device/name; receipt=read(path/'COMPLETE.json')
    require(receipt.get('complete') is True and receipt['stage']==name and receipt['device']==device,'Prior parity stage incomplete')
    require(receipt.get('input_binding_sha256')==expected_binding and receipt.get('source_ordinals')==[0,PREFIX_ROWS],'Prior parity input binding/source interval differs')
    require(type(receipt['pid']) is int and receipt['pid']!=os.getpid() and not process_live(receipt['pid']),'Prior stage must finish in a different actual process')
    mandatory={'baseline':{'FRAME_SCORES.npy','CORE_WARNING.npy','B_NO_EVIDENCE.npy','WINDOWS.npz','CONTRIBUTIONS.json','THROUGHPUT.json','STORAGE_PREALLOCATION.json','PROGRESS.json'},'compare':{'PARITY.json'},'split-first':set(),'split-rest':set()}
    require(name in mandatory and set(receipt['files'])==mandatory[name],'Prior stage mandatory artifacts differ')
    actual={str(p.relative_to(path)) for p in path.rglob('*') if p.is_file() and p!=path/'COMPLETE.json'}
    require(actual==set(receipt['files']),'Prior stage has unbound artifacts/failure')
    for name,digest in receipt['files'].items():
        require(Path(name).is_absolute() is False and '..' not in Path(name).parts and sha(path/name)==digest,'Prior parity output changed')
    chunks=receipt.get('chunk_receipts',{});required_chunks={'split-first':[0,1],'split-rest':[2,3]}.get(name,[])
    require(len(chunks)==len(required_chunks),'Prior stage required split chunk receipts missing/extra')
    found={}
    for filename,digest in chunks.items():
        item=Path(filename);require(item.is_relative_to(root/device/'chunks') and sha(item)==digest,'Prior chunk completion changed')
        chunk=read(item);index=chunk.get('chunk');require(type(index) is int and index in required_chunks and index not in found,'Wrong/duplicate prior split chunk index')
        require(item.name=='COMPLETE.json' and item.parent.parent==root/device/'chunks'/'fitting'/capture/f'chunk-{index:05d}','Prior chunk path/source differs')
        require(chunk.get('schema')=='can-evaluation-chunk-002-v1' and chunk.get('complete') is True and chunk.get('capture')==capture and chunk.get('input_binding_sha256')==expected_binding,'Prior chunk identity/binding differs')
        require(chunk.get('start_row')==index*ODD_CHUNK and chunk.get('stop_row')==min((index+1)*ODD_CHUNK,PREFIX_ROWS),'Prior chunk source interval differs')
        needed={'STATE_BEFORE.npz','STATE_AFTER.npz','TAIL_BEFORE.npz','TAIL_AFTER.npz','FRAME_SCORES.npy','CORE_WARNING.npy','B_NO_EVIDENCE.npy','WINDOWS.npz','CONTRIBUTIONS.json','THROUGHPUT.json'}
        require(needed.issubset(chunk['files']),'Prior chunk mandatory evidence missing')
        for artifact,value in chunk['files'].items():require(Path(artifact).name==artifact and sha(item.parent/artifact)==value,'Prior chunk artifact changed')
        found[index]=(digest,chunk)
    previous=None
    if name=='split-rest':
        first=previous_stage(root,device,'split-first',process_live,expected_binding,capture)
        previous=next(d for p,d in first['chunk_receipts'].items() if read(p)['chunk']==1)
    for index in required_chunks:
        require(found[index][1].get('previous_complete_sha256')==previous,'Prior split chunk hash chain differs')
        previous=found[index][0]
    return receipt


@contextlib.contextmanager
def odd_chunks(module):
    """Owned qualification-only override, restored even after failure."""
    production=module.MAX_ROWS
    try: module.MAX_ROWS=ODD_CHUNK;yield
    finally: module.MAX_ROWS=production


def analytic_windows(frames,scores,warning,none):
    import numpy as np
    start=np.arange(0,max(0,len(frames)-63),32,dtype=np.int64);end=start+63
    rows=start[:,None]+np.arange(64);times=frames['timestamp'][rows];edges=np.diff(times,axis=1)
    run=np.cumsum(np.r_[False,np.diff(frames['timestamp'])>1],dtype=np.int64)
    return dict(start=start,end=end,valid=np.isfinite(times).all(1)&(edges>=0).all(1)&(edges<=1).all(1),continuity=run[end],
        label=(frames['label'][rows]>0).any(1),score=scores[rows].max(1),core_warning=warning[rows].any(1),
        B_no_evidence=none[rows].all(1),B_partial_no_evidence=none[rows].any(1))


def analytic_flags(scores,warning):
    import numpy as np
    columns=[]
    for seed_index in range(3):
        a,full,metadata=scores[:,3*seed_index:3*seed_index+3].T;force=warning[:,seed_index]
        columns.extend(((a>.5)|(full>.5)|force,(a>.5)|(metadata>.5)|force,(a>.5)|force))
    return np.column_stack(columns)


def compare_outputs(prefix,old,new,old_w,new_w):
    import numpy as np
    frame_scores,warning,none=old;chunk_scores,chunk_warning,chunk_none=new
    require(np.isfinite(frame_scores).all() and np.isfinite(chunk_scores).all(),'Nonfinite parity scores')
    require(np.allclose(frame_scores,chunk_scores,atol=ATOL,rtol=RTOL),'Old/chunked frame score tolerance failed; preserve, do not retune')
    for left,right in ((warning,chunk_warning),(none,chunk_none),(analytic_flags(frame_scores,warning),analytic_flags(chunk_scores,chunk_warning))):
        require(np.array_equal(left,right),'Frame flags/support masks differ')
    for expected,actual in ((analytic_windows(prefix,*old),old_w),(analytic_windows(prefix,*new),new_w)):
        require(set(actual)==set(expected),'Window artifact keys differ')
        for key,value in expected.items(): require(np.array_equal(value,actual[key]),'Independent window aggregation differs '+key)
    for key in old_w:
        require(np.allclose(old_w[key],new_w[key],atol=ATOL,rtol=RTOL) if key=='score' else np.array_equal(old_w[key],new_w[key]),'Old/chunked window mismatch '+key)
    require(np.array_equal(analytic_flags(old_w['score'],old_w['core_warning']),analytic_flags(new_w['score'],new_w['core_warning'])),'Window flags differ at fixed0.5 cutoff')
    return dict(frame_max_absolute_difference=float(np.abs(frame_scores-chunk_scores).max()),window_max_absolute_difference=float(np.abs(old_w['score']-new_w['score']).max()),
        frame_scores_bit_exact=bool(np.array_equal(frame_scores,chunk_scores)),window_scores_bit_exact=bool(np.array_equal(old_w['score'],new_w['score'])),
        frame_flags_exact=True,window_flags_exact=True,support_masks_exact=True,window_identities_exact=True,windows=len(old_w['start']))


def state_invariants(path,prefix,vocab):
    import numpy as np
    with np.load(path,allow_pickle=False) as z:
        state={key:z[key] for key in z.files}
    n=int(state['next_row']);require(0<=n<=len(prefix),'State next_row outside fitting prefix')
    require(np.array_equal(state['vocab'],vocab),'State vocabulary differs')
    ref=state['ref'];require(ref.dtype==np.int64 and ref.shape==(len(vocab)+1,2) and ((ref< n)&(ref>=-1)).all(),'State has current/future reference')
    begin=0
    for edge in range(1,n):
        if prefix['timestamp'][edge]-prefix['timestamp'][edge-1]>1: begin=edge
    require((ref[0]==-1).all(),'Unknown-ID state invented')
    for code,ident in enumerate(vocab,1):
        past=np.flatnonzero(prefix['can_id'][begin:n]==ident)+begin;expected=list(past[-2:][::-1]);expected += [-1]*(2-len(expected))
        require(np.array_equal(ref[code],expected),'State most-recent/lag2 ordinal differs')
        for slot,ordinal in enumerate(expected):
            for key in ('timestamp','dlc','payload'):
                wanted=prefix[key][ordinal] if ordinal>=0 else np.zeros_like(state[key][code,slot])
                require(np.array_equal(state[key][code,slot],wanted),'State raw source content differs '+key)
    return dict(next_row=n,strict_past=True,latest_lag2_exact=True)


def release_inputs(review,guard=lambda:None):
    release=read(review);sources=release.get('source_hashes',{});inputs=release.get('input_hashes',{});receipts=release.get('review_receipts',{})
    require(release.get('passed') is True and 'chunked_parity' in release.get('approved_phases',[]) and bool(receipts),'Independent root chunked_parity release required')
    mandatory=[Path(__file__),Path(__file__).with_name('test_qualify_chunked_parity_002.py')]
    mandatory += [Path(__file__).with_name(name+'.py') for name in ('run_owned_audit','reference_002','resource_budget_002','features_002','native_fields_002','decoder','network_002','scoring_002','evaluate_002','evaluate_002_chunked','chunked_state_002','evaluate_runner','features','network','train_runner','packed_layout','inference_features')]
    require({str(p.resolve()) for p in mandatory}.issubset(sources),'Parity source/test hashes unbound')
    method=ROOT/'EXPERIMENT_BRIEF_002_EFFECTIVE.json';amendment=ROOT/'EXECUTION_PHASE_AMENDMENT_002_v3.json'
    require(release.get('method_sha256')==sha(method) and inputs.get(str(method))==sha(method) and inputs.get(str(amendment))==sha(amendment),'Effective method/execution amendment unbound')
    for mapping in (sources,inputs,receipts):
        for path,digest in mapping.items():
            guard();require(Path(path).is_absolute() and sha(path)==digest,'Released source/input/review changed '+path)
    return release,{**sources,**inputs,**receipts,str(Path(review).resolve()):sha(review)}


def models_on(device,dataset,hashes,process_live,guard=lambda:None):
    import torch
    guard()
    from network_002 import ChangeNetwork,ConditionNetwork,jeffreys_bit_logits
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    require(device=='cpu' or torch.cuda.is_available(),'CUDA requested but unavailable')
    models={};manifest_sha=sha(dataset.path)
    for seed in SEEDS:
        models[seed]={}
        for channel,cls in (('A',ChangeNetwork),('B',ConditionNetwork)):
            guard()
            folder=EXPERIMENT/'models'/channel/f'seed-{seed}';cfg=read(folder/'config.json');status=read(folder/'status.json')
            for path in (folder/'config.json',folder/'model.pt',folder/'status.json'):
                require(hashes.get(str(path))==sha(path),'Final model/config/status not release-bound')
            required=dict(schema='can-two-channel-training-v1',channel=channel,seed=seed,epochs=20,pilot_steps=0,vocab_size=len(dataset.vocab),field_count=dataset.layout.width,cache_manifest_sha256=manifest_sha)
            require(all(cfg.get(k)==v for k,v in required.items()),'Formal20epoch configuration differs')
            require(cfg.get('method_sha256')==hashes.get(str(ROOT/'EXPERIMENT_BRIEF_002_EFFECTIVE.json')),'Model effective-method identity differs')
            require(status.get('status')=='complete' and status.get('formal_model') is True and status.get('epoch')==20 and not process_live(status['pid']),'All six formal model workers must finish')
            require(status.get('config_sha256')==sha(folder/'config.json') and status.get('checkpoint_sha256')==sha(folder/'model.pt') and status.get('cache_manifest_sha256')==manifest_sha,'Final training receipt hashes differ')
            require(all(hashes.get(p)==h for p,h in cfg['source_hashes'].items()),'Training source lineage omitted from release')
            guard();checkpoint=torch.load(folder/'model.pt',map_location=device,weights_only=False);guard()
            require(checkpoint.get('channel')==channel and checkpoint.get('seed')==seed and checkpoint.get('epoch')==20 and checkpoint.get('source_hashes')==cfg['source_hashes'] and checkpoint.get('cache_manifest_sha256')==manifest_sha,'Final checkpoint identity differs')
            require([h['epoch'] for h in checkpoint.get('history',[])]==list(range(1,21)),'Checkpoint20epoch history incomplete')
            count=dataset.counts['a_observed' if channel=='A' else 'b_observed'];ones=dataset.counts['a_changed' if channel=='A' else 'b_ones']
            guard();counts=torch.as_tensor(count.copy(),device=device);base=jeffreys_bit_logits(torch.as_tensor(ones.copy(),device=device),counts)
            model=cls(base,counts) if channel=='A' else cls(base,counts,dataset.layout.width)
            model.to(device);model.load_state_dict(checkpoint['model']);model.eval();models[seed][channel]=model
    return models


def execute(args):
    from run_owned_audit import numerical_lease,process_live
    from reference_002 import Budget
    with numerical_lease(ROOT,'chunked-parity-'+args.device+'-'+args.stage,out=OUT):
        budget=Budget(OUT);budget.check(planned_extra_bytes=32*1024**2)
        release,hashes=release_inputs(args.review,budget.check)
        import numpy as np
        import features_002 as features,scoring_002 as scoring,evaluate_002 as old,evaluate_002_chunked as new
        metadata_path=old.DATA/'metadata.json';manifest=EXPERIMENT/'preparation/PREPARATION.json'
        source_row,source_path=accepted_training_source(metadata_path,old.DATA,manifest,hashes)
        dataset=features.PackedDataset(manifest,verify=True)
        for p in [Path(dataset.manifest[k]['path']) for k in ('native_layout','qualification','base_counts')]+[Path(s['directory'])/'COMPLETE.json' for s in dataset.shards]:
            require(hashes.get(str(p))==sha(p),'Cache dependency not release-bound')
        for shard in dataset.shards:
            for name,digest in read(Path(shard['directory'])/'COMPLETE.json')['files'].items():require(hashes.get(str(Path(shard['directory'])/name))==digest,'Cache array/count binding omitted')
        models=models_on(args.device,dataset,hashes,process_live,budget.check) if args.stage!='compare' else None
        identity=dict(schema='owned-fitting-parity-002-v1',release_sha256=sha(args.review),source=str(source_path),source_sha256=hashes[str(source_path)],capture=source_row['capture'],rows=PREFIX_ROWS,
            chunk_rows=ODD_CHUNK,atol=ATOL,rtol=RTOL,cutoffs=.5,normalizers='Identitycenter0/scale1/count1; no fitting; qualification only')
        own_root(OUT,identity,args.stage)
        prefix_path=OUT/'FITTING_PREFIX.npy';raw=np.load(source_path,mmap_mode='r',allow_pickle=False)
        require(len(raw)>=PREFIX_ROWS and not raw['label'][:PREFIX_ROWS].any(),'Prefix must be1024unaltered benign fitting rows')
        if not prefix_path.exists():
            require(args.stage=='baseline','Only baseline may initialize prefix copy');np.save(prefix_path,np.asarray(raw[:PREFIX_ROWS]).copy())
            write(OUT/'PREFIX.json',dict(source=str(source_path),source_sha256=hashes[str(source_path)],first_source_row=0,stop_source_row=PREFIX_ROWS,role='benign',split='train',prefix_sha256=sha(prefix_path)))
        prefix=np.load(prefix_path,mmap_mode='r',allow_pickle=False)
        require(np.array_equal(prefix,raw[:PREFIX_ROWS]) and read(OUT/'PREFIX.json')['prefix_sha256']==sha(prefix_path),'Fitting prefix changed')
        del raw
        hashes[str(prefix_path)]=sha(prefix_path);hashes[str(OUT/'OWNER.json')]=sha(OUT/'OWNER.json');hashes[str(OUT/'PREFIX.json')]=sha(OUT/'PREFIX.json')
        def check_imports():
            for module in tuple(sys.modules.values()):
                path=getattr(module,'__file__',None)
                if path and Path(path).suffix=='.py' and Path(path).resolve().parent==Path(__file__).resolve().parent:
                    require(hashes.get(str(Path(path).resolve()))==sha(path),'Imported local source omitted from release '+path)
        check_imports()
        normalizers={seed:{name:scoring.compile_normalizers({int(key):dict(center=0.,scale=1.,count=1) for key in keys}) for name,keys in (
            ('A',[code*64+bit for code,bit in np.argwhere(dataset.counts['a_observed']>0)]),('Bfull',dataset.qualified_field_codes),('Bmetadata',dataset.qualified_field_codes))} for seed in SEEDS}
        current_binding=new.binding(hashes)
        if args.stage!='baseline':previous_stage(OUT,args.device,'baseline',process_live,current_binding,source_row['capture'])
        if args.stage in ('split-rest','compare'):first=previous_stage(OUT,args.device,'split-first',process_live,current_binding,source_row['capture'])
        if args.stage=='compare':rest=previous_stage(OUT,args.device,'split-rest',process_live,current_binding,source_row['capture']);require(first['pid']!=rest['pid'],'Resume must use different actual process')
        stage=OUT/args.device/args.stage;stage.mkdir(parents=True,exist_ok=False);row=dict(source_row,file=str(prefix_path),rows=PREFIX_ROWS)
        chunk_receipts={}
        try:
            with odd_chunks(new):
                if args.stage=='baseline':old.score_capture(row,stage,dataset,models,normalizers,budget)
                elif args.stage in ('split-first','split-rest'):
                    for index in ((0,1) if args.stage=='split-first' else (2,3)):
                        path=new.run_chunk(OUT/args.device/'chunks','fitting',row,index,dataset,models,normalizers,hashes,budget)
                        chunk_receipts[str(path/'COMPLETE.json')]=sha(path/'COMPLETE.json')
                else:
                    w,paths=new.capture_windows(OUT/args.device/'chunks','fitting',row,hashes)
                    combined=[np.concatenate([np.load(p/name,mmap_mode='r') for p in paths]) for name in ('FRAME_SCORES.npy','CORE_WARNING.npy','B_NO_EVIDENCE.npy')]
                    baseline=OUT/args.device/'baseline';arrays=[np.load(baseline/name,mmap_mode='r') for name in ('FRAME_SCORES.npy','CORE_WARNING.npy','B_NO_EVIDENCE.npy')]
                    with np.load(baseline/'WINDOWS.npz') as z:old_w={k:z[k] for k in z.files}
                    result=compare_outputs(prefix,arrays,combined,old_w,w);result['states']=[dict(path=str(p),before=state_invariants(p/'STATE_BEFORE.npz',prefix,dataset.vocab),after=state_invariants(p/'STATE_AFTER.npz',prefix,dataset.vocab)) for p in paths]
                    result.update(passed=True,device=args.device,fresh_resume_pids=[first['pid'],rest['pid']],scope='Fitting-only execution parity; identity normalizers and analyticcutoffs; no learned performance/calibration or cross-device bit-exact claim',goal_complete=False)
                    result.update(schema='can-chunked-fitting-parity-002-v1',protocol=dict(source_rows=PREFIX_ROWS,split_rows=ODD_CHUNK,fitting_only=True,score_atol=ATOL,score_rtol=RTOL,fixed_cutoff=.5),method_sha256=hashes[str(ROOT/'EXPERIMENT_BRIEF_002_EFFECTIVE.json')],cache_manifest_sha256=hashes[str(manifest)],
                        source_hashes=release['source_hashes'],model_hashes={str(EXPERIMENT/'models'/channel/f'seed-{seed}'/'model.pt'):hashes[str(EXPERIMENT/'models'/channel/f'seed-{seed}'/'model.pt')] for seed in SEEDS for channel in ('A','B')},input_binding_sha256=current_binding)
                    write(stage/'PARITY.json',result)
            budget.check()
            check_imports()
            for path,digest in hashes.items():require(sha(path)==digest,'Parity source/model/cache changed '+path)
            files={str(p.relative_to(stage)):sha(p) for p in stage.rglob('*') if p.is_file()}
            write(stage/'COMPLETE.json',dict(complete=True,stage=args.stage,device=args.device,pid=os.getpid(),files=files,chunk_receipts=chunk_receipts,input_binding_sha256=new.binding(hashes),source_ordinals=[0,1024],production_chunk_rows_restored=new.MAX_ROWS,goal_complete=False))
            return dict(complete=True,stage=args.stage,device=args.device,pid=os.getpid(),goal_complete=False)
        except BaseException as error:
            write(stage/'FAILURE.json',dict(complete=False,error=repr(error),pid=os.getpid(),preserved=True));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--review',required=True);parser.add_argument('--device',choices=('cpu','cuda'),required=True);parser.add_argument('--stage',choices=('baseline','split-first','split-rest','compare'),required=True)
    print(json.dumps(execute(parser.parse_args())))
