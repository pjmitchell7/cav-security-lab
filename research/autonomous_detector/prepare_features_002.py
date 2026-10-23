"""Owned, hash-bound, fitting-only packed002 preparation. No Torch/model I/O.

Completed capture shards are immutable and reused on resume. Interrupted capture
attempts stay preserved; a fresh attempt restarts only that incomplete capture.
Source hashes are verification I/O, separate from the single successful count/
snapshot pass per fitting capture. Calibration/test arrays are never opened.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_key]='2'
import argparse
import json
from pathlib import Path
import time
import numpy as np
import features_002 as features
from native_fields_002 import NativeLayout
from decoder import parse
from run_owned_audit import numerical_lease,resources
from resource_budget_002 import check_budget

ROOT=Path(__file__).resolve().parents[2]/'outputs/detector-engineering/autonomous'
DATA=Path('C:/Users/mitch/Documents/cav-security-lab/data/processed/road-capture-v1')


def require(condition,message):
    if not condition:raise ValueError(message)


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def atomic(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w',encoding='utf-8') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)


def bytes_for_rows(rows,history_count):
    return rows*sum(np.dtype(dtype).itemsize*int(np.prod(shape,dtype=np.int64)) for dtype,shape in features.cache_schema(history_count).values())


class Budget:
    def __init__(self,out):self.out=out;self.started=time.monotonic()
    def check(self):
        require(time.monotonic()-self.started<=7200,'Two-hour preparation phase limit; preserve progress and resume')
        parent=self.out
        while not parent.exists():parent=parent.parent
        resources(parent)
        return check_budget(ROOT/'experiments/002-change-and-conditional-evidence')
    def reserve(self,cache_bytes,additional_bytes):
        self.check()
        return check_budget(ROOT/'experiments/002-change-and-conditional-evidence',
            planned_cache_extra_bytes=int(cache_bytes),planned_extra_bytes=int(additional_bytes))


def attempt_directory(parent):
    parent.mkdir(parents=True,exist_ok=True)
    for attempt in range(1,10000):
        path=parent/f'attempt-{attempt:04d}'
        try:path.mkdir();return path
        except FileExistsError:continue
    raise ValueError('Excessive preserved attempts')


def completed_shard(parent,capture,source_sha,selected,history_count,guard=lambda:None):
    if not parent.exists():return None
    for path in sorted(parent.glob('attempt-*')):
        receipt_path=path/'COMPLETE.json'
        if not receipt_path.exists():continue
        receipt=read(receipt_path)
        require(receipt.get('complete') is True and receipt['capture']==capture and receipt['source_sha256']==source_sha and receipt['rows']==len(selected),'Completed shard identity differs')
        require(receipt['history_count']==history_count,'Completed shard vocabulary size differs')
        for name,expected in receipt['files'].items():guard();require(features.file_sha(path/name)==expected,'Completed shard changed: '+name)
        actual=np.load(path/'source_row.npy',mmap_mode='r',allow_pickle=False);require(np.array_equal(actual,selected),'Completed shard selected identities differ')
        return path,receipt
    return None


def prepare_capture(frames,selected,vocab,layout,capture,destination,source_sha,guard=lambda:None,progress=lambda **kw:None,reserve=lambda cache,extra:None):
    require(destination.is_dir() and not any(destination.iterdir()),'Fresh empty capture attempt required')
    selected=np.asarray(selected)
    require(selected.dtype==np.int64 and selected.ndim==1 and not np.any(np.diff(selected)<=0),'Sorted unique int64 selected ordinals required')
    require(not len(selected) or selected[0]>=0 and selected[-1]<len(frames),'Selected source ordinal out of range')
    require(frames.dtype.names is not None and {'timestamp','can_id','dlc','payload','label'}.issubset(frames.dtype.names),'Missing immutable frame columns')
    require(frames['timestamp'].dtype==np.float64,'Original float64 timestamps required')
    reserve(bytes_for_rows(len(selected),len(vocab))+4096*len(features.cache_schema(len(vocab))),
        len(selected)*layout.slots*80+4*(len(vocab)+1)*64*8+1024**2)
    arrays={key:np.lib.format.open_memmap(destination/(key+'.npy'),mode='w+',dtype=dtype,shape=(len(selected),)+shape) for key,(dtype,shape) in features.cache_schema(len(vocab)).items()}
    builder=features.CausalSnapshots(vocab,capture,True);tasks=features.SelectedTaskCounts(layout);pointer=0
    try:
        for ordinal,frame in enumerate(frames):
            require(frame['label']==0,'Nonbenign frame reached fitting-only stream')
            emit=pointer<len(selected) and ordinal==selected[pointer]
            snapshot=builder.observe(frame['timestamp'],frame['can_id'],frame['dlc'],frame['payload'],ordinal,emit)
            if emit:
                for key in arrays:arrays[key][pointer]=snapshot[key]
                tasks.observe(frames[ordinal:ordinal+1]);pointer+=1
            if ordinal%65536==0:
                guard();progress(source_rows_processed=ordinal+1,source_rows=len(frames),selected_written=pointer,selected_rows=len(selected))
                require(sum(len(counter) for counter in tasks.counts.values())*500+64*1024**2<=2*1024**3,'Task-count working-state estimate exceeds2GiB')
        require(pointer==len(selected),'Selected fitting rows not fully emitted')
        for array in arrays.values():array.flush()
        np.savez_compressed(destination/'COUNTS.npz',**builder.counts)
        write(destination/'TASK_COUNTS.json',tasks.serializable())
        file_hashes={p.name:features.file_sha(p) for p in destination.iterdir() if p.is_file()}
        receipt=dict(complete=True,capture=capture,source_sha256=source_sha,rows=len(selected),source_rows=len(frames),history_count=len(vocab),unknown_source_frames=builder.unknown_frames,files=file_hashes,physical_timestamps='float64 source timestamps; age subtraction deferred to bounded minibatches',source_passes='One successful count/snapshot pass; verification hashing is separate I/O')
        write(destination/'COMPLETE.json',receipt);return receipt
    except BaseException as error:
        for array in arrays.values():array.flush()
        write(destination/'FAILURE.json',dict(error=repr(error),capture=capture,selected_written=pointer,next_source_ordinal=builder.next_row,complete=False,restart_policy='Preserve this attempt; restart incomplete capture in a fresh attempt directory'))
        raise


def check_review(path):
    review=read(path);sources=review.get('source_hashes',{});receipts=review.get('review_receipts',{})
    method=ROOT/'EXPERIMENT_BRIEF_002_EFFECTIVE.json'
    mandatory={str(Path(__file__).resolve()),str(Path(features.__file__).resolve())}
    mandatory.update(str(Path(__file__).with_name(name).resolve()) for name in ('native_fields_002.py','decoder.py','run_owned_audit.py','resource_budget_002.py'))
    require(review.get('passed') is True and 'prepare' in review.get('approved_phases',[]) and review.get('method_sha256')==features.file_sha(method) and bool(receipts),'Root-reviewed preparation phase release required')
    require(mandatory.issubset(sources),'Release must bind actual worker and every used feature/codec/lease module')
    for source,expected in {**sources,**receipts}.items():
        require(Path(source).is_absolute(),'Release source/receipt paths must be absolute')
        require(features.file_sha(source)==expected,'Reviewed source or receipt changed: '+source)
    return {**sources,**receipts}


def preflight(args,budget):
    reviewed=check_review(args.review)
    method=ROOT/'EXPERIMENT_BRIEF_002_EFFECTIVE.json';effective=read(method);refs=effective['references']
    paths=[Path(__file__),Path(features.__file__),Path(__file__).with_name('test_features_002.py'),Path(__file__).with_name('test_prepare_features_002.py'),
        Path(__file__).with_name('native_fields_002.py'),Path(__file__).with_name('decoder.py'),Path(__file__).with_name('run_owned_audit.py'),Path(__file__).with_name('resource_budget_002.py'),ROOT/'NATIVE_FIELDS_002_REVIEW.json',method,ROOT/refs['starting_brief'],ROOT/refs['independent_amendment'],Path(args.review).resolve(),DATA/'metadata.json',DATA/'vocabulary.npy',ROOT/'external_reference/anonymized.dbc',ROOT/refs['selected_fit_rows']]
    require(features.file_sha(ROOT/refs['starting_brief'])==refs['starting_sha256'] and features.file_sha(ROOT/refs['independent_amendment'])==refs['amendment_sha256'],'Effective method reference changed')
    require(features.file_sha(ROOT/refs['selected_fit_rows'])==refs['selected_fit_rows_sha256'],'Original001 selected identities changed')
    native_review=read(ROOT/'NATIVE_FIELDS_002_REVIEW.json');require(features.file_sha(Path(__file__).with_name('native_fields_002.py'))==native_review['source_sha256'],'Accepted native codec changed')
    metadata=read(DATA/'metadata.json');rows=[r for r in metadata['segments'] if r['split']=='train']
    require(len(rows)==len({r['capture'] for r in rows})==7 and all(r['role']=='benign' for r in rows),'Exactly seven original benign fitting captures required')
    lineage=ROOT/'experiments/001-decoded-causal-context';prior={**read(lineage/'FROZEN.json'),**read(lineage/'TRAIN_INPUTS.json')}
    paths.extend([lineage/'FROZEN.json',lineage/'TRAIN_INPUTS.json'])
    paths.extend(DATA/r['file'] for r in rows);hashes=dict(reviewed)
    for path in paths:budget.check();hashes[str(path.resolve())]=features.file_sha(path)
    for path in [DATA/'metadata.json',DATA/'vocabulary.npy',ROOT/'external_reference/anonymized.dbc']+[DATA/r['file'] for r in rows]:
        name=str(path.resolve());require(name in prior and hashes[name]==prior[name],'Original001 allocation/source changed: '+name)
    vocab=np.load(DATA/'vocabulary.npy',allow_pickle=False);require(len(vocab)==106,'Original106-ID vocabulary required')
    with np.load(ROOT/refs['selected_fit_rows'],allow_pickle=False) as archive:
        require(set(archive.files)=={r['capture'] for r in rows},'Selected capture lineage differs')
        selected={r['capture']:archive[r['capture']] for r in rows}
    require(sum(map(len,selected.values()))==174602,'Original174602 selected fitting rows required')
    require(all(len(indices)>0 for indices in selected.values()),'Original selected fitting capture became empty')
    require(bytes_for_rows(174602,len(vocab))<=1024**3,'Packed cache plan exceeds1GiB')
    layout=NativeLayout(parse((ROOT/'external_reference/anonymized.dbc').read_text()),vocab)
    return hashes,rows,selected,vocab,layout


def execute(args):
    out=Path(args.out).resolve()
    experiment=ROOT/'experiments/002-change-and-conditional-evidence'
    require(out==(experiment/'preparation').resolve(),'Preparation output must use the fixed002 preparation path')
    with numerical_lease(ROOT,'prepare-features-002',out=out):
        budget=Budget(out);created=False;run_name='run-'+str(time.time_ns());phase='preflight'
        try:
            hashes,rows,selected,vocab,layout=preflight(args,budget)
            frozen=dict(schema='packed-preparation-inputs-002-v1',hashes=hashes,capture_order=[r['capture'] for r in rows],selected_rows=174602,vocabulary=vocab.tolist(),native_version=layout.VERSION)
            if out.exists():
                require(args.resume,'Output exists; explicit resume of unchanged inputs required')
                require(read(out/'FROZEN.json')==frozen,'Resume source/input binding differs')
            else:
                out.mkdir(parents=True);write(out/'FROZEN.json',frozen)
            created=True
            if (out/'PREPARATION.json').exists():
                features.PackedDataset(out/'PREPARATION.json',verify=True);return read(out/'PREPARATION.json')
            shards=[];offset=0;per_capture={};aggregate={key:np.zeros((107,64),np.int64) for key in ('a_observed','a_changed','b_observed','b_ones')}
            for row in rows:
                capture=row['capture'];phase='capture/'+capture;source=DATA/row['file'];source_sha=hashes[str(source.resolve())]
                parent=out/'captures'/capture;complete=completed_shard(parent,capture,source_sha,selected[capture],len(vocab),budget.check)
                if complete is None:
                    destination=attempt_directory(parent);frames=np.load(source,mmap_mode='r',allow_pickle=False);before=source.stat()
                    def progress(**details):atomic(out/'PROGRESS.json',dict(pid=os.getpid(),phase=phase,capture=capture,completed_captures=len(shards),updated_unix=time.time(),**details))
                    receipt=prepare_capture(frames,selected[capture],vocab,layout,capture,destination,source_sha,budget.check,progress,budget.reserve)
                    after=source.stat();require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'Source changed during stream')
                else:destination,receipt=complete
                for path,expected in hashes.items():
                    if path.endswith('.py'):require(features.file_sha(path)==expected,'Source changed during preparation')
                with np.load(destination/'COUNTS.npz',allow_pickle=False) as archive:
                    for key in aggregate:aggregate[key]+=archive[key]
                per_capture[capture]=read(destination/'TASK_COUNTS.json')
                shards.append(dict(capture=capture,selected_offset=offset,rows=len(selected[capture]),directory=str(destination),completion_sha256=features.file_sha(destination/'COMPLETE.json')));offset+=len(selected[capture]);budget.check()
            phase='aggregate';final=attempt_directory(out/'final');np.savez_compressed(final/'BASE_COUNTS.npz',**aggregate)
            write(final/'QUALIFICATION.json',features.qualify_tasks(layout,per_capture));write(final/'NATIVE_LAYOUT.json',dict(version=layout.VERSION,slots=layout.slots,width=layout.width,specs=layout.specs))
            for path,expected in hashes.items():budget.check();require(features.file_sha(path)==expected,'Input changed during preparation: '+path)
            manifest=dict(schema='packed-causal-features-002-v1',complete=True,selected_rows=offset,vocabulary=vocab.tolist(),shards=shards,source_hashes=hashes,
                bit_order='8*byte+LSBbit',capture_identity='Per-shard capture name plus exact int64 source_row; global order equals001 capture/selected-row concatenation',
                qualification=dict(path=str(final/'QUALIFICATION.json'),sha256=features.file_sha(final/'QUALIFICATION.json')),
                base_counts=dict(path=str(final/'BASE_COUNTS.npz'),sha256=features.file_sha(final/'BASE_COUNTS.npz')),
                native_layout=dict(path=str(final/'NATIVE_LAYOUT.json'),sha256=features.file_sha(final/'NATIVE_LAYOUT.json')),
                counts_population='All original fitting frames; Acounts need same-run active predecessor; Bcounts all present current bits',qualification_population='Only original task-active selected fitting targets',
                scope='No calibration/test arrays accessed; no model fitting or likelihood scores',wall_seconds=time.monotonic()-budget.started)
            write(out/'PREPARATION.json',manifest);atomic(out/'PROGRESS.json',dict(pid=os.getpid(),phase='complete',complete=True,selected_rows=offset,completed_captures=len(shards)))
            return manifest
        except BaseException as error:
            if created:write(out/(run_name+'-FAILURE.json'),dict(pid=os.getpid(),error=repr(error),phase=phase,goal_remains_active=True,wall_seconds=time.monotonic()-budget.started,resume_policy='Verify unchanged inputs; reuse completed shards only; restart preserved incomplete capture in fresh attempt'))
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',required=True);parser.add_argument('--review',required=True);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();result=execute(args);print(json.dumps(dict(complete=True,rows=result['selected_rows'],manifest=str(Path(args.out)/'PREPARATION.json'))))
