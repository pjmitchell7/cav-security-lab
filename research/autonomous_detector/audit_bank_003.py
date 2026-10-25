"""Independent saved003 fitting-bank codec/geometry/reference audit.

No neural forward, checkpoint loading, raw captures, calibration/test arrays or
writer predicates. NumPy is imported only in the owned execution path.
"""
import os
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_name]='2'
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import time

ROOT=Path(__file__).resolve().parents[2]/'outputs/detector-engineering/autonomous'
EXPERIMENT=ROOT/'experiments/003-elementary-conditional-evidence'
CACHE=ROOT/'experiments/002-change-and-conditional-evidence/preparation/PREPARATION.json'
CACHE_SHA='fdc12e9d6b5046a8340fafcc2851d2562b1abf248452b57bba2defb867e38884'
METHOD=ROOT/'EXPERIMENT_BRIEF_003_EFFECTIVE.json'
METHOD_SHA='f2943d0868a18de0e78f13cff93c5f5a18f9778875e5ba6afd0ef4ec5d5e4490'
FORMAT_SHA='1e7886915d3a0c1e291789b8933c9472c6397a7a369bf5168e2982b313cca349'
OLD_METHOD_SHA='696f0a4f63bdc2d3330c6adedaf0f6cd592c17dda5e06036bacbd1f8544a90ee'
SEEDS=(42,43,44)
TOTAL_ROWS=174602
TOTAL_QUERIES=693944
TOTAL_BITS=3673222
LIMIT=32*1024**2
BANK_BYTES=228986264
np=None

def need(value,message):
    if not value:raise ValueError(message)
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def sha(path,guard=lambda:None):
    result=hashlib.sha256();guard()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024**2),b''):result.update(block);guard()
    return result.hexdigest()
def load_numpy():
    global np
    if np is None:
        import numpy
        np=numpy

def index_dtype():return np.dtype([('global_row','<i8'),('field_code','<i8'),('bit_offset','<i8'),('available','?')],align=False)

def same(actual,expected,where='receipt'):
    if isinstance(expected,dict):
        need(type(actual) is dict and set(actual)==set(expected),'Fields differ '+where)
        for key,value in expected.items():same(actual[key],value,where+'/'+str(key))
    elif isinstance(expected,list):
        need(type(actual) is list and len(actual)==len(expected),'List differs '+where)
        for i,(a,b) in enumerate(zip(actual,expected)):same(a,b,where+'/'+str(i))
    elif isinstance(expected,float):need(type(actual) in (float,int) and math.isfinite(actual) and actual==expected,'Arithmetic differs '+where)
    else:need(type(actual) is type(expected) and actual==expected,'Value differs '+where)

def check_descriptor(specs,qualification,vocab):
    need(len(vocab)>0 and np.issubdtype(vocab.dtype,np.integer) and np.all(np.diff(vocab)>0),'Sorted unique fitting vocabulary')
    groups={}
    for number,spec in enumerate(specs):
        need(spec['global_index']==number and spec['can_id'] in vocab,'Descriptor index/vocabulary')
        positions=spec['positions_lsb']
        need(type(positions) is list and 1<=len(positions)<=64 and all(type(x) is int and 0<=x<64 for x in positions) and len(set(positions))==len(positions),'Physical target-bit set')
        need(str(number) in qualification and type(qualification[str(number)]['qualified']) is bool,'Frozen qualification entry')
        need(type(spec['task_dlcs']) is list and all(type(x) is int and 0<=x<=8 for x in spec['task_dlcs']),'Field DLC activation')
        groups.setdefault(int(spec['can_id']),[]).append(spec)
    return groups

def geometry(packed,global_rows,specs,qualification,vocab):
    """Independent target support from selected cache; no feature/helper reuse."""
    groups=check_descriptor(specs,qualification,vocab);records=[];positions=[];query_rows=[];bit_offset=0
    n=len(global_rows);need(n<=512 and np.array_equal(global_rows,np.arange(int(global_rows[0]),int(global_rows[0])+n)) if n else True,'Consecutive <=512 cache-global rows')
    required={'can_id','id_code','dlc','payload','timestamp','source_row','history_ref','history_timestamp','history_dlc','lag_ref','lag_timestamp'}
    need(required<=set(packed),'Independent packed support fields missing')
    for row in range(n):
        ident=int(packed['can_id'][row]);code=int(packed['id_code'][row]);dlc=int(packed['dlc'][row]);t=float(packed['timestamp'][row]);ordinal=int(packed['source_row'][row])
        expected=int(np.searchsorted(vocab,ident))+1 if ident in vocab else 0
        need(code==expected and 0<=dlc<=8 and ordinal>=0 and math.isfinite(t),'Current selected source identity')
        for refkey,timekey in (('history_ref','history_timestamp'),('lag_ref','lag_timestamp')):
            present=packed[refkey][row]>=0;refs=packed[refkey][row];ages=t-packed[timekey][row]
            need(np.all(refs>=-1) and np.all(refs[present]<ordinal) and np.isfinite(ages[present]).all() and np.all(ages[present]>=0),'Noncausal cached predecessor')
        history=(packed['history_ref'][row]>=0)&(t-packed['history_timestamp'][row]>=0)&(t-packed['history_timestamp'][row]<=1)&(packed['history_dlc'][row]>0)
        if code:history[code-1]=False
        for spec in groups.get(ident,[]):
            if not qualification[str(spec['global_index'])]['qualified'] or dlc not in spec['task_dlcs']:continue
            physical=sorted(spec['positions_lsb']);complete=bool(physical) and physical[-1]<8*dlc
            context=bool(set(range(8*dlc))-set(physical)) or bool(history.any())
            available=complete and context
            records.append((int(global_rows[row]),spec['global_index']+1,bit_offset,available));positions.append(physical);query_rows.append(row);bit_offset+=len(physical)
    return np.asarray(records,dtype=index_dtype()),positions,np.asarray(query_rows,np.int64),bit_offset

def validate_index(actual,expected,bits):
    need(actual.dtype==index_dtype() and actual.dtype.itemsize==25 and not actual.dtype.isalignedstruct and actual.shape==expected.shape and np.array_equal(actual,expected) and np.all(actual['available'].view(np.uint8)<=1),'Shared query index identity/codec differs')
    if len(actual):need(actual['bit_offset'][0]==0 and np.all(np.diff(actual['bit_offset'])>0) and actual['bit_offset'][-1]<bits,'Packed target offsets invalid')
    else:need(bits==0,'Empty-query target extent must be0')

def npy(path,dtype,shape,guard=lambda:None):
    """Validate headers/byte extents BEFORE mmap; never trust writer metadata."""
    guard();path=Path(path);need(path.is_file() and not path.is_symlink() and path.resolve()==path,'Canonical regular bank array required')
    with path.open('rb') as stream:
        version=np.lib.format.read_magic(stream)
        need(version in ((1,0),(2,0)),'Unsupported NPY version')
        parsed_shape,fortran,parsed_dtype=(np.lib.format.read_array_header_1_0(stream) if version==(1,0) else np.lib.format.read_array_header_2_0(stream))
        header=stream.tell()
    need(parsed_shape==tuple(shape) and parsed_dtype==np.dtype(dtype) and not parsed_dtype.hasobject and not fortran,'NPY typed schema/order differs')
    payload=math.prod(shape)*parsed_dtype.itemsize
    need(header<=256 and path.stat().st_size==header+payload,'NPY header/payload byte bound differs')
    array=np.load(path,mmap_mode='r',allow_pickle=False)
    meta=dict(shape=list(shape),dtype=json.loads(json.dumps(parsed_dtype.descr)) if parsed_dtype.fields else parsed_dtype.str,bytes=header+payload,header_bytes=header,sha256=sha(path,guard))
    return array,meta

def scalar_log_mass(logit,bit):
    need(math.isfinite(float(logit)) and bit in (0,1),'Finite Bernoulli logit and bit required')
    value=-float(logit) if bit else float(logit)
    return -(max(value,0.)+math.log1p(math.exp(-abs(value))))

def s1_reconstruct(logits,base,index,positions,query_rows,packed):
    need(logits.dtype==np.float32 and logits.shape==(4,sum(map(len,positions))) and np.isfinite(logits).all(),'All target logits finite float32')
    values=np.full((4,len(index)),np.nan,np.float64);nll=np.full_like(values,np.nan)
    for query,(entry,physical,row) in enumerate(zip(index,positions,query_rows)):
        if not bool(entry['available']):continue
        code=int(packed['id_code'][row]);offset=int(entry['bit_offset'])
        for mode in range(4):
            maximum=0.;loss=0.
            for j,bit_position in enumerate(physical):
                y=(int(packed['payload'][row,bit_position//8])>>(bit_position%8))&1
                conditional=scalar_log_mass(logits[mode,offset+j],y);marginal=scalar_log_mass(base[code,bit_position],y)
                maximum=max(maximum,marginal-conditional);loss-=conditional
            values[mode,query]=maximum;nll[mode,query]=loss/len(physical)
    return values,nll

def median(values):
    v=np.sort(np.asarray(values,np.float64));need(v.ndim==1 and len(v)>0 and np.isfinite(v).all(),'Finite nonempty reference values')
    middle=len(v)//2
    return float(v[middle]) if len(v)%2 else float((v[middle-1]+v[middle])/2)

def normalizer(values):
    center=median(values);mad=median(np.abs(np.asarray(values,np.float64)-center))
    return dict(center=center,mad=mad,scale=max(1.4826*mad,.1),count=len(values),zero_mad=mad==0)

class Guard:
    def __init__(self,out,resources,budget):self.out=out;self.resources=resources;self.budget=budget;self.started=time.monotonic();self.last=-math.inf
    def check(self,reserve=0,force=False):
        need(type(reserve) is int and reserve>=0,'Exact nonnegative audit reservation')
        need(time.monotonic()-self.started<=7200,'7200second bank audit deadline')
        self.resources(EXPERIMENT)
        if force or reserve or time.monotonic()-self.last>=5:
            self.budget(EXPERIMENT,planned_extra_bytes=reserve)
            size=sum(p.stat().st_size for p in self.out.rglob('*') if p.is_file()) if self.out.exists() else 0
            need(size+reserve<=LIMIT,'32MiB bank-audit output cap');self.last=time.monotonic()


class SelectedCache:
    """Independent selected-cache reader, one <=512-row copied batch."""
    def __init__(self,guard):
        need(sha(CACHE,guard)==CACHE_SHA,'Exact immutable preparation required')
        self.manifest=read(CACHE);m=self.manifest
        need(m['schema']=='packed-causal-features-002-v1' and m['complete'] is True and m['selected_rows']==TOTAL_ROWS and len(m['shards'])==7,'Complete seven-capture selected population required')
        prep_freeze=CACHE.parent/'FROZEN.json';original=read(prep_freeze)
        need(original.get('schema')=='packed-preparation-inputs-002-v1' and original.get('hashes')==m['source_hashes'] and original.get('selected_rows')==TOTAL_ROWS and original.get('vocabulary')==m['vocabulary'] and original.get('capture_order')==[s['capture'] for s in m['shards']],'Preparation freeze/source/capture order differs')
        self.vocab=np.asarray(m['vocabulary'],np.int64);self.groups=[];self.ends=[];self.artifacts={str(CACHE):CACHE_SHA,str(prep_freeze):sha(prep_freeze,guard)};offset=0;total_bytes=0
        for number,shard in enumerate(m['shards']):
            directory=Path(shard['directory']);need(directory.is_absolute() and directory.resolve()==directory and directory.is_relative_to(CACHE.parent),'Canonical fitting cache shard path')
            receipt=directory/'COMPLETE.json';need(sha(receipt,guard)==shard['completion_sha256'],'Packed completion changed');self.artifacts[str(receipt)]=shard['completion_sha256']
            need(read(receipt).get('complete') is True and read(receipt).get('capture')==shard['capture'] and read(receipt).get('rows')==shard['rows'],'Packed shard receipt identity')
            need(shard['selected_offset']==offset and shard['capture']==original['capture_order'][number] and shard['rows']>0,'Packed source capture ordering/offset')
            entries={}
            for name,h in read(receipt)['files'].items():
                need(Path(name).name==name,'Unsafe packed cache artifact')
                path=directory/name;need(sha(path,guard)==h,'Packed cache artifact changed');self.artifacts[str(path)]=h
                if path.suffix=='.npy':
                    value=np.load(path,mmap_mode='r',allow_pickle=False);need(len(value)==shard['rows'] and not value.dtype.hasobject,'Packed selected array count/type');entries[path.stem]=value;total_bytes+=value.nbytes
            self.groups.append(entries);offset+=shard['rows'];self.ends.append(offset)
        need(offset==TOTAL_ROWS and total_bytes<=1024**3,'Fitting cache rows/1GiB reuse bound')
        for key in ('native_layout','qualification','base_counts'):
            entry=m[key];need(sha(entry['path'],guard)==entry['sha256'],'Fitting input changed '+key);self.artifacts[entry['path']]=entry['sha256']
        self.specs=read(m['native_layout']['path'])['specs'];self.qualification=read(m['qualification']['path']);check_descriptor(self.specs,self.qualification,self.vocab)
        with np.load(m['base_counts']['path'],allow_pickle=False) as arrays:
            ones=arrays['b_ones'];observed=arrays['b_observed']
            need(ones.shape==observed.shape==(len(self.vocab)+1,64) and ones.dtype==observed.dtype==np.dtype('int64') and np.all((ones>=0)&(ones<=observed)),'Frozen marginal counts')
            self.base=(np.log(ones.astype(np.float64)+.5)-np.log((observed-ones).astype(np.float64)+.5)).astype(np.float32)
    def batch(self,lo,hi):
        need(0<=lo<hi<=TOTAL_ROWS and hi-lo<=512,'Independent cache batch range')
        keys=('can_id','id_code','dlc','payload','timestamp','source_row','history_ref','history_timestamp','history_dlc','lag_ref','lag_timestamp')
        pieces={key:[] for key in keys};offset=0
        for end,arrays in zip(self.ends,self.groups):
            a=max(lo,offset);b=min(hi,end)
            if a<b:
                for key in keys:pieces[key].append(np.asarray(arrays[key][a-offset:b-offset]))
            offset=end
        return {key:np.concatenate(values) for key,values in pieces.items()}


def audit_batch(directory,receipt,batch,lo,hi,freeze_sha,cache,guard):
    need((directory/'COMPLETE.json').stat().st_size<=4096,'Completion receipt exceeds4096byte budget')
    need(receipt.get('schema')=='can003-bank-batch-v1' and receipt.get('batch')==batch and receipt.get('lo')==lo and receipt.get('hi')==hi and receipt.get('source_rows')==hi-lo and receipt.get('freeze_sha256')==freeze_sha,'Completion range/freeze identity')
    packed=cache.batch(lo,hi);expected,positions,query_rows,bits=geometry(packed,np.arange(lo,hi,dtype=np.int64),cache.specs,cache.qualification,cache.vocab)
    need(receipt.get('queries')==len(expected) and receipt.get('target_bits')==bits,'Saved bank query/target extent differs')
    files={'INDEX.npy'}|{f'seed{seed}-{kind}.npy' for seed in SEEDS for kind in ('LOGITS','P1S0')}
    need(set(receipt['files'])==files,'Exactly seven bank array files required')
    need(all(p.is_file() and not p.is_symlink() for p in directory.iterdir()) and {p.name for p in directory.iterdir()}==files|{'COMPLETE.json'},'Unexpected committed bank payload')
    index,meta=npy(directory/'INDEX.npy',index_dtype(),(len(expected),),guard);same(receipt['files']['INDEX.npy'],meta,'INDEX codec');validate_index(index,expected,bits)
    raw=[];summaries=[];artifact_hashes={str(directory/'COMPLETE.json'):sha(directory/'COMPLETE.json',guard),str(directory/'INDEX.npy'):meta['sha256']}
    for seed in SEEDS:
        logits,meta=npy(directory/f'seed{seed}-LOGITS.npy','<f4',(4,bits),guard);same(receipt['files'][f'seed{seed}-LOGITS.npy'],meta,'LOGITS codec');artifact_hashes[str(directory/f'seed{seed}-LOGITS.npy')]=meta['sha256']
        scores,meta=npy(directory/f'seed{seed}-P1S0.npy','<f8',(2,len(index)),guard);same(receipt['files'][f'seed{seed}-P1S0.npy'],meta,'P1S0 codec');artifact_hashes[str(directory/f'seed{seed}-P1S0.npy')]=meta['sha256']
        need(np.isfinite(scores[:,index['available']]).all() and np.all(scores[:,index['available']]>=0) and np.isnan(scores[:,~index['available']]).all(),'Stored S0 availability/nonnegative/NaN invariant')
        with np.errstate(over='ignore',invalid='ignore'):need(np.array_equal(scores[:,index['available']],scores[:,index['available']].astype(np.float32).astype(np.float64)),'S0 float64 storage must preserve original float32 values exactly')
        s1,nll=s1_reconstruct(logits,cache.base,index,positions,query_rows,packed)
        summaries.append(dict(seed=seed,S1_float64_sha256=hashlib.sha256(s1.tobytes()).hexdigest(),proper_mean_bit_NLL_float64_sha256=hashlib.sha256(nll.tobytes()).hexdigest(),available_queries=int(index['available'].sum())))
        raw.append(scores);del logits,s1,nll
    return dict(queries=len(index),bits=bits,available_queries=int(index['available'].sum()),summaries=summaries,index=index,raw=raw,artifact_hashes=artifact_hashes)


def reconstruct_normalizers(batches,fields,guard):
    """One field/seed/modality at a time; only raw saved S0 scalars gathered."""
    tables={};absent={};counts={}
    for si,seed in enumerate(SEEDS):
        tables[str(seed)]={};absent[str(seed)]={};counts[str(seed)]={}
        for mode,mi in (('full',0),('metadata',1)):
            table={};missing=[];available=0
            for field in fields:
                guard();parts=[]
                for batch in batches:
                    index=batch['index'];use=(index['field_code']==field)&index['available']
                    if use.any():parts.append(np.asarray(batch['raw'][si][mi,use]))
                if not parts:missing.append(field);continue
                values=np.concatenate(parts);need(values.nbytes<=2*1024**3-256*1024**2,'One-field reference working bound')
                table[str(field)]=normalizer(values);available+=len(values)
            tables[str(seed)][mode]=table;absent[str(seed)][mode]=missing
            counts[str(seed)][mode]=dict(available_queries=available,represented_fields=len(table),absent_fields=len(missing))
    return tables,absent,counts


def verify_sources(maps,guard):
    combined={}
    for group in maps:
        for p,h in group.items():
            need(Path(p).is_absolute() and (p not in combined or combined[p]==h),'Conflicting/nonabsolute source/input binding');combined[p]=h
    for p,h in combined.items():need(sha(p,guard)==h,'Source/input provenance changed '+p)
    return combined


def model_provenance(frozen,release,guard):
    """Independent final-model JSON identity; no checkpoint parser/forward."""
    inputs=frozen['input_hashes'];records=[]
    old_method=ROOT/'EXPERIMENT_BRIEF_002_EFFECTIVE.json'
    need(release['input_hashes'].get(str(old_method))==OLD_METHOD_SHA==sha(old_method,guard),'Original P0 method must be audit-bound')
    for seed in SEEDS:
        for kind in ('P0','P1'):
            folder=CACHE.parent.parent/'models/B'/f'seed-{seed}' if kind=='P0' else EXPERIMENT/'models/P1'/f'seed{seed}'
            config_path=folder/'config.json';status_path=folder/'status.json';checkpoint=folder/('model.pt' if kind=='P0' else 'checkpoint.pt')
            for path in (config_path,status_path,checkpoint):
                need(str(path) in inputs and release['input_hashes'].get(str(path))==inputs[str(path)],'Six exact final model/config/status/checkpoint bindings required')
            cfg=read(config_path);status=read(status_path)
            need(sha(config_path,guard)==inputs[str(config_path)] and sha(status_path,guard)==inputs[str(status_path)],'Final model JSON changed')
            need(cfg.get('seed')==seed and cfg.get('channel')=='B' and cfg.get('epochs')==20 and cfg.get('pilot_steps')==0 and cfg.get('batch_rows')==256 and cfg.get('cache_manifest_sha256')==CACHE_SHA,'Final model config seed/channel/20epochs/cache')
            need(status.get('status')=='complete' and status.get('formal_model') is True and status.get('epoch')==20 and status.get('seed')==seed and status.get('cache_manifest_sha256')==CACHE_SHA and status.get('config_sha256')==inputs[str(config_path)] and status.get('checkpoint_sha256')==inputs[str(checkpoint)],'Final model status/config/checkpoint hashes')
            need(type(status.get('pid')) is int and status['pid'] in release.get('terminal_workers',[]),'Every final model worker must be explicitly terminal-bound')
            if kind=='P1':
                need(cfg.get('schema')=='can-P1-training-003-v1' and cfg.get('kind')=='P1' and cfg.get('method_sha256')==METHOD_SHA and cfg.get('device')==frozen['device'] and cfg.get('pilot_weights_are_not_formal') is False and status.get('kind')=='P1' and status.get('phase')=='003-train' and status.get('method_sha256')==METHOD_SHA,'P1 must be fresh formal003 model, not pilot/toy')
            else:
                need(cfg.get('schema')=='can-two-channel-training-v1' and cfg.get('method_sha256')==OLD_METHOD_SHA and status.get('channel')=='B','P0 must be original002 B final model')
            need(cfg.get('source_hashes'),'Model source provenance missing')
            for path,h in cfg['source_hashes'].items():need(release['source_hashes'].get(path)==h and sha(path,guard)==h,'Original model execution source changed')
            records.append(dict(seed=seed,kind=kind,epoch=20,config_path=str(config_path),config_sha256=inputs[str(config_path)],status_path=str(status_path),status_sha256=inputs[str(status_path)],checkpoint_path=str(checkpoint),checkpoint_sha256=inputs[str(checkpoint)]))
    return records


def bank_phase_provenance(frozen,release,guard):
    candidates=[]
    for name,h in release.get('phase_releases',{}).items():
        path=Path(name)
        need(path.is_absolute() and release['input_hashes'].get(name)==h==sha(path,guard),'Original phase release must be root bound')
        phase=read(path)
        if phase.get('passed') is not True or '003-bank' not in phase.get('approved_phases',[]):continue
        if phase.get('method_sha256')!=METHOD_SHA or phase.get('format_sha256')!=FORMAT_SHA or phase.get('device') not in ('cpu','cuda:0') or phase['device']!=frozen.get('device') or phase.get('input_hashes',{}).get(str(CACHE))!=CACHE_SHA:continue
        if any(phase.get(key)!=frozen.get(key) for key in ('source_hashes','input_hashes','review_receipts')):continue
        review=ROOT/'BANK_SOURCE_ACCEPTANCE_003.json'
        need(phase['review_receipts'].get(str(review))==sha(review,guard) and read(review).get('passed') is True,'Original bank phase source acceptance missing')
        candidates.append((name,h))
    need(len(candidates)==1,'One unique original003-bank release must match exact frozen maps/device/method/cache/format')
    return candidates[0]


def audit_bank(bank,release,guard):
    frozen=read(bank/'FROZEN.json');manifest=read(bank/'BANK.json');reference=read(bank/'REFERENCE.json');normalizers=read(bank/'NORMALIZERS.json')
    freeze_sha=sha(bank/'FROZEN.json',guard);bank_sha=sha(bank/'BANK.json',guard)
    need(frozen.get('schema')=='can003-bank-freeze-v1' and frozen.get('method_sha256')==METHOD_SHA and frozen.get('format_sha256')==FORMAT_SHA and frozen.get('cache_manifest_sha256')==CACHE_SHA and frozen.get('selected_rows')==TOTAL_ROWS,'Bank freeze method/format/population')
    need(manifest.get('schema')=='can003-bank-v1' and manifest.get('complete') is True and manifest.get('source_rows')==TOTAL_ROWS and manifest.get('total_queries')==TOTAL_QUERIES and manifest.get('total_target_bits')==TOTAL_BITS and manifest.get('batch_rows')==512 and manifest.get('seed_order')==list(SEEDS),'Complete full-fitting bank required')
    need(manifest.get('logit_paths')==['P0full','P0metadata','P1full','P1metadata'] and manifest.get('P1S0_modes')==['full','metadata'] and manifest.get('freeze_sha256')==freeze_sha and manifest.get('method_sha256')==METHOD_SHA and manifest.get('format_sha256')==FORMAT_SHA and manifest.get('cache_manifest_sha256')==CACHE_SHA,'Bank path/method/freeze identities')
    need(frozen['source_hashes'].items()<=release['source_hashes'].items(),'All exact bank sources must be audit release-bound')
    bank_release_path,bank_release_sha=bank_phase_provenance(frozen,release,guard)
    models=model_provenance(frozen,release,guard)
    provenance=verify_sources([frozen['source_hashes'],frozen['review_receipts']],guard)
    writer_review=ROOT/'BANK_SOURCE_ACCEPTANCE_003.json'
    need(str(writer_review) in frozen['review_receipts'],'Independent bank/reference source acceptance provenance required')
    accepted=read(writer_review)
    need(accepted.get('passed') is True and accepted.get('source_hashes') and all(frozen['source_hashes'].get(p)==h for p,h in accepted['source_hashes'].items()),'Accepted bank/reference source identities differ')
    # Original raw-capture digests are provenance claims anchored by the accepted
    # preparation receipt, not a new raw-source reread in this artifact audit.
    cache=SelectedCache(guard)
    need(frozen['preparation_source_hashes']==cache.manifest['source_hashes'] and frozen['counts_population']==cache.manifest['counts_population'],'Preparation source/count population provenance differs')
    unread_raw_provenance={}
    for path,h in frozen['input_hashes'].items():
        if Path(path).suffix=='.npy' and path in cache.manifest['source_hashes'] and not Path(path).is_relative_to(CACHE.parent):
            need(cache.manifest['source_hashes'][path]==h,'Original raw fitting provenance differs');unread_raw_provenance[path]=h;continue
        need(release['input_hashes'].get(path)==h,'Bank model/input must be audit-release-bound');need(sha(path,guard)==h,'Bank model/input content changed');provenance[path]=h
    entries=manifest['batches'];need(len(entries)==(TOTAL_ROWS+511)//512,'Full exactly-once batch coverage required')
    expected_commits={bank/entry['directory']/'COMPLETE.json' for entry in entries}
    actual_commits=set((bank/'batches').rglob('COMPLETE.json'))
    need(actual_commits==expected_commits,'Unlisted or duplicate committed bank coverage')
    batches=[];all_artifacts={};summaries=[];total_q=total_bits=total_available=rows_sum=0
    for number,entry in enumerate(entries):
        guard();relative=Path(entry['directory'])
        need(not relative.is_absolute() and '..' not in relative.parts and len(relative.parts)==3 and relative.parts[0]=='batches' and relative.parts[1]==f'batch-{number:04d}' and re.fullmatch('attempt-[0-9]+',relative.parts[2]),'Batch namespace/order differs')
        directory=bank/relative;need(directory.resolve()==directory and not directory.is_symlink(),'Redirected bank batch')
        completions=[p/'COMPLETE.json' for p in directory.parent.iterdir() if p.is_dir() and (p/'COMPLETE.json').is_file()]
        need(completions==[directory/'COMPLETE.json'],'Missing/duplicate committed attempt')
        need(sha(directory/'COMPLETE.json',guard)==entry['completion_sha256'],'Bank committed receipt changed')
        value=audit_batch(directory,read(directory/'COMPLETE.json'),number,number*512,min(TOTAL_ROWS,(number+1)*512),freeze_sha,cache,guard)
        rows_sum+=min(TOTAL_ROWS,(number+1)*512)-number*512
        total_q+=value['queries'];total_bits+=value['bits'];total_available+=value['available_queries'];all_artifacts.update(value['artifact_hashes'])
        summaries.append(dict(batch=number,queries=value['queries'],target_bits=value['bits'],available_queries=value['available_queries'],S1=value['summaries']))
        batches.append(dict(index=value['index'],raw=value['raw']))
    need(rows_sum==TOTAL_ROWS and (total_q,total_bits)==(TOTAL_QUERIES,TOTAL_BITS),'Full source row/query/bit coverage differs')
    committed_bytes=sum(Path(p).stat().st_size for p in all_artifacts)
    need(committed_bytes<=BANK_BYTES,'Whole committed bank exceeds frozen228986264byte allocation')
    preserved_partial_bytes=sum(p.stat().st_size for p in (bank/'batches').rglob('*') if p.is_file() and str(p) not in all_artifacts)
    mapped_bytes=sum(b['index'].nbytes+sum(v.nbytes for v in b['raw']) for b in batches)
    need(mapped_bytes+256*1024**2<=2*1024**3,'Reference mmap plus one-field working plan exceeds2GiB')
    fields=[spec['global_index']+1 for spec in cache.specs if cache.qualification[str(spec['global_index'])]['qualified']]
    tables,absent,counts=reconstruct_normalizers(batches,fields,guard)
    expected=dict(schema='can003-P1S0-normalizers-v1',population='ALL174602 selected fitting source rows; every available qualified task-active query',seed_order=list(SEEDS),modes=['full','metadata'],tables=tables)
    same(normalizers,expected,'full-fitting normalizers')
    need(reference.get('schema')=='can003-bank-reference-v1' and reference.get('complete') is True and reference.get('bank_sha256')==bank_sha and reference.get('freeze_sha256')==freeze_sha and reference.get('normalizers_sha256')==sha(bank/'NORMALIZERS.json',guard) and reference.get('method_sha256')==METHOD_SHA and reference.get('format_sha256')==FORMAT_SHA and reference.get('cache_manifest_sha256')==CACHE_SHA,'Reference identity/provenance')
    same(reference['absent_fields'],absent,'absent fields');same(reference['counts'],counts,'reference counts')
    need(reference['source_hashes'].items()<=release['source_hashes'].items(),'Exact reference sources must be audit release-bound');verify_sources([reference['source_hashes']],guard)
    phase_releases=release.get('phase_releases',{})
    need(reference['release_sha256'] in phase_releases.values() and all(release['input_hashes'].get(p)==h and sha(p,guard)==h for p,h in phase_releases.items()),'Original reference phase release proof missing')
    reference_paths=[p for p,h in phase_releases.items() if h==reference['release_sha256']]
    need(len(reference_paths)==1,'Unique original reference phase release required')
    reference_phase=read(reference_paths[0])
    need(reference_phase.get('passed') is True and '003-reference' in reference_phase.get('approved_phases',[]) and reference_phase.get('method_sha256')==METHOD_SHA and reference_phase.get('format_sha256')==FORMAT_SHA and reference_phase.get('input_hashes',{}).get(str(bank/'BANK.json'))==bank_sha and reference_phase.get('input_hashes',{}).get(str(bank/'FROZEN.json'))==freeze_sha,'Reference phase method/bank authorization differs')
    for path,h in {**provenance,**cache.artifacts,**all_artifacts}.items():need(sha(path,guard)==h,'Bank/cache/source changed during audit')
    return dict(schema='independent-bank-artifact-003-audit-v1',passed=True,complete=True,method_sha256=METHOD_SHA,format_sha256=FORMAT_SHA,cache_manifest_sha256=CACHE_SHA,
        bank_release_path=bank_release_path,bank_release_sha256=bank_release_sha,final_model_provenance=models,bank_directory=str(bank),bank_sha256=bank_sha,bank_freeze_sha256=freeze_sha,reference_sha256=sha(bank/'REFERENCE.json',guard),normalizers_sha256=sha(bank/'NORMALIZERS.json',guard),
        source_rows=rows_sum,total_queries=total_q,total_target_bits=total_bits,available_queries=total_available,unavailable_queries=total_q-total_available,
        unread_original_raw_provenance=unread_raw_provenance,committed_bank_bytes=committed_bytes,committed_bank_allocation_bytes=BANK_BYTES,remaining_bank_allocation_bytes=BANK_BYTES-committed_bytes,preserved_partial_bank_bytes=preserved_partial_bytes,
        batches=summaries,normalizers_canonical_sha256=digest(tables),normalizer_counts=counts,absent_fields=absent,working_reference_mmap_bytes=mapped_bytes,goal_complete=False,
        limits=['No writer predicates, feature constructors, neural forward or model checkpoint parser reused. Source cache/state and all shared query support/index/offset/NPY geometry independently derived; frozen qualification/counts are hash-bound inputs, not refitted.',
        'Scalar S1 and proper Bernoulli mean bit NLL independently reconstructed in float64 from saved float32 logits plus frozen float32 fitting marginals; summaries/digests are audit outputs, not detector performance.',
        'P1S0 storage, availability and full-fitting medians/MADs independently checked. Original-device observed/counterfactual S0 precision parity remains HELD; float64 storage is not a replacement CPU likelihood computation.',
        'Only persisted target logits are independently checked finite; the writer all64-logit guard is source-level evidence because non-target outputs are not stored. Model payload identity hashes may be rehashed but model inference/training is not replayed. Original raw capture digests are preparation provenance, not new raw-source content verification.',
        'Bank alone proves neither learned conditional competence nor postcal witnesses/window traces, full-cohort gains, physical signal meaning, industry readiness or overall goal completion.'])


def execute(args):
    bank=Path(args.bank);out=Path(args.out);rp=Path(args.review)
    need(bank.is_absolute() and bank.resolve()==bank and bank==EXPERIMENT/'bank-v1','Exact canonical bank root required')
    need(out.is_absolute() and out.resolve()==out and out.parent==EXPERIMENT and re.fullmatch('bank-audit-attempt-[0-9]+',out.name) and not out.exists(),'Fresh fixed bank audit attempt required')
    need(rp.is_absolute() and rp.resolve()==rp,'Canonical audit release required')
    release=read(rp);initial_release_sha=sha(rp)
    need(release.get('passed') is True and '003-bank-audit' in release.get('approved_phases',[]) and release.get('method_sha256')==METHOD_SHA==sha(METHOD) and release.get('format_sha256')==FORMAT_SHA,'Exact method/format/audit phase release')
    sources=[Path(__file__).resolve(),Path(__file__).with_name('test_audit_bank_003.py').resolve(),Path(__file__).with_name('run_owned_audit.py').resolve(),Path(__file__).with_name('resource_budget_003.py').resolve()]
    acceptance=ROOT/'BANK_AUDITOR_SOURCE_ACCEPTANCE_003.json'
    need(set(map(str,sources))<=set(release.get('source_hashes',{})) and release.get('review_receipts',{}).get(str(acceptance))==sha(acceptance),'Independent bank auditor source receipt required')
    reviewed=read(acceptance);need(reviewed.get('passed') is True and all(reviewed.get('source_hashes',{}).get(str(p))==release['source_hashes'][str(p)] for p in sources),'Exact reviewed auditor sources differ')
    mandatory=[CACHE,bank/'FROZEN.json',bank/'BANK.json',bank/'REFERENCE.json',bank/'NORMALIZERS.json']
    need(set(map(str,mandatory))<=set(release.get('input_hashes',{})),'Root must bind completed bank/reference inputs')
    bindings={}
    for group in (release['source_hashes'],release['review_receipts'],release['input_hashes']):
        for p,h in group.items():need(p not in bindings or bindings[p]==h,'Conflicting audit binding');bindings[p]=h
    # Never hash/read a raw source recording, calibration/test array or toy checkpoint.
    for p in release['input_hashes']:
        path=Path(p)
        if path.suffix in ('.npy','.npz'):need(path.is_relative_to(bank) or path.is_relative_to(CACHE.parent),'Only bank/selected-cache numerical inputs allowed')
        need(not path.is_relative_to(EXPERIMENT/'qualification-attempt-1'),'No synthetic weights/outputs needed for bank artifact audit')
    from run_owned_audit import numerical_lease,process_live,resources
    from resource_budget_003 import check_budget
    def terminal():
        need(read(ROOT/'EXPERIMENT_LEDGER.json').get('owned_serial_queue') is None,'Serial owner blocks bank audit')
        workers=release.get('terminal_workers');need(type(workers) is list and len(workers)>0,'Root terminal worker identities required')
        for value in workers:need(type(value) is int and value>0 and not process_live(value),'Bank/reference/model worker remains live')
    terminal()
    with numerical_lease(ROOT,'independent003-bank-audit',out=out):
        guard=Guard(out,resources,check_budget);guard.check(force=True);terminal()
        check_budget(EXPERIMENT,planned_extra_bytes=1024**2);out.mkdir()
        def write(name,value):
            payload=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode();need(len(payload)<=8*1024**2,'Single audit receipt8MiB cap');guard.check(len(payload),force=True)
            with (out/name).open('xb') as stream:stream.write(payload);stream.flush();os.fsync(stream.fileno())
        try:
            for p,h in bindings.items():need(Path(p).is_absolute() and sha(p,guard.check)==h,'Released artifact changed '+p)
            write('FROZEN.json',dict(root_release=str(rp),root_release_sha256=initial_release_sha,bindings=bindings))
            own_freeze=sha(out/'FROZEN.json',guard.check)
            load_numpy();result=audit_bank(bank,release,guard.check)
            for p,h in bindings.items():need(sha(p,guard.check)==h,'Root-bound artifact changed during audit')
            need(sha(rp,guard.check)==initial_release_sha and sha(out/'FROZEN.json',guard.check)==own_freeze,'Initial audit freeze/release changed');terminal();guard.check(force=True)
            result.update(auditor_sha256=sha(__file__,guard.check),root_release_sha256=initial_release_sha,wall_seconds=time.monotonic()-guard.started)
            write('AUDIT.json',result);return result
        except BaseException as error:
            try:write('FAILURE.json',dict(passed=False,complete=False,error=repr(error),preserve_attempt=True))
            except BaseException:pass
            raise

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--bank',required=True);parser.add_argument('--out',required=True);parser.add_argument('--review',required=True)
    result=execute(parser.parse_args());print(json.dumps(dict(passed=result['passed'],complete=result['complete'])))
