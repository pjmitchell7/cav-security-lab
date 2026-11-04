"""Read-only RAM causal indexing, equivalent to source-order codec lookup.

No source I/O, labels, training or role certification. NumPy is injected. Parent
coordinates remain raw integers; extraction is NOT permission to use target bits.
"""
from dataclasses import dataclass
from types import MappingProxyType
from coordinate_raw_stream_010 import RAW_DTYPE
from wire_coordinate_context_010 import active_fields,PARTITIONS,_vocabulary


def need(ok,message):
    if not ok:raise ValueError(message)


@dataclass(frozen=True)
class CausalIndex:
    raw:object
    times:object
    epochs:object
    rows_by_query:object
    vocabulary:tuple
    capture:str
    unknown_rows:int


def build_index(np,raw,vocabulary,*,capture,check=lambda:None):
    need(isinstance(raw,np.ndarray) and raw.ndim==1 and raw.dtype==np.dtype(RAW_DTYPE)
         and 0<len(raw)<1<<31 and not raw.flags.writeable,'Exact readonly original structured raw array')
    need(type(capture) is str and bool(capture),'Explicit capture identity')
    vocabulary=_vocabulary(vocabulary);times=np.ascontiguousarray(raw['timestamp'],dtype=np.float64)
    epochs=np.empty(len(raw),dtype=np.int32);offset=0
    for start in range(0,len(raw),262144):
        check();end=min(start+262144,len(raw));t=times[start:end]
        need(bool(np.all(np.isfinite(t))) and bool(np.all(raw['dlc'][start:end]<=8))
             and bool(np.all(raw['can_id'][start:end]<=0x1fffffff)),'Finite valid classic raw frames')
        before=times[start-1:end-1] if start else np.concatenate((times[:1],times[:end-1]))
        delta=t-before;need(bool(np.all(delta>=0)),'Nondecreasing original timestamps')
        epoch=np.cumsum(delta>1.,dtype=np.int32)+offset;epochs[start:end]=epoch
        offset=int(epoch[-1])
    check();order=np.argsort(raw['can_id'],kind='stable');ids=raw['can_id'][order]
    by={};known=0
    for query in vocabulary:
        check();left=int(np.searchsorted(ids,query,side='left'));right=int(np.searchsorted(ids,query,side='right'))
        rows=np.ascontiguousarray(order[left:right],dtype=np.int32);rows.flags.writeable=False
        by[query]=rows;known+=len(rows)
    times.flags.writeable=False;epochs.flags.writeable=False;check()
    return CausalIndex(raw,times,epochs,MappingProxyType(by),vocabulary,capture,len(raw)-known)


def coordinate_values(np,index,target_query,target_rows,field,partition):
    """<=65536 target rows; same-query means CURRENT frame, never own history.

    Flags:1 unknown query,2 missing latest,4 reset across bus gap,8 stale,
    16 absent/different-DLC coordinate. Multiple flags retain exact cause strata.
    Present stale values may be decoded but usable=False; missing is -1, never0.
    Owner masks the entire target/alias block before selecting model parents.
    """
    need(isinstance(index,CausalIndex) and partition in PARTITIONS,'Declared index/partition')
    need(type(target_query) is int and 0<=target_query<=0x1fffffff,'Exact target CAN ID')
    need(not field.signed and field.kind!='uncertain'
         and (field.query in index.vocabulary or field.query==target_query),'Known external fixed coordinate')
    allowed=tuple(d for d in range(9) if any(f.key==field.key and f.bits==field.bits
                                          for f in active_fields(field.query,partition,d)))
    need(bool(allowed),'Coordinate belongs to fixed wire class')
    rows0=np.asarray(target_rows)
    need(rows0.ndim==1 and rows0.dtype.kind in 'iu' and len(rows0)<=65536
         and bool(np.all(rows0<len(index.raw))),'Bounded exact original target row vector')
    need(bool(np.all(rows0>=0)),'Nonnegative target rows')
    rows=np.array(rows0,dtype=np.int64,copy=True)
    need(bool(np.all(index.raw['can_id'][rows]==target_query))
         and (len(rows)<2 or bool(np.all(rows[1:]>rows[:-1]))),'Unique ordered rows of this query')
    flags=np.zeros(len(rows),dtype=np.uint16)
    if target_query not in index.vocabulary:flags|=1
    if field.query==target_query:refs=rows.copy()
    else:
        history=index.rows_by_query[field.query];positions=np.searchsorted(history,rows,side='left')-1
        refs=np.full(len(rows),-1,dtype=np.int64);present=positions>=0
        refs[present]=history[positions[present]];flags[~present]|=2
    safe=np.maximum(refs,0);present=refs>=0
    same_epoch=index.epochs[safe]==index.epochs[rows]
    reset=present&~same_epoch;flags[reset]|=4;refs[reset]=-1
    present=refs>=0;safe=np.maximum(refs,0)
    age=index.times[rows]-index.times[safe]
    flags[present&(age>1.)]|=8
    dlc=index.raw['dlc'][safe];coordinate_present=present&np.isin(dlc,allowed)
    flags[present&~coordinate_present]|=16
    values=np.full(len(rows),-1,dtype=np.int64);chosen=np.flatnonzero(coordinate_present)
    codes=np.zeros(len(chosen),dtype=np.int64)
    for significance,bit in enumerate(field.bits):
        byte=index.raw['payload'][safe[chosen],bit//8].astype(np.int64)
        codes|=((byte>>(bit%8))&1)<<significance
    values[chosen]=codes;usable=flags==0
    for array in (values,refs,flags,usable):array.flags.writeable=False
    return dict(values=values,latest_rows=refs,flags=flags,usable=usable,
                capture=index.capture,scope='Raw causal coordinate extraction only; no domain/role/model evidence')
