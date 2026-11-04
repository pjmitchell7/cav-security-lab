"""EXP010 fixed wire coordinates and causal source interface; no data I/O/fit.

BYTE/WORD_LE/WORD_BE are unsigned observational coordinates, NOT physical fields.
Only this module's raw/cache adapters construct authenticated snapshot candidates;
future owners must additionally close source paths, hashes, inventories and roles.
"""
from dataclasses import dataclass
from types import MappingProxyType
import math
from joint_field_residual_010_v3 import FieldSpec,Observation,MechanicsError,need,validate_partition

PARTITIONS=('BYTE','WORD_LE','WORD_BE')

def _int(x,low,high,label):
    need(type(x) is int and low<=x<=high,label);return x

def _vocabulary(vocabulary):
    result=tuple(vocabulary)
    need(result==tuple(sorted(set(result))) and all(type(q) is int and 0<=q<=0x1fffffff for q in result),'Sorted unique classic ID vocabulary')
    return result

def partition_fields(query,partition,dlc):
    """Complete64bit partition, odd final word byte a separate8bit coordinate.

    Inactive bits are explicitly uncertain fragments, never zero-valued inputs.
    Native block identity includes class/start/width and survives batch splits.
    """
    _int(query,0,0x1fffffff,'Classic ID');_int(dlc,0,8,'Classic DLC');need(partition in PARTITIONS,'Exactly one fixed global coordinate class')
    fields=[]
    if partition=='BYTE':
        for byte in range(8):fields.append(FieldSpec(query,f'BYTE:{byte}:8',tuple(range(8*byte,8*byte+8)),kind='continuous' if byte<dlc else 'uncertain'))
    else:
        for byte in range(0,8,2):
            if byte+1<dlc:
                order=(byte,byte+1) if partition=='WORD_LE' else (byte+1,byte)
                bits=tuple(bit for b in order for bit in range(8*b,8*b+8))
                fields.append(FieldSpec(query,f'{partition}:{byte}:16',bits))
            elif byte<dlc:
                fields.append(FieldSpec(query,f'{partition}:{byte}:8',tuple(range(8*byte,8*byte+8))))
                fields.append(FieldSpec(query,f'ABSENT:{partition}:{byte+1}:8',tuple(range(8*(byte+1),8*(byte+2))),kind='uncertain'))
            else:fields.append(FieldSpec(query,f'ABSENT:{partition}:{byte}:16',tuple(range(8*byte,8*byte+16)),kind='uncertain'))
    return validate_partition(query,tuple(fields))

def active_fields(query,partition,dlc):return tuple(f for f in partition_fields(query,partition,dlc) if f.kind!='uncertain')

@dataclass(frozen=True)
class WireFrame:
    capture:str
    source_row:int
    timestamp:float
    query:int
    dlc:int
    payload:tuple
    def __post_init__(self):
        need(type(self.capture) is str and bool(self.capture),'Explicit capture identity')
        _int(self.source_row,0,2**63-1,'Nonnegative exact source ordinal');_int(self.query,0,0x1fffffff,'Classic CAN ID');_int(self.dlc,0,8,'Classic DLC')
        need(type(self.timestamp) in (int,float) and math.isfinite(self.timestamp),'Finite source timestamp')
        need(type(self.payload) is tuple and len(self.payload)==8 and all(type(v) is int and 0<=v<=255 for v in self.payload),'Immutable padded eight-byte wire payload')
    @classmethod
    def from_mapping(cls,capture,row):
        # Labels, lag arrays, model scores and any extra keys are never inspected.
        return cls(capture,row['source_row'],row['timestamp'],row['can_id'],row['dlc'],tuple(row['payload']))

@dataclass(frozen=True)
class Snapshot:
    current:WireFrame
    latest:object
    vocabulary:tuple
    def __post_init__(self):
        need(isinstance(self.latest,MappingProxyType) and self.current.query not in self.latest,'Own-query history physically absent from immutable view')
    @property
    def known(self):return self.current.query in self.vocabulary
    def encoded_current(self,partition):
        fields=active_fields(self.current.query,partition,self.current.dlc)
        values=tuple((field,field.extract(self.current.payload,self.current.dlc)) for field in fields)
        need(sum(field.mask for field,_ in values)==(1<<(8*self.current.dlc))-1,'All actual current bits exactly once')
        return dict(values=values,known=self.known,active_bit_count=8*self.current.dlc,warning=(not self.known or self.current.dlc==0),reasons=(() if self.known else ('UNKNOWN_QUERY',))+(('NO_CURRENT_BITS',) if self.current.dlc==0 else ()))
    def parent_context(self,partition,target,aliases=()):return ParentContext(self,partition,target,aliases)

class ParentContext:
    """Lazy at-most-two-parent extraction; no848-feature per-frame materialization."""
    def __init__(self,snapshot,partition,target,aliases=()):
        self.snapshot=snapshot;self.partition=partition;self.target=target
        need(partition in PARTITIONS and target.query==snapshot.current.query,'Same selected class/current query target')
        self._require_coordinate(target,snapshot.current)
        self.blocked={}
        for field in (target,)+tuple(aliases):self.blocked[field.query]=self.blocked.get(field.query,0)|field.mask
    def _require_coordinate(self,field,frame):
        need(not field.signed and field.kind!='uncertain' and any(field.key==f.key and field.bits==f.bits for f in active_fields(frame.query,self.partition,frame.dlc)),'Exact active unsigned fixed coordinate, including odd-DLC width')
    def observations(self,parents,max_age=1.):
        need(type(parents) is tuple and len(parents)<=2 and len({f.key for f in parents})==len(parents),'At most two distinct required parent coordinates')
        need(type(max_age) in (int,float) and math.isfinite(max_age) and 0<max_age<=1.,'At most one source-second context')
        current=self.snapshot.current;observations={};reasons={}
        if not self.snapshot.known:return dict(observations={},reasons={f.key:'UNKNOWN_QUERY' for f in parents},complete=False)
        for field in parents:
            if field.mask&self.blocked.get(field.query,0):reasons[field.key]='TARGET_OR_ALIAS_MASKED';continue
            if field.query==current.query:frame=current
            else:frame=self.snapshot.latest.get(field.query)
            if frame is None:reasons[field.key]='MISSING_EXTERNAL_CONTEXT';continue
            if frame.capture!=current.capture or (field.query!=current.query and frame.source_row>=current.source_row) or frame.timestamp>current.timestamp:
                reasons[field.key]='NONCAUSAL_OR_CROSS_CAPTURE';continue
            if current.timestamp-frame.timestamp>max_age:reasons[field.key]='STALE_EXTERNAL_CONTEXT';continue
            try:self._require_coordinate(field,frame)
            except MechanicsError:reasons[field.key]='ABSENT_OR_DIFFERENT_DLC_COORDINATE';continue
            observations[field.key]=Observation(frame.payload,frame.dlc,frame.source_row,frame.timestamp,frame.capture)
        return dict(observations=observations,reasons=reasons,complete=len(observations)==len(parents))

class CaptureContext:
    def __init__(self,vocabulary,capture):
        self.vocabulary=_vocabulary(vocabulary);need(type(capture) is str and bool(capture),'Explicit capture identity')
        self.capture=capture;self.next_row=0;self.last_bus=None;self._latest={};self.unknown_frames=0
    def observe(self,frame):
        need(isinstance(frame,WireFrame) and frame.capture==self.capture and frame.source_row==self.next_row,'One capture, contiguous original raw ordinals')
        need(self.last_bus is None or frame.timestamp>=self.last_bus,'Nondecreasing original source times')
        if self.last_bus is not None and frame.timestamp-self.last_bus>1.:self._latest.clear()
        # C-level dict copy, then remove own query: no Python loop over106IDs.
        external=self._latest.copy();external.pop(frame.query,None)
        snapshot=Snapshot(frame,MappingProxyType(external),self.vocabulary)
        if frame.query in self.vocabulary:self._latest[frame.query]=frame
        else:self.unknown_frames+=1
        self.last_bus=frame.timestamp;self.next_row+=1
        return snapshot
    def consume(self,rows):
        need(len(rows)<=512,'Bounded raw source batch<=512; empty accepted')
        return tuple(self.observe(row) for row in rows)

def snapshot_from_cache(item,vocabulary,source_times,capture,capture_code):
    """Python view of one hash-authenticated accepted0082750B selected record.

    Future owner converts fixed typed scalar values to Python without changing
    them. Uses current row and latest external slot0; slot1 and any ownlag extras
    are not predictors. References index the SAME capture's immutable F64 vector.
    This helper does not authenticate files/selection identities or read data.
    """
    vocabulary=_vocabulary(vocabulary);need(len(vocabulary)==106,'Accepted008 complete106-ID vocabulary')
    _int(capture_code,0,6,'Original fit capture code');need(item['capture_code']==capture_code and type(item['capture_code']) is int,'Selected record capture identity')
    code=_int(item['query_code'],0,105,'Selected query code');row=_int(item['source_row'],0,len(source_times)-1,'Selected original source ordinal')
    current=WireFrame(capture,row,source_times[row],vocabulary[code],item['dlc'],tuple(item['payload']))
    queries=vocabulary[:code]+vocabulary[code+1:]
    need(len(item['external_ref'])==len(item['external_dlc'])==len(item['external_payload'])==105,'Physical own-query slot absent: exactly105 externalIDs')
    latest={}
    for index,query in enumerate(queries):
        refs=item['external_ref'][index];dlcs=item['external_dlc'][index];payloads=item['external_payload'][index]
        need(len(refs)==len(dlcs)==len(payloads)==2,'Accepted two-slot cache shape; latest only consumed')
        ref=refs[0];_int(ref,-1,row-1,'Strict original-source-past latest reference')
        if ref<0:continue
        frame=WireFrame(capture,ref,source_times[ref],query,dlcs[0],tuple(payloads[0]))
        need(frame.timestamp<=current.timestamp,'Nonfuture same-capture precise reference time')
        latest[query]=frame
    return Snapshot(current,MappingProxyType(latest),vocabulary)
