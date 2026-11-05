"""Lossless four-context additive-loss grouping; no source or numerical I/O.

The caller authenticates every source opportunity and descriptive stratum.
Grouped records cannot substitute for source order in a detector evaluation.
"""
from dataclasses import dataclass
import hashlib
import math
import struct

ARMS=('reference','null_native','single_native','pair_native','pair_bits')
GROUPS=('full','cold_output_code','input_range_shift','joint_input_code_novel','prediction_unavailable')
MAX_ROWS=283402

def need(ok,message):
    if not ok:raise ValueError(message)

@dataclass(frozen=True)
class Grouped17:
    keys:object
    multiplicities:object
    rows:int
    width:int
    parent_widths:tuple
    source_rows_sha256:str
    sha256:str

def _identity(value):
    need(type(value)is str and len(value)==64 and all(c in '0123456789abcdef' for c in value),'Explicit caller-authenticated source-row SHA256')

def _digest(keys,counts,rows,width,parent_widths,source_sha):
    h=hashlib.sha256(b'can017-common-context-group-v2\0')
    h.update(bytes((width,len(parent_widths),*parent_widths)))
    h.update(struct.pack('<Q',rows));h.update(bytes.fromhex(source_sha))
    if len(keys):h.update(memoryview(keys).cast('B'));h.update(memoryview(counts).cast('B'))
    return h.hexdigest()

def validate(np,group):
    need(type(group)is Grouped17 and type(group.rows)is int and 0<=group.rows<=MAX_ROWS,'Bounded complete head opportunities')
    need(group.width in (8,16) and type(group.parent_widths)is tuple and len(group.parent_widths)<=4 and all(w in (8,16) for w in group.parent_widths),'Exact byte/word and zero-to-four context widths')
    _identity(group.source_rows_sha256);k=len(group.parent_widths);keys=group.keys;counts=group.multiplicities
    need(isinstance(keys,np.ndarray) and keys.ndim==2 and keys.shape[1]==k+3 and keys.dtype==np.dtype('<i8') and keys.flags.c_contiguous and not keys.flags.writeable,'Immutable exact grouped integer keys')
    need(isinstance(counts,np.ndarray) and counts.shape==(len(keys),) and counts.dtype==np.dtype('<i8') and counts.flags.c_contiguous and not counts.flags.writeable and np.all(counts>0),'Positive immutable multiplicities')
    # rows<=283402 and both bounds imply sum<=rows**2<2**63. This also
    # protects independently decoded groups, not just np.unique output.
    need(len(keys)<=group.rows and np.all(counts<=group.rows),'Count/key bounds before any fixed-width accumulation')
    need(int(np.sum(counts,dtype=np.int64))==group.rows,'Exact source opportunity conservation')
    if len(keys)>1:
        different=keys[1:]!=keys[:-1];first=np.argmax(different,axis=1);indices=np.arange(len(keys)-1)
        need(np.all(np.any(different,axis=1)) and np.all(keys[1:][indices,first]>keys[:-1][indices,first]),'Strict canonical unique lexicographic key order')
    need(np.all((keys[:,0]>=0)&(keys[:,0]<(1<<group.width))),'Complete target code alphabet')
    for j,w in enumerate(group.parent_widths):
        need(np.all((keys[:,1+j]>=-1)&(keys[:,1+j]<(1<<w))),'Exact context code or absent -1')
    eligibility=keys[:,-2];novelty=keys[:,-1]
    need(np.all((eligibility>=0)&(eligibility<(1<<(6*k)))) and np.all((novelty>=0)&(novelty<8)),'Declared all-context usability/flags and three descriptive novelty bits')
    for j in range(k):
        usable=((eligibility>>j)&1)!=0;flags=(eligibility>>(k+5*j))&31
        need(np.all(usable==(flags==0)) and np.all(~usable|(keys[:,1+j]>=0)),'Usable iff causal flags zero; a missing coordinate cannot be usable')
    need(group.sha256==_digest(keys,counts,group.rows,group.width,group.parent_widths,group.source_rows_sha256),'Immutable exact population identity')
    return group

def compress(np,targets,contexts,eligibility,novelty,*,width,parent_widths,source_rows_sha256):
    """Keys: target, ALL shortlisted inputs, causal flags, descriptive strata.

    For K inputs, bits0..K-1 record usability and the following K*5 bits
    record each coordinate's original five causal-reason flags. Novelty bits
    0/1/2 mean cold output/input-range shift/joint selected-pair novelty.
    These bits are caller-supplied descriptions, never prediction eligibility.
    """
    need(type(width)is int and width in (8,16) and type(parent_widths)is tuple and len(parent_widths)<=4 and all(type(w)is int and w in (8,16) for w in parent_widths),'Explicit complete alphabet and bounded shortlist')
    _identity(source_rows_sha256);y,x,e,s=tuple(np.asarray(v) for v in (targets,contexts,eligibility,novelty));k=len(parent_widths)
    need(all(a.dtype.kind in 'iu' for a in (y,x,e,s)) and y.ndim==1 and len(y)<=MAX_ROWS and x.shape==(len(y),k) and e.shape==s.shape==y.shape,'Exact aligned full head arrays, no floats or sampling')
    need(np.all((y>=0)&(y<(1<<width))) and np.all((e>=0)&(e<(1<<(6*k)))) and np.all((s>=0)&(s<8)),'Codes/flags bounded before integer casting')
    for j,w in enumerate(parent_widths):need(np.all((x[:,j]>=-1)&(x[:,j]<(1<<w))),'Context codes bounded before cast')
    matrix=np.column_stack((y,x,e,s)).astype('<i8',copy=False)
    keys,counts=np.unique(matrix,axis=0,return_counts=True)
    # Bytes backing makes read-only status irreversible by a flag toggle.
    frozen_keys=np.frombuffer(np.ascontiguousarray(keys,dtype='<i8').tobytes(),dtype='<i8').reshape(-1,k+3)
    frozen_counts=np.frombuffer(np.ascontiguousarray(counts,dtype='<i8').tobytes(),dtype='<i8')
    digest=_digest(frozen_keys,frozen_counts,len(y),width,parent_widths,source_rows_sha256)
    del matrix,keys,counts
    return validate(np,Grouped17(frozen_keys,frozen_counts,len(y),width,parent_widths,source_rows_sha256,digest))

def reduce(np,group,score,*,batch_rows=8192,check=lambda:None):
    """Score every unique tuple once, conserve every original multiplicity.

    score(targets, ALL-shortlist codes, common_complete) returns five arrays
    under losses, prediction_available and unavailable_reason0..3. It must
    propagate unexpected PMF errors. This reducer never catches them or
    repairs an outcome. The caller supplies fitted models and proper PMFs.
    """
    validate(np,group);need(callable(score) and callable(check) and type(batch_rows)is int and 1<=batch_rows<=8192,'Bounded caller-owned scorer/guard')
    keys=group.keys;weights=group.multiplicities;k=len(group.parent_widths);n=len(keys)
    losses={arm:np.empty(n,dtype=np.float64) for arm in ARMS};available=np.empty(n,dtype=np.bool_);reasons=np.empty(n,dtype=np.uint8)
    for start in range(0,n,batch_rows):
        check();end=min(n,start+batch_rows);part=keys[start:end]
        complete=(part[:,-2]&((1<<k)-1))==((1<<k)-1)
        result=score(part[:,0],part[:,1:1+k],complete)
        need(type(result)is dict and set(result['losses'])==set(ARMS),'All five arms at identical tuples')
        a=np.asarray(result['prediction_available']);r=np.asarray(result['unavailable_reason'])
        need(a.dtype==np.dtype('bool') and a.shape==(end-start,) and r.dtype==np.dtype('uint8') and r.shape==a.shape and np.all(r<=3),'Exact availability/reason vectors')
        need(np.all(a==(r==0)) and np.all(~a|complete),'No prediction may ignore a missing non-pair shortlist input')
        for arm in ARMS:
            value=np.asarray(result['losses'][arm]);need(value.dtype==np.dtype('float64') and value.shape==a.shape and np.all(np.isfinite(value)&(value>=0)),'Finite complete F64 proper-score losses')
            losses[arm][start:end]=value
        for arm in ARMS[1:]:need(np.array_equal(losses[arm][start:end][~a],losses['reference'][start:end][~a]),'Every unavailable outcome receives EXACT common reference in every arm')
        available[start:end]=a;reasons[start:end]=r
    reports={}
    for name,mask in (
        ('full',np.ones(n,dtype=np.bool_)),('cold_output_code',(keys[:,-1]&1)!=0),
        ('input_range_shift',(keys[:,-1]&2)!=0),('joint_input_code_novel',(keys[:,-1]&4)!=0),
        ('prediction_unavailable',~available)):
        check();indices=np.flatnonzero(mask);count=sum(int(weights[i]) for i in indices)
        total={arm:math.fsum(float(losses[arm][i])*int(weights[i]) for i in indices) for arm in ARMS}
        need(all(math.isfinite(v) and v>=0 for v in total.values()),'Finite all-population loss totals')
        used=sum(int(weights[i]) for i in indices if bool(available[i]));unavailable={str(r):sum(int(weights[i]) for i in indices if int(reasons[i])==r) for r in (1,2,3)}
        need(used+sum(unavailable.values())==count,'Every opportunity has one availability outcome')
        reports[name]=dict(opportunities=count,active_bits=count*group.width,prediction_available=used,unavailable_by_reason=unavailable,total_nll=total,
            nll_per_active_bit={arm:v/(count*group.width) if count else None for arm,v in total.items()})
    validate(np,group);need(reports['full']['opportunities']==group.rows,'Every original opportunity retained')
    return dict(groups=reports,population_sha256=group.sha256,source_rows_sha256=group.source_rows_sha256,rows=group.rows,unique_keys=n,
        context_count=k,temporal_geometry_preserved=False,operational_evidence_certified=False,healthy_relabel=False)
