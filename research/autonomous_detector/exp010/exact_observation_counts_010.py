"""Lossless additive-loss compression; never a temporal/window representation.

Owner supplies EVERY opportunity for one capture/head and authenticates source
rows, eligibility bits and strata. No selected-row substitution or quantization.
"""
from dataclasses import dataclass
import hashlib
import math


@dataclass(frozen=True)
class ExactCounts:
    keys: object
    multiplicities: object
    rows: int
    width: int
    parent_widths: tuple
    sha256: str


def compress(np, targets, parents, eligibility, strata, *, width, parent_widths):
    """Exact integer keys: target, <=2 parent codes, eligibility, stratum.

    Parent -1 explicitly means absent. A stale but present parent retains its
    code AND eligibility bits. Real zero is always distinct from absent -1.
    Eligibility/stratum encoding is frozen by owner; neither is inferred here.
    """
    if type(width) is not int or not 1<=width<=16 or type(parent_widths) is not tuple or len(parent_widths)>2 or any(type(w) is not int or not 1<=w<=16 for w in parent_widths):
        raise ValueError('Explicit unsigned native widths')
    arrays=tuple(np.asarray(x) for x in (targets,parents,eligibility,strata))
    y,x,e,s=arrays
    if any(v.dtype.kind not in 'iu' for v in arrays):raise ValueError('Exact integer inputs only')
    if y.ndim!=1 or x.shape!=(len(y),len(parent_widths)) or e.shape!=y.shape or s.shape!=y.shape:
        raise ValueError('One complete capture/head population and aligned columns')
    if not bool(np.all((y>=0)&(y<(1<<width)))):raise ValueError('Native target alphabet')
    for i,w in enumerate(parent_widths):
        if not bool(np.all((x[:,i]>=-1)&(x[:,i]<(1<<w)))):raise ValueError('Native parent alphabet or absent -1')
    if not bool(np.all((e>=0)&(e<1<<32))) or not bool(np.all((s>=0)&(s<1<<32))):
        raise ValueError('Exact bounded eligibility and stratum codes')
    matrix=np.column_stack((y,x,e,s)).astype(np.int64,copy=False)
    keys,counts=np.unique(matrix,axis=0,return_counts=True)
    keys=np.ascontiguousarray(keys,dtype='<i8');counts=np.ascontiguousarray(counts,dtype='<i8')
    if int(np.sum(counts,dtype=np.int64))!=len(y):raise ValueError('Opportunity conservation failed')
    h=hashlib.sha256();h.update(bytes((width,len(parent_widths),*parent_widths)))
    h.update(keys.tobytes());h.update(counts.tobytes())
    keys.flags.writeable=False;counts.flags.writeable=False
    return ExactCounts(keys,counts,len(y),width,parent_widths,h.hexdigest())


def weighted_loss(summary, losses):
    """Canonical sorted-key F64 weighted reduction; no sequential-bitexact claim.

    Each supplied loss must include the same fallback and support rules as the
    uncompressed stream. Window positions and warning occupancy cannot be
    recovered from these counts and must be evaluated on original source order.
    """
    if len(losses)!=len(summary.multiplicities):raise ValueError('One loss per exact key')
    values=tuple(float(x) for x in losses)
    if any(not math.isfinite(x) or x<0 for x in values):raise ValueError('Finite nonnegative NLLs')
    total=math.fsum(x*int(n) for x,n in zip(values,summary.multiplicities))
    if not math.isfinite(total):raise ValueError('Finite weighted loss required')
    return dict(total_nll=total,opportunities=summary.rows,active_bit_opportunities=summary.rows*summary.width,
                nll_per_active_bit=(total/(summary.rows*summary.width) if summary.rows else None),
                exact_unique_keys=len(values),population_sha256=summary.sha256,
                temporal_geometry_preserved=False)
