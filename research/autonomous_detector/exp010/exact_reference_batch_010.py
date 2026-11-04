"""Bounded exact empirical upper-tail counts; injected NumPy, no data I/O.

Prospective vector F64 log arithmetic is authoritative when used consistently
through reference/cut/validation. No bitwise scalar-libm equivalence is claimed.
"""
from exact_benign_reference_010 import SortedF64


def score_batch(np,reference,nll,qualified,*,stale=False):
    values=np.asarray(nll);mask=np.asarray(qualified)
    if values.ndim!=1 or values.dtype!=np.dtype('float64') or len(values)>8192:
        raise ValueError('Bounded <=8192 exact one-dimensional F64 current NLLs')
    if mask.shape!=values.shape or mask.dtype!=np.dtype('bool'):
        raise ValueError('Explicit same-population boolean qualification')
    if type(stale) is bool:old=np.full(values.shape,stale,dtype=np.bool_)
    else:
        old=np.asarray(stale)
        if old.shape!=values.shape or old.dtype!=np.dtype('bool'):
            raise ValueError('Same-population boolean stale mask')
    #0evidence,1unqualified,2stale,3missingreference,4fewer64,5nonfinite.
    reasons=np.ones(values.shape,dtype=np.uint8);reasons[mask&old]=2
    active=mask&~old;answer=np.full(values.shape,np.nan,dtype=np.float64)
    counts=np.full(values.shape,-1,dtype=np.int64)
    if not isinstance(reference,SortedF64):reasons[active]=3
    elif reference.count<64:reasons[active]=4
    else:
        reasons[active]=5;active=active&np.isfinite(values)
        stored=np.frombuffer(reference.data,dtype='<f8')
        positions=np.searchsorted(stored,values[active],side='left')
        tail=reference.count-positions;counts[active]=tail
        answer[active]=-np.log((1.+tail)/(reference.count+1.))
        reasons[active]=0
    return dict(score=answer,evidence=reasons==0,reason=reasons,tail_count=counts,
                reference_count=reference.count if isinstance(reference,SortedF64) else None,
                reference_sha256=reference.sha256 if isinstance(reference,SortedF64) else None,
                scope='Exact reference counts only; external head/context/role qualification required')
