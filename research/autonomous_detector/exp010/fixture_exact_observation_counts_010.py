"""Invented conservation/stratum/missing-value and weighted-loss checks."""
import math
from exact_observation_counts_010 import compress,weighted_loss


def run(np):
    y=np.array([0,0,0,0,5,5,5],dtype=np.int64)
    x=np.array([[0],[-1],[0],[0],[7],[7],[7]],dtype=np.int64)
    eligible=np.array([0,1,2,0,0,0,0],dtype=np.int64)
    strata=np.array([0,0,0,0,1,1,2],dtype=np.int64)
    before=tuple(a.copy() for a in (y,x,eligible,strata))
    summary=compress(np,y,x,eligible,strata,width=8,parent_widths=(8,))
    assert summary.rows==7 and len(summary.keys)==5 and int(np.sum(summary.multiplicities))==7
    assert any(tuple(row)==(0,-1,1,0) for row in summary.keys)
    assert any(tuple(row)==(0,0,2,0) for row in summary.keys)
    assert sum(int(n) for row,n in zip(summary.keys,summary.multiplicities) if row[-1]==1)==2
    losses=[math.log(2+int(row[0])+int(row[-1])) for row in summary.keys]
    actual=weighted_loss(summary,losses)
    expected=math.fsum(math.log(2+int(code)+int(st)) for code,st in zip(y,strata))
    assert abs(actual['total_nll']-expected)<1e-13 and actual['active_bit_opportunities']==56
    assert actual['temporal_geometry_preserved'] is False
    replay=compress(np,y[::-1],x[::-1],eligible[::-1],strata[::-1],width=8,parent_widths=(8,))
    assert replay.sha256==summary.sha256
    assert all(np.array_equal(a,b) for a,b in zip((y,x,eligible,strata),before))
    assert not summary.keys.flags.writeable and not summary.multiplicities.flags.writeable
    def reject(fn):
        try:fn()
        except ValueError:return
        raise AssertionError('Expected rejected input')
    reject(lambda:compress(np,y.astype(float),x,eligible,strata,width=8,parent_widths=(8,)))
    reject(lambda:compress(np,y,x,eligible[:-1],strata,width=8,parent_widths=(8,)))
    reject(lambda:compress(np,y,x-2,eligible,strata,width=8,parent_widths=(8,)))
    reject(lambda:weighted_loss(summary,[float('nan')]*5))
    reject(lambda:weighted_loss(summary,[1.]*4))
    empty=compress(np,np.array([],dtype=np.int64),np.empty((0,0),dtype=np.int64),np.array([],dtype=np.int64),np.array([],dtype=np.int64),width=16,parent_widths=())
    assert weighted_loss(empty,[])['nll_per_active_bit'] is None
    return dict(passed=True,invented_only=True,rows=7,exact_keys=5,rejections=5,
                scope='Additive loss conservation only; no source completeness, route quality or temporal/window acceptance')
