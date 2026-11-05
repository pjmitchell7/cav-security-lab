"""Invented scalar oracle for exact four-context grouping, not a detector test."""
from dataclasses import replace
import hashlib
import math
from protected_grouping_017_v2 import ARMS,GROUPS,Grouped17,_digest,compress,reduce,validate

def run(np):
    # Pair inputs0/1, single input2, and mandatory unused context3.
    x=np.array([[1,2,3,4],[1,2,3,4],[2,1,4,3],[1,2,3,-1],
                [0,0,0,0],[0,0,0,0],[3,2,1,4],[2,3,4,1],[1,2,3,9]],dtype=np.int64)
    y=np.array([0,0,1,0,2,2,3,4,0],dtype=np.int64)
    e=np.full(9,15,dtype=np.int64);e[3]=7|(2<<(4+15));e[8]=7|(8<<(4+15))
    s=np.array([0,0,1,2,3,3,4,5,6],dtype=np.int64)
    identity=hashlib.sha256(b'invented-source-rows-0-through-8').hexdigest()
    group=compress(np,y,x,e,s,width=8,parent_widths=(8,8,8,8),source_rows_sha256=identity)
    assert group.rows==9 and len(group.keys)==7 and int(group.multiplicities.sum())==9
    assert not group.keys.flags.writeable and not group.multiplicities.flags.writeable
    try:group.keys.flags.writeable=True
    except ValueError:pass
    else:raise AssertionError('Immutable backing can be toggled')
    def scalar(value,codes,complete):
        reference=8*math.log(2.)
        if not complete:return dict.fromkeys(ARMS,reference)
        # Each Q is a proper Bernoulli on the low bit times7 uniform bits.
        probabilities=(.5,.75 if codes[2]&1 else .25,.75 if (codes[0]+codes[1])&1 else .25,.625)
        out={'reference':reference}
        for arm,p1 in zip(ARMS[1:],probabilities):
            q=(p1 if value&1 else 1-p1)/128.
            out[arm]=-math.log(.5*q+.5/256.)
        return out
    def scorer(targets,codes,complete):
        losses={a:np.empty(len(targets),dtype=np.float64) for a in ARMS}
        for i,value in enumerate(targets):
            result=scalar(int(value),codes[i],bool(complete[i]))
            for a in ARMS:losses[a][i]=result[a]
        return dict(losses=losses,prediction_available=complete.copy(),unavailable_reason=np.where(complete,0,2).astype(np.uint8))
    expected={}
    flags=(np.ones(9,dtype=np.bool_),s&1!=0,s&2!=0,s&4!=0,e&15!=15)
    for name,mask in zip(GROUPS,flags):
        rows=[i for i in range(9) if bool(mask[i])]
        expected[name]={a:math.fsum(scalar(int(y[i]),x[i],bool((int(e[i])&15)==15))[a] for i in rows) for a in ARMS}
    checks=0
    for batch in (1,3,8192):
        result=reduce(np,group,scorer,batch_rows=batch)
        for name,mask in zip(GROUPS,flags):
            report=result['groups'][name];count=int(mask.sum())
            assert report['opportunities']==count and report['active_bits']==8*count
            for arm in ARMS:
                value=report['total_nll'][arm];truth=expected[name][arm]
                assert abs(value-truth)<=math.ulp(truth) if truth else value==0
                checks+=1
        assert result['groups']['prediction_unavailable']['opportunities']==2
        assert result['groups']['full']['prediction_available']==7
    empty=compress(np,np.empty(0,dtype=np.int64),np.empty((0,0),dtype=np.int64),np.empty(0,dtype=np.int64),np.empty(0,dtype=np.int64),width=16,parent_widths=(),source_rows_sha256=hashlib.sha256(b'empty').hexdigest())
    z=reduce(np,empty,lambda *args:(_ for _ in ()).throw(AssertionError('Empty scorer called')))
    assert all(v['opportunities']==0 and all(n is None for n in v['nll_per_active_bit'].values()) for v in z['groups'].values())
    rejected=0
    def reject(call):
        nonlocal rejected
        try:call()
        except ValueError:rejected+=1
        else:raise AssertionError('Expected malformed population/scorer rejection')
    reject(lambda:compress(np,y,x,e.astype(np.float64),s,width=8,parent_widths=(8,8,8,8),source_rows_sha256=identity))
    bad=e.copy();bad[3]=15
    reject(lambda:compress(np,y,x,bad,s,width=8,parent_widths=(8,8,8,8),source_rows_sha256=identity))
    reject(lambda:validate(np,replace(group,rows=10)))
    reject(lambda:validate(np,replace(group,sha256='0'*64)))
    # A self-consistent forged digest must not make an int64 modular sum9
    # authenticate three huge counts. The original compress path never makes
    # these values; this exercises the independently decoded-group boundary.
    huge=np.frombuffer(np.array([2**63-1,2**63-1,11],dtype='<i8').tobytes(),dtype='<i8')
    first=group.keys[:3]
    forged=Grouped17(first,huge,9,8,(8,8,8,8),identity,_digest(first,huge,9,8,(8,8,8,8),identity))
    reject(lambda:validate(np,forged))
    def bypass(targets,codes,complete):
        result=scorer(targets,codes,complete);result['prediction_available'][:]=True;result['unavailable_reason'][:]=0;return result
    reject(lambda:reduce(np,group,bypass))
    def altered_reference(targets,codes,complete):
        result=scorer(targets,codes,complete);result['losses']['pair_native'][~complete]+=1.;return result
    reject(lambda:reduce(np,group,altered_reference))
    def broken_pmf(*args):raise ValueError('invented unexpected PMF evaluation failure')
    reject(lambda:reduce(np,group,broken_pmf))
    return dict(passed=True,invented_rows=9,unique_keys=7,context_count=4,single_outside_pair=True,missing_or_stale_nonpair_retained=True,
        scalar_weighted_loss_checks=checks,batch_plans=3,empty_16bit_population_retained=True,malformed_cases_rejected=rejected,forged_multiplicity_overflow_rejected=True,actual_data_or_model_read=False)
