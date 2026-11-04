"""Invented exhaustive ties and scalar-tail-count differential checks."""
from exact_benign_reference_010 import build_sorted,score
from exact_reference_batch_010 import score_batch


def run(np):
    values=np.array([0.,1.,1.,2.,8.]*30,dtype=np.float64)
    ref=build_sorted(np,values,np.ones(len(values),dtype=np.bool_))
    query=np.array([-1.,0.,.5,1.,1.0000000000000002,2.,9.,np.nan,np.inf],dtype=np.float64)
    qualified=np.array([True]*7+[False,True]);stale=np.array([False]*6+[True,False,False])
    before=(query.copy(),qualified.copy(),stale.copy(),ref.data)
    result=score_batch(np,ref,query,qualified,stale=stale)
    matched=0
    for i,value in enumerate(query):
        scalar=score(ref,float(value),qualified=bool(qualified[i]),stale=bool(stale[i]))
        assert bool(result['evidence'][i])==scalar['evidence']
        if scalar['evidence']:
            assert int(result['tail_count'][i])==scalar['tail_count']
            assert abs(float(result['score'][i])-scalar['score'])<2e-15
            matched+=1
        else:assert np.isnan(result['score'][i]) and result['tail_count'][i]==-1
    assert all(np.array_equal(a,b,equal_nan=True) for a,b in zip((query,qualified,stale),before[:3])) and ref.data==before[3]
    for count in (63,64):
        r=build_sorted(np,np.ones(count,dtype=np.float64),np.ones(count,dtype=np.bool_))
        got=score_batch(np,r,np.array([0.,1.,2.]),np.ones(3,dtype=np.bool_))
        assert bool(np.all(got['evidence']))==(count==64)
        if count==64:assert tuple(got['tail_count'])==(64,64,0)
    missing=score_batch(np,None,query,qualified)
    assert not bool(np.any(missing['evidence'])) and bool(np.all(np.isnan(missing['score'])))
    def reject(fn):
        try:fn()
        except ValueError:return
        raise AssertionError('Expected invalid reference-batch input')
    reject(lambda:score_batch(np,ref,query.astype(np.float32),qualified))
    reject(lambda:score_batch(np,ref,query,qualified[:-1]))
    reject(lambda:score_batch(np,ref,np.zeros(8193,dtype=np.float64),np.ones(8193,dtype=np.bool_)))
    return dict(passed=True,invented_only=True,scalar_tail_count_matches=matched,
                tie_boundary_counts=(63,64),rejections=3,
                scope='Exact empirical count arithmetic; not source completeness, model quality or scalar-log bitwise equivalence')
