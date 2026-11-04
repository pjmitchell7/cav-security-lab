"""Additional source-chunk boundary and stale-only causal index regression."""
from coordinate_causal_index_010 import build_index,coordinate_values
from coordinate_raw_stream_010 import RAW_DTYPE
from wire_coordinate_context_010 import active_fields
from fixture_coordinate_causal_index_010 import run as small_differential


def run(np):
    small=small_differential(np)
    n=262150;raw=np.zeros(n,dtype=np.dtype(RAW_DTYPE))
    raw['timestamp']=np.arange(n,dtype=np.float64)/1024.
    raw['timestamp'][262144:]+=2.
    raw['can_id']=256;raw['can_id'][[0,262142,262145]]=257
    raw['dlc']=1;raw['payload'][:,0]=np.arange(n,dtype=np.int64)%256
    raw.flags.writeable=False
    index=build_index(np,raw,(256,257),capture='chunk-boundary')
    field=active_fields(257,'BYTE',1)[0]
    rows=np.array([1024,1025,262143,262144,262146],dtype=np.int64)
    result=coordinate_values(np,index,256,rows,field,'BYTE')
    assert tuple(result['latest_rows'])==(0,0,262142,-1,262145)
    assert tuple(result['flags'])==(0,8,0,4,0)
    assert tuple(result['usable'])==(True,False,True,False,True)
    assert tuple(index.epochs[rows])==(0,0,0,1,1)
    assert result['values'][1]==0 and result['values'][3]==-1
    return dict(passed=True,invented_only=True,small_differential=small,
                boundary_source_rows=n,target_checks=len(rows),
                scope='Synthetic epoch chunk-boundary and exact1s/stale-only regression, not actual capture performance')
