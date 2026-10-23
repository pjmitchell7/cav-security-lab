import unittest
import numpy as np
from chunked_state_002 import export_state,restore_state,bridge_windows


class ChunkStateTests(unittest.TestCase):
    def test_noncanonical_absent_state_and_predecessor_time_rejected(self):
        from features_002 import CausalSnapshots
        vocab=np.array([1,2],np.int64);builder=CausalSnapshots(vocab,'synthetic')
        for ordinal,(ident,ts) in enumerate(((1,0.),(1,.1),(2,.3))):builder.observe(ts,ident,1,np.zeros(8,np.uint8),ordinal)
        for key in ('payload','dlc','timestamp'):
            state=export_state(builder);state[key][0]=1
            with self.assertRaises(ValueError):restore_state(state,vocab,'synthetic')
        state=export_state(builder);state['timestamp'][1,1]=.2
        with self.assertRaises(ValueError):restore_state(state,vocab,'synthetic')

    def test_nonfinite_tail_score_rejected(self):
        score=np.zeros((64,9),np.float32);warning=np.zeros((64,3),bool);none=np.zeros((64,6),bool);ts=np.arange(64)*.01;label=np.zeros(64,bool)
        _,tail=bridge_windows(score,warning,none,ts,label,0)
        tail['score'][0,0]=np.nan
        with self.assertRaises(ValueError):bridge_windows(score,warning,none,ts+.64,label,64,tail)

    def test_typed_state_restart_and_raw_snapshots_exact(self):
        from features_002 import CausalSnapshots
        vocab=np.array([1,2],np.int64);whole=CausalSnapshots(vocab,'synthetic');chunked=CausalSnapshots(vocab,'synthetic')
        for ordinal in range(137):
            timestamp=ordinal*.01+(2 if ordinal>=69 else 0);ident=(1,2,999)[ordinal%3];payload=np.full(8,ordinal%256,np.uint8);dlc=ordinal%9
            expected=whole.observe(timestamp,ident,dlc,payload,ordinal,True)
            actual=chunked.observe(timestamp,ident,dlc,payload,ordinal,True)
            for key in expected:np.testing.assert_array_equal(actual[key],expected[key])
            if ordinal in (0,31,68,69,100):chunked=restore_state(export_state(chunked),vocab,'synthetic')
        state=export_state(chunked);state['ref'][1,0]=int(state['next_row'])
        with self.assertRaises(ValueError):restore_state(state,vocab,'synthetic')

    def test_all_windows_bridge_gaps_and_odd_chunks(self):
        from evaluate_002 import aggregate_windows
        rng=np.random.default_rng(1);n=311;score=rng.random((n,9),dtype=np.float32);warning=rng.random((n,3))<.1;none=rng.random((n,6))<.2
        ts=np.arange(n)*.01;ts[130:]+=2;labels=np.arange(n)%17==0
        expected=aggregate_windows(score,warning,none,ts,labels);tail=None;parts=[]
        for start,end in ((0,1),(1,33),(33,70),(70,130),(130,194),(194,195),(195,n)):
            result,tail=bridge_windows(score[start:end],warning[start:end],none[start:end],ts[start:end],labels[start:end],start,tail)
            # A persisted tail is copied, preserving exact float64/int64 values.
            tail={key:value.copy() for key,value in tail.items()};parts.append(result)
        for key,value in expected.items():np.testing.assert_array_equal(np.concatenate([part[key] for part in parts]),value)
        self.assertEqual(tail['source_row'].tolist(),list(range(n-63,n)))


if __name__=='__main__':unittest.main()
