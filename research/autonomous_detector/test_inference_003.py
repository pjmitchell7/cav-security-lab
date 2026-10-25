"""Invented tiny source parity only; no dataset/checkpoint files."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
from features_002 import CausalSnapshots,stack_snapshots
from network_002 import ConditionNetwork
from network_003 import UnboundedConditionNetwork
from scoring_002 import infer_b
from inference_003 import infer_b_dual

class DualFixtures(unittest.TestCase):
    def fixture(self):
        state=CausalSnapshots(np.array([1,2]),'invented');snapshots=[]
        for row,ident in enumerate((1,2,1,2,1,2)):
            payload=np.zeros(8,np.uint8);payload[0]=row
            snapshots.append(state.observe(row*.01,ident,1,payload,row,True))
        class Layout:
            width=2;groups={1:[0],2:[1]}
            specs=[dict(global_index=0,can_id=1,positions_lsb=[0],task_dlcs=[1]),dict(global_index=1,can_id=2,positions_lsb=[0,1],task_dlcs=[1])]
        return stack_snapshots(snapshots,2),Layout(),{'0':dict(qualified=True),'1':dict(qualified=True)}
    def test_old_S0_exact_parity_and_one_shared_forward_full_meta_P0_P1(self):
        packed,layout,qualification=self.fixture()
        for cls in (ConditionNetwork,UnboundedConditionNetwork):
            torch.manual_seed(42);model=cls(torch.zeros(3,64),torch.cat((torch.zeros(1,64,dtype=torch.int64),torch.ones(2,64,dtype=torch.int64))),2).eval()
            for mode in (False,True):
                expected=infer_b(model,packed,layout,qualification,mode,query_chunk_size=512)
                with patch.object(model,'encode_history',wraps=model.encode_history) as encode,patch.object(model,'forward_queries',wraps=model.forward_queries) as forward:
                    actual=infer_b_dual(model,packed,layout,qualification,mode)
                    self.assertEqual(encode.call_count,1);self.assertEqual(forward.call_count,1)
                for key,value in expected.items():
                    if isinstance(value,np.ndarray):np.testing.assert_array_equal(actual['S0'][key],value)
                    elif isinstance(value,dict):
                        for sub,item in value.items():np.testing.assert_array_equal(actual['S0'][key][sub],item)
                    else:self.assertEqual(actual['S0'][key],value)
                self.assertTrue(actual['timings']['shared_forward'])
                self.assertEqual(len(actual['target_conditional_logits']),9)
                self.assertEqual(actual['target_offsets'].tolist(),[0,1,3,4,6,7,9])
                self.assertEqual(actual['raw_S0_float64'].dtype,np.float64)
    def test_empty_queries_support_and_nonfinite_allbit_abort(self):
        packed,layout,qualification=self.fixture();model=ConditionNetwork(torch.zeros(3,64),torch.cat((torch.zeros(1,64,dtype=torch.int64),torch.ones(2,64,dtype=torch.int64))),2)
        empty=infer_b_dual(model,packed,layout,{'0':dict(qualified=False),'1':dict(qualified=False)})
        self.assertEqual(len(empty['raw_S0_float64']),0);self.assertTrue(empty['S1_frame']['no_evidence'].all())
        model=UnboundedConditionNetwork(torch.zeros(3,64),torch.cat((torch.zeros(1,64,dtype=torch.int64),torch.ones(2,64,dtype=torch.int64))),2)
        with torch.no_grad():model.head[-1].bias[63]=float('inf')
        with self.assertRaises(FloatingPointError):infer_b_dual(model,packed,layout,qualification)

if __name__=='__main__':unittest.main()
