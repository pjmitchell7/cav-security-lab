"""Analytic/synthetic only: no capture/model-file I/O."""
import math
import unittest
import numpy as np
from scoring_002 import (shared_ratio,fit_normalizers,normalize,a_row_scores,b_row_scores,
    calibration,a_caps,b_caps,query_indices,infer_a,infer_b)


class ScoringTests(unittest.TestCase):
    def test_total_nats_and_prior_null_tail(self):
        self.assertEqual(float(shared_ratio(-3,-3,8)['score']),0)
        tail=shared_ratio(-1000,-1001,32)
        self.assertAlmostEqual(float(tail['score']),0)
        self.assertTrue(tail['both_prior_dominated'])
        contradiction=shared_ratio(math.log(.1),math.log(.9),1)
        self.assertGreater(float(contradiction['score']),1)
        unavailable=shared_ratio(np.nan,np.nan,1,False)
        self.assertTrue(np.isnan(unavailable['score']))
        # Width changes the shared prior mass, never a field-width divisor.
        self.assertGreater(float(shared_ratio(-8,-4,32)['score']),3.9)

    def test_medians_mad_and_empty_support(self):
        norm=fit_normalizers([1,2,3,4,np.nan],[1,1,1,1,2],[1,1,1,1,0])
        self.assertEqual(norm[1]['center'],2.5)
        self.assertEqual(norm[1]['mad'],1)
        self.assertEqual(norm[1]['scale'],1.4826)
        constant=fit_normalizers([2,2],[1,1]);self.assertEqual(constant[1]['scale'],.1)
        excess,missing=normalize([2,3],[1,2],constant)
        self.assertEqual(excess[0],0);self.assertTrue(np.isnan(excess[1]));self.assertTrue(missing[1])

    def test_a_missing_reference_is_forced_not_dropped(self):
        raw=np.full((2,64),np.nan);active=np.zeros((2,64),bool)
        raw[:,0]=1;active[:,0]=True
        norm={64:dict(center=0,mad=0,scale=.1,count=1)}
        result=a_row_scores(raw,active,[1,2],norm,[0,0])
        self.assertEqual(result['score'][0],10)
        self.assertTrue(np.isinf(result['risk'][1]));self.assertTrue(result['core_warning'][1])

    def test_b_empty_identity_and_no_width_averaging(self):
        norm={1:dict(center=0,scale=.1,count=1)}
        result=b_row_scores([2,np.nan],[1,0],[0,1],[1,1],norm,3)
        self.assertEqual(result['score'].tolist(),[20,0,0])
        self.assertEqual(result['no_evidence'].tolist(),[False,True,True])
        self.assertTrue(np.isnan(result['excess'][1]))
        with self.assertRaises(ValueError):b_row_scores([2],[1],[0],[2],norm,1)

    def test_full_calibration_and_nonfinite_abort(self):
        a=np.zeros(1000);a[:2]=np.inf;warning=np.isinf(a)
        result=calibration(a,np.zeros(1000),np.zeros(1000),warning,np.ones(1000,bool),np.ones(1000,bool))
        self.assertTrue(result['passed']);self.assertEqual(result['counts']['windows'],1000)
        self.assertEqual(result['counts']['full']['union'],2)
        self.assertEqual(result['counts']['bfull_no_evidence'],1000)
        a[:6]=np.inf
        failed=calibration(a,np.zeros(1000),np.zeros(1000),np.isinf(a),np.zeros(1000,bool),np.zeros(1000,bool))
        self.assertFalse(failed['passed']);self.assertTrue(np.isinf(failed['cutoffs'][0]))

    def test_caps_binary_strict_and_wide_single_bit(self):
        norm=dict(center=0,scale=.1,count=1)
        bound=b_caps(np.zeros(64),[0],norm,100)
        self.assertFalse(bound['binary_can_cross_strict_cutoff'])
        self.assertAlmostEqual(bound['exact_binary_excess_max'],max(v['excess_cap'] for v in bound['single_bit_scenarios'][0]['outcomes']))
        exact=bound['exact_binary_excess_max']
        self.assertFalse(b_caps(np.zeros(64),[0],norm,exact)['binary_can_cross_strict_cutoff'])
        wide=b_caps(np.zeros(64),list(range(32)),norm,0)
        self.assertEqual(len(wide['single_bit_scenarios']),32)
        self.assertGreater(wide['single_bit_scenarios'][0]['excess_cap'],20)
        self.assertGreaterEqual(wide['fitted_excess_upper_bound'],wide['single_bit_scenarios'][0]['excess_cap'])
        cap=a_caps(np.zeros((2,64)),{64:norm})[0]
        self.assertAlmostEqual(cap['loose_raw_cap'],float(np.logaddexp(0,4)))

    def test_shared_batch_inference_preserves_queries_and_targets(self):
        import torch
        from unittest.mock import patch
        from features_002 import CausalSnapshots,stack_snapshots
        from network_002 import ChangeNetwork,ConditionNetwork
        state=CausalSnapshots(np.array([1,2]),'synthetic');snapshots=[]
        for row,ident in enumerate((1,2,1,2)):
            payload=np.zeros(8,np.uint8);payload[0]=row
            snapshots.append(state.observe(row*.01,ident,1,payload,row,True))
        packed=stack_snapshots(snapshots,2)
        class Layout:
            width=2;groups={1:[0],2:[1]}
            specs=[dict(global_index=0,can_id=1,positions_lsb=[0],task_dlcs=[1]),dict(global_index=1,can_id=2,positions_lsb=[0],task_dlcs=[1])]
        layout=Layout();qualification={str(i):dict(qualified=True) for i in range(2)}
        rows,codes=query_indices(packed,layout,qualification)
        self.assertEqual(rows.tolist(),[0,1,2,3]);self.assertEqual(codes.tolist(),[1,2,1,2])
        bases=torch.zeros(3,64);counts=torch.ones(3,64,dtype=torch.int64);counts[0]=0
        a=ChangeNetwork(bases,counts).eval();b=ConditionNetwork(bases,counts,2).eval()
        ar=infer_a(a,packed)
        self.assertEqual(ar['raw'].shape,(4,64));self.assertEqual(ar['warnings']['missing_prior_bits'].tolist(),[True,True,False,False])
        with patch.object(b,'encode_history',wraps=b.encode_history) as encoder:
            full=infer_b(b,packed,layout,qualification,False)
            self.assertEqual(encoder.call_count,1)
        metadata=infer_b(b,packed,layout,qualification,True)
        self.assertTrue(np.isfinite(full['score']).all());self.assertEqual(metadata['field_code'].tolist(),codes.tolist())
        self.assertEqual(full['source_row'].tolist(),[0,1,2,3])
        chunked=infer_b(b,packed,layout,qualification,False,query_chunk_size=1)
        np.testing.assert_allclose(chunked['score'],full['score'],rtol=1e-6,atol=1e-6)
        empty=infer_b(b,packed,layout,{str(i):dict(qualified=False) for i in range(2)})
        self.assertEqual(len(empty['score']),0)


if __name__=='__main__':unittest.main()
