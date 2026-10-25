"""Synthetic probability/conservation fixtures only; no model/data runs."""
import math
import unittest
import numpy as np
from scoring_003 import elementary_bit_scores,frame_max


def inputs(rows=1):
    mask=np.zeros((rows,64),bool);mask[:,12]=True
    return dict(conditional_logits=np.zeros((rows,64)),marginal_logits=np.zeros((rows,64)),
        observed_bits=np.ones((rows,64),bool),target_mask=mask,
        observed_mask=np.ones((rows,64),bool),query_available=np.ones(rows,bool))


class Scoring003Fixtures(unittest.TestCase):
    def test_exact_elementary_probability_and_signed_contrast(self):
        x=inputs();x['conditional_logits'][0,12]=math.log(.2/.8);x['marginal_logits'][0,12]=math.log(.8/.2)
        result=elementary_bit_scores(**x)
        self.assertAlmostEqual(result['score'][0],math.log(4),places=14)
        self.assertEqual(result['winning_physical_bit'][0],12)
        x['observed_bits'][0,12]=False
        result=elementary_bit_scores(**x)
        self.assertEqual(result['score'][0],0)
        self.assertAlmostEqual(result['signed_bit_contrast'][0,12],-math.log(4),places=14)

    def test_adding_uninformative_target_bits_does_not_dilute(self):
        x=inputs();x['conditional_logits'][0,12]=-8
        one=elementary_bit_scores(**x)
        x['target_mask'][:]=True
        many=elementary_bit_scores(**x)
        self.assertEqual(one['score'][0],many['score'][0])
        self.assertEqual(many['width'][0],64);self.assertEqual(many['winning_physical_bit'][0],12)

    def test_familiar_common_wrong_state_exceeds_old_prior_cap(self):
        x=inputs();x['marginal_logits'][0,12]=math.log(99)
        x['conditional_logits'][0,12]=-40
        result=elementary_bit_scores(**x)
        self.assertAlmostEqual(result['score'][0],math.log(.99)+40,places=12)
        self.assertGreater(result['score'][0],math.log(39))
        # A synthetic finite conditional, not a claim a trained model learns it.

    def test_huge_finite_logits_stable_no_probability_clip(self):
        x=inputs(rows=2);x['marginal_logits'][:,12]=[1e308,-1e308]
        x['conditional_logits'][:,12]=[-1e308,1e308]
        with np.errstate(over='raise',invalid='raise'):
            result=elementary_bit_scores(**x)
        self.assertEqual(result['score'].tolist(),[1e308,0.])
        self.assertTrue(np.isfinite(result['score']).all())

    def test_masked_bits_missing_target_and_qualification(self):
        x=inputs(rows=4);x['conditional_logits'][:,7]=-100
        x['observed_mask'][1,12]=False;x['query_available'][2]=False;x['target_mask'][3]=False
        result=elementary_bit_scores(**x)
        self.assertEqual(result['available'].tolist(),[True,False,False,False])
        self.assertEqual(result['score'][0],0)
        self.assertTrue(np.isnan(result['score'][1:]).all())
        self.assertTrue(np.isnan(result['bit_score'][:,7]).all())
        self.assertEqual(result['winning_physical_bit'].tolist(),[12,-1,-1,-1])
        aggregate=frame_max(result,np.arange(4),5)
        self.assertEqual(aggregate['score'].tolist(),[0.]*5)
        self.assertEqual(aggregate['no_evidence'].tolist(),[False,True,True,True,True])
        self.assertEqual(int(aggregate['eligible_queries'].sum()),int(result['available'].sum()))

    def test_ties_lowest_physical_bit_then_earliest_query(self):
        x=inputs(rows=3);x['target_mask'][:]=False
        x['target_mask'][0,[12,20]]=True;x['target_mask'][1,[3,7]]=True;x['target_mask'][2,3]=True
        query=elementary_bit_scores(**x)
        self.assertEqual(query['winning_physical_bit'].tolist(),[12,3,3])
        frame=frame_max(query,np.array([0,0,0]),1)
        self.assertEqual(frame['winning_physical_bit'][0],3)
        self.assertEqual(frame['winning_query_index'][0],1)
        self.assertEqual(frame['eligible_queries'][0],3)

    def test_empty_and_all_unavailable_frames_preserve_zero_identity(self):
        query=elementary_bit_scores(**inputs(rows=0))
        frame=frame_max(query,np.array([],np.int64),2)
        self.assertEqual(frame['score'].tolist(),[0.,0.])
        self.assertEqual(frame['no_evidence'].tolist(),[True,True])
        self.assertEqual(frame['winning_query_index'].tolist(),[-1,-1])
        self.assertEqual(frame_max(query,np.array([],np.int64),0)['score'].shape,(0,))

    def test_invalid_logit_support_shape_and_aggregate_inputs_rejected(self):
        for value in (np.nan,np.inf,-np.inf):
            x=inputs();x['conditional_logits'][0,0]=value
            with self.assertRaises(ValueError):elementary_bit_scores(**x)
        x=inputs();x['marginal_logits']=np.zeros((64,))
        with self.assertRaises(ValueError):elementary_bit_scores(**x)
        x=inputs();x['query_available']=np.array([1])
        with self.assertRaises(ValueError):elementary_bit_scores(**x)
        x=inputs();x['observed_bits']=np.full((1,64),2)
        with self.assertRaises(ValueError):elementary_bit_scores(**x)
        query=elementary_bit_scores(**inputs())
        with self.assertRaises(ValueError):frame_max(query,np.array([1]),1)
        with self.assertRaises(ValueError):frame_max(query,np.array([0.]),1)
        query['available'][:]=False
        with self.assertRaises(ValueError):frame_max(query,np.array([0]),1)


if __name__=='__main__':unittest.main()
