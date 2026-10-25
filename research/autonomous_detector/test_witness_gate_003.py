"""Tiny invented predicate fixtures; no actual bank/calibration/model accesses."""
import copy
import unittest
import numpy as np
import witness_gate_003 as gate


def fixture(tasks=(11,),captures=('fit-a','fit-b'),outcomes=(0,1),repeats=1):
    expected=[]
    for task in tasks:
        for capture in captures:
            for outcome in outcomes:
                for repeat in range(repeats):
                    expected.append(dict(global_row=len(expected),task=task,capture=capture,outcome=outcome,input_available=True))
    records=[(seed,record) for seed in gate.SEEDS for record in expected];n=len(records)
    evidence=dict(seed=np.array([s for s,_ in records],np.int64),global_row=np.array([r['global_row'] for _,r in records],np.int64),
        task=np.array([r['task'] for _,r in records],np.int64),capture=np.array([r['capture'] for _,r in records]),
        outcome=np.array([r['outcome'] for _,r in records],np.int64),input_available=np.ones(n,bool),score_available=np.ones(n,bool),
        full_logits=np.array([4 if r['outcome'] else -4 for _,r in records],np.float32),metadata_logits=np.zeros(n,np.float32),marginal_logits=np.zeros(n,np.float32),
        actual_full_query=np.full(n,.1,np.float32),actual_full_frame=np.full(n,.2,np.float32),actual_full_no_evidence=np.zeros(n,bool),
        flipped_full_query=np.full(n,1.,np.float32),flipped_metadata_frame=np.full(n,.3,np.float32),flipped_metadata_no_evidence=np.zeros(n,bool))
    return expected,evidence


def cutoffs(arm):return {str(seed):dict(full=.5,metadata=.5,score_kind=gate.KINDS[arm],score_dtype='float32') for seed in gate.SEEDS}
def assess(expected,evidence,tasks=(11,),captures=('fit-a','fit-b'),arm='P1S1'):
    return gate.assess_arm(arm,gate.KINDS[arm],evidence,tasks,captures,expected,cutoffs(arm))


class WitnessFixtures(unittest.TestCase):
    def test_all_strata_competence_witnesses_and_no_test_permission(self):
        expected,evidence=fixture();result=assess(expected,evidence)
        self.assertTrue(result['passed']);self.assertEqual(result['common_tasks'],[11]);self.assertFalse(result['test_permission'])
        self.assertEqual(len(result['strata']),3*1*2*2)
        self.assertTrue(all(row['competent'] and row['witness_count']==1 and len(row['witness_global_rows'])==1 for row in result['strata']))

    def test_query_below_cutoff_cannot_hide_actual_frame_alarm(self):
        expected,evidence=fixture();evidence['actual_full_frame'][:]=.75
        result=assess(expected,evidence);self.assertFalse(result['passed'])
        self.assertTrue(all(row['predicate_failure_counts']['actual_full_frame_below_cutoff']==1 for row in result['strata']))
        evidence['actual_full_query'][:]=.75
        self.assertFalse(assess(expected,evidence)['passed'])

    def test_metadata_other_query_false_witness_and_tie_substitution(self):
        q=np.array([.9,.9,.2],np.float32);active=np.ones(3,bool);rows=np.zeros(3,np.int64)
        change=gate.substitute_query_frames(q,active,rows,np.array([0,1]),np.array([.1,.1],np.float32),np.ones(2,bool),1)
        self.assertEqual(change['other_count'].tolist(),[2,2]);self.assertTrue(np.all(change['counterfactual_frame']==np.float32(.9)))
        expected,evidence=fixture();evidence['flipped_metadata_frame'][:]=change['counterfactual_frame'][0]
        self.assertFalse(assess(expected,evidence)['passed'])
        single=gate.substitute_query_frames(np.array([.9],np.float32),np.array([True]),np.array([0]),np.array([0]),np.array([.1],np.float32),np.array([True]),1)
        self.assertEqual(single['other_count'][0],0);self.assertEqual(single['counterfactual_frame'][0],np.float32(.1));self.assertFalse(single['counterfactual_frame_no_evidence'][0])
        absent=gate.substitute_query_frames(np.array([np.nan],np.float32),np.array([False]),np.array([0]),np.array([0]),np.array([np.nan],np.float32),np.array([False]),1)
        self.assertTrue(absent['counterfactual_frame_no_evidence'][0]);self.assertEqual(absent['counterfactual_frame'][0],0.)

    def test_strict_cutoff_ties_and_unchanged_float64_threshold(self):
        expected,evidence=fixture();evidence['flipped_full_query'][:]=.5
        self.assertFalse(assess(expected,evidence)['passed'])
        evidence['actual_full_query'][:]=1.;evidence['actual_full_frame'][:]=1.;evidence['flipped_full_query'][:]=np.nextafter(np.float32(1),np.float32(2))
        cuts=cutoffs('P1S1')
        for value in cuts.values():value['full']=np.nextafter(np.float64(1),np.float64(0))
        result=gate.assess_arm('P1S1',gate.KINDS['P1S1'],evidence,(11,),('fit-a','fit-b'),expected,cuts)
        self.assertFalse(result['passed']) # cutoff must not round back up to1f32
        for value in cuts.values():value['full']=1.
        self.assertTrue(gate.assess_arm('P1S1',gate.KINDS['P1S1'],evidence,(11,),('fit-a','fit-b'),expected,cuts)['passed'])

    def test_extreme_proper_NLL_and_tiny_probability_order_without_underflow(self):
        logits=np.array([-1000.,-999.,np.finfo(np.float64).max]);outcome=np.array([1,1,0]);active=np.ones(3,bool)
        with np.errstate(over='raise',invalid='raise'):
            nll=gate.proper_binary_nll(logits,outcome,active)
            self.assertEqual(nll[0],1000.);self.assertEqual(nll[1],999.);self.assertTrue(np.isfinite(nll).all())
            self.assertEqual(gate._stable_mean(np.full(3,np.finfo(np.float64).max)),np.finfo(np.float64).max)
        expected,evidence=fixture();evidence['full_logits'][:]=np.where(evidence['outcome'], -999.,999.)
        evidence['metadata_logits'][:]=np.where(evidence['outcome'],-1000.,1000.);evidence['marginal_logits'][:]=np.where(evidence['outcome'],-1001.,1001.)
        # Injected arm-score scalars test predicates only; not a detector fixture.
        self.assertTrue(assess(expected,evidence)['passed'])
        fields={key:evidence[key][:1] for key in ('actual_full_query','actual_full_frame','actual_full_no_evidence','flipped_full_query','flipped_metadata_frame','flipped_metadata_no_evidence')}
        saturated=gate.witness_predicates('P1S1',gate.KINDS['P1S1'],np.array([1000.],np.float32),np.array([999.],np.float32),np.array([998.],np.float32),np.array([1]),np.array([True]),**fields,full_cutoff=.5,metadata_cutoff=.5)
        self.assertTrue(saturated['predicates']['legal_full_probability_above_metadata'][0])

    def test_absent_outcome_one_capture_and_missing_favorable_subsets(self):
        expected,evidence=fixture(outcomes=(0,));result=assess(expected,evidence)
        self.assertFalse(result['passed']);absent=[r for r in result['strata'] if r['outcome']==1]
        self.assertEqual(len(absent),6);self.assertTrue(all(r['contexts']==0 and r['full_mean_NLL'] is None for r in absent))
        expected,evidence=fixture(captures=('fit-a',))
        self.assertFalse(assess(expected,evidence,captures=('fit-a',))['passed'])
        expected,evidence=fixture();truncated={key:value[1:] for key,value in evidence.items()}
        with self.assertRaisesRegex(ValueError,'Missing declared'):assess(expected,truncated)

    def test_all_common_contexts_used_not_only_good_witness(self):
        expected,evidence=fixture(repeats=2)
        bad=evidence['global_row']%2==1
        evidence['full_logits'][bad]=np.where(evidence['outcome'][bad],-100.,100.)
        result=assess(expected,evidence);self.assertFalse(result['passed'])
        self.assertTrue(all(r['common_input_available']==2 and not r['competent'] for r in result['strata']))

    def test_nonempty_per_seed_sets_without_common_task_fail(self):
        tasks=(11,12,13);expected,evidence=fixture(tasks=tasks)
        for seed,task in zip(gate.SEEDS,tasks):evidence['flipped_full_query'][(evidence['seed']==seed)&(evidence['task']!=task)]=.4
        result=assess(expected,evidence,tasks=tasks)
        self.assertFalse(result['passed']);self.assertEqual(result['common_tasks'],[])
        self.assertTrue(all(result['passing_tasks_by_seed'][str(seed)] for seed in gate.SEEDS))

    def test_control_success_cannot_replace_failed_candidate(self):
        expected,evidence=fixture();byarm={arm:copy.deepcopy(evidence) for arm in gate.ARMS}
        byarm['P1S1']['flipped_full_query'][:]=.4
        result=gate.assess_all_arms(byarm,(11,),('fit-a','fit-b'),expected,{arm:cutoffs(arm) for arm in gate.ARMS})
        self.assertTrue(result['arms']['P0S1']['passed']);self.assertTrue(result['arms']['P1S0']['passed'])
        self.assertFalse(result['candidate_gate_passed']);self.assertFalse(result['controls_can_replace_candidate']);self.assertFalse(result['test_permission'])

    def test_unknown_duplicate_nonfinite_missing_support_and_wrong_arm_rejected(self):
        expected,evidence=fixture()
        for key,bad in (('seed',99),('task',999),('global_row',999),('capture','unknown')):
            forged=copy.deepcopy(evidence);forged[key][0]=bad
            with self.assertRaises(ValueError):assess(expected,forged)
        duplicate={key:np.concatenate((value,value[:1])) for key,value in evidence.items()}
        with self.assertRaisesRegex(ValueError,'Duplicate'):assess(expected,duplicate)
        forged=copy.deepcopy(evidence);forged['full_logits'][0]=np.inf
        with self.assertRaises(ValueError):assess(expected,forged)
        forged=copy.deepcopy(evidence);forged['actual_full_query']=forged['actual_full_query'].astype(np.float64)
        with self.assertRaisesRegex(ValueError,'float32'):assess(expected,forged)
        forged=copy.deepcopy(evidence);del forged['score_available']
        with self.assertRaisesRegex(ValueError,'missing support'):assess(expected,forged)
        cuts=cutoffs('P1S1');cuts['42']['full']=np.inf
        with self.assertRaisesRegex(ValueError,'cutoff'):gate.assess_arm('P1S1',gate.KINDS['P1S1'],evidence,(11,),('fit-a','fit-b'),expected,cuts)
        with self.assertRaisesRegex(ValueError,'score kind'):gate.assess_arm('P1S0','elementary-bit-max',evidence,(11,),('fit-a','fit-b'),expected,cutoffs('P1S0'))

    def test_higher_precision_near_ULP_logits_cannot_manufacture_legal_probability(self):
        expected,evidence=fixture()
        # A counts-recomputed float64 base appears strictly smaller, but the
        # actual frozen model base rounds to the identical float32 logit.
        forged=copy.deepcopy(evidence)
        forged['marginal_logits']=np.where(forged['outcome'],4.-1e-8,-(4.-1e-8)).astype(np.float64)
        with self.assertRaisesRegex(ValueError,'saved float32'):assess(expected,forged)
        forged['marginal_logits']=forged['marginal_logits'].astype(np.float32)
        self.assertFalse(assess(expected,forged)['passed'])
        # Every bank/base path is checked, including saturated logits where
        # tiny invented float64 differences could otherwise change ordering.
        for key in ('full_logits','metadata_logits','marginal_logits'):
            forged=copy.deepcopy(evidence)
            forged[key]=forged[key].astype(np.float64)+1e-8
            with self.assertRaisesRegex(ValueError,'saved float32'):assess(expected,forged)
        saturated=copy.deepcopy(evidence)
        saturated['full_logits'][:]=np.where(saturated['outcome'],1000.,-1000.)
        saturated['metadata_logits'][:]=saturated['full_logits']
        saturated['marginal_logits'][:]=saturated['full_logits']
        self.assertFalse(assess(expected,saturated)['passed'])
        saturated['metadata_logits']=np.where(saturated['outcome'],1000.-1e-8,-(1000.-1e-8)).astype(np.float64)
        with self.assertRaisesRegex(ValueError,'saved float32'):assess(expected,saturated)


if __name__=='__main__':unittest.main()
