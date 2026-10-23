"""Tiny causal/packed schema fixtures; no actual capture or learned model I/O."""
import copy
import unittest
import numpy as np
from decoder import Signal
from native_fields_002 import NativeLayout
from features_002 import CausalSnapshots,stack_snapshots,a_batch,b_row_batch,b_query_batch,sanitize_current_queries,SelectedTaskCounts,qualify_tasks


def sequence(rows,vocab=(1,2)):
    builder=CausalSnapshots(np.array(vocab),'synthetic',True);snapshots=[]
    for ordinal,(timestamp,ident,dlc,payload) in enumerate(rows):snapshots.append(builder.observe(timestamp,ident,dlc,np.array(payload,np.uint8),ordinal,True))
    return builder,stack_snapshots(snapshots,len(vocab))


def qualification(layout):return {str(s['global_index']):dict(qualified=True) for s in layout.specs}


class Feature002Tests(unittest.TestCase):
    def test_DLC_zero_other_message_does_not_supply_payload_context(self):
        layout=NativeLayout({1:[Signal('entire_byte',0,8,True,False)]},np.array([1,2]))
        _,packed=sequence([(0,2,0,[0]*8),(.1,1,1,[0]*8)])
        query,diag=b_query_batch(packed,np.array([1]),np.array([1]),qualification(layout),layout)
        self.assertTrue(diag['target_complete'][0])
        self.assertFalse(diag['permitted_current_other_bits'][0])
        self.assertFalse(diag['permitted_other_history'][0])
        self.assertFalse(diag['relational_available'][0])

    def test_equal_timestamp_strict_refs_full_counts_and_masks(self):
        rows=[(0,1,8,[0]*8),(0,2,8,[2]*8),(0,1,8,[1]+[0]*7)]
        builder,packed=sequence(rows);inputs,target,mask,warnings=a_batch(packed,builder.counts['a_observed'])
        self.assertEqual(packed['lag_ref'][2,0],0);self.assertEqual(packed['history_ref'][2,1],1)
        self.assertEqual(inputs['ages'].dtype,np.float64);self.assertEqual(inputs['ages'][2,0],0)
        self.assertEqual(target[2,0],1);self.assertTrue(mask[2].all());self.assertFalse(warnings['core_unavailable'][2])
        self.assertTrue(warnings['core_unavailable'][0]);self.assertFalse(inputs['presence'][2,1])
        self.assertEqual(builder.counts['a_changed'][1,0],1);self.assertEqual(builder.counts['a_observed'][1,0],1)
        self.assertEqual(builder.counts['b_ones'][1,0],1);self.assertEqual(builder.counts['b_observed'][1,0],2)

    def test_gap_capture_reset_new_bits_unknown_and_no_payload_warn(self):
        rows=[(0,1,1,[0]*8),(.1,1,2,[1]*8),(.2,1,2,[1]*8),(2,1,0,[0]*8),(2.1,99,8,[0]*8)]
        builder,packed=sequence(rows);_,_,_,warning=a_batch(packed,builder.counts['a_observed'])
        self.assertTrue(warning['missing_prior_bits'][1]);self.assertTrue(warning['no_current_bits'][3]);self.assertTrue(warning['unknown'][4])
        self.assertTrue(np.all(packed['history_ref'][3]==-1));self.assertEqual(builder.unknown_frames,1)
        fresh=CausalSnapshots(np.array([1,2]),'second-capture');snapshot=fresh.observe(0,1,8,np.zeros(8,np.uint8),0,True)
        self.assertTrue(np.all(snapshot['lag_ref']==-1));self.assertEqual(fresh.capture_identity,'second-capture')

    def test_A_fixed_bit_complement_invariance_even_cold_start(self):
        rows=[(0,1,8,[0,1,2,3,4,5,6,7]),(.1,2,8,[3]*8),(.2,1,8,[1,1,2,3,4,5,6,7]),(.3,1,8,[1]*8)]
        first,p1=sequence(rows)
        changed=[(t,i,d,(np.array(p,np.uint8)^np.array([0xA5]*8,np.uint8)).tolist()) for t,i,d,p in rows]
        second,p2=sequence(changed)
        x1,y1,m1,w1=a_batch(p1,first.counts['a_observed']);x2,y2,m2,w2=a_batch(p2,second.counts['a_observed'])
        for key in x1:np.testing.assert_array_equal(x1[key],x2[key])
        np.testing.assert_array_equal(y1,y2);np.testing.assert_array_equal(m1,m2)
        np.testing.assert_array_equal(first.counts['a_changed'],second.counts['a_changed'])

    def test_B_fresh_target_and_own_history_mutation_invariance_companion_survives(self):
        layout=NativeLayout({1:[Signal('target',0,4,True,False),Signal('overlapping',2,6,True,False)]},np.array([1,2]))
        rows=[(0,1,8,[0]*8),(.1,2,8,[4]*8),(.2,1,8,[0]*8)]
        _,original=sequence(rows);changed=copy.deepcopy(rows)
        changed[0]=(0,1,8,[255]*8);changed[2]=(.2,1,8,[15]+[0]*7)
        _,mutated=sequence(changed)
        query,diag=b_query_batch(original,np.array([2]),np.array([1]),qualification(layout),layout)
        q2,d2=b_query_batch(mutated,np.array([2]),np.array([1]),qualification(layout),layout)
        one=b_row_batch(original);two=b_row_batch(mutated)
        for a,b in zip(sanitize_current_queries(one,np.array([2]),query),sanitize_current_queries(two,np.array([2]),q2)):np.testing.assert_array_equal(a,b)
        for key in ('history_bits','history_masks','history_id_codes','history_age_seconds','history_present','history_dlc'):np.testing.assert_array_equal(one[key][2],two[key][2])
        self.assertFalse(one['history_present'][2,0]);self.assertTrue(one['history_present'][2,1]);self.assertFalse(query['alias_mask'].any())
        companion=copy.deepcopy(rows);companion[2]=(.2,1,8,[32]+[0]*7);_,third=sequence(companion)
        clean=sanitize_current_queries(b_row_batch(original),np.array([2]),query)[0]
        changed_bits=sanitize_current_queries(b_row_batch(third),np.array([2]),query)[0]
        self.assertNotEqual(clean[0,5],changed_bits[0,5]);self.assertTrue(diag['relational_available'][0])

    def test_B_metadata_stale_history_and_DLC_task_activation(self):
        layout=NativeLayout({1:[Signal('wide',8,16,True,False)]},np.array([1,2]))
        rows=[(0,2,8,[7]*8),(.5,1,8,[3]*8),(1.,1,8,[5]*8),(1.1,1,8,[1]*8)]
        _,packed=sequence(rows);full=b_row_batch(packed);meta=b_row_batch(packed,True)
        self.assertFalse(full['history_present'][3].any());self.assertFalse(meta['history_bits'].any() or meta['current_bits'].any())
        np.testing.assert_array_equal(full['history_masks'],meta['history_masks']);np.testing.assert_array_equal(full['current_mask'],meta['current_mask'])
        fragment=next(s for s in layout.specs if s['can_id']==1 and s['kind']=='dense_masked_byte_fragment' and s['byte']==1 and 2 in s['task_dlcs'])
        query,diag=b_query_batch(packed,np.array([3]),np.array([fragment['global_index']+1]),qualification(layout),layout)
        self.assertTrue(diag['train_qualified'][0]);self.assertFalse(diag['task_active_at_current_dlc'][0]);self.assertFalse(query['task_qualified'][0])

    def test_training_task_qualification_exact_nonmodal_and_capture_variation(self):
        layout=NativeLayout({1:[Signal('field',0,1,True,False)]},np.array([1,2]));key=str(layout.specs[0]['global_index'])
        counts={'fit-a':{key:[[0,64],[1,16]]},'fit-b':{key:[[0,64],[1,16]]}}
        result=qualify_tasks(layout,counts);self.assertTrue(result[key]['qualified']);self.assertEqual(result[key]['nonmodal_observations'],32)
        self.assertFalse(result[str(layout.specs[-1]['global_index'])]['qualified'])
        counts['fit-b']={key:[[0,80]]};self.assertFalse(qualify_tasks(layout,counts)[key]['qualified'])
        dtype=[('can_id','i8'),('dlc','u1'),('payload','u1',(8,))];frames=np.zeros(2,dtype);frames['can_id']=1;frames['dlc']=8;frames['payload'][1,0]=1
        selected=SelectedTaskCounts(layout);selected.observe(frames);self.assertEqual(selected.serializable()[key],[[0,1],[1,1]])

    def test_malformed_cache_and_future_refs_fail_before_features(self):
        builder,packed=sequence([(0,1,8,[0]*8),(.1,1,8,[1]*8)])
        bad=copy.deepcopy(packed);bad['lag_ref'][1,0]=1
        with self.assertRaises(ValueError):a_batch(bad,builder.counts['a_observed'])
        bad=copy.deepcopy(packed);bad['dlc'][1]=9
        with self.assertRaises(ValueError):b_row_batch(bad)
        before=builder.next_row
        with self.assertRaises(ValueError):builder.observe(-1,1,8,np.zeros(8,np.uint8),2,True)
        self.assertEqual(builder.next_row,before)


if __name__=='__main__':unittest.main()
