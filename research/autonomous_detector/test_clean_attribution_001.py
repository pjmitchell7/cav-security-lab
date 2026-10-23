"""Analytic-only clean attribution fixtures; never opens real arrays/models."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from features import Layout
from inference_features import StreamingCapture
from test_inference_features import fixture
import clean_attribution_001 as clean


DTYPE=[('timestamp','f8'),('can_id','i8'),('dlc','i2'),('payload','u1',(8,)),('label','i1')]


def saved_fixture(with_flags):
    f=np.zeros(160,DTYPE);f['timestamp']=np.arange(160)/100;f['can_id']=np.arange(160)%2+1;f['dlc']=8
    residual=np.zeros((160,9),np.float32);residual[32:34,:6]=10;residual[80,:6]=6;residual[150,:6]=3
    novel=np.zeros(160,bool);novel[0]=True;residual[0]=np.nan
    unsupported=np.zeros((160,3),bool);unsupported[:,2]=True;residual[:,6:]=np.nan
    starts=np.arange(4)*32;ends=starts+63;score=np.zeros((4,9),np.float32);unknown=[];unavailable=[]
    for i,(lo,hi) in enumerate(zip(starts,ends)):
        for column in range(9):
            finite=residual[lo:hi+1,column];finite=finite[np.isfinite(finite)]
            score[i,column]=finite.max() if len(finite) else np.nan
        unknown.append(novel[lo:hi+1].any());unavailable.append(np.repeat(unsupported[lo:hi+1].any(0),3))
    windows=dict(start=starts,end=ends,score=score,valid=np.array([True,True,True,False]),novelty=np.array(unknown),unsupported=np.array(unavailable))
    if with_flags:windows['flag']=(score>5)|windows['novelty'][:,None]|windows['unsupported']
    return f,residual,novel,unsupported,windows,{name:5 for name in clean.NAMES}


class CleanAttributionTests(unittest.TestCase):
    def test_score_blind_time_selection_invalid_quiet_duplicate_tail(self):
        f=np.zeros(160,DTYPE);f['timestamp']=np.arange(160)/100;f['timestamp'][50:]+=2
        selections=clean.select_windows(f,[.1,.5,.9,1.1])
        self.assertEqual(selections[0]['window'],0);self.assertEqual(selections[0]['geometry_status'],'invalid_bus_gap')
        self.assertEqual(selections[1]['status'],'duplicate')
        self.assertEqual(selections[-1]['status'],'unavailable')
        f['payload']^=255;f['label']=1
        self.assertEqual(selections,clean.select_windows(f,[.1,.5,.9,1.1]))

    def test_population_exact_ties_support_remainders_and_calibration_no_flags(self):
        for with_flags in (False,True):
            result=clean.population_attribution(*saved_fixture(with_flags))
            first=result['models'][clean.NAMES[0]]
            self.assertEqual(first['finite_scored_valid_windows'],3)
            self.assertEqual(first['representative_ID_counts']['1'],3)
            self.assertEqual(first['tied_maximum_ID_incidences']['1'],3)
            self.assertEqual(first['tied_maximum_ID_incidences']['2'],2)
            self.assertEqual(first['crossing_frame_ID_counts']['1'],2)
            self.assertEqual(first['crossing_frame_ID_counts']['2'],1)
            self.assertEqual(first['flag_source'],'saved_test_flags_exact' if with_flags else 'derived_frozen_cutoff')
            last=result['models'][clean.NAMES[-1]]
            self.assertEqual(last['unscored_valid_windows'],3);self.assertEqual(last['finite_scored_valid_windows'],0)
            self.assertEqual(sum(last['representative_ID_counts'].values()),0)
            self.assertEqual(last['unsupported_valid_windows'],3)

    def test_corrupt_saved_test_flags_or_maxima_fail_closed(self):
        args=list(saved_fixture(True));args[4]['flag'][0,0]=False
        with self.assertRaises(ValueError):clean.population_attribution(*args)
        args=list(saved_fixture(False));args[4]['score'][1,0]+=1
        with self.assertRaises(ValueError):clean.population_attribution(*args)

    def test_codec_negative_factors_signed_bounds_masks_and_rounding(self):
        spec=dict(kind='signal',positions=list(range(4)),signed=True,factor=-2.,offset=3.)
        self.assertEqual(clean.codec_bounds(spec),(-11.,19.))
        self.assertEqual(clean.codec_bounds(dict(kind='byte',mask=0x28)),(0.,40.))
        scope=clean.codec_prediction_scope(19.0000001,spec)
        self.assertTrue(scope['prediction_outside_codec']);self.assertGreater(scope['prediction_overshoot'],0)
        self.assertGreater(scope['float32_codec_endpoint_spacing'],scope['prediction_overshoot'])

    def test_persistence_mask_presence_and_normalization_qualifiers(self):
        slots=2;x=np.zeros(4*slots+4,np.float32);y=np.array([2,3],np.float32);active=np.array([True,True])
        x[0]=1;x[slots]=1;x[2*slots+1]=1
        self.assertEqual(clean.persistence_trace(x,y,active,0,slots)['persistence_squared_standardized_error'],1)
        self.assertFalse(clean.persistence_trace(x,y,active,1,slots)['persistence_available'])
        active[0]=False;self.assertFalse(clean.persistence_trace(x,y,active,0,slots)['persistence_available'])
        layout=Layout({},[1],'raw');norm={1:dict(mean=np.zeros(8),scale=np.ones(8),count=np.zeros(8))};zero=np.zeros(8)
        records=clean.accepted.fields_record(layout,1,zero,zero,zero,np.ones(8,bool),zero,zero,norm)
        self.assertEqual(records[0]['raw_std_status'],'unavailable_no_observations')

    def test_all_reference_inputs_strictly_past_and_fresh_future_mutation(self):
        f,layout,norm=fixture('decoded');rows=np.array([0,2,8,13,17]);cap=StreamingCapture(f,layout)
        self.assertGreater(clean.assert_causal_history(cap,rows,True),0)
        row=13;baseline=cap.build(np.array([row]),norm,True)
        future=f.copy();future['payload'][row:]^=255
        fresh=StreamingCapture(future,layout).build(np.array([row]),norm,True)
        for i in (0,2,3):np.testing.assert_array_equal(baseline[i],fresh[i])
        overlay=StreamingCapture(f,layout);overlay.frames=clean.CurrentFutureMutation(f,row)
        mutated=overlay.build(np.array([row]),norm,True)
        for i in (0,2,3):np.testing.assert_array_equal(baseline[i],mutated[i])
        self.assertFalse(np.array_equal(baseline[1],mutated[1]))

    def test_foreign_numerical_owner_blocks_preflight_and_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);experiment=root/'experiment';experiment.mkdir();evaluation=experiment/'evaluation-v5';evaluation.mkdir()
            foreign=dict(pid=123,kind='foreign');(root/'EXPERIMENT_LEDGER.json').write_text(json.dumps(dict(owned_numerical_job=foreign)))
            out=experiment/'clean-attribution-001';args=SimpleNamespace(evaluation=str(evaluation),out=str(out),core_audit='missing',events_audit='missing')
            with patch.object(clean,'ROOT',root),patch.object(clean,'frozen_inputs') as preflight:
                with self.assertRaises(ValueError):clean.execute(args)
                preflight.assert_not_called()
            self.assertFalse(out.exists());self.assertEqual(json.loads((root/'EXPERIMENT_LEDGER.json').read_text())['owned_numerical_job'],foreign)

    def test_structural_count_zero_is_separate_from_scale_floor(self):
        totals={mode+'_all_present_bits_structurally_represented_frames':27414978 for mode in ('raw','decoded')}
        totals.update({mode+'_unknown_id_separate_novelty_frames':1005 for mode in ('raw','decoded')})
        clean.validate_structural_totals(totals)
        for key in ('decoded_untrained_active_frames','raw_normalization_count_unavailable_frames','decoded_zero_payload_no_active_field_frames'):
            invalid=dict(totals);invalid[key]=1
            with self.assertRaises(ValueError):clean.validate_structural_totals(invalid)


if __name__=='__main__':unittest.main()
