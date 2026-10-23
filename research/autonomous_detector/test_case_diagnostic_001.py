"""Analytic fixtures only: no captured traffic, checkpoints, or Torch import."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from decoder import Signal
from features import Capture, Layout
from test_inference_features import fixture
from case_diagnostic_001 import (BRIEF, choose_cases, earliest_window, select_anchors,
    bit_mapping, row_account, window_account, sparse_capture, CurrentMutation,
    fields_record, prerequisites, lease, execute, ATOL, RTOL)
import case_diagnostic_001 as diagnostic


class CaseDiagnosticTests(unittest.TestCase):
    def test_unequal_field_counts_are_row_means_not_pooled_sse(self):
        prediction=np.array([[2,100],[2,2]],np.float32);target=np.zeros_like(prediction)
        mask=np.array([[True,False],[True,True]])
        score,error,count,share=row_account(prediction,target,mask,np.ones(2,np.int64))
        np.testing.assert_array_equal(score,[4,4]);np.testing.assert_array_equal(count,[1,2])
        np.testing.assert_array_equal(share.sum(1),score)
        self.assertEqual(float(np.where(mask,error,0).sum()),12)
        self.assertNotEqual(float(np.where(mask,error,0).sum()),float(score.max()))

    def test_all_or_channels_ties_and_invalid_geometry(self):
        for residual,novel,unsupported in ((False,False,False),(True,False,False),(False,True,False),(False,False,True),(True,True,True)):
            scores=np.array([2,2] if residual else [0,0],np.float32)
            result=window_account(scores,np.array([novel,False]),np.array([False,unsupported]),1,False)
            self.assertEqual(result['raw_flag'],residual or novel or unsupported)
            self.assertFalse(result['eligible_alert']);self.assertEqual(result['tied_peaks'],[0,1]);self.assertEqual(result['peak'],0)
        with self.assertRaises(ValueError):window_account(np.array([np.nan]),np.array([False]),np.array([False]),1,True)
        novelty_only=window_account(np.array([np.nan]),np.array([True]),np.array([False]),1,True)
        self.assertTrue(novelty_only['raw_flag']);self.assertIsNone(novelty_only['score'])
        saved=np.array([1,1.000001],np.float32);replay=saved[::-1].copy()
        self.assertTrue(np.allclose(saved,replay,atol=ATOL,rtol=RTOL))
        a=window_account(saved,np.zeros(2,bool),np.zeros(2,bool),2,True)
        b=window_account(replay,np.zeros(2,bool),np.zeros(2,bool),2,True)
        self.assertEqual(a['peak'],1);self.assertEqual(b['peak'],0)

    def test_anchor_offsets_are_from_published_onset_and_never_relocated(self):
        f=np.zeros(160,[('timestamp','f8'),('label','i1'),('can_id','i8')]);f['timestamp']=np.arange(160)/100;f['can_id']=1
        f['label'][[30,45,110,130]]=1
        result=select_anchors(f,[.2,1.4],'0x1')
        self.assertEqual(result['anchors'][0]['row'],30)
        self.assertEqual(result['anchors'][1]['row'],45) # onset+.25, not firstpositive+.25
        self.assertEqual(result['anchors'][2]['row'],130)
        self.assertEqual(result['anchors'][3]['row'],110)
        self.assertEqual(result['anchors'][4]['status'],'duplicate')
        self.assertEqual(earliest_window(64,160),1)
        self.assertIsNone(earliest_window(150,150))
        empty=select_anchors(f,[2,3],'0x1');self.assertTrue(all(a['status']=='unavailable' for a in empty['anchors']))
        wildcard=select_anchors(f,[.2,1.4],'*')
        self.assertIsNone(wildcard['pre_event_target_row']);self.assertEqual(wildcard['pre_event_target_status'],'wildcard_no_single_target_ID')
        f['label']=0;f['label'][64]=1;f['timestamp'][50:]+=2
        gap=select_anchors(f,[2.6,3.0],'0x1')['anchors'][0]
        self.assertEqual(gap['row'],64);self.assertEqual(gap['window'],1)
        self.assertEqual(gap['window_status'],'invalid_bus_gap') # never relocate to valid window2

    def test_fixed_six_original_five_derived_definitions(self):
        brief=json.loads(BRIEF.read_text());published=[];segments=[]
        for d in brief['case_selection']['original_captures']:
            for suffix in ('','_masquerade'):
                if suffix and d['family']=='fuzzing':continue
                name=d['capture']+suffix
                published.append(dict(id=name,family=d['family'],interval_timebase='capture_elapsed',attack_intervals=[d['published_interval_elapsed_s']],attack_patterns=[dict(id='XXX' if d['target_ID']=='*' else d['target_ID'],data=d['label_pattern'])]))
                segments.append(dict(capture=name,split='test',role='attack',family=d['family']))
        self.assertEqual(len(choose_cases(brief,dict(captures=published),dict(segments=segments))),11)
        published[0]['attack_patterns'][0]['data']='0'*16
        with self.assertRaises(ValueError):choose_cases(brief,dict(captures=published),dict(segments=segments))

    def test_pattern_support_conserved_not_guessed_physical_semantics(self):
        layout=Layout({1:[Signal('anonymous',16,1,True,False)]},[1,2],'decoded')
        mapping=bit_mapping(layout,1,'XXXX04XXXXXXXXXX',8)
        self.assertEqual(mapping['pattern_active_bits'],list(range(16,24)))
        self.assertFalse(mapping['unsupported_bits'])
        self.assertEqual(mapping['reverse_pattern_contrast_bit'],19)
        unknown=bit_mapping(layout,99,'XXXX04XXXXXXXXXX',8)
        self.assertEqual(unknown['unsupported_bits'],list(range(16,24)))
        self.assertEqual(bit_mapping(layout,1,'XXXX04XXXXXXXXXX',2)['pattern_active_bits'],[])
        partial=Layout({1:[Signal('wide',0,16,True,False)]},[1],'decoded')
        mapping=bit_mapping(partial,1,'04XXXXXXXXXXXXXX',1)
        self.assertEqual(mapping['unsupported_bits'],list(range(8)))
        self.assertFalse(mapping['candidate_fields'][0]['active'])
        partial=Layout({1:[Signal('wide',8,16,True,False)]},[1],'decoded')
        mapping=bit_mapping(partial,1,'XX04XXXXXXXXXXXX',2)
        self.assertEqual(mapping['unsupported_bits'],list(range(8,16)))
        f=np.zeros(1,[('payload','u1',(8,)),('can_id','i8'),('dlc','i2')]);f['can_id']=1;f['dlc']=2
        # Residual byte0 is active, so frame-level no-active support cannot
        # stand in for target-specific partial-field coverage accounting.
        self.assertTrue(partial.decode(f)[1].any())

    def test_sparse_state_exact_reference_for_all_views_and_queries(self):
        for mode in ('raw','decoded'):
            f,layout,norm=fixture(mode)
            # No bus gap, but ID3 becomes >1s stale: preserve presence with clipped age.
            f['timestamp'][8:]=[.6,.7,.8,.9,1.,1.1,1.2,1.6,1.7,1.8]
            for frames in (f,fixture(mode)[0]):
                rows=np.array([17,2,2,0,9,8,4,7,16])
                sparse=sparse_capture(frames,layout,rows)
                reference=Capture(frames,layout)
                for context in (False,True):
                    a=reference.build(rows,norm,context);b=sparse.build(rows,norm,context)
                    for x,y in zip(a,b):np.testing.assert_array_equal(x,y)

    def test_current_mutation_preserves_exact_past_feature_inputs(self):
        f,layout,norm=fixture('decoded');row=13;sparse=sparse_capture(f,layout,np.array([row]))
        expected=sparse.build(np.array([row]),norm,True)
        sparse.frames=CurrentMutation(f,row);actual=sparse.build(np.array([row]),norm,True)
        np.testing.assert_array_equal(expected[0],actual[0]);np.testing.assert_array_equal(expected[2],actual[2]);np.testing.assert_array_equal(expected[3],actual[3])
        self.assertFalse(np.array_equal(expected[1],actual[1]))

    def test_unrelated_unknown_id_state_is_bounded(self):
        dtype=[('timestamp','f8'),('can_id','i8'),('dlc','i2'),('payload','u1',(8,))]
        f=np.zeros(302,dtype);f['timestamp']=np.arange(len(f))/1000;f['can_id']=np.arange(10000,10302);f['dlc']=8
        f['can_id'][[0,100,301]]=1;f['can_id'][[1,299,300]]=999
        layout=Layout({},[1],'raw');normalization={1:dict(mean=np.zeros(8),scale=np.ones(8))}
        rows=np.array([300,301]);sparse=sparse_capture(f,layout,rows)
        self.assertEqual(sparse.diagnostic_state['tracked_id_bound'],2)
        self.assertLessEqual(sparse.diagnostic_state['maximum_tracked_ids'],2)
        self.assertLess(sparse.diagnostic_state['retained_source_rows'],10)
        for context in (False,True):
            expected=Capture(f,layout).build(rows,normalization,context)
            actual=sparse.build(rows,normalization,context)
            for a,b in zip(expected,actual):np.testing.assert_array_equal(a,b)

    def test_scale_floor_does_not_invent_raw_std(self):
        layout=Layout({},[1],'raw');norm={1:dict(mean=np.zeros(8),scale=np.array([1,2,1,1,1,1,1,1]),count=np.ones(8))}
        values=np.zeros(8);active=np.ones(8,bool)
        fields=fields_record(layout,1,values,values,values,active,values,values,norm)
        self.assertIsNone(fields[0]['training_raw_std']);self.assertEqual(fields[1]['training_raw_std'],2)
        norm[1]['mean'][0]=2**41
        prediction=np.zeros(8,np.float32);prediction[0]=1
        fields=fields_record(layout,1,values,prediction,values,active,values,values,norm)
        self.assertEqual(fields[0]['prediction'],2**41+1)
        norm[1]['count'][0]=0
        fields=fields_record(layout,1,values,prediction,values,active,values,values,norm)
        self.assertEqual(fields[0]['raw_std_status'],'unavailable_no_observations')
        self.assertFalse(fields[0]['fitting_field_observed']);self.assertIsNone(fields[0]['training_raw_std'])

    def test_incomplete_evaluation_and_owned_lease_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'FROZEN.json').write_text(json.dumps(dict(schema='causal-evaluation-v4')))
            with self.assertRaises(ValueError):prerequisites(root,root/'missing-core',root/'missing-events',lambda:None)
            (root/'EXPERIMENT_LEDGER.json').write_text(json.dumps(dict(owned_numerical_job=dict(pid=123))))
            with self.assertRaises(ValueError):
                with lease(root):self.fail('Cannot acquire owned numerical worker')
            self.assertFalse((root/'COORDINATOR.lock').exists())
        self.assertEqual((ATOL,RTOL),(1e-5,1e-5))

    def test_blocked_execution_creates_no_output_and_preserves_attempts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);experiment=root/'experiment';experiment.mkdir();evaluation=experiment/'evaluation-v5';evaluation.mkdir()
            out=experiment/'case-diagnostic-001';ledger=root/'EXPERIMENT_LEDGER.json'
            ledger.write_text(json.dumps(dict(owned_numerical_job=dict(pid=123))))
            args=SimpleNamespace(evaluation=str(evaluation),out=str(out),core_audit='absent',events_audit='absent')
            with patch.object(diagnostic,'ROOT',root):
                with self.assertRaises(ValueError):execute(args)
            self.assertFalse(out.exists())
            ledger.write_text(json.dumps(dict(owned_numerical_job=None)))
            (root/'COORDINATOR.lock').write_text(json.dumps(dict(pid=123)))
            with patch.object(diagnostic,'ROOT',root):
                with self.assertRaises(FileExistsError):execute(args)
            self.assertFalse(out.exists());(root/'COORDINATOR.lock').unlink()
            # A failed source-only preflight leaves no output; no Torch imports.
            with patch.object(diagnostic,'ROOT',root),patch.object(diagnostic,'prerequisites',side_effect=ValueError('not audited')):
                with self.assertRaisesRegex(ValueError,'not audited'):execute(args)
            self.assertFalse(out.exists())
            out.mkdir();failure=out/'FAILURE.json';failure.write_text('preserve-original-failure')
            args.out=str(experiment/'case-diagnostic-001-attempt-2')
            fake_brief=root/'brief.json';fake_brief.write_text(json.dumps(dict(immutable_sources=dict(prepared_root=str(root),attack_manifest=str(root/'published.json')))))
            (root/'metadata.json').write_text('{}');(root/'published.json').write_text('{}')
            original_write=diagnostic.write
            def injected_write(path,value):
                if Path(path).name=='CASE_SELECTION.json':raise RuntimeError('injected after fresh attempt starts')
                return original_write(path,value)
            with patch.object(diagnostic,'ROOT',root),patch.object(diagnostic,'BRIEF',fake_brief),patch.object(diagnostic,'prerequisites',return_value={}),patch.object(diagnostic,'choose_cases',return_value=[]),patch.object(diagnostic,'write',injected_write):
                with self.assertRaisesRegex(RuntimeError,'fresh attempt'):execute(args)
            self.assertEqual(failure.read_text(),'preserve-original-failure')
            self.assertTrue((Path(args.out)/'FAILURE.json').exists())
            self.assertIsNone(json.loads(ledger.read_text())['owned_numerical_job'])


if __name__=='__main__':unittest.main()
