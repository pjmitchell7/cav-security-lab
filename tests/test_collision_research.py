"""Measurement/lifecycle/export regressions with analytic trajectories, no server."""
import copy
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest

from cavlab.collision_research import IncidentRecorder, export_report, format_report


def actor(identity, position=(0, 0, 0), velocity=(0, 0, 0), yaw=0, roll=0):
    return dict(actor_id=identity, type='vehicle.test',
                position=dict(zip('xyz', position)), velocity=dict(zip('xyz', velocity)),
                speed_kmh=math.sqrt(sum(v*v for v in velocity))*3.6,
                yaw_deg=yaw, roll_deg=roll, pitch_deg=0)


def snap(frame, timestamp, *actors):
    return dict(frame=frame, sim_time_s=timestamp,
                actors={str(a['actor_id']): a for a in actors})


def contact(frame=11, timestamp=1.0, other=2, impulse=(3, 4, 0)):
    return dict(frame=frame, sim_time_s=timestamp, actor_id=1, actor_type='vehicle.test',
                other_actor_id=other, other_type='vehicle.test' if other else 'world object',
                impulse_vector=dict(zip('xyz', impulse)), sensor_position=dict(x=0, y=0, z=1))


class CollisionResearchTests(unittest.TestCase):
    def initial(self, response='unchanged'):
        recorder=IncidentRecorder()
        recorder.add_snapshot(snap(10, .95, actor(1, (0,0,0), (3,4,0),179,-2),
                                   actor(2,(10,0,0),(1,0,0))))
        report,new=recorder.contact(contact(),dict(response=response,map='analytic'))
        self.assertTrue(new)
        return recorder,report

    def test_vector_outcomes_differ_from_scalar_speed_change(self):
        recorder,report=self.initial()
        recorder.add_snapshot(snap(12,1.1,actor(1,(3,4,0),(-3,4,0),-179,8),actor(2)))
        recorder.advance(12,1.1)
        outcome=report['metrics']['per_actor']['1']
        self.assertEqual(outcome['delta_v_mps'],dict(x=-6.,y=0.,z=0.))
        self.assertEqual(outcome['delta_v_magnitude_mps'],6.)
        self.assertEqual(outcome['speed_change_kmh'],0.)
        self.assertEqual(outcome['displacement_m'],5.)
        self.assertEqual(outcome['heading_change_deg'],2.)
        self.assertEqual(outcome['max_abs_roll_deg'],8.)
        self.assertAlmostEqual(report['metrics']['relative_speed_mps'],math.sqrt(20))
        self.assertEqual(report['metrics']['radial_closing_speed_mps'],2.)
        self.assertEqual(report['metrics']['peak_impulse_ns'],5.)

    def test_same_frame_snapshot_is_never_pre_contact(self):
        recorder=IncidentRecorder()
        recorder.add_snapshot(snap(11,1.,actor(1),actor(2)))
        report,_=recorder.contact(contact(),{})
        self.assertIsNone(report['before']['frame'])
        self.assertIn('no_strictly_pre_contact_snapshot',report['quality_flags'])
        self.assertIsNone(report['metrics']['relative_speed_mps'])

    def test_missing_actor_and_world_geometry_stay_unavailable(self):
        recorder=IncidentRecorder();recorder.add_snapshot(snap(10,.95,actor(1)))
        report,_=recorder.contact(contact(other=None),{})
        self.assertIsNone(report['metrics']['relative_speed_mps'])
        self.assertIsNone(report['metrics']['radial_closing_speed_mps'])
        self.assertIn('unknown_contact_target_identity',report['quality_flags'])
        self.assertNotIn('None',report['participants'])

    def test_pre_sample_age_and_trajectory_gaps_are_explicit(self):
        recorder=IncidentRecorder();recorder.add_snapshot(snap(2,0.,actor(1),actor(2)))
        report,_=recorder.contact(contact(),{})
        recorder.add_snapshot(snap(15,1.2,actor(1),actor(2)));recorder.advance(15,1.2)
        self.assertEqual(report['before']['age_s'],1.)
        self.assertIn('pre_contact_snapshot_older_than_250ms',report['quality_flags'])
        self.assertIn('trajectory_has_frame_gaps',report['quality_flags'])
        self.assertEqual(report['metrics']['per_actor']['1']['missing_frame_count'],12)

    def test_duplicate_and_secondary_contacts_group_by_selected_actor(self):
        recorder,report=self.initial()
        again,new=recorder.contact(contact(),{})
        self.assertIs(again,report);self.assertFalse(new)
        second,new=recorder.contact(contact(12,1.5,3,(0,0,12)),{})
        self.assertIs(second,report);self.assertFalse(new)
        self.assertEqual(report['metrics']['unique_contact_count'],2)
        self.assertEqual(report['metrics']['unique_target_count'],2)
        self.assertEqual(report['metrics']['peak_impulse_ns'],12.)
        third,new=recorder.contact(contact(13,2.251,2),{})
        self.assertTrue(new);self.assertIsNot(third,report)

    def test_observation_deadline_extends_from_last_contact(self):
        recorder,report=self.initial()
        recorder.contact(contact(12,1.7,3),{})
        recorder.add_snapshot(snap(20,4.,actor(1),actor(2),actor(3)))
        recorder.advance(20,4.)
        self.assertEqual(report['status'],'collecting')
        recorder.add_snapshot(snap(21,4.7,actor(1),actor(2),actor(3)))
        recorder.advance(21,4.7)
        self.assertEqual(report['status'],'complete')
        self.assertAlmostEqual(report['observation_deadline_sim_time_s'],4.7)

    def test_continuous_contacts_stop_at_ten_second_cap(self):
        recorder,report=self.initial()
        for step in range(1,21):
            t=1.+step*.5
            recorder.add_snapshot(snap(11+step,t,actor(1),actor(2)))
            recorder.contact(contact(11+step,t),{})
            recorder.advance(11+step,t)
        self.assertEqual(report['status'],'complete')
        self.assertEqual(report['observation_deadline_sim_time_s'],11.)
        self.assertTrue(report['prolonged_contact'])
        frozen=copy.deepcopy(report)
        recorder.contact(contact(32,11.5),{})
        recorder.add_snapshot(snap(33,12.,actor(1),actor(2)))
        self.assertEqual(report,frozen)

    def test_out_of_order_contacts_repair_strict_baseline(self):
        recorder=IncidentRecorder()
        for frame,t in [(9,.8),(10,.9),(11,1.)]:
            recorder.add_snapshot(snap(frame,t,actor(1),actor(2)))
        report,_=recorder.contact(contact(12,1.1),{})
        recorder.contact(contact(10,.95,3),{})
        self.assertEqual(report['start_frame'],10)
        self.assertEqual(report['before']['frame'],9)
        self.assertIn('contact_callbacks_arrived_out_of_order',report['quality_flags'])

    def test_checkpoint_uses_actual_sample_and_signed_offset(self):
        recorder,report=self.initial()
        recorder.add_snapshot(snap(20,2.4,actor(1),actor(2)));recorder.advance(20,2.4)
        checkpoint=report['checkpoints']['post_1s']
        self.assertAlmostEqual(checkpoint['sampling_offset_s'],.4)
        self.assertIn('checkpoint_sample_more_than_250ms_late',checkpoint['quality_flags'])
        recorder.add_snapshot(snap(30,3.9,actor(1),actor(2)));recorder.advance(31,4.1)
        checkpoint=report['checkpoints']['post_3s']
        self.assertEqual(checkpoint['status'],'measured_before_target')
        self.assertAlmostEqual(checkpoint['sampling_offset_s'],-.1)
        self.assertIn('checkpoint_uses_prior_sample',checkpoint['quality_flags'])

    def test_interrupted_observation_does_not_fabricate_three_seconds(self):
        recorder,report=self.initial()
        recorder.add_snapshot(snap(12,1.2,actor(1),actor(2)))
        recorder.interrupt('operator applied brake and hold',12,1.2)
        self.assertEqual(report['status'],'interrupted')
        self.assertEqual(report['interruption_reason'],'operator applied brake and hold')
        self.assertEqual(report['checkpoints']['post_3s']['status'],'unavailable')
        self.assertIn('observation_interrupted',report['quality_flags'])

    def test_response_interpretation_is_not_collision_only_causality(self):
        for mode,phrase in [('coast','Coast releases'),('freeze','Freeze explicitly changes'),('unchanged','Vehicle inputs were unchanged')]:
            _,report=self.initial(mode)
            self.assertIn(phrase,format_report(report))
            self.assertIn('not collision-only delta-v',report['measurement_note'])

    def test_reports_do_not_alias_input_snapshots_or_context(self):
        recorder=IncidentRecorder();a=actor(1);s=snap(10,.9,a,actor(2))
        recorder.add_snapshot(s);a['velocity']['x']=999
        context=dict(response='coast',requested_control=dict(target_kmh=30))
        report,_=recorder.contact(contact(),context);context['requested_control']['target_kmh']=999
        self.assertEqual(report['before']['actors']['1']['velocity']['x'],0)
        self.assertEqual(report['context']['requested_control']['target_kmh'],30)

    def test_json_csv_and_html_retain_measured_evidence_and_escape_text(self):
        recorder,report=self.initial('coast')
        recorder.add_snapshot(snap(12,1.1,actor(1,(1,2,3),(4,0,0)),actor(2)))
        recorder.advance(12,1.1)
        report['context']['map']='<script>alert("x")</script>'
        report['participants']['1']['type']='<img src=x onerror=alert(1)>'
        with tempfile.TemporaryDirectory() as d:
            paths=export_report(report,d)
            self.assertEqual(json.loads(Path(paths['json']).read_text(encoding='utf-8')),report)
            with Path(paths['csv']).open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),len(report['trajectory']))
            for actual,expected in zip(rows,report['trajectory']):
                self.assertEqual(int(actual['frame']),expected['frame'])
                for field in ['position','velocity']:
                    for axis in 'xyz':self.assertEqual(float(actual[field+'_'+axis]),expected[field][axis])
                self.assertEqual(actual['failure_state'],'')
            document=Path(paths['html']).read_text(encoding='utf-8')
            self.assertIn('<svg',document);self.assertIn('<polyline',document)
            self.assertIn('COLLECTING',document);self.assertIn('N s',document)
            self.assertIn('&lt;script&gt;',document);self.assertNotIn('<script>',document)
            self.assertNotIn('<img src=x',document)
            recorder.interrupt('session closed',12,1.2);export_report(report,d)
            self.assertEqual(json.loads(Path(paths['json']).read_text())['status'],'interrupted')

    def test_nonfinite_optional_values_export_as_null_and_safe_name(self):
        _,report=self.initial();report['collision_id']='../outside<script>'
        report['optional']=dict(unknown=float('nan'),infinite=float('inf'))
        with tempfile.TemporaryDirectory() as d:
            paths=export_report(report,d)
            for p in paths.values():self.assertEqual(Path(p).parent,Path(d).resolve())
            actual=json.loads(Path(paths['json']).read_text())
            self.assertEqual(actual['optional'],dict(unknown=None,infinite=None))


if __name__=='__main__':unittest.main()
