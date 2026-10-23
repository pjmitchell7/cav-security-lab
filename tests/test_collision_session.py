"""Research capture/session regressions, using the existing CARLA test double."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_direct_session as doubles
from cavlab.guidance import Guidance


class CollisionSessionTests(unittest.TestCase):
    def create(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        world,tm=doubles.World(),doubles.TrafficManager()
        module=doubles.load_session_module(world,tm);module.ROOT=Path(temp.name)
        with patch.object(module.threading,'Thread',doubles.DormantThread):
            session=module.Session('no-server',0,8000,output=lambda s:None)
        session.select(1)
        def cleanup():
            for a in world.actors.values():a.fail_control=False
            if not session.log_file.closed:session.close()
        self.addCleanup(cleanup)
        return session,world

    def collision(self,s,w):
        s._collision(SimpleNamespace(actor=w.actors[1],other_actor=w.actors[2],
            frame=101,timestamp=10.05,normal_impulse=doubles.Vector(3,4)))
        w.frame=102;w.time=10.1;s._drain_collisions()
        return s.collision_reports[-1]

    def test_capture_uses_one_world_snapshot_without_actor_rpc_reads(self):
        s,w=self.create();observation=SimpleNamespace(
            get_transform=lambda:SimpleNamespace(location=doubles.Vector(1,2,3),rotation=SimpleNamespace(yaw=5,roll=6,pitch=7)),
            get_velocity=lambda:doubles.Vector(3,4,0))
        snapshot=SimpleNamespace(frame=90,timestamp=SimpleNamespace(elapsed_seconds=9.5),
                                 find=lambda identity:observation if identity==1 else None)
        with patch.object(w.actors[1],'get_velocity',side_effect=AssertionError('live actor RPC is incoherent')):
            s._on_snapshot(snapshot)
        s._drain_motion();report=self.collision(s,w)
        before=report['before']['actors']['1']
        self.assertEqual(before['frame'],90);self.assertEqual(before['speed_kmh'],18.)
        self.assertEqual(before['position'],dict(x=1.,y=2.,z=3.))
        self.assertEqual(before['roll_deg'],6.)

    def test_coast_submits_released_inputs_without_velocity_override(self):
        s,w=self.create();s.start_direct(100,follow_road=False,collision_response='coast')
        report=self.collision(s,w)
        for actor in [w.actors[1],w.actors[2]]:
            control=actor.controls[-1]
            self.assertEqual((control.throttle,control.brake,control.steer,control.hand_brake),(0,0,0,False))
            self.assertEqual(actor.velocity_overrides,[])
        applied=report['context']['applied_response']
        self.assertEqual(applied['status'],'submitted');self.assertEqual(applied['actor_ids'],[1,2])
        self.assertEqual(applied['frame'],102);self.assertAlmostEqual(applied['response_delay_s'],.05)
        self.assertIn('later ticks',applied['timing'])

    def test_freeze_records_imposed_velocity_and_braking(self):
        s,w=self.create();s.start_direct(100,follow_road=False,collision_response='freeze')
        report=self.collision(s,w)
        self.assertIn('post_impact_motion_confounded_by_freeze',report['quality_flags'])
        for actor in [w.actors[1],w.actors[2]]:
            self.assertEqual(actor.velocity_overrides[-1].length(),0)
            self.assertEqual(actor.angular_overrides[-1].length(),0)
            self.assertEqual(actor.controls[-1].brake,1)

    def test_unchanged_records_no_collision_response_submission(self):
        s,w=self.create();s.start_direct(100,follow_road=False,collision_response='unchanged')
        controls=[len(w.actors[i].controls) for i in [1,2]]
        report=self.collision(s,w)
        self.assertIsNone(report['context']['applied_response']);self.assertFalse(s.direct_crashed)
        self.assertEqual([len(w.actors[i].controls) for i in [1,2]],controls)

    def test_response_rpc_failure_remains_visible_in_reports(self):
        s,w=self.create();s.start_direct(100,follow_road=False,collision_response='coast')
        w.actors[2].fail_control=True
        report=self.collision(s,w)
        self.assertEqual(report['context']['applied_response']['status'],'partially submitted')
        self.assertTrue(report['context']['applied_response']['errors'])
        self.assertTrue(any('command failure' in f for f in report['quality_flags']))

    def test_operator_controls_interrupt_without_erasing_previous_report(self):
        actions=[('speed',lambda s:s.start_direct(30,follow_road=False)),
                 ('steering',lambda s:s.start_direct(100,steer=.2,follow_road=False)),
                 ('brake',lambda s:s.brake_direct()),('autopilot',lambda s:s.release_direct()),
                 ('selection',lambda s:s.select(2)),('close',lambda s:s.close())]
        for name,action in actions:
            with self.subTest(action=name):
                s,w=self.create();s.start_direct(100,follow_road=False,collision_response='coast')
                report=self.collision(s,w);action(s)
                self.assertEqual(report['status'],'interrupted')
                self.assertTrue(report['interruption_reason'])
                self.assertEqual(report['checkpoints']['post_3s']['status'],'unavailable')
                path=s.run_dir/'collisions'/(report['collision_id']+'.json')
                self.assertEqual(json.loads(path.read_text())['status'],'interrupted')
                self.assertIn(report,s.collision_reports)

    def test_guidance_change_and_expiry_interrupt_capture(self):
        for expiry in [False,True]:
            with self.subTest(expiry=expiry):
                s,w=self.create();s.submit(Guidance('speed',20))
                report=self.collision(s,w)
                if expiry:s.clear()
                else:s.submit(Guidance('speed',25))
                self.assertEqual(report['status'],'interrupted')
                self.assertIn('guidance',report['interruption_reason'])

    def test_callback_after_selection_is_excluded_from_new_actor_reports(self):
        s,w=self.create();sensor=s.collision_sensor;s.select(2)
        sensor.callback(SimpleNamespace(actor=w.actors[1],other_actor=w.actors[2],
            frame=101,timestamp=10.05,normal_impulse=doubles.Vector(3,4)))
        s._drain_collisions();self.assertEqual(s.collision_reports,[])
        events=[json.loads(line) for line in (s.run_dir/'events.jsonl').read_text().splitlines()]
        self.assertTrue(any(e['event']=='collision_contact_excluded' for e in events))

    def test_export_callback_uses_original_closed_session_after_reconnect(self):
        from cavlab import carla_gui as gui
        first,w=self.create();first.start_direct(100,follow_road=False,collision_response='coast')
        report=self.collision(first,w);first.close()
        second,_=self.create()
        class ListDouble:
            def __init__(self):self.rows=[];self.selection=()
            def get(self,*args):return tuple(self.rows)
            def yview(self):return (0.,1.)
            def delete(self,*args):self.rows=[]
            def insert(self,_where,label):self.rows.append(label)
            def selection_set(self,index):self.selection=(index,)
            def activate(self,index):pass
            def yview_moveto(self,value):pass
            def curselection(self):return self.selection
        panel=gui.CarlaPanel.__new__(gui.CarlaPanel)
        panel.session=first;panel.report_cache={};panel.report_sessions={};panel.report_keys=[]
        panel.active_report_key=None;panel.report_list=ListDouble();panel.messages=[];panel.hints=[]
        panel.report_hint_var=SimpleNamespace(set=panel.hints.append)
        panel._render_collision_report=lambda:None
        panel._feed_line=lambda *args:panel.messages.append(args)
        panel._async=lambda work,done,*args:done(work())
        panel._sync_collision_reports()
        original_key=panel.active_report_key
        panel.session=second;panel._sync_collision_reports()
        self.assertIs(panel.report_sessions[original_key],first)
        self.assertEqual(panel.active_report_key,original_key)
        with patch.object(gui.os,'startfile') as opened:
            panel.export_collision_report(open_html=True)
        opened.assert_called_once()
        path=Path(opened.call_args[0][0])
        self.assertTrue(path.is_file());self.assertEqual(path.parent,first.run_dir/'collisions')
        self.assertEqual(json.loads(path.with_suffix('.json').read_text())['status'],'interrupted')
        self.assertTrue(first.log_file.closed)


if __name__=='__main__':unittest.main()
