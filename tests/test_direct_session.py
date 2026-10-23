"""Session regressions against an in-memory CARLA double; never contact a server."""

import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from cavlab.guidance import Guidance


class Vector:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z

    def length(self):
        return math.sqrt(self.x ** 2 + self.y ** 2 + self.z ** 2)


class Transform:
    def __init__(self, location=None, rotation=None):
        self.location = location or Vector()
        self.rotation = rotation or SimpleNamespace(yaw=0.0, pitch=0.0)

    def get_forward_vector(self):
        return Vector(1.0)


class Actor:
    def __init__(self, actor_id, role="autopilot", type_id="vehicle.test"):
        self.id = actor_id
        self.type_id = type_id
        self.attributes = {"role_name": role}
        self.is_alive = True
        self.velocity = Vector()
        self.transform = Transform()
        self.controls = []
        self.autopilot = []
        self.velocity_overrides = []
        self.angular_overrides = []
        self.physics = []
        self.constant_velocity_disabled = 0
        self.fail_control = False

    def get_velocity(self):
        return self.velocity

    def get_transform(self):
        return self.transform

    def get_location(self):
        return self.transform.location

    def get_speed_limit(self):
        return 30.0

    def apply_control(self, control):
        if self.fail_control:
            raise RuntimeError("actor RPC failed")
        self.controls.append(control)

    def set_autopilot(self, enabled, port):
        self.autopilot.append((enabled, port))

    def disable_constant_velocity(self):
        self.constant_velocity_disabled += 1

    def set_simulate_physics(self, enabled):
        self.physics.append(enabled)

    def set_target_velocity(self, value):
        self.velocity_overrides.append(value)

    def set_target_angular_velocity(self, value):
        self.angular_overrides.append(value)


class Sensor:
    def __init__(self):
        self.callback = None
        self.stopped = False
        self.destroyed = False

    def listen(self, callback):
        self.callback = callback

    def stop(self):
        self.stopped = True

    def destroy(self):
        self.destroyed = True


class TrafficManager:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda *args: self.calls.append((name, args))


class World:
    def __init__(self):
        self.time = 10.0
        self.frame = 100
        self.actors = {1: Actor(1), 2: Actor(2), 3: Actor(3, role="hero")}
        self.sensors = []
        self.fail_sensor = False
        self.road_map = SimpleNamespace(name="FakeTown", get_waypoint=lambda *a, **kw: None)
        self.original_view = Transform()
        self.views = []
        self.spectator = SimpleNamespace(get_transform=lambda: self.original_view,
                                         set_transform=self.views.append)

    def get_map(self):
        return self.road_map

    def get_actor(self, actor_id):
        return self.actors.get(actor_id)

    def get_actors(self):
        return SimpleNamespace(filter=lambda pattern: list(self.actors.values()))

    def get_snapshot(self):
        return SimpleNamespace(frame=self.frame,
                               timestamp=SimpleNamespace(elapsed_seconds=self.time))

    def get_spectator(self):
        return self.spectator

    def get_blueprint_library(self):
        return SimpleNamespace(find=lambda name: name)

    def try_spawn_actor(self, *args, **kwargs):
        if self.fail_sensor:
            return None
        sensor = Sensor()
        self.sensors.append(sensor)
        return sensor


class DormantThread:
    def __init__(self, **kwargs):
        self.target = kwargs["target"]

    def start(self):
        pass

    def join(self, timeout=None):
        pass


def load_session_module(world, tm):
    fake = ModuleType("carla")
    fake.Vector3D = Vector
    fake.Location = Vector
    fake.Transform = Transform
    fake.Rotation = lambda **kw: SimpleNamespace(**kw)
    fake.VehicleControl = lambda **kw: SimpleNamespace(**kw)
    fake.LaneType = SimpleNamespace(Driving=1)
    fake.Client = lambda *args: SimpleNamespace(
        set_timeout=lambda value: None, get_world=lambda: world,
        get_trafficmanager=lambda port: tm, get_server_version=lambda: "fake-only")
    source = Path(__file__).resolve().parents[1] / "cavlab" / "carla_console.py"
    spec = importlib.util.spec_from_file_location("cavlab._fake_session_test", source)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"carla": fake}):
        spec.loader.exec_module(module)
    return module


class DirectSessionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.world, self.tm = World(), TrafficManager()
        self.module = load_session_module(self.world, self.tm)
        self.module.ROOT = Path(self.tmp.name)
        self.messages = []
        with patch.object(self.module.threading, "Thread", DormantThread):
            self.session = self.module.Session("no-server", 0, 8000, output=self.messages.append)
        self.session.select(1)
        self.actor = self.world.actors[1]
        self.addCleanup(self.finish_session)

    def finish_session(self):
        for actor in self.world.actors.values():
            actor.fail_control = False
        if not self.session.log_file.closed:
            self.session.close()

    def events(self, name):
        content = (self.session.run_dir / "events.jsonl").read_text(encoding="utf-8")
        return [row for row in map(json.loads, content.splitlines()) if row["event"] == name]

    def contact(self, actor=None, other=None, timestamp=None, frame=101, sensor=None):
        event = SimpleNamespace(actor=actor or self.actor,
                                other_actor=other or self.world.actors[2],
                                timestamp=self.world.time if timestamp is None else timestamp,
                                frame=frame, normal_impulse=Vector(3, 4))
        (sensor or self.session.collision_sensor).callback(event)

    def test_takeover_clears_guidance_and_uses_controls_with_physics(self):
        self.session.submit(Guidance("speed", 80))
        self.session.start_direct(100, steer=-0.4, follow_road=False)
        self.assertIsNone(self.session.active)
        self.assertIsNone(self.session.active_until_sim)
        self.assertEqual(self.actor.autopilot[-1], (False, 8000))
        self.assertEqual(self.actor.physics[-1], True)
        self.assertEqual(self.actor.constant_velocity_disabled, 1)
        self.assertEqual(self.actor.controls[-1].steer, -0.4)
        self.assertGreater(self.actor.controls[-1].throttle, 0)
        self.assertEqual(self.actor.velocity_overrides, [])
        self.assertEqual(self.actor.angular_overrides, [])

    def test_replacing_100_with_1_brakes_immediately_and_keeps_takeover(self):
        self.session.start_direct(100, follow_road=False)
        self.actor.velocity = Vector(100 / 3.6)
        self.session.start_direct(1, follow_road=False)
        control = self.actor.controls[-1]
        self.assertEqual(control.throttle, 0.0)
        self.assertEqual(control.brake, 1.0)
        self.assertFalse(control.hand_brake)
        self.assertEqual(self.session.direct.target_kmh, 1)
        self.assertTrue(self.session.direct_restore_autopilot)
        self.assertTrue(all(not enabled for enabled, _ in self.actor.autopilot))

    def test_invalid_replacement_preserves_current_target_and_controls(self):
        self.session.start_direct(100, follow_road=False)
        controller, controls = self.session.direct, list(self.actor.controls)
        for kwargs in ({"speed_kmh": -1}, {"speed_kmh": 50, "steer": 3},
                       {"speed_kmh": 50, "pause_on_impact": "yes"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.session.start_direct(**kwargs)
            self.assertIs(self.session.direct, controller)
            self.assertEqual(self.actor.controls, controls)

    def test_brake_holds_zero_and_can_take_over_from_guidance(self):
        self.session.brake_direct()
        self.assertEqual(self.session.direct.target_kmh, 0)
        self.assertTrue(self.session.direct.holding_brake)
        self.assertEqual(self.actor.controls[-1].brake, 1)
        self.actor.velocity = Vector(10)
        self.session.start_direct(100, follow_road=False)
        self.session.brake_direct()
        self.assertEqual(self.session.direct.target_kmh, 0)
        self.assertEqual(self.actor.controls[-1].throttle, 0)
        self.assertEqual(self.actor.controls[-1].brake, 1)

    def test_enforce_blocks_guidance_but_direct_is_explicitly_separate(self):
        self.session.mode = "enforce"
        result = self.session.submit(Guidance("speed", 100))
        self.assertFalse(result["applied"])
        self.assertEqual(self.actor.controls, [])
        self.session.start_direct(100, follow_road=False)
        self.assertEqual(self.session.mode, "enforce")
        self.assertGreater(self.actor.controls[-1].throttle, 0)
        with self.assertRaisesRegex(ValueError, "Return to autopilot"):
            self.session.submit(Guidance("speed", 20))
        self.assertEqual(self.actor.autopilot[-1], (False, 8000))

    def test_target_switch_keeps_pre_switch_contact_and_excludes_late_old_sensor(self):
        old_sensor = self.session.collision_sensor
        self.session.start_direct(100, follow_road=False)
        self.contact(sensor=old_sensor)
        self.session.select(2)
        self.contact(sensor=old_sensor)
        self.session._drain_collisions()
        collisions = self.events("collision")
        self.assertEqual([event["actor_id"] for event in collisions], [1])
        self.assertIsNone(self.session.crash_summary)
        self.assertEqual(len(self.events("collision_contact_excluded")), 1)
        self.assertTrue(old_sensor.stopped and old_sensor.destroyed)
        self.assertEqual(self.actor.autopilot[-1], (True, 8000))
        self.contact(actor=self.world.actors[2], other=self.world.actors[3])
        self.session._drain_collisions()
        event = self.events("collision")[-1]
        self.assertEqual(event["actor_id"], 2)
        self.assertEqual(event["other_actor_id"], 3)
        self.assertEqual(event["impact_impulse"], 5)

    def test_wrong_actor_from_current_sensor_is_rejected(self):
        self.contact(actor=self.world.actors[3])
        self.session._drain_collisions()
        self.assertEqual(self.events("collision"), [])

    def test_persistent_contact_deduplicates_and_later_recontact_counts(self):
        for timestamp in (10.0, 10.5, 11.0, 11.8):
            self.contact(timestamp=timestamp)
        self.session._drain_collisions()
        self.assertEqual([row["sim_time_s"] for row in self.events("collision")], [10.0, 11.8])

    def test_impact_pause_holds_both_vehicles_and_restart_releases_them(self):
        self.session.start_direct(100, follow_road=False, pause_on_impact=True)
        self.contact()
        self.session._drain_collisions()
        other = self.world.actors[2]
        self.assertTrue(self.session.direct_crashed)
        self.assertEqual(set(self.session.held_vehicles), {1, 2})
        self.assertTrue(self.session.crash_summary["paused"])
        for actor in (self.actor, other):
            self.assertEqual(actor.velocity_overrides[-1].length(), 0)
            self.assertEqual(actor.angular_overrides[-1].length(), 0)
            self.assertEqual(actor.autopilot[-1], (False, 8000))
            self.assertTrue(actor.controls[-1].hand_brake)
        self.world.time += 1
        self.session.start_direct(30, follow_road=False)
        self.assertFalse(self.session.direct_crashed)
        self.assertEqual(self.session.held_vehicles, {})
        self.assertEqual(other.autopilot[-1], (True, 8000))
        self.assertFalse(other.controls[-1].hand_brake)
        self.assertEqual(self.actor.autopilot[-1], (False, 8000))

    def test_unpaused_impact_records_contact_without_overriding_physics(self):
        self.session.start_direct(100, follow_road=False, pause_on_impact=False)
        self.contact()
        self.session._drain_collisions()
        self.assertFalse(self.session.direct_crashed)
        self.assertFalse(self.session.crash_summary["paused"])
        self.assertEqual(self.session.held_vehicles, {})
        self.assertEqual(self.actor.velocity_overrides, [])
        self.assertEqual(self.world.actors[2].controls, [])

    def test_world_object_contact_is_identified_without_vehicle_hold(self):
        obstacle = Actor(99, role="", type_id="static.prop.streetbarrier")
        self.session.start_direct(30, follow_road=False)
        self.contact(other=obstacle)
        self.session._drain_collisions()
        self.assertEqual(self.session.crash_summary["other_type"], "static.prop.streetbarrier")
        self.assertEqual(set(self.session.held_vehicles), {1})

    def test_queued_contact_before_new_direct_attempt_does_not_pause_it(self):
        self.contact(timestamp=9.0, frame=99)
        self.session.start_direct(30, follow_road=False)
        self.session._drain_collisions()
        self.assertFalse(self.session.direct_crashed,
                         "a contact predating Start must not pause the new direct attempt")
        self.assertEqual(self.session.held_vehicles, {})

    def test_delayed_callback_from_before_start_does_not_pause_new_attempt(self):
        self.session.start_direct(30, follow_road=False)
        self.contact(timestamp=9.0, frame=99)
        self.session._drain_collisions()
        self.assertFalse(self.session.direct_crashed)
        self.assertFalse(self.events("collision")[-1]["paused"])
        self.assertEqual(self.session.held_vehicles, {})

    def test_return_to_autopilot_releases_brakes_and_held_vehicles(self):
        self.session.select(3)
        hero = self.world.actors[3]
        self.session.start_direct(100, follow_road=False)
        self.contact(actor=hero)
        self.session._drain_collisions()
        self.session.release_direct()
        self.assertIsNone(self.session.direct)
        self.assertFalse(self.session.direct_crashed)
        self.assertEqual(self.session.held_vehicles, {})
        self.assertEqual(hero.autopilot[-1], (True, 8000))
        self.assertEqual(hero.controls[-1].brake, 0)
        self.assertFalse(hero.controls[-1].hand_brake)

    def test_close_restores_owned_state_and_stops_late_callbacks(self):
        self.session.follow = True
        self.session.start_direct(100, follow_road=False)
        self.contact()
        self.session._drain_collisions()
        sensor = self.session.collision_sensor
        self.session.close()
        self.assertTrue(sensor.stopped and sensor.destroyed)
        self.assertTrue(self.session.log_file.closed)
        self.assertEqual(self.world.views[-1], self.world.original_view)
        self.assertEqual(self.actor.autopilot[-1], (True, 8000))
        self.assertEqual(self.world.actors[2].autopilot[-1], (True, 8000))
        self.assertFalse(self.actor.controls[-1].hand_brake)
        self.contact(sensor=sensor)
        self.assertTrue(self.session.collision_queue.empty())

    def test_close_preserves_manual_role_for_selected_and_contacted_vehicle(self):
        self.session.select(3)
        hero = self.world.actors[3]
        self.world.actors[2].attributes["role_name"] = "manual"
        self.session.start_direct(100, follow_road=False)
        self.contact(actor=hero)
        self.session._drain_collisions()
        self.session.close()
        self.assertEqual(hero.autopilot[-1], (False, 8000))
        self.assertTrue(all(not enabled for enabled, _ in self.world.actors[2].autopilot))
        self.assertFalse(hero.controls[-1].hand_brake)
        self.assertFalse(self.world.actors[2].controls[-1].hand_brake)

    def test_close_cleans_sensor_even_if_held_vehicle_rpc_fails(self):
        self.session.start_direct(100, follow_road=False)
        self.contact()
        self.session._drain_collisions()
        sensor = self.session.collision_sensor
        self.world.actors[2].fail_control = True
        try:
            self.session.close()
        except RuntimeError:
            pass
        self.assertTrue(sensor.stopped and sensor.destroyed,
                        "one actor cleanup failure must not leak the collision sensor")
        self.assertTrue(self.session.log_file.closed)

    def test_sensor_failure_is_recorded_truthfully(self):
        self.world.fail_sensor = True
        self.session.select(2)
        self.assertIsNone(self.session.collision_sensor)
        self.assertFalse(self.events("select")[-1]["collision_sensor"])

    def test_monitor_controls_advance_only_with_simulation_time(self):
        self.session.start_direct(100, follow_road=False)
        initial_count = len(self.actor.controls)
        real_stop = self.session.stopping
        world = self.world

        class ThreeIterations:
            count = 0

            def is_set(self):
                return self.count >= 3

            def wait(self, duration):
                self.count += 1
                if self.count == 2:
                    world.time += 0.1

        self.session.stopping = ThreeIterations()
        try:
            self.session._monitor()
        finally:
            self.session.stopping = real_stop
        self.assertEqual(len(self.actor.controls), initial_count + 1)
        self.assertEqual(self.events("monitor_error"), [])
        self.assertEqual(self.session.last_sample["control_mode"], "direct")

    def make_panel(self):
        """Build only panel state; no Tk root, window, or event loop is created."""
        source = Path(__file__).resolve().parents[1] / "cavlab" / "carla_gui.py"
        spec = importlib.util.spec_from_file_location("cavlab._fake_panel_test", source)
        gui = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"cavlab.carla_console": self.module}):
            spec.loader.exec_module(gui)
        panel = gui.CarlaPanel.__new__(gui.CarlaPanel)

        class Value:
            def __init__(self, value=""):
                self.value = value

            def set(self, value):
                self.value = value

            def get(self):
                return self.value

        class Window:
            shows = 0

            def winfo_exists(self):
                return True

            def deiconify(self):
                self.shows += 1

            def lift(self):
                pass

        class Banner:
            shows = 0

            def grid(self):
                self.shows += 1

        panel.session = self.session
        panel.busy = False
        panel.closing = False
        panel.pending_direct = None
        panel.pending_direct_after_impact = False
        panel.direct_status_var = Value()
        panel.impact_var = Value()
        panel.impact_detail_var = Value()
        panel.impact_banner = Banner()
        panel.impact_window = Window()
        panel.seen_impacts = set()
        panel.last_impact_event = None
        panel.errors = []
        panel._feed_line = lambda *args: None
        panel._update_direct_status = lambda: None

        def run(work, done=None, *args):
            try:
                result = work()
            except Exception as exc:
                panel.errors.append(exc)
            else:
                if done:
                    done(result)

        panel._async = run
        return panel

    def test_gui_latest_request_replaces_pending_target(self):
        panel = self.make_panel()
        panel.busy = True
        panel._queue_direct("start", {"speed_kmh": 100, "steer": 0, "follow_road": False})
        panel._queue_direct("start", {"speed_kmh": 1, "steer": 0, "follow_road": False})
        self.assertIsNone(self.session.direct)
        panel.busy = False
        panel._drain_direct()
        self.assertEqual(panel.errors, [])
        self.assertEqual(self.session.direct.target_kmh, 1)
        self.assertEqual(len(self.events("direct_target")), 1)
        self.assertIsNone(panel.pending_direct)

    def test_gui_pending_request_cannot_move_newly_selected_actor(self):
        panel = self.make_panel()
        panel.busy = True
        panel._queue_direct("start", {"speed_kmh": 100, "steer": 0, "follow_road": False})
        self.session.select(2)
        panel.busy = False
        panel._drain_direct()
        self.assertEqual(len(panel.errors), 1)
        self.assertIn("selected actor changed", str(panel.errors[0]))
        self.assertIsNone(self.session.direct)
        self.assertEqual(self.world.actors[2].controls, [])

    def test_gui_pending_target_cannot_resume_queued_impact(self):
        panel = self.make_panel()
        self.session.start_direct(100, follow_road=False)
        panel.busy = True
        panel._queue_direct("start", {"speed_kmh": 30, "steer": 0, "follow_road": False})
        self.contact()
        panel.busy = False
        panel._drain_direct()
        self.assertEqual(len(panel.errors), 1)
        self.assertIn("impact", str(panel.errors[0]).lower())
        self.assertTrue(self.session.direct_crashed)
        self.assertEqual(self.session.direct.target_kmh, 0)
        self.assertTrue(self.actor.controls[-1].hand_brake)

    def test_gui_callback_between_precheck_and_session_apply_cannot_resume_impact(self):
        panel = self.make_panel()
        self.session.start_direct(100, follow_road=False)
        original_drain = self.session._drain_collisions
        drains = []

        def race_callback():
            original_drain()
            drains.append(True)
            if len(drains) == 1:
                self.contact()

        with patch.object(self.session, "_drain_collisions", race_callback):
            panel._queue_direct("start", {"speed_kmh": 30, "steer": 0, "follow_road": False})
        self.assertGreaterEqual(len(drains), 2)
        self.assertEqual(len(panel.errors), 1)
        self.assertTrue(self.session.direct_crashed)
        self.assertEqual(self.session.direct.target_kmh, 0)

    def test_gui_fresh_request_after_impact_intentionally_resumes(self):
        panel = self.make_panel()
        self.session.start_direct(100, follow_road=False)
        self.contact()
        self.session._drain_collisions()
        self.world.frame += 10
        self.world.time += 1
        panel._queue_direct("start", {"speed_kmh": 30, "steer": 0, "follow_road": False})
        self.assertEqual(panel.errors, [])
        self.assertFalse(self.session.direct_crashed)
        self.assertEqual(self.session.direct.target_kmh, 30)
        self.assertEqual(self.session.held_vehicles, {})

    def test_gui_collision_banner_deduplicates_same_event(self):
        panel = self.make_panel()
        self.session.start_direct(100, follow_road=False)
        self.contact()
        self.session._drain_collisions()
        panel._show_impact(self.session.crash_summary)
        panel._show_impact(dict(self.session.crash_summary))
        self.assertEqual(panel.impact_banner.shows, 1)
        self.assertIn("FROZEN AFTER IMPACT", panel.impact_var.get())
        self.assertIn("Actor 1 contacted 2", panel.impact_var.get())

    def test_gui_delayed_notice_does_not_claim_resumed_actor_is_held(self):
        panel = self.make_panel()
        self.session.start_direct(100, follow_road=False)
        self.contact()
        self.session._drain_collisions()
        collision = dict(self.session.crash_summary)
        self.world.time += 1
        self.world.frame += 10
        self.session.start_direct(30, follow_road=False)
        panel._show_impact(collision)
        self.assertIn("LAST IMPACT", panel.impact_var.get())
        self.assertNotIn("The impact is held", panel.impact_detail_var.get())
        self.assertNotIn("no impact hold was applied", panel.impact_detail_var.get(),
                         "a historical hold must not be misrepresented as never applied")


if __name__ == "__main__":
    unittest.main()
