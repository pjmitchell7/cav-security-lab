"""Pure controller tests: no CARLA server or Python package is required."""

import math
from types import SimpleNamespace
import unittest

from cavlab.direct_drive import DirectDrive


def location(x=0.0, y=0.0, z=0.0):
    return SimpleNamespace(x=x, y=y, z=z)


class Actor:
    def __init__(self, speed_kmh=0.0, yaw=0.0):
        self.velocity = location(speed_kmh / 3.6)
        self.transform = SimpleNamespace(location=location(),
                                         rotation=SimpleNamespace(yaw=yaw))

    def get_velocity(self):
        return self.velocity

    def get_transform(self):
        return self.transform


class Waypoint:
    def __init__(self, x=0.0, y=0.0, successors=None):
        self.transform = SimpleNamespace(location=location(x, y))
        self.successors = successors or []
        self.lookahead = None

    def next(self, distance):
        self.lookahead = distance
        return self.successors


class RoadMap:
    def __init__(self, waypoint):
        self.waypoint = waypoint

    def get_waypoint(self, position, project_to_road=True):
        return self.waypoint


class DirectDriveTests(unittest.TestCase):
    def test_speed_control_changes_from_throttle_to_brake(self):
        controller = DirectDrive(100, follow_road=False)
        accelerate = controller.step(Actor(20), None, 0.1)
        self.assertEqual(accelerate["throttle"], 1.0)
        self.assertEqual(accelerate["brake"], 0.0)
        approach = controller.step(Actor(98), None, 0.1)
        self.assertGreater(approach["throttle"], 0.0)
        self.assertLess(approach["throttle"], 1.0)
        decelerate = controller.step(Actor(110), None, 0.1)
        self.assertEqual(decelerate["throttle"], 0.0)
        self.assertEqual(decelerate["brake"], 1.0)
        self.assertFalse(decelerate["hand_brake"])
        self.assertAlmostEqual(controller.as_dict()["actual_kmh"], 110.0)

    def test_zero_and_brake_hold_until_new_positive_target(self):
        controller = DirectDrive(80, follow_road=False)
        controller.brake()
        moving = controller.step(Actor(30), None, 0.1)
        self.assertEqual(moving["brake"], 1.0)
        self.assertEqual(moving["throttle"], 0.0)
        self.assertFalse(moving["hand_brake"])
        self.assertTrue(controller.step(Actor(0.1), None, 0.1)["hand_brake"])
        self.assertTrue(controller.as_dict()["holding_brake"])
        controller.set_target(20)
        released = controller.step(Actor(), None, 0.1)
        self.assertGreater(released["throttle"], 0.0)
        self.assertFalse(released["hand_brake"])
        self.assertFalse(controller.as_dict()["holding_brake"])
        controller.set_target(0)
        self.assertEqual(controller.step(Actor(10), None, 0.1)["brake"], 1.0)

    def test_validation_is_finite_bounded_and_atomic(self):
        controller = DirectDrive(45, steer=0.2, follow_road=False)
        for speed in (-1, 401, math.inf, -math.inf, math.nan, "bad", True):
            with self.subTest(speed=speed):
                with self.assertRaises(ValueError):
                    controller.set_target(speed)
        for steering in (-1.01, 1.01, math.inf, math.nan):
            with self.subTest(steer=steering):
                with self.assertRaises(ValueError):
                    controller.set_target(70, steer=steering, follow_road=True)
        with self.assertRaises(ValueError):
            controller.set_target(70, follow_road="false")
        self.assertEqual(controller.target_kmh, 45)
        self.assertEqual(controller.steer, 0.2)
        self.assertFalse(controller.follow_road)
        controller.set_target(400, -1, True)
        self.assertEqual(controller.target_kmh, 400)
        for dt in (0, -1, math.inf, math.nan):
            with self.subTest(dt=dt):
                with self.assertRaises(ValueError):
                    controller.step(Actor(), None, dt)

    def test_manual_steering_needs_no_map_or_transform(self):
        actor = SimpleNamespace(get_velocity=lambda: location())
        controller = DirectDrive(30, steer=-0.75, follow_road=False)
        self.assertEqual(controller.step(actor, None, 0.01)["steer"], -0.75)
        self.assertIsNone(controller.as_dict()["road_available"])
        controller.set_target(30, steer=1.0)
        self.assertEqual(controller.step(actor, None, 0.01)["steer"], 1.0)

    def test_road_following_direction_and_heading_rotation(self):
        for yaw, x, y in ((0, 10, 4), (90, -4, 10)):
            with self.subTest(yaw=yaw):
                waypoint = Waypoint(successors=[Waypoint(x, y)])
                controller = DirectDrive(40)
                controls = controller.step(Actor(36, yaw), RoadMap(waypoint), 0.1)
                self.assertGreater(controls["steer"], 0)
                self.assertLessEqual(controls["steer"], 0.3 + 1e-9)
                self.assertEqual(waypoint.lookahead, 10.0)
                self.assertTrue(controller.as_dict()["road_available"])
        controller = DirectDrive(40)
        controls = controller.step(Actor(), RoadMap(Waypoint(successors=[Waypoint(10, -4)])), 1)
        self.assertLess(controls["steer"], 0)

    def test_junction_chooses_straightest_forward_branch(self):
        waypoint = Waypoint(successors=[Waypoint(-10, 0), Waypoint(10, 6), Waypoint(10, 0)])
        controls = DirectDrive(40).step(Actor(), RoadMap(waypoint), 0.1)
        self.assertEqual(controls["steer"], 0.0)

    def test_road_failures_are_visible_and_recover(self):
        controller = DirectDrive(40)
        for road_map in (None, RoadMap(None), RoadMap(Waypoint()),
                         RoadMap(Waypoint(successors=[Waypoint(-10, 0)]))):
            with self.subTest(road_map=road_map):
                result = controller.step(Actor(), road_map, 0.1)
                self.assertEqual(result["steer"], 0.0)
                self.assertFalse(controller.as_dict()["road_available"])
                self.assertTrue(controller.as_dict()["road_error"])
                self.assertGreater(result["throttle"], 0.0)

        def broken_lookup(*args, **kwargs):
            raise RuntimeError("map connection failed")

        controller.step(Actor(), SimpleNamespace(get_waypoint=broken_lookup), 0.1)
        self.assertIn("map connection failed", controller.as_dict()["road_error"])
        valid_map = RoadMap(Waypoint(successors=[Waypoint(10, 1)]))
        controller.step(Actor(), valid_map, 0.1)
        self.assertTrue(controller.as_dict()["road_available"])
        self.assertIsNone(controller.as_dict()["road_error"])

    def test_returned_control_cannot_mutate_controller(self):
        controller = DirectDrive(30, follow_road=False)
        result = controller.step(Actor(), None, 0.1)
        result["throttle"] = -5
        self.assertEqual(controller.as_dict()["throttle"], 1.0)


if __name__ == "__main__":
    unittest.main()
