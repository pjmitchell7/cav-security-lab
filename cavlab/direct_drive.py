"""Direct vehicle controls without Traffic Manager or obstacle avoidance.

This module deliberately does not import CARLA. The session owns the actor,
physics, autopilot, collision sensors, and applying the returned controls.
"""

import math


def _number(value, name, low=None, high=None):
    if isinstance(value, bool):
        raise ValueError("{} must be a finite number".format(name))
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("{} must be a finite number".format(name))
    if not math.isfinite(result):
        raise ValueError("{} must be a finite number".format(name))
    if low is not None and result < low:
        raise ValueError("{} must be at least {}".format(name, low))
    if high is not None and result > high:
        raise ValueError("{} must be at most {}".format(name, high))
    return result


def _clamp(value, low, high):
    return max(low, min(high, value))


class DirectDrive:
    """Proportional speed control and optional waypoint steering.

    ``steer`` is a manual request from -1 (left) to +1 (right), used when
    ``follow_road`` is false. Road following uses a simple pure-pursuit model
    with nominal vehicle geometry; it is not a route planner. At junctions it
    chooses the forward waypoint closest to the car's current heading.

    Targets up to 400 km/h are accepted as an experiment input range. Vehicle
    physics and the road determine the achievable speed and cornering ability.
    No obstacle, traffic-light, or speed-limit information is consulted.
    """

    MAX_TARGET_KMH = 400.0
    STOPPED_KMH = 0.5
    THROTTLE_GAIN = 0.12  # Control fraction per km/h of speed error.
    BRAKE_GAIN = 0.10
    WHEELBASE_M = 2.8
    MAX_STEER_RAD = math.radians(35.0)
    ROAD_STEER_RATE = 3.0  # Maximum change in normalized steering per second.

    def __init__(self, target_kmh=0.0, steer=0.0, follow_road=True):
        self.target_kmh = 0.0
        self.steer = 0.0
        self.follow_road = True
        self.holding_brake = True
        self.actual_kmh = None
        self.road_available = None
        self.road_error = None
        self._control = {
            "throttle": 0.0, "brake": 1.0,
            "steer": 0.0, "hand_brake": False,
        }
        self.set_target(target_kmh, steer, follow_road)

    def set_target(self, speed_kmh, steer=None, follow_road=None):
        """Validate the whole request before changing controller state."""
        speed = _number(speed_kmh, "speed_kmh", 0.0, self.MAX_TARGET_KMH)
        steering = self.steer if steer is None else _number(steer, "steer", -1.0, 1.0)
        if follow_road is not None and not isinstance(follow_road, bool):
            raise ValueError("follow_road must be a bool")
        following = self.follow_road if follow_road is None else follow_road
        if following != self.follow_road:
            self.road_available = None
            self.road_error = None
        self.target_kmh = speed
        self.steer = steering
        self.follow_road = following
        self.holding_brake = speed == 0.0

    def brake(self):
        """Request full braking on every subsequent step until a new target."""
        self.target_kmh = 0.0
        self.holding_brake = True

    def _road_steering(self, actor, road_map, speed_kmh):
        """Return a steering request, or visibly report unavailable guidance."""
        try:
            if road_map is None:
                raise ValueError("No road map is available")
            transform = actor.get_transform()
            position = transform.location
            px = _number(position.x, "vehicle x")
            py = _number(position.y, "vehicle y")
            yaw = math.radians(_number(transform.rotation.yaw, "vehicle yaw"))
            waypoint = road_map.get_waypoint(position, project_to_road=True)
            if waypoint is None:
                raise ValueError("No driving waypoint at the vehicle location")
            lookahead = _clamp(5.0 + (speed_kmh / 3.6) * 0.5, 5.0, 40.0)
            candidates = waypoint.next(lookahead)
            if not candidates:
                raise ValueError("No forward driving waypoint is available")
            forward_x, forward_y = math.cos(yaw), math.sin(yaw)
            choices = []
            for candidate in candidates:
                if candidate is None:
                    continue
                target = candidate.transform.location
                dx = _number(target.x, "waypoint x") - px
                dy = _number(target.y, "waypoint y") - py
                distance = math.hypot(dx, dy)
                along = dx * forward_x + dy * forward_y
                if distance < 0.01 or along <= 0.0:
                    continue
                across = dy * forward_x - dx * forward_y
                angle = math.atan2(across, along)
                choices.append((abs(angle), angle, distance))
            if not choices:
                raise ValueError("No valid waypoint ahead of the vehicle")
            _, angle, distance = min(choices)
            wheel_angle = math.atan2(2.0 * self.WHEELBASE_M * math.sin(angle), distance)
            steering = _clamp(wheel_angle / self.MAX_STEER_RAD, -1.0, 1.0)
        except Exception as error:
            # Map/RPC errors remain observable instead of pretending to follow.
            self.road_available = False
            self.road_error = "{}: {}".format(type(error).__name__, error)
            return 0.0
        self.road_available = True
        self.road_error = None
        return steering

    def step(self, actor, road_map, dt):
        """Return kwargs for CARLA VehicleControl; do not mutate the actor.

        ``dt`` is elapsed simulation time in seconds and must be positive.
        It limits how quickly road-following steering changes. Manual steering
        takes effect immediately. Actor velocity failures propagate to the
        owning session; map failures are exposed through controller status.
        """
        elapsed = _number(dt, "dt", 0.0)
        if elapsed <= 0.0:
            raise ValueError("dt must be greater than zero")
        velocity = actor.get_velocity()
        vx = _number(velocity.x, "velocity x")
        vy = _number(velocity.y, "velocity y")
        vz = _number(velocity.z, "velocity z")
        speed = 3.6 * math.sqrt(vx * vx + vy * vy + vz * vz)
        self.actual_kmh = _number(speed, "actual speed")

        if self.follow_road:
            steering = self._road_steering(actor, road_map, speed)
            if self.road_available:
                max_change = self.ROAD_STEER_RATE * elapsed
                steering = _clamp(steering, self._control["steer"] - max_change,
                                  self._control["steer"] + max_change)
        else:
            steering = self.steer
            self.road_available = None
            self.road_error = None

        if self.target_kmh == 0.0 or self.holding_brake:
            throttle, braking = 0.0, 1.0
            hand_brake = speed <= self.STOPPED_KMH
        else:
            error = self.target_kmh - speed
            throttle = _clamp(error * self.THROTTLE_GAIN, 0.0, 1.0)
            braking = _clamp(-error * self.BRAKE_GAIN, 0.0, 1.0)
            hand_brake = False
        self._control = {
            "throttle": throttle, "brake": braking,
            "steer": steering, "hand_brake": hand_brake,
        }
        return dict(self._control)

    def as_dict(self):
        """Return requested settings and the latest sampled controller status."""
        return {
            "target_kmh": self.target_kmh,
            "actual_kmh": self.actual_kmh,
            "steer": self.steer,
            "applied_steer": self._control["steer"],
            "follow_road": self.follow_road,
            "holding_brake": self.holding_brake,
            "road_available": self.road_available,
            "road_error": self.road_error,
            "throttle": self._control["throttle"],
            "brake": self._control["brake"],
            "hand_brake": self._control["hand_brake"],
        }

    def observe_applied(self, actor, control):
        """Keep reported controls current when the session owns an impact response."""
        velocity = actor.get_velocity()
        self.actual_kmh = 3.6 * math.sqrt(velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2)
        self._control = dict(control)
        self.holding_brake = control.get("brake", 0.0) >= 0.99
