"""Bounded live CARLA check for direct control and a real sensor collision.

Inspect without changing the simulator::

    C:\\carla\\venv37\\Scripts\\python.exe -m scripts.direct_collision_smoke

Run the explicitly destructive *simulation* trial::

    C:\\carla\\venv37\\Scripts\\python.exe -m scripts.direct_collision_smoke --run

Only the two vehicles and sensor created by this process are removed. This
client never reloads a map, changes world settings, or sends a world tick.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import carla


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cavlab.carla_console import Session


ROLE = "cavlab_smoke"
REQUEST_KMH = 160.9344  # 100 mph


def angle_difference(left, right):
    return abs((left - right + 180.0) % 360.0 - 180.0)


def path_points(start, length=80.0):
    """Return a straight, unbranched driving lane including runout space."""
    points = [start]
    for _ in range(int(length / 5.0)):
        choices = points[-1].next(5.0)
        if len(choices) != 1:
            return None
        waypoint = choices[0]
        if (waypoint.is_junction or waypoint.lane_type != carla.LaneType.Driving
                or waypoint.lane_width < 3.0
                or angle_difference(waypoint.transform.rotation.yaw,
                                    start.transform.rotation.yaw) > 2.0
                or abs(waypoint.transform.location.z - start.transform.location.z) > 1.5):
            return None
        points.append(waypoint)
    return points


def corridor_gap(location, points):
    return min(location.distance(point.transform.location) for point in points)


def occupied(world, points, own_ids=()):
    """Keep a wide corridor clear of existing vehicles and pedestrians."""
    result = []
    for actor in world.get_actors():
        if (actor.id not in own_ids
                and (actor.type_id.startswith("vehicle.")
                     or actor.type_id.startswith("walker.pedestrian."))):
            gap = corridor_gap(actor.get_location(), points)
            if gap < 7.5:
                result.append(actor.id)
    return result


def find_corridor(world, deadline):
    road_map = world.get_map()
    actors = [actor.get_location() for actor in world.get_actors()
              if actor.type_id.startswith(("vehicle.", "walker.pedestrian."))]
    candidates = []
    for waypoint in road_map.generate_waypoints(10.0):
        if time.monotonic() >= deadline:
            raise TimeoutError("Lane search reached the trial time limit")
        if waypoint.is_junction or waypoint.lane_type != carla.LaneType.Driving:
            continue
        points = path_points(waypoint)
        if points is None:
            continue
        gap = min((corridor_gap(location, points) for location in actors),
                  default=9999.0)
        if gap >= 8.0:
            candidates.append((gap, points))
    if not candidates:
        raise RuntimeError("No unoccupied 80 m straight driving lane has an 8 m traffic buffer")
    return max(candidates, key=lambda item: item[0])


def spawn_transform(waypoint):
    transform = waypoint.transform
    return carla.Transform(
        carla.Location(x=transform.location.x, y=transform.location.y,
                       z=transform.location.z + 0.35),
        transform.rotation)


def read_events(session):
    events = []
    with (session.run_dir / "events.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            try:
                events.append(json.loads(line))
            except ValueError:
                # The monitor may currently be writing the final line.
                continue
    return events


def observe_advancing_world(world, deadline):
    frame = world.get_snapshot().frame
    until = min(deadline, time.monotonic() + 1.0)
    while time.monotonic() < until:
        time.sleep(0.05)
        if world.get_snapshot().frame != frame:
            return
    raise RuntimeError("World is not advancing; leave ticking to its existing owner")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true",
                        help="spawn two disposable vehicles and execute the collision trial")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--tm-port", type=int, default=8000)
    args = parser.parse_args()
    started = time.monotonic()
    deadline = started + 22.0  # Reserve the remainder of 30 s for cleanup.
    client = carla.Client(args.host, args.port)
    client.set_timeout(1.0)
    session = None
    own_vehicles = []
    own_sensor_id = None
    session_closed = False
    summary = {"passed": False, "executed": args.run,
               "requested_speed_kmh": REQUEST_KMH, "role_name": ROLE}
    cleanup_errors = []
    exit_code = 0
    try:
        world = client.get_world()
        settings = world.get_settings()
        summary["world"] = {"map": world.get_map().name,
                            "synchronous_mode": settings.synchronous_mode,
                            "fixed_delta_seconds": settings.fixed_delta_seconds}
        gap, points = find_corridor(world, deadline)
        start = points[0]
        target_waypoint = points[12]  # 60 m of lane distance ahead.
        summary["lane"] = {
            "road_id": start.road_id, "lane_id": start.lane_id,
            "start": {"x": start.transform.location.x,
                      "y": start.transform.location.y,
                      "z": start.transform.location.z},
            "target_distance_m": 60.0,
            "nearest_existing_actor_m": round(gap, 2)}
        if not args.run:
            summary["inspection_ok"] = True
            return 0
        observe_advancing_world(world, deadline)
        if occupied(world, points):
            raise RuntimeError("Existing traffic entered the selected corridor before spawning")
        session = Session(args.host, args.port, args.tm_port, follow=False,
                          output=lambda message: print(message, flush=True))
        session.client.set_timeout(1.0)
        if time.monotonic() >= deadline - 5.0:
            raise TimeoutError("Setup used the available trial time")
        blueprint = world.get_blueprint_library().find("vehicle.tesla.model3")
        blueprint.set_attribute("role_name", ROLE)
        for waypoint in (target_waypoint, start):
            vehicle = world.try_spawn_actor(blueprint, spawn_transform(waypoint))
            if vehicle is None:
                raise RuntimeError("CARLA rejected a test vehicle spawn")
            own_vehicles.append(vehicle)
            vehicle.set_autopilot(False, args.tm_port)
            vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0,
                                                       hand_brake=True))
        target, rear = own_vehicles
        summary["actor_ids"] = {"rear": rear.id, "parked_target": target.id}
        session.select(rear.id)
        if session.collision_sensor is None:
            raise RuntimeError("Session could not attach its real collision sensor")
        own_sensor_id = session.collision_sensor.id
        summary["sensor_id"] = own_sensor_id
        summary["run_log"] = str(session.run_dir / "events.jsonl")
        # Let the cars settle onto the road before enabling the impact pause.
        settle_until = min(deadline, time.monotonic() + 0.5)
        while time.monotonic() < settle_until:
            time.sleep(0.05)
        if occupied(world, points, [car.id for car in own_vehicles]):
            raise RuntimeError("Existing traffic approached during setup")
        session.start_direct(REQUEST_KMH, follow_road=True, pause_on_impact=True)
        summary["maximum_observed_speed_kmh"] = 0.0
        impact_seen = False
        post_impact = []
        impact_wall = None
        last_frame = None
        next_traffic_check = time.monotonic()
        while time.monotonic() < deadline:
            speed = rear.get_velocity().length() * 3.6
            summary["maximum_observed_speed_kmh"] = max(
                summary["maximum_observed_speed_kmh"], speed)
            if session.direct_crashed:
                if not impact_seen:
                    impact_seen = True
                    impact_wall = time.monotonic()
                snapshot = world.get_snapshot()
                if snapshot.frame != last_frame and time.monotonic() - impact_wall >= 0.15:
                    control = rear.get_control()
                    post_impact.append({"frame": snapshot.frame,
                                        "throttle": control.throttle,
                                        "brake": control.brake})
                    last_frame = snapshot.frame
                if len(post_impact) >= 5 and time.monotonic() - impact_wall >= 0.6:
                    break
            elif time.monotonic() >= next_traffic_check:
                intruders = occupied(world, points, [car.id for car in own_vehicles])
                if intruders:
                    raise RuntimeError("Aborted because existing traffic approached: {}".format(intruders))
                next_traffic_check = time.monotonic() + 0.25
            time.sleep(0.03)
        events = read_events(session)
        collisions = [event for event in events if event.get("event") == "collision"
                      and event.get("actor_id") == rear.id
                      and event.get("other_actor_id") == target.id]
        telemetry = [event.get("speed_kmh", 0.0) for event in events
                     if event.get("event") == "sample" and event.get("actor_id") == rear.id]
        summary["maximum_telemetry_speed_kmh"] = max(telemetry, default=0.0)
        summary["target_collision_events"] = collisions
        summary["direct_crashed"] = bool(session.direct_crashed)
        summary["crash_summary"] = session.crash_summary
        summary["post_impact_controls"] = post_impact
        summary["passed"] = bool(
            summary["maximum_telemetry_speed_kmh"] > 45.0
            and collisions and session.direct_crashed and len(post_impact) >= 5
            and all(row["throttle"] <= 0.01 and row["brake"] >= 0.8
                    for row in post_impact))
        if not summary["passed"]:
            raise RuntimeError("Trial did not satisfy speed, actual target collision, and sustained impact braking")
    except Exception as exc:
        summary["error"] = str(exc)
        exit_code = 1
    finally:
        client.set_timeout(0.5)
        if session is not None:
            session.client.set_timeout(0.5)
        # Never look up actors by role and delete them: another run could share it.
        for vehicle in own_vehicles:
            try:
                vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0,
                                                           hand_brake=True))
            except Exception as exc:
                cleanup_errors.append("Brake {}: {}".format(vehicle.id, exc))
        if session is not None:
            try:
                session.close()
                session_closed = True
            except Exception as exc:
                cleanup_errors.append("Session cleanup: {}".format(exc))
        try:
            # This sensor ID came from our Session.select, never a world scan.
            # A successful close already destroyed it; the world snapshot may
            # briefly retain its ID and must not trigger a second destruction.
            sensor = (world.get_actor(own_sensor_id)
                      if own_sensor_id and not session_closed else None)
            if sensor is not None:
                sensor.stop()
                sensor.destroy()
        except Exception as exc:
            cleanup_errors.append("Sensor cleanup: {}".format(exc))
        for vehicle in reversed(own_vehicles):
            try:
                if vehicle.is_alive:
                    vehicle.destroy()
            except Exception as exc:
                cleanup_errors.append("Destroy {}: {}".format(vehicle.id, exc))
        summary["cleanup_errors"] = cleanup_errors
        summary["wall_seconds"] = round(time.monotonic() - started, 3)
        if cleanup_errors or summary["wall_seconds"] >= 30.0:
            summary["passed"] = False
            exit_code = 1
        if session is not None:
            destination = session.run_dir / "direct_collision_smoke_summary.json"
            destination.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            summary["summary_file"] = str(destination)
        print(json.dumps(summary, indent=2), flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
