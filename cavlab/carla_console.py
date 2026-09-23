"""Interactive guidance experiments against a locally running CARLA server."""

from __future__ import annotations

import argparse
import json
import math
import shlex
import threading
from datetime import datetime
from pathlib import Path

import carla

from .guidance import Guidance, assess
from .telemetry import sample


ROOT = Path(__file__).resolve().parents[1]


class Session:
    def __init__(self, host, port, tm_port, follow=False, output=print):
        self.client = carla.Client(host, port)
        self.client.set_timeout(8.0)
        self.world = self.client.get_world()
        self.tm = self.client.get_trafficmanager(tm_port)
        self.tm_port = tm_port
        self.output = output
        self.spectator = self.world.get_spectator()
        self.original_view = self.spectator.get_transform()
        self.follow = follow
        self.follow_place = None
        self.follow_yaw = None
        self.actor = None
        self.collision_sensor = None
        self.mode = "observe"
        self.active = None
        self.active_until_sim = None
        self.last_sample = None
        self.last_alert = {}
        self.lock = threading.RLock()
        self.stopping = threading.Event()
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_dir = ROOT / "runs" / ("carla-" + stamp)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = (self.run_dir / "events.jsonl").open("a", encoding="utf-8")
        self.monitor = threading.Thread(target=self._monitor, daemon=True)
        self.monitor.start()
        self.record("session_start", {"map": self.world.get_map().name,
                                      "server_version": self.client.get_server_version(),
                                      "mode": self.mode, "tm_port": tm_port})

    def record(self, kind, fields):
        with self.lock:
            row = {"time": datetime.now().isoformat(timespec="milliseconds"), "event": kind}
            row.update(fields)
            self.log_file.write(json.dumps(row, sort_keys=True) + "\n")
            self.log_file.flush()

    def vehicles(self):
        actors = sorted(self.world.get_actors().filter("vehicle.*"), key=lambda a: a.id)
        if not actors:
            self.output("No vehicles found. Start CARLA traffic before selecting a car.")
        for actor in actors:
            speed = actor.get_velocity().length() * 3.6
            self.output("{:>6}  {:<44} {:>5.1f} km/h".format(actor.id, actor.type_id, speed))

    def select(self, actor_id):
        actor = self.world.get_actor(int(actor_id))
        if actor is None or not actor.type_id.startswith("vehicle."):
            raise ValueError("No vehicle has that actor ID")
        with self.lock:
            self.clear()
            if self.collision_sensor is not None:
                self.collision_sensor.stop()
                self.collision_sensor.destroy()
                self.collision_sensor = None
            self.actor = actor
            self.follow_place = None
            self.follow_yaw = None
            blueprint = self.world.get_blueprint_library().find("sensor.other.collision")
            self.collision_sensor = self.world.try_spawn_actor(
                blueprint, carla.Transform(), attach_to=actor)
            if self.collision_sensor is not None:
                self.collision_sensor.listen(self._collision)
            self.record("select", {"actor_id": actor.id, "type": actor.type_id,
                                   "collision_sensor": self.collision_sensor is not None})
        self.output("Selected {} ({}).".format(actor.id, actor.type_id))

    def _collision(self, event):
        if self.stopping.is_set():
            return
        other = getattr(event, "other_actor", None)
        self.record("collision", {"actor_id": self.actor.id if self.actor else None,
                                  "other_actor_id": other.id if other else None,
                                  "frame": event.frame})
        self.output("COLLISION recorded. Details saved to the run log.")

    def _path_gap(self, points):
        road_map = self.world.get_map()
        worst = 0.0
        for x, y, z in points:
            location = carla.Location(x=x, y=y, z=z)
            waypoint = road_map.get_waypoint(location, project_to_road=True,
                                             lane_type=carla.LaneType.Driving)
            if waypoint is None:
                return float("inf")
            center = waypoint.transform.location
            worst = max(worst, math.hypot(x - center.x, y - center.y))
        return worst

    def submit(self, guidance):
        with self.lock:
            if self.actor is None or not self.actor.is_alive:
                raise ValueError("Select a live vehicle first")
            gap = self._path_gap(guidance.value) if guidance.kind == "path" else None
            reasons = assess(guidance, gap)
            sim_time = self.world.get_snapshot().timestamp.elapsed_seconds
            self.record("guidance_request", {"actor_id": self.actor.id,
                                             "guidance": guidance.as_dict(),
                                             "policy_reasons": reasons, "mode": self.mode,
                                             "sim_time_s": sim_time})
            if reasons:
                self.output("ALERT: " + "; ".join(reasons))
                self.record("guidance_alert", {"actor_id": self.actor.id,
                                                 "guidance": guidance.as_dict(),
                                                 "reasons": reasons,
                                                 "mode": self.mode,
                                                 "sim_time_s": sim_time})
            if reasons and self.mode == "enforce":
                self.output("Guidance blocked in enforce mode. The selected vehicle keeps its current behavior.")
                self.record("guidance_blocked", {"actor_id": self.actor.id,
                                                  "guidance": guidance.as_dict(),
                                                  "reasons": reasons,
                                                  "mode": self.mode,
                                                  "sim_time_s": sim_time})
                return {"applied": False, "reasons": reasons, "mode": self.mode}
            self.clear()
            self.actor.set_autopilot(True, self.tm_port)
            if guidance.kind == "speed":
                # CARLA accepts this exact desired speed in km/h and converts internally.
                self.tm.set_desired_speed(self.actor, guidance.value)
            elif guidance.kind == "offset":
                self.tm.vehicle_lane_offset(self.actor, guidance.value)
            elif guidance.kind == "lane":
                self.tm.force_lane_change(self.actor, guidance.value == "right")
            elif guidance.kind == "path":
                points = [carla.Location(x=x, y=y, z=z) for x, y, z in guidance.value]
                self.tm.set_path(self.actor, points)
            elif guidance.kind == "stop":
                self.actor.set_autopilot(False, self.tm_port)
                self.actor.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))
            self.active = guidance
            self.active_until_sim = sim_time + (
                guidance.value if guidance.kind == "stop" else guidance.duration_s)
            self.record("guidance_applied", {"actor_id": self.actor.id,
                                             "guidance": guidance.as_dict(),
                                             "sim_time_s": sim_time})
            self.output("Applied {} guidance for this simulation trial.".format(guidance.kind))
            return {"applied": True, "reasons": reasons, "mode": self.mode}

    def clear(self):
        with self.lock:
            if self.active is None:
                return
            guidance = self.active
            actor = self.actor
            self.active = None
            self.active_until_sim = None
            if actor is not None and actor.is_alive:
                if guidance.kind == "speed":
                    limit = actor.get_speed_limit()
                    self.tm.set_desired_speed(actor, limit if limit > 0 else 30.0)
                elif guidance.kind == "offset":
                    self.tm.vehicle_lane_offset(actor, 0.0)
                elif guidance.kind == "path":
                    self.tm.set_path(actor, [])
                elif guidance.kind == "stop":
                    actor.set_autopilot(True, self.tm_port)
            self.record("guidance_cleared", {"actor_id": actor.id if actor else None,
                                             "kind": guidance.kind,
                                             "sim_time_s": self.world.get_snapshot().timestamp.elapsed_seconds})

    def _follow(self, actor):
        transform = actor.get_transform()
        direction = transform.get_forward_vector()
        target = carla.Location(x=transform.location.x - 9 * direction.x,
                                y=transform.location.y - 9 * direction.y,
                                z=transform.location.z + 4)
        if self.follow_place is None:
            self.follow_place = target
            self.follow_yaw = transform.rotation.yaw
        else:
            alpha = 0.22
            self.follow_place = carla.Location(
                x=self.follow_place.x + alpha * (target.x - self.follow_place.x),
                y=self.follow_place.y + alpha * (target.y - self.follow_place.y),
                z=self.follow_place.z + alpha * (target.z - self.follow_place.z))
            turn = (transform.rotation.yaw - self.follow_yaw + 180) % 360 - 180
            self.follow_yaw += alpha * turn
        self.spectator.set_transform(carla.Transform(
            self.follow_place, carla.Rotation(pitch=-15, yaw=self.follow_yaw)))

    def _monitor(self):
        last_sample_sim = None
        while not self.stopping.is_set():
            try:
                with self.lock:
                    actor = self.actor
                    if actor is not None and actor.is_alive:
                        sim_time = self.world.get_snapshot().timestamp.elapsed_seconds
                        if self.active_until_sim is not None and sim_time >= self.active_until_sim:
                            self.clear()
                        if self.follow:
                            self._follow(actor)
                        if last_sample_sim is None or sim_time - last_sample_sim >= 0.25:
                            row = sample(self.world, actor)
                            self.last_sample = row
                            self.record("sample", row)
                            self._risk_alerts(row)
                            last_sample_sim = row["sim_time_s"]
            except Exception as exc:
                self.record("monitor_error", {"message": str(exc)})
            self.stopping.wait(0.05)

    def _risk_alerts(self, row):
        candidates = []
        if not row["road_lane"]:
            candidates.append("outside mapped driving lane")
        nearest = row["nearest_vehicle"]
        if nearest and nearest["distance_m"] < 3:
            candidates.append("vehicle center gap below 3 m")
        if nearest and nearest["radial_ttc_s"] is not None and nearest["radial_ttc_s"] < 1.5:
            candidates.append("radial closing time below 1.5 s")
        for reason in candidates:
            now = row["sim_time_s"]
            if now - self.last_alert.get(reason, float("-inf")) >= 2:
                self.last_alert[reason] = now
                self.record("risk_alert", {"actor_id": row["actor_id"], "reason": reason,
                                           "sim_time_s": row["sim_time_s"]})
                self.output("RISK: {}".format(reason))

    def status(self):
        with self.lock:
            self.output("Mode: {} | Selected: {} | Follow: {} | Active: {}".format(
                self.mode, self.actor.id if self.actor else "none",
                "on" if self.follow else "off",
                self.active.kind if self.active else "none"))
            if self.last_sample:
                self.output(json.dumps(self.last_sample, indent=2))
            self.output("Run log: {}".format(self.run_dir))

    def close(self):
        self.stopping.set()
        self.monitor.join(timeout=2)
        with self.lock:
            try:
                self.clear()
                if self.collision_sensor is not None:
                    self.collision_sensor.stop()
                    self.collision_sensor.destroy()
                if self.follow:
                    self.spectator.set_transform(self.original_view)
            finally:
                self.record("session_end", {})
                self.log_file.close()


HELP = """Commands:
  vehicles                       list cars and actor IDs
  select ID                      choose a car
  follow on|off                  follow the selected car without a camera sensor
  mode observe|enforce           alert only, or block policy violations
  attack speed VALUE [kmh|mph] [SECONDS]  suggest a target speed (default kmh)
  attack offset METERS [SECONDS] suggest a lane offset
  attack lane left|right         force a lane change
  attack stop SECONDS            brake temporarily
  attack file PATH               load a JSON guidance message
  clear                          reset current guidance
  status                         show latest measurements and run path
  quit                           restore view and exit
"""


def parse_attack(args):
    if not args:
        raise ValueError("Give an attack kind. Type help for examples")
    kind = args[0].lower()
    if kind == "file" and len(args) == 2:
        with open(args[1], encoding="utf-8") as handle:
            return Guidance.from_dict(json.load(handle))
    if kind == "speed" and len(args) in {2, 3, 4}:
        value = float(args[1])
        unit = "kmh"
        duration = 8.0
        if len(args) == 3:
            if args[2].lower() in {"kmh", "km/h", "kph", "mph"}:
                unit = "mph" if args[2].lower() == "mph" else "kmh"
            else:
                duration = float(args[2])
        elif len(args) == 4:
            requested_unit = args[2].lower()
            if requested_unit not in {"kmh", "km/h", "kph", "mph"}:
                raise ValueError("Speed unit must be kmh or mph")
            unit = "mph" if requested_unit == "mph" else "kmh"
            duration = float(args[3])
        if unit == "mph":
            value *= 1.609344
        return Guidance.from_dict({"kind": "speed", "value": value,
                                   "duration_s": duration,
                                   "name": "terminal_speed_{}".format(unit)})
    if kind == "offset" and len(args) in {2, 3}:
        return Guidance.from_dict({"kind": kind, "value": args[1],
                                   "duration_s": args[2] if len(args) == 3 else 8})
    if kind == "lane" and len(args) == 2:
        return Guidance.from_dict({"kind": kind, "value": args[1]})
    if kind == "stop" and len(args) == 2:
        return Guidance.from_dict({"kind": kind, "value": args[1]})
    raise ValueError("Invalid attack command. Type help for examples")


def main():
    parser = argparse.ArgumentParser(description="CARLA guidance experiment console")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--tm-port", type=int, default=8000)
    parser.add_argument("--actor-id", type=int)
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    session = Session(args.host, args.port, args.tm_port, args.follow)
    try:
        print("Connected to {}. Logs: {}".format(session.world.get_map().name, session.run_dir))
        print(HELP)
        if args.actor_id:
            session.select(args.actor_id)
        while True:
            try:
                words = shlex.split(input("cavlab> ").strip())
                if not words:
                    continue
                command = words[0].lower()
                if command in {"quit", "exit"}:
                    break
                if command == "help":
                    print(HELP)
                elif command == "vehicles":
                    session.vehicles()
                elif command == "select" and len(words) == 2:
                    session.select(words[1])
                elif command == "follow" and len(words) == 2 and words[1] in {"on", "off"}:
                    session.follow = words[1] == "on"
                    session.follow_place = None
                    session.record("follow", {"enabled": session.follow})
                elif command == "mode" and len(words) == 2 and words[1] in {"observe", "enforce"}:
                    session.mode = words[1]
                    session.record("mode", {"value": session.mode})
                elif command == "attack":
                    session.submit(parse_attack(words[1:]))
                elif command == "clear":
                    session.clear()
                elif command == "status":
                    session.status()
                else:
                    print("Unknown command. Type help.")
            except (ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
                print("Input error: {}".format(exc))
            except EOFError:
                break
    except KeyboardInterrupt:
        print("\nEnding session.")
    finally:
        session.close()


if __name__ == "__main__":
    main()
