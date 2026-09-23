"""Interactive guidance experiments against a locally running CARLA server."""

from __future__ import annotations

import argparse
import json
import math
import queue
import shlex
import threading
from collections import deque
from datetime import datetime
from pathlib import Path

import carla

from .guidance import Guidance, assess
from .direct_drive import DirectDrive
from .collision_research import IncidentRecorder, export_report
from .telemetry import sample


ROOT = Path(__file__).resolve().parents[1]


class Session:
    def __init__(self, host, port, tm_port, follow=False, output=print):
        self.client = carla.Client(host, port)
        self.client.set_timeout(8.0)
        self.world = self.client.get_world()
        self.server_version = self.client.get_server_version()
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
        self.direct = None
        self.direct_crashed = False
        self.crash_summary = None
        self.pause_on_impact = True
        self.collision_response = "freeze"
        self.incidents = IncidentRecorder()
        self.collision_reports = self.incidents.reports
        self.motion_queue = queue.Queue(maxsize=600)
        self.motion_actors = ()
        self.tick_listener_id = None
        self.last_motion_frame = None
        self.last_motion_sim = None
        self.motion_dropped = 0
        self.research_settings = {}
        self.control_history = deque(maxlen=200)
        self.direct_restore_autopilot = False
        self.direct_last_sim = None
        self.direct_started_frame = None
        self.road_map = self.world.get_map()
        self.held_vehicles = {}
        self.collision_queue = queue.Queue()
        self.sensor_generation = 0
        self.contact_times = {}
        self.last_sample = None
        self.last_alert = {}
        self.lock = threading.RLock()
        self.stopping = threading.Event()
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self.run_dir = ROOT / "runs" / ("carla-" + stamp)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = (self.run_dir / "events.jsonl").open("a", encoding="utf-8")
        if hasattr(self.world, "on_tick"):
            self.tick_listener_id = self.world.on_tick(self._on_snapshot)
        self.monitor = threading.Thread(target=self._monitor, daemon=True)
        self.monitor.start()
        self.record("session_start", {"map": self.world.get_map().name,
                                      "server_version": self.server_version,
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
            self._finish_incidents("selected vehicle changed")
            self.release_direct(autopilot=False)
            self.clear()
            self.sensor_generation += 1
            if self.collision_sensor is not None:
                self.collision_sensor.stop()
                self.collision_sensor.destroy()
                self.collision_sensor = None
            self.actor = actor
            self.last_sample = None
            self.crash_summary = None
            self.contact_times.clear()
            self._refresh_motion_actors()
            self._remember_control()
            self.follow_place = None
            self.follow_yaw = None
            blueprint = self.world.get_blueprint_library().find("sensor.other.collision")
            self.collision_sensor = self.world.try_spawn_actor(
                blueprint, carla.Transform(), attach_to=actor)
            if self.collision_sensor is not None:
                generation = self.sensor_generation
                self.collision_sensor.listen(lambda event: self._collision(event, generation))
            self.record("select", {"actor_id": actor.id, "type": actor.type_id,
                                   "collision_sensor": self.collision_sensor is not None})
        self.output("Selected {} ({}).".format(actor.id, actor.type_id))

    def _refresh_motion_actors(self):
        self.motion_actors = tuple((actor.id, actor.type_id) for actor in
                                   self.world.get_actors().filter("vehicle.*"))

    @staticmethod
    def _vector(value):
        return {axis: float(getattr(value, axis)) for axis in ("x", "y", "z")}

    def _on_snapshot(self, snapshot):
        if self.stopping.is_set() or not self.motion_actors or not hasattr(snapshot, "find"):
            return
        actors = {}
        for actor_id, type_id in self.motion_actors:
            observed = snapshot.find(actor_id)
            if observed is None:
                continue
            transform = observed.get_transform()
            velocity = observed.get_velocity()
            actors[str(actor_id)] = {
                "actor_id": actor_id, "type": type_id,
                "position": self._vector(transform.location),
                "velocity": self._vector(velocity),
                "speed_kmh": velocity.length() * 3.6,
                "yaw_deg": transform.rotation.yaw,
                "roll_deg": transform.rotation.roll,
                "pitch_deg": transform.rotation.pitch,
            }
        row = {"frame": snapshot.frame, "sim_time_s": snapshot.timestamp.elapsed_seconds,
               "actors": actors}
        try:
            self.motion_queue.put_nowait(row)
        except queue.Full:
            try:
                self.motion_queue.get_nowait()
            except queue.Empty:
                pass
            self.motion_dropped += 1
            try:
                self.motion_queue.put_nowait(row)
            except queue.Full:
                pass

    def _drain_motion(self):
        while True:
            try:
                row = self.motion_queue.get_nowait()
            except queue.Empty:
                break
            if self.last_motion_frame is not None and row["frame"] <= self.last_motion_frame:
                continue
            self.incidents.add_snapshot(row)
            self.last_motion_frame = row["frame"]
            self.last_motion_sim = row["sim_time_s"]

    def _save_collision_report(self, report):
        paths = export_report(report, self.run_dir / "collisions")
        self.record("collision_report", {"collision_id": report["collision_id"],
                                         "status": report["status"], "paths": paths})

    def export_collision(self, collision_id):
        with self.lock:
            report = next((item for item in self.collision_reports
                           if item["collision_id"] == collision_id), None)
            if report is None:
                raise ValueError("Choose an available collision report")
            return export_report(report, self.run_dir / "collisions")

    def _finish_incidents(self, reason):
        self._drain_collisions()
        snapshot = self.world.get_snapshot()
        for report in self.incidents.interrupt(reason, snapshot.frame,
                                               snapshot.timestamp.elapsed_seconds):
            self._save_collision_report(report)

    def _remember_control(self, frame=None):
        if self.actor is None:
            return
        frame = self.world.get_snapshot().frame if frame is None else frame
        self.control_history.append({
            "actor_id": self.actor.id, "effective_after_frame": frame,
            "control_mode": "direct" if self.direct else "guidance",
            "response": self.collision_response if self.direct else "unchanged",
            "requested_control": self.direct.as_dict() if self.direct else None,
            "guidance": self.active.as_dict() if self.active else None,
            "policy_mode": self.mode,
        })

    def _collision(self, event, generation=None):
        if self.stopping.is_set():
            return
        other = getattr(event, "other_actor", None)
        actor = getattr(event, "actor", None)
        impulse = getattr(event, "normal_impulse", None)
        transform = getattr(event, "transform", None)
        self.collision_queue.put({
            "generation": self.sensor_generation if generation is None else generation,
            "actor_id": actor.id if actor else None,
            "actor_type": actor.type_id if actor else None,
            "other_actor_id": other.id if other else None,
            "other_type": other.type_id if other else "world object",
            "frame": event.frame, "sim_time_s": event.timestamp,
            "impact_impulse": impulse.length() if impulse else None,
            "impulse_vector": self._vector(impulse) if impulse else None,
            "sensor_position": self._vector(transform.location) if transform else None,
        })

    def _drain_collisions(self):
        self._drain_motion()
        while True:
            try:
                event = self.collision_queue.get_nowait()
            except queue.Empty:
                return
            generation = event.pop("generation")
            if (generation != self.sensor_generation or self.actor is None
                    or event["actor_id"] != self.actor.id):
                self.record("collision_contact_excluded", dict(event, reason="callback arrived after target selection changed"))
                continue
            key = (event["actor_id"], event["other_actor_id"])
            previous = self.contact_times.get(key, float("-inf"))
            self.contact_times[key] = event["sim_time_s"]
            new_contact = event["sim_time_s"] - previous > 0.75
            current_direct = (self.direct is not None and self.direct_started_frame is not None
                              and event["frame"] > self.direct_started_frame)
            historical = next((entry for entry in reversed(self.control_history)
                               if entry["actor_id"] == event["actor_id"]
                               and entry["effective_after_frame"] < event["frame"]), None)
            event["control_mode"] = historical["control_mode"] if historical else "unavailable"
            response = self.collision_response if current_direct else "unchanged"
            event["paused"] = bool(current_direct and response == "freeze")
            event["response"] = response
            context = {"map": self.road_map.name, "control_mode": event["control_mode"],
                       "server_version": self.server_version,
                       "world_settings_at_takeover": dict(self.research_settings),
                       "policy_mode": historical["policy_mode"] if historical else None,
                       "guidance": historical["guidance"] if historical else None,
                       "response": response,
                       "requested_control": historical["requested_control"] if historical else None,
                       "control_at_contact": historical,
                       "motion_queue_dropped": self.motion_dropped,
                       "applied_response": None}
            event["contact_key"] = "{}:{}:{}".format(event["frame"], event["actor_id"], event["other_actor_id"])
            self.record("collision_contact", event)
            report, new_incident = self.incidents.contact(event, context)
            event["collision_id"] = report["collision_id"]
            if current_direct and response != "unchanged":
                response_snapshot = self.world.get_snapshot()
                intervention = {
                    "frame": response_snapshot.frame,
                    "sim_time_s": response_snapshot.timestamp.elapsed_seconds,
                    "response": response, "collision_frame": event["frame"],
                    "timing": "client submission interval; physics applies commands on later ticks",
                    "response_delay_s": response_snapshot.timestamp.elapsed_seconds - event["sim_time_s"],
                    "description": ("CAVLAB forced zero linear/angular velocity and full braking on involved vehicles."
                                    if response == "freeze" else
                                    "CAVLAB disabled autopilot and set throttle, brake, and steering to zero on involved vehicles; motion continues under physics."),
                }
                self.direct_crashed = True
                if response == "freeze":
                    self.direct.brake()
                actors = [self.actor]
                errors = []
                try:
                    other = self.world.get_actor(event["other_actor_id"]) if event["other_actor_id"] else None
                    if other is not None and other.type_id.startswith("vehicle."):
                        actors.append(other)
                except Exception as exc:
                    errors.append(str(exc))
                submitted = []
                for actor in actors:
                    try:
                        self._hold_after_impact(actor)
                        submitted.append(actor.id)
                    except Exception as exc:
                        errors.append("actor {}: {}".format(actor.id, exc))
                end = self.world.get_snapshot()
                intervention.update(end_frame=end.frame, end_sim_time_s=end.timestamp.elapsed_seconds,
                                    actor_ids=submitted, errors=errors,
                                    status="partially submitted" if errors else "submitted")
                if report["status"] == "collecting":
                    if report["context"].get("applied_response") is None:
                        report["context"]["applied_response"] = intervention
                    for contact in reversed(report["contacts"]):
                        if contact.get("contact_key") == event["contact_key"]:
                            contact["context"]["applied_response"] = intervention
                            break
                if new_contact or errors:
                    if report["status"] == "collecting":
                        report.setdefault("interventions", []).append(intervention)
                    self.record("collision_response", dict(intervention, collision_id=report["collision_id"]))
                if errors and report["status"] == "collecting":
                    report["quality_flags"].append("Impact response command failure: " + "; ".join(errors))
            if new_incident:
                self._save_collision_report(report)
            if new_contact:
                self.crash_summary = dict(event)
                self.record("collision", event)
                self.output("COLLISION recorded. Details saved to the run log.")

    def _hold_after_impact(self, actor):
        if not actor.is_alive:
            return
        if actor.id not in self.held_vehicles:
            restore = (self.direct_restore_autopilot if actor == self.actor
                       else actor.attributes.get("role_name") == "autopilot")
            self.held_vehicles[actor.id] = (actor, restore)
            actor.set_autopilot(False, self.tm_port)
        if self.collision_response == "freeze":
            # The report marks the imposed freeze separately from physical motion.
            actor.set_target_velocity(carla.Vector3D())
            actor.set_target_angular_velocity(carla.Vector3D())
            control = {"throttle": 0.0, "brake": 1.0, "steer": 0.0, "hand_brake": True}
        else:
            control = {"throttle": 0.0, "brake": 0.0, "steer": 0.0, "hand_brake": False}
        actor.apply_control(carla.VehicleControl(**control))
        if actor.id == getattr(self.actor, "id", None) and self.direct is not None:
            self.direct.observe_applied(actor, control)

    def _release_held(self):
        errors = []
        for actor, restore in list(self.held_vehicles.values()):
            try:
                if actor.is_alive:
                    actor.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0,
                                                           hand_brake=False))
                    if actor != self.actor and restore:
                        actor.set_autopilot(True, self.tm_port)
            except Exception as exc:
                errors.append("actor {}: {}".format(actor.id, exc))
            else:
                self.held_vehicles.pop(actor.id, None)
        if errors:
            raise RuntimeError("Could not release held vehicle: " + "; ".join(errors))

    def start_direct(self, speed_kmh, steer=0.0, follow_road=True, pause_on_impact=True,
                     allow_impact_resume=True, collision_response=None):
        requested = DirectDrive(speed_kmh, steer, follow_road)
        if not isinstance(pause_on_impact, bool):
            raise ValueError("pause_on_impact must be a bool")
        response = collision_response or ("freeze" if pause_on_impact else "unchanged")
        if response not in {"coast", "freeze", "unchanged"}:
            raise ValueError("Collision response must be coast, freeze, or unchanged")
        with self.lock:
            if self.actor is None or not self.actor.is_alive:
                raise ValueError("Select a live vehicle first")
            self._drain_collisions()
            if self.direct_crashed and not allow_impact_resume:
                raise ValueError("Direct request discarded after impact. Apply a fresh target to continue.")
            self._finish_incidents("new direct-control request")
            if self.direct_crashed and not allow_impact_resume:
                raise ValueError("Direct request discarded after impact. Apply a fresh target to continue.")
            self.clear()
            if hasattr(self.world, "get_settings"):
                settings = self.world.get_settings()
                self.research_settings = {
                    "synchronous_mode": settings.synchronous_mode,
                    "fixed_delta_seconds": settings.fixed_delta_seconds,
                }
            if self.direct is None:
                self.direct_restore_autopilot = self.actor.attributes.get("role_name") == "autopilot"
            self.actor.set_autopilot(False, self.tm_port)
            self.actor.disable_constant_velocity()
            self.actor.set_simulate_physics(True)
            self._release_held()
            self.direct = requested
            self.direct_crashed = False
            self.collision_response = response
            self.pause_on_impact = response == "freeze"
            snapshot = self.world.get_snapshot()
            self.direct_last_sim = snapshot.timestamp.elapsed_seconds
            self.direct_started_frame = snapshot.frame
            self.actor.apply_control(carla.VehicleControl(**self.direct.step(self.actor, self.road_map, 0.05)))
            self._remember_control(self.direct_started_frame)
            row = self.direct.as_dict()
            row.update(actor_id=self.actor.id, pause_on_impact=self.pause_on_impact,
                       collision_response=response,
                       sim_time_s=self.direct_last_sim)
            self.record("direct_target", row)
            return row

    def brake_direct(self):
        with self.lock:
            if self.direct is None:
                return self.start_direct(0.0)
            self._finish_incidents("operator applied brake and hold")
            # An explicit brake command ends coasting while preserving an inspection freeze.
            if self.collision_response == "coast":
                self._release_held()
                self.direct_crashed = False
            self.direct.brake()
            self.actor.apply_control(carla.VehicleControl(**self.direct.step(self.actor, self.road_map, 0.05)))
            self.direct_started_frame = self.world.get_snapshot().frame
            self._remember_control(self.direct_started_frame)
            self.record("direct_brake", {"actor_id": self.actor.id})
            return self.direct.as_dict()

    def release_direct(self, autopilot=True):
        with self.lock:
            if self.direct is None and not self.held_vehicles:
                return
            self._finish_incidents("direct control released")
            actor = self.actor
            errors = []
            try:
                self._release_held()
            except Exception as exc:
                errors.append(str(exc))
            self.direct = None
            self.direct_crashed = False
            self.direct_last_sim = None
            self.direct_started_frame = None
            if actor is not None and actor.is_alive:
                try:
                    actor.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0, hand_brake=False))
                    actor.set_autopilot(bool(autopilot or self.direct_restore_autopilot), self.tm_port)
                except Exception as exc:
                    errors.append(str(exc))
            self.record("direct_released", {"actor_id": actor.id if actor else None,
                                            "autopilot": bool(autopilot or self.direct_restore_autopilot),
                                            "errors": errors})
            self._remember_control()
            if errors:
                raise RuntimeError("; ".join(errors))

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
            if self.direct is not None:
                raise ValueError("Return to autopilot before sending guidance tests")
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
            self._finish_incidents("new guidance request")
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
            self._remember_control()
            self.record("guidance_applied", {"actor_id": self.actor.id,
                                             "guidance": guidance.as_dict(),
                                             "sim_time_s": sim_time})
            self.output("Applied {} guidance for this simulation trial.".format(guidance.kind))
            return {"applied": True, "reasons": reasons, "mode": self.mode}

    def clear(self):
        with self.lock:
            if self.active is None:
                return
            self._finish_incidents("guidance cleared or expired")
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
            self._remember_control()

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
                    snapshot = self.world.get_snapshot()
                    if self.tick_listener_id is None:
                        self._on_snapshot(snapshot)
                    self._drain_collisions()
                    observed_frame = self.last_motion_frame if self.last_motion_frame is not None else snapshot.frame
                    observed_time = self.last_motion_sim if self.last_motion_sim is not None else snapshot.timestamp.elapsed_seconds
                    for report in self.incidents.advance(observed_frame, observed_time):
                        if report["status"] != "collecting":
                            self._save_collision_report(report)
                    actor = self.actor
                    if actor is not None and actor.is_alive:
                        sim_time = snapshot.timestamp.elapsed_seconds
                        if self.direct is not None:
                            if self.direct_crashed and self.collision_response != "unchanged":
                                for held, _restore in list(self.held_vehicles.values()):
                                    self._hold_after_impact(held)
                            elif self.direct_last_sim is None or sim_time > self.direct_last_sim:
                                dt = sim_time - self.direct_last_sim if self.direct_last_sim is not None else 0.05
                                actor.apply_control(carla.VehicleControl(**self.direct.step(actor, self.road_map, dt)))
                            self.direct_last_sim = sim_time
                        if self.active_until_sim is not None and sim_time >= self.active_until_sim:
                            self.clear()
                        if self.follow:
                            self._follow(actor)
                        if last_sample_sim is None or sim_time - last_sample_sim >= 0.25:
                            row = sample(self.world, actor)
                            row["control_mode"] = "direct" if self.direct else "guidance"
                            row["direct"] = self.direct.as_dict() if self.direct else None
                            row["impact_paused"] = self.direct_crashed and self.pause_on_impact
                            row["collision_response"] = self.collision_response
                            row["sample_reference_frame"] = snapshot.frame
                            if hasattr(actor, "get_failure_state"):
                                row["native_failure_state"] = str(actor.get_failure_state())
                            self.last_sample = row
                            self.record("sample", row)
                            self._risk_alerts(row)
                            last_sample_sim = row["sim_time_s"]
                            self._refresh_motion_actors()
            except Exception as exc:
                self.record("monitor_error", {"message": str(exc)})
            self.stopping.wait(0.01 if self.direct is not None else 0.05)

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
            if self.direct:
                self.output("Direct control: " + json.dumps(self.direct.as_dict()))
            self.output("Run log: {}".format(self.run_dir))

    def close(self):
        self.stopping.set()
        self.monitor.join(timeout=2)
        with self.lock:
            if self.log_file.closed:
                return
            errors = []
            steps = [lambda: self._finish_incidents("session closed"),
                     lambda: self.release_direct(autopilot=False), self.clear]
            if self.tick_listener_id is not None:
                steps.append(lambda: self.world.remove_on_tick(self.tick_listener_id))
            if self.collision_sensor is not None:
                steps.extend([self.collision_sensor.stop, self.collision_sensor.destroy])
            if self.follow:
                steps.append(lambda: self.spectator.set_transform(self.original_view))
            try:
                for step in steps:
                    try:
                        step()
                    except Exception as exc:
                        errors.append(str(exc))
                self.record("session_end", {"cleanup_errors": errors})
            finally:
                self.log_file.close()
            if errors:
                raise RuntimeError("Session cleanup: " + "; ".join(errors))


HELP = """Commands:
  vehicles                       list cars and actor IDs
  select ID                      choose a car
  follow on|off                  follow the selected car without a camera sensor
  mode observe|enforce           alert only, or block policy violations
  drive VALUE [mph|kmh]           take direct control; persistent speed (default mph)
  response coast|freeze|unchanged choose the response for the next drive command
  collisions                     list captured research incidents
  report COLLISION_ID            export an incident as HTML, CSV, and JSON
  steer VALUE                    direct steering -1 left to +1 right; disables road following
  brake                          brake and hold under direct control
  autopilot                      return direct control to Traffic Manager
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
    response_mode = "coast"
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
                    with session.lock:
                        session._remember_control()
                    session.record("mode", {"value": session.mode})
                elif command == "attack":
                    session.submit(parse_attack(words[1:]))
                elif command == "drive" and len(words) in {2, 3}:
                    unit = words[2].lower() if len(words) == 3 else "mph"
                    if unit not in {"mph", "kmh", "km/h"}:
                        raise ValueError("Use mph or kmh")
                    speed = float(words[1]) * (1.609344 if unit == "mph" else 1.0)
                    session.start_direct(speed, collision_response=response_mode)
                    print("Direct speed target set. It stays active until changed, brake, or autopilot.")
                elif command == "response" and len(words) == 2 and words[1] in {"coast", "freeze", "unchanged"}:
                    response_mode = words[1]
                    print("Next drive command will use collision response: " + response_mode)
                elif command == "collisions":
                    with session.lock:
                        for report in session.collision_reports:
                            print("{}  {}".format(report["collision_id"], report["status"]))
                elif command == "report" and len(words) == 2:
                    print(json.dumps(session.export_collision(words[1]), indent=2))
                elif command == "steer" and len(words) == 2:
                    with session.lock:
                        if session.direct is None:
                            raise ValueError("Use drive to take direct control first")
                        session.start_direct(session.direct.target_kmh, float(words[1]),
                                             follow_road=False, collision_response=session.collision_response)
                elif command == "brake" and len(words) == 1:
                    session.brake_direct()
                elif command == "autopilot" and len(words) == 1:
                    session.release_direct()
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
