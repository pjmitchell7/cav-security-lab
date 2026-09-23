"""Measured collision incidents and portable exports, without a CARLA dependency.

The caller serializes access and supplies snapshots in simulation coordinates.
Velocity is m/s, positions are metres, angles are degrees, and CARLA 0.9.15
collision impulses are N s. Outcomes describe the observed interval: they are
not injury estimates, damage scores, or estimates of collision-only delta-v.
"""

import copy
import csv
import html
import json
import math
from pathlib import Path
import re


def _finite(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _required_number(value, name):
    number = _finite(value)
    if number is None:
        raise ValueError("{} must be a finite number".format(name))
    return number


def _safe(value):
    """Keep public reports JSON-compatible, including optional simulator data."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    return str(value)


def _vector(value):
    if not isinstance(value, dict):
        return None
    result = {axis: _finite(value.get(axis)) for axis in ("x", "y", "z")}
    return result if all(item is not None for item in result.values()) else None


def _length(vector):
    return math.sqrt(sum(value * value for value in vector.values())) if vector is not None else None


def _difference(after, before):
    if after is None or before is None:
        return None
    return {axis: after[axis] - before[axis] for axis in ("x", "y", "z")}


def _key(actor_id):
    return None if actor_id is None else str(actor_id)


def _flag(flags, value):
    if value not in flags:
        flags.append(value)


def _row(snapshot, actor_key):
    actor = snapshot.get("actors", {}).get(actor_key) if snapshot else None
    if actor is None:
        return None
    result = copy.deepcopy(actor)
    result["frame"] = snapshot["frame"]
    result["sim_time_s"] = snapshot["sim_time_s"]
    return result


def _approach(before, actor_key, other_key):
    actors = before.get("actors", {})
    ego, other = actors.get(actor_key), actors.get(other_key)
    result = {"relative_speed_mps": None, "radial_closing_speed_mps": None,
              "pre_snapshot_frame": before.get("frame"),
              "pre_snapshot_sim_time_s": before.get("sim_time_s")}
    if ego is None or other is None:
        return result
    velocity = _difference(_vector(ego.get("velocity")), _vector(other.get("velocity")))
    gap = _difference(_vector(other.get("position")), _vector(ego.get("position")))
    result["relative_speed_mps"] = _length(velocity)
    distance = _length(gap)
    if velocity is not None and distance is not None and distance > 1e-9:
        result["radial_closing_speed_mps"] = sum(velocity[axis] * gap[axis] for axis in gap) / distance
    return result


class IncidentRecorder:
    """Group contacts and measure their surrounding trajectories.

    ``contact`` returns the public mutable report and whether a new incident
    was created. Repeated (frame, actor, other actor) contacts are ignored.
    ``advance`` reports only new checkpoints or final states. ``add_snapshot``
    records measurements but does not itself advance the report lifecycle.
    """

    def __init__(self, history_seconds=5.0, max_snapshots=600,
                 contact_gap_seconds=0.75, post_seconds=3.0,
                 max_incident_seconds=10.0):
        self.history_seconds = _required_number(history_seconds, "history_seconds")
        self.max_snapshots = int(max_snapshots)
        self.contact_gap_seconds = _required_number(contact_gap_seconds, "contact_gap_seconds")
        self.post_seconds = _required_number(post_seconds, "post_seconds")
        self.max_incident_seconds = _required_number(max_incident_seconds, "max_incident_seconds")
        if min(self.history_seconds, self.contact_gap_seconds, self.post_seconds,
               self.max_incident_seconds) <= 0 or self.max_snapshots <= 0:
            raise ValueError("retention and incident limits must be positive")
        self.reports = []
        self._snapshots = []
        self._state = {}
        self._contacts = {}

    def add_snapshot(self, snapshot):
        source = _safe(snapshot)
        frame = int(_required_number(source.get("frame"), "snapshot frame"))
        timestamp = _required_number(source.get("sim_time_s"), "snapshot sim_time_s")
        actors = source.get("actors")
        if not isinstance(actors, dict):
            raise ValueError("snapshot actors must be a dictionary keyed by actor ID")
        source["frame"], source["sim_time_s"] = frame, timestamp
        source["actors"] = {str(key): actor for key, actor in actors.items()
                            if isinstance(actor, dict)}
        self._snapshots = [item for item in self._snapshots if item["frame"] != frame]
        self._snapshots.append(source)
        self._snapshots.sort(key=lambda item: (item["sim_time_s"], item["frame"]))
        latest = max(item["sim_time_s"] for item in self._snapshots)
        self._snapshots = [item for item in self._snapshots
                           if latest - item["sim_time_s"] <= self.history_seconds][-self.max_snapshots:]
        for report in self.reports:
            if report["status"] == "collecting":
                state = self._state[report["collision_id"]]
                baseline = state["baseline"]
                if frame < report["start_frame"] and (baseline is None or frame > baseline["frame"]):
                    state["baseline"] = copy.deepcopy(source)
                    self._update_before(report)
                for contact in report["contacts"]:
                    previous = contact["before"].get("frame")
                    if frame < contact["frame"] and (previous is None or frame > previous):
                        contact["before"] = self._contact_before(contact, source)
                self._append_snapshot(report, source)

    def _deadline(self, report):
        return min(report["last_contact_sim_time_s"] + self.post_seconds,
                   report["start_sim_time_s"] + self.max_incident_seconds)

    def _baseline(self, frame):
        candidates = [item for item in self._snapshots if item["frame"] < frame]
        return copy.deepcopy(max(candidates, key=lambda item: item["frame"])) if candidates else None

    def _update_before(self, report):
        baseline = self._state[report["collision_id"]]["baseline"]
        flags = []
        before = {"frame": baseline["frame"] if baseline else None,
                  "sim_time_s": baseline["sim_time_s"] if baseline else None,
                  "age_s": report["start_sim_time_s"] - baseline["sim_time_s"] if baseline else None,
                  "frame_gap": report["start_frame"] - baseline["frame"] if baseline else None,
                  "actors": {}, "quality_flags": flags}
        if baseline is None:
            flags.append("no_strictly_pre_contact_snapshot")
        elif before["age_s"] < 0:
            flags.append("pre_snapshot_time_after_contact")
        elif before["age_s"] > 0.25:
            flags.append("pre_contact_snapshot_older_than_250ms")
        if baseline and before["frame_gap"] > 1:
            flags.append("pre_contact_frame_gap")
        for actor_key in report["participants"]:
            actor = _row(baseline, actor_key)
            before["actors"][actor_key] = actor
            if actor is None:
                flags.append("pre_contact_actor_missing:" + actor_key)
        report["before"] = before

    def _contact_before(self, contact, baseline):
        before = {"frame": baseline["frame"] if baseline else None,
                  "sim_time_s": baseline["sim_time_s"] if baseline else None,
                  "age_s": contact["sim_time_s"] - baseline["sim_time_s"] if baseline else None,
                  "frame_gap": contact["frame"] - baseline["frame"] if baseline else None,
                  "actors": {}, "quality_flags": []}
        if baseline is None:
            before["quality_flags"].append("no_strictly_pre_contact_snapshot")
        elif before["frame_gap"] > 1:
            before["quality_flags"].append("pre_contact_frame_gap")
        if before["age_s"] is not None and before["age_s"] > 0.25:
            before["quality_flags"].append("pre_contact_snapshot_older_than_250ms")
        for actor_id in (contact.get("actor_id"), contact.get("other_actor_id")):
            actor_key = _key(actor_id)
            if actor_key is not None:
                before["actors"][actor_key] = _row(baseline, actor_key)
                if before["actors"][actor_key] is None:
                    before["quality_flags"].append("pre_contact_actor_missing:" + actor_key)
        return before

    def _participant(self, report, actor_id, actor_type):
        actor_key = _key(actor_id)
        if actor_key is None:
            _flag(report["quality_flags"], "unknown_contact_target_identity")
            return
        if actor_key not in report["participants"]:
            report["participants"][actor_key] = {"actor_id": actor_id,
                                                  "type": actor_type or "unknown"}

    def _append_snapshot(self, report, snapshot):
        if snapshot["sim_time_s"] > self._deadline(report):
            return
        if snapshot["sim_time_s"] < report["start_sim_time_s"] - self.history_seconds:
            return
        rows = self._state[report["collision_id"]]["rows"]
        for actor_key, participant in report["participants"].items():
            actor = _row(snapshot, actor_key)
            if actor is None:
                continue
            actor["actor_id"] = participant["actor_id"]
            actor["type"] = actor.get("type", participant["type"])
            actor["phase"] = "before" if actor["frame"] < report["start_frame"] else "after"
            rows[(snapshot["frame"], actor_key)] = actor
            if participant["type"] == "unknown":
                participant["type"] = actor.get("type", "unknown")

    def contact(self, event, context):
        contact = _safe(event)
        contact["frame"] = int(_required_number(contact.get("frame"), "contact frame"))
        contact["sim_time_s"] = _required_number(contact.get("sim_time_s"), "contact sim_time_s")
        identity = (contact["frame"], _key(contact.get("actor_id")), _key(contact.get("other_actor_id")))
        if identity in self._contacts:
            return self._contacts[identity], False
        timestamp = contact["sim_time_s"]
        eligible = [report for report in self.reports
                    if report["status"] in ("collecting", "complete")
                    and _key(report["selected_actor_id"]) == _key(contact.get("actor_id"))
                    and report["start_sim_time_s"] - self.contact_gap_seconds <= timestamp
                    <= self._state[report["collision_id"]]["last_seen_contact_time"] + self.contact_gap_seconds]
        new_incident = not eligible
        if new_incident:
            collision_id = "collision-{:04d}".format(len(self.reports) + 1)
            report = {"schema_version": 1, "collision_id": collision_id,
                      "units": {"position": "m", "velocity": "m/s", "speed": "km/h",
                                "angles": "degrees", "impulse": "N s", "time": "simulation seconds"},
                      "status": "collecting", "selected_actor_id": contact.get("actor_id"),
                      "start_frame": contact["frame"], "start_sim_time_s": timestamp,
                      "last_contact_frame": contact["frame"], "last_contact_sim_time_s": timestamp,
                      "contacts": [], "context": _safe(context or {}), "participants": {},
                      "before": {}, "trajectory": [], "metrics": {}, "checkpoints": {},
                      "quality_flags": [], "prolonged_contact": False,
                      "contact_retention_note": "Additional contacts after the observation cap or report finalization are retained in the session event log; finalized report measurements are unchanged.",
                      "measurement_note": "Interval outcomes include collision response, gravity, road contact, and subsequent controls. They are not collision-only delta-v, injury estimates, or damage scores."}
            response = report["context"].get("response", "unchanged")
            if response == "freeze":
                report["quality_flags"].append("post_impact_motion_confounded_by_freeze")
            elif response == "coast":
                report["quality_flags"].append("post_impact_controls_released_to_coast")
            self.reports.append(report)
            self._state[collision_id] = {"baseline": self._baseline(contact["frame"]), "rows": {},
                                         "computed_quality_flags": [], "last_seen_contact_time": timestamp}
        else:
            report = max(eligible, key=lambda item: item["start_sim_time_s"])
            state = self._state[report["collision_id"]]
            state["last_seen_contact_time"] = max(timestamp, state["last_seen_contact_time"])
            if report["status"] == "complete":
                return report, False
            if timestamp > report["start_sim_time_s"] + self.max_incident_seconds:
                report["prolonged_contact"] = True
                _flag(report["quality_flags"], "additional_contacts_after_observation_cap_retained_in_session_log")
                return report, False
            if contact["frame"] < report["start_frame"]:
                report["start_frame"] = contact["frame"]
                report["start_sim_time_s"] = min(timestamp, report["start_sim_time_s"])
                self._state[report["collision_id"]]["baseline"] = self._baseline(contact["frame"])
                report["checkpoints"] = {}
                _flag(report["quality_flags"], "contact_callbacks_arrived_out_of_order")
            report["last_contact_frame"] = max(report["last_contact_frame"], contact["frame"])
            report["last_contact_sim_time_s"] = max(report["last_contact_sim_time_s"], timestamp)
        self._participant(report, contact.get("actor_id"), contact.get("actor_type"))
        self._participant(report, contact.get("other_actor_id"), contact.get("other_type"))
        self._update_before(report)
        contact["context"] = _safe(context or {})
        if contact["context"].get("response") == "freeze":
            _flag(report["quality_flags"], "post_impact_motion_confounded_by_freeze")
        elif contact["context"].get("response") == "coast":
            _flag(report["quality_flags"], "post_impact_controls_released_to_coast")
        contact["before"] = self._contact_before(contact, self._baseline(contact["frame"]))
        report["contacts"].append(contact)
        report["contacts"].sort(key=lambda item: (item["frame"], item["sim_time_s"]))
        self._contacts[identity] = report
        baseline = self._state[report["collision_id"]]["baseline"]
        if baseline:
            self._append_snapshot(report, baseline)
        for snapshot in self._snapshots:
            self._append_snapshot(report, snapshot)
        self._refresh(report)
        for seconds in (1, 3):
            name = "post_{}s".format(seconds)
            if name in report["checkpoints"]:
                report["checkpoints"].pop(name)
                self._checkpoint(report, seconds, final=report["status"] == "complete",
                                 observation_time=report.get("end_sim_time_s"))
        return report, new_incident

    def _actor_metrics(self, report, actor_key, endpoint=None):
        before = report["before"]["actors"].get(actor_key)
        rows = [row for row in report["trajectory"]
                if _key(row["actor_id"]) == actor_key
                and row["frame"] >= report["start_frame"]
                and (endpoint is None or row["frame"] <= endpoint)]
        after = max(rows, key=lambda row: row["frame"]) if rows else None
        if endpoint is not None and after is not None and after["frame"] != endpoint:
            after = None
        quality = []
        if before is None:
            quality.append("pre_contact_measurement_missing")
        if after is None:
            quality.append("post_contact_measurement_missing")
        result = {"before": copy.deepcopy(before), "after": copy.deepcopy(after),
                  "delta_v_mps": None, "delta_v_magnitude_mps": None,
                  "speed_change_kmh": None, "displacement_m": None,
                  "heading_change_deg": None, "max_abs_roll_deg": None,
                  "observed_elapsed_s": None, "post_observed_elapsed_s": None,
                  "observation_count": len(rows), "quality_flags": quality}
        measured = rows + ([before] if before else [])
        ordered = sorted(measured, key=lambda row: row["frame"])
        gaps = [{"from_frame": first["frame"], "to_frame": last["frame"],
                 "missing_frames": last["frame"] - first["frame"] - 1,
                 "gap_s": last["sim_time_s"] - first["sim_time_s"]}
                for first, last in zip(ordered, ordered[1:])
                if last["frame"] - first["frame"] > 1]
        result["sample_gaps"] = gaps
        result["missing_frame_count"] = sum(gap["missing_frames"] for gap in gaps)
        if gaps:
            quality.append("nonconsecutive_simulation_frames")
        rolls = [abs(_finite(row.get("roll_deg"))) for row in measured
                 if _finite(row.get("roll_deg")) is not None]
        result["max_abs_roll_deg"] = max(rolls) if rolls else None
        if after is not None:
            result["post_observed_elapsed_s"] = max(0.0, after["sim_time_s"] - report["start_sim_time_s"])
        if before is not None and after is not None:
            delta = _difference(_vector(after.get("velocity")), _vector(before.get("velocity")))
            result["delta_v_mps"] = delta
            result["delta_v_magnitude_mps"] = _length(delta)
            result["displacement_m"] = _length(_difference(_vector(after.get("position")), _vector(before.get("position"))))
            if delta is None:
                quality.append("velocity_measurement_missing")
            if result["displacement_m"] is None:
                quality.append("position_measurement_missing")
            first_speed, last_speed = _finite(before.get("speed_kmh")), _finite(after.get("speed_kmh"))
            if first_speed is not None and last_speed is not None:
                result["speed_change_kmh"] = last_speed - first_speed
            first_yaw, last_yaw = _finite(before.get("yaw_deg")), _finite(after.get("yaw_deg"))
            if first_yaw is not None and last_yaw is not None:
                result["heading_change_deg"] = (last_yaw - first_yaw + 180.0) % 360.0 - 180.0
            result["observed_elapsed_s"] = after["sim_time_s"] - before["sim_time_s"]
        return result

    def _refresh(self, report):
        state = self._state[report["collision_id"]]
        report["quality_flags"] = [flag for flag in report["quality_flags"]
                                   if flag not in state["computed_quality_flags"]]
        report["trajectory"] = sorted(self._state[report["collision_id"]]["rows"].values(),
                                      key=lambda row: (row["frame"], str(row["actor_id"])))
        for row in report["trajectory"]:
            row["phase"] = "before" if row["frame"] < report["start_frame"] else "after"
        impulses, targets = [], set()
        unknown_targets = 0
        for contact in report["contacts"]:
            impulse = _finite(contact.get("impact_impulse"))
            if impulse is None:
                impulse = _length(_vector(contact.get("impulse_vector")))
            if impulse is not None:
                impulses.append(abs(impulse))
            if contact.get("other_actor_id") is None:
                unknown_targets += 1
            else:
                targets.add(_key(contact["other_actor_id"]))
            contact["pre_contact_approach"] = _approach(contact["before"], _key(contact.get("actor_id")),
                                                       _key(contact.get("other_actor_id")))
            contact["pre_contact_approach"]["age_s"] = contact["before"]["age_s"]
        initial = report["contacts"][0]["pre_contact_approach"]
        report["metrics"] = {"peak_impulse_ns": max(impulses) if impulses else None,
                             "unique_contact_count": len(report["contacts"]),
                             "unique_target_count": len(targets),
                             "unknown_target_contact_count": unknown_targets,
                             "relative_speed_mps": initial["relative_speed_mps"],
                             "radial_closing_speed_mps": initial["radial_closing_speed_mps"],
                             "per_actor": {key: self._actor_metrics(report, key)
                                           for key in report["participants"]}}
        for checkpoint in report["checkpoints"].values():
            if checkpoint.get("frame") is not None:
                checkpoint["per_actor"] = {key: self._actor_metrics(report, key, checkpoint["frame"])
                                           for key in report["participants"]}
        computed = list(report["before"]["quality_flags"])
        if initial["relative_speed_mps"] is None:
            computed.append("initial_relative_speed_unavailable")
        if any(outcome["sample_gaps"] for outcome in report["metrics"]["per_actor"].values()):
            computed.append("trajectory_has_frame_gaps")
        state["computed_quality_flags"] = computed
        for flag in computed:
            _flag(report["quality_flags"], flag)

    def _checkpoint(self, report, seconds, final=False, observation_time=None):
        name = "post_{}s".format(seconds)
        if name in report["checkpoints"]:
            return False
        target = report["start_sim_time_s"] + seconds
        candidates = [row for row in report["trajectory"] if row["frame"] >= report["start_frame"]
                      and row["sim_time_s"] >= target]
        if not candidates and not final:
            return False
        point = min(candidates, key=lambda row: (row["sim_time_s"], row["frame"])) if candidates else None
        if point is None and final and observation_time is not None and observation_time >= target:
            earlier = [row for row in report["trajectory"] if row["frame"] >= report["start_frame"]
                       and row["sim_time_s"] < target]
            point = max(earlier, key=lambda row: (row["sim_time_s"], row["frame"])) if earlier else None
        offset = point["sim_time_s"] - target if point else None
        report["checkpoints"][name] = {
            "target_sim_time_s": target, "frame": point["frame"] if point else None,
            "sim_time_s": point["sim_time_s"] if point else None,
            "sampling_delay_s": offset, "sampling_offset_s": offset,
            "status": "measured_before_target" if offset is not None and offset < 0 else "measured" if point else "unavailable",
            "per_actor": {key: self._actor_metrics(report, key, point["frame"])
                          for key in report["participants"]} if point else {},
            "quality_flags": (["checkpoint_sample_missing"] if point is None else
                              ["checkpoint_uses_prior_sample"] if offset < 0 else
                              ["checkpoint_sample_more_than_250ms_late"] if offset > 0.25 else [])}
        return True

    def advance(self, frame, sim_time_s):
        timestamp = _required_number(sim_time_s, "advance sim_time_s")
        frame = int(_required_number(frame, "advance frame"))
        changed = []
        for report in self.reports:
            if report["status"] != "collecting":
                continue
            self._refresh(report)
            finalized = timestamp >= self._deadline(report)
            milestone = False
            for seconds in (1, 3):
                if timestamp >= report["start_sim_time_s"] + seconds or finalized:
                    milestone = self._checkpoint(report, seconds, final=finalized, observation_time=timestamp) or milestone
            if finalized:
                report["status"] = "complete"
                report["end_frame"] = frame
                report["end_sim_time_s"] = timestamp
                report["observation_deadline_sim_time_s"] = self._deadline(report)
                report["prolonged_contact"] = (report["last_contact_sim_time_s"] + self.post_seconds
                                               > report["start_sim_time_s"] + self.max_incident_seconds)
                if report["prolonged_contact"]:
                    _flag(report["quality_flags"], "observation_capped_after_prolonged_contact")
                    _flag(report["quality_flags"], "additional_contacts_after_observation_cap_retained_in_session_log")
            if milestone or finalized:
                changed.append(report)
        return changed

    def interrupt(self, reason, frame, sim_time_s):
        timestamp = _required_number(sim_time_s, "interrupt sim_time_s")
        frame = int(_required_number(frame, "interrupt frame"))
        changed = []
        for report in self.reports:
            if report["status"] != "collecting":
                continue
            self._refresh(report)
            for seconds in (1, 3):
                self._checkpoint(report, seconds, final=True, observation_time=timestamp)
            report.update(status="interrupted", interruption_reason=str(reason),
                          end_frame=frame, end_sim_time_s=timestamp)
            _flag(report["quality_flags"], "observation_interrupted")
            changed.append(report)
        return changed


def _fmt(value, digits=2):
    number = _finite(value)
    return "unavailable" if number is None else ("{:,." + str(digits) + "f}").format(number)


def _vfmt(value):
    vector = _vector(value)
    return "unavailable" if vector is None else "({:.3f}, {:.3f}, {:.3f})".format(vector["x"], vector["y"], vector["z"])


def _speedfmt(value):
    number = _finite(value)
    return "unavailable" if number is None else "{} mph ({} km/h)".format(_fmt(number / 1.609344), _fmt(number))


def _control_text(control):
    if not isinstance(control, dict):
        return "unavailable" if control is None else str(control)
    target = _finite(control.get("target_kmh", control.get("speed_kmh")))
    if target is not None:
        steering = "following road" if control.get("follow_road") else "manual steering {}".format(_fmt(control.get("steer")))
        return "Target {} | {}".format(_speedfmt(target), steering)
    if "kind" in control:
        return "{}: {}".format(control["kind"], control.get("value", "unavailable"))
    return "Recorded; see control metadata below."


def _response_text(response):
    if not isinstance(response, dict):
        return "Response submission details unavailable."
    text = str(response.get("description", "Response recorded."))
    if response.get("status"):
        text += " Status: {}.".format(response["status"])
    if response.get("response_delay_s") is not None:
        text += " Submitted {} simulation seconds after contact.".format(_fmt(response["response_delay_s"], 3))
    if response.get("errors"):
        text += " Errors: " + "; ".join(str(error) for error in response["errors"])
    return text


def format_report(report):
    """Human-readable evidence and limitations for the desktop panel or export."""
    metrics, context, before = report.get("metrics", {}), report.get("context", {}), report.get("before", {})
    lines = ["{}  |  {}".format(report.get("collision_id", "Collision"), report.get("status", "unknown").upper()),
             "First contact: frame {} | simulation {} s".format(report.get("start_frame"), _fmt(report.get("start_sim_time_s"), 3)),
             "Selected actor: {} | map: {}".format(report.get("selected_actor_id"), context.get("map", "unavailable")),
             "{} contacts | {} identified targets | peak impulse {} N s".format(metrics.get("unique_contact_count", 0), metrics.get("unique_target_count", 0), _fmt(metrics.get("peak_impulse_ns"))),
             "Pre-contact relative speed: {} m/s | radial closing speed: {} m/s (positive = approaching)".format(_fmt(metrics.get("relative_speed_mps")), _fmt(metrics.get("radial_closing_speed_mps"))),
             "Shared pre-contact snapshot: frame {} | age {} s".format(before.get("frame", "unavailable"), _fmt(before.get("age_s"), 3)),
             "Control mode: {} | response: {}".format(context.get("control_mode", "unavailable"), context.get("response", "unchanged")),
             "Requested control: " + _control_text(context.get("requested_control") or context.get("guidance")),
             "Applied response: " + _response_text(context.get("applied_response")),
             "Response timing describes client submissions; physical application occurs on later simulation ticks.", ""]
    control_metadata = []
    for actor_key, participant in report.get("participants", {}).items():
        outcome = metrics.get("per_actor", {}).get(actor_key, {})
        first, last = outcome.get("before") or {}, outcome.get("after") or {}
        lines.extend(["Actor {} ({})".format(participant.get("actor_id"), participant.get("type", "unknown")),
                      "  Velocity before -> after: {} -> {} m/s".format(_vfmt(first.get("velocity")), _vfmt(last.get("velocity"))),
                      "  Speed before -> after: {} -> {}".format(_speedfmt(first.get("speed_kmh")), _speedfmt(last.get("speed_kmh"))),
                      "  Interval delta-v: {} m/s | magnitude {} m/s".format(_vfmt(outcome.get("delta_v_mps")), _fmt(outcome.get("delta_v_magnitude_mps"))),
                      "  Speed change {} | displacement {} m | heading change {} deg".format(_speedfmt(outcome.get("speed_change_kmh")), _fmt(outcome.get("displacement_m")), _fmt(outcome.get("heading_change_deg"))),
                      "  Maximum absolute roll {} deg | observed interval {} s | post-contact observation {} s".format(_fmt(outcome.get("max_abs_roll_deg")), _fmt(outcome.get("observed_elapsed_s"), 3), _fmt(outcome.get("post_observed_elapsed_s"), 3))])
        control_metadata.append("Actor {} controls before -> after: {} -> {}".format(actor_key, json.dumps(first.get("control", first.get("applied_control", "unavailable")), sort_keys=True), json.dumps(last.get("control", last.get("applied_control", "unavailable")), sort_keys=True)))
        if first.get("failure_state") is not None or last.get("failure_state") is not None:
            lines.append("  Simulator failure state before -> after: {} -> {}".format(first.get("failure_state", "unavailable"), last.get("failure_state", "unavailable")))
        if outcome.get("quality_flags"):
            lines.append("  Measurement flags: " + "; ".join(outcome["quality_flags"]))
        if outcome.get("sample_gaps"):
            lines.append("  {} unobserved simulation frames across {} sample gaps.".format(outcome.get("missing_frame_count", 0), len(outcome["sample_gaps"])))
        lines.append("")
    for name, checkpoint in report.get("checkpoints", {}).items():
        lines.append("{}: {} | frame {} | simulation {} s | signed sample offset {} s".format(name, checkpoint.get("status"), checkpoint.get("frame"), _fmt(checkpoint.get("sim_time_s"), 3), _fmt(checkpoint.get("sampling_offset_s", checkpoint.get("sampling_delay_s")), 3)))
        for actor_key, outcome in checkpoint.get("per_actor", {}).items():
            after = outcome.get("after") or {}
            lines.append("  Actor {}: speed {} | interval delta-v magnitude {} m/s".format(actor_key, _speedfmt(after.get("speed_kmh")), _fmt(outcome.get("delta_v_magnitude_mps"))))
    lines.extend(["", "Contacts:"])
    for contact in report.get("contacts", []):
        lines.append("  Frame {} | {} s | actor {} -> {} ({}) | impulse {} N s | vector {} | sensor position {} m".format(contact.get("frame"), _fmt(contact.get("sim_time_s"), 3), contact.get("actor_id"), contact.get("other_actor_id", "unknown"), contact.get("other_type", "unknown"), _fmt(contact.get("impact_impulse")), _vfmt(contact.get("impulse_vector")), _vfmt(contact.get("sensor_position"))))
        contact_context = contact.get("context", {})
        approach = contact.get("pre_contact_approach", {})
        lines.append("    Pre snapshot frame {} | age {} s | relative speed {} m/s | radial closing {} m/s".format(approach.get("pre_snapshot_frame"), _fmt(approach.get("age_s"), 3), _fmt(approach.get("relative_speed_mps")), _fmt(approach.get("radial_closing_speed_mps"))))
        lines.append("    Response {} | {}".format(contact_context.get("response", "unavailable"), _response_text(contact_context.get("applied_response"))))
    lines.extend(["", "Interpretation:", report.get("measurement_note", "Measured simulation outcomes only.")])
    responses = {context.get("response")}
    responses.update(contact.get("context", {}).get("response") for contact in report.get("contacts", []))
    if "freeze" in responses:
        lines.append("Freeze explicitly changes post-contact velocities. Delta-v and stopping outcomes include that intervention.")
    if "coast" in responses:
        lines.append("Coast releases driving inputs after contact. Residual motion, drag, gravity, and further contacts remain in the measurements.")
    if "unchanged" in responses:
        lines.append("Vehicle inputs were unchanged by the reporting response; subsequent controls may affect interval outcomes.")
    if report.get("prolonged_contact"):
        lines.append("Prolonged contact reached the observation cap; a full three seconds after the final contact was not observed.")
        lines.append(report.get("contact_retention_note", "Additional contacts are retained in the session event log."))
    if report.get("interruption_reason"):
        lines.append("Observation interrupted: " + str(report["interruption_reason"]))
    flags = report.get("quality_flags", [])
    lines.append("Quality flags: " + ("; ".join(flags) if flags else "none recorded"))
    lines.extend(["", "Technical details / control metadata:",
                  "Requested control: " + json.dumps(context.get("requested_control"), sort_keys=True)])
    lines.extend(control_metadata)
    return "\n".join(lines)


def _speed_chart(report):
    rows = [dict(row, speed_kmh=_finite(row.get("speed_kmh")), sim_time_s=_finite(row.get("sim_time_s")))
            for row in report.get("trajectory", [])
            if _finite(row.get("speed_kmh")) is not None and _finite(row.get("sim_time_s")) is not None]
    if not rows:
        return '<p class="muted">No measured speed trajectory is available.</p>'
    width, height, left, top, plot_width, plot_height = 940, 300, 68, 30, 845, 220
    first_time = min(row["sim_time_s"] for row in rows)
    last_time = max(row["sim_time_s"] for row in rows)
    span = max(last_time - first_time, 0.001)
    peak = max(10.0, max(row["speed_kmh"] for row in rows) * 1.1)
    x = lambda timestamp: left + (timestamp - first_time) / span * plot_width
    y = lambda speed: top + plot_height - speed / peak * plot_height
    elements = ['<svg viewBox="0 0 {} {}" role="img" aria-label="Measured speed by simulation time" xmlns="http://www.w3.org/2000/svg">'.format(width, height),
                '<rect width="940" height="300" fill="#190d12"/>']
    for tick in range(5):
        speed = peak * tick / 4
        ypos = y(speed)
        timestamp = first_time + span * tick / 4
        elements.append('<path d="M {} {:.2f} H {}" stroke="#54323f"/><text x="58" y="{:.2f}" text-anchor="end" fill="#cdbac0" font-size="12">{:.0f}</text>'.format(left, ypos, left + plot_width, ypos + 4, speed))
        elements.append('<text x="{:.2f}" y="273" text-anchor="middle" fill="#cdbac0" font-size="12">{:.2f}</text>'.format(x(timestamp), timestamp))
    elements.append('<text x="12" y="18" fill="#eee1e7" font-size="12">km/h</text><text x="485" y="295" fill="#eee1e7" text-anchor="middle" font-size="12">Simulation time (s)</text>')
    contact_x = x(report.get("start_sim_time_s", first_time))
    if left <= contact_x <= left + plot_width:
        elements.append('<path d="M {:.2f} 20 V 250" stroke="#fff" stroke-dasharray="5 5"/><text x="{:.2f}" y="16" fill="#fff" font-size="12">First contact</text>'.format(contact_x, contact_x + 4))
    palette = ("#ff647f", "#83d6c2", "#f1c078", "#bfa8ff", "#83c8ef", "#eee1e7")
    legends = []
    for index, (actor_key, participant) in enumerate(report.get("participants", {}).items()):
        series = sorted([row for row in rows if _key(row.get("actor_id")) == actor_key], key=lambda row: row["sim_time_s"])
        if not series:
            continue
        color = palette[index % len(palette)]
        points = " ".join("{:.2f},{:.2f}".format(x(row["sim_time_s"]), y(row["speed_kmh"])) for row in series)
        elements.append('<polyline points="{}" fill="none" stroke="{}" stroke-width="2.5"/>'.format(points, color))
        legends.append('<span style="color:{}">Actor {} ({})</span>'.format(color, html.escape(str(participant.get("actor_id"))), html.escape(str(participant.get("type", "unknown")))))
    elements.append("</svg>")
    return "".join(elements) + '<p class="legend">' + " &nbsp; / &nbsp; ".join(legends) + "</p>"


def export_report(report, directory):
    """Write JSON, trajectory CSV and self-contained escaped HTML; return paths."""
    destination = Path(directory).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    safe_report = _safe(copy.deepcopy(report))
    name = re.sub(r"[^A-Za-z0-9_-]", "_", str(safe_report.get("collision_id", "collision"))) or "collision"
    paths = {extension: destination / (name + "." + extension) for extension in ("json", "csv", "html")}
    paths["json"].write_text(json.dumps(safe_report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    columns = ["frame", "sim_time_s", "actor_id", "type", "phase", "position_x", "position_y", "position_z",
               "velocity_x", "velocity_y", "velocity_z", "speed_kmh", "yaw_deg", "roll_deg", "pitch_deg", "failure_state"]
    with paths["csv"].open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in safe_report.get("trajectory", []):
            flattened = {key: row.get(key) for key in columns}
            for field in ("position", "velocity"):
                values = row.get(field) or {}
                for axis in ("x", "y", "z"):
                    flattened[field + "_" + axis] = values.get(axis)
            writer.writerow(flattened)
    title = html.escape(str(safe_report.get("collision_id", "Collision report")))
    summary = html.escape(format_report(safe_report))
    document = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} | CAVLAB measured collision report</title>
<style>body{{margin:0;background:#120a0e;color:#f4e9ed;font:16px/1.55 system-ui,sans-serif}}main{{max-width:1080px;margin:40px auto;padding:0 24px 48px}}header{{border-bottom:2px solid #ff647f;padding-bottom:18px}}h1{{font-size:30px;margin:.2em 0}}h2{{font-size:20px;color:#ff91a4}}.eyebrow{{color:#ff647f;font:13px monospace;letter-spacing:.1em}}.muted,.legend{{color:#cdbac0;font-size:13px}}section{{background:#211218;border:1px solid #54323f;padding:22px;margin-top:24px;border-radius:8px}}svg{{width:100%;height:auto;display:block}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.7 ui-monospace,monospace}}@media print{{body{{background:white;color:#111}}section{{background:white;border-color:#aaa;break-inside:avoid}}h2,.eyebrow,.muted{{color:#333}}}}</style></head>
<body><main><header><div class="eyebrow">CAVLAB / MEASURED COLLISION OUTCOMES</div><h1>{title}</h1><p class="muted">Simulation evidence with explicit control response and measurement limitations. No injury or damage score.</p></header>
<section><h2>Measured speed trajectory</h2>{chart}<p class="muted">Lines connect supplied samples; intervening motion is unobserved. The marker indicates the first contact.</p></section>
<section><h2>Incident evidence</h2><pre>{summary}</pre></section>
</main></body></html>""".format(title=title, chart=_speed_chart(safe_report), summary=summary)
    paths["html"].write_text(document, encoding="utf-8")
    return {extension: str(path) for extension, path in paths.items()}
