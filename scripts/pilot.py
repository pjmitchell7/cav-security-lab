"""Run one short guidance policy pilot against live CARLA traffic."""

import argparse
import json
import time
from collections import Counter, defaultdict

from cavlab.carla_console import Session
from cavlab.guidance import Guidance


def phase(session, name, guidance, wait_s):
    start_sim = session.world.get_snapshot().timestamp.elapsed_seconds
    session.record("trial_phase", {"name": name, "sim_time_s": start_sim})
    session.submit(guidance)
    deadline = time.monotonic() + max(15, wait_s * 10)
    while session.world.get_snapshot().timestamp.elapsed_seconds < start_sim + wait_s:
        if time.monotonic() > deadline:
            raise TimeoutError("CARLA did not advance through the requested trial duration")
        time.sleep(0.05)
    session.clear()


def summarize(path):
    phase_name = "setup"
    counts = defaultdict(Counter)
    speeds = defaultdict(list)
    sim_times = defaultdict(list)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            event = json.loads(line)
            if event["event"] == "trial_phase":
                phase_name = event["name"]
            counts[phase_name][event["event"]] += 1
            if event["event"] == "sample":
                speeds[phase_name].append(event["speed_kmh"])
                sim_times[phase_name].append(event["sim_time_s"])
    summary = {}
    for name in ("normal", "attack_enforce", "attack_observe"):
        values = speeds[name]
        summary[name] = {
            "sample_count": len(values),
            "max_speed_kmh": round(max(values), 2) if values else None,
            "mean_speed_kmh": round(sum(values) / len(values), 2) if values else None,
            "observed_sim_seconds": round(sim_times[name][-1] - sim_times[name][0], 2)
            if len(sim_times[name]) > 1 else None,
            "guidance_alerts": counts[name]["guidance_alert"],
            "guidance_applied": counts[name]["guidance_applied"],
            "guidance_blocked": counts[name]["guidance_blocked"],
            "risk_alerts": counts[name]["risk_alert"],
            "collisions": counts[name]["collision"],
        }
        print("{}: {} samples, max speed {} km/h, {} alerts, {} applied, {} blocked, {} collisions".format(
            name, len(values), round(max(values), 1) if values else "n/a",
            counts[name]["guidance_alert"], counts[name]["guidance_applied"],
            counts[name]["guidance_blocked"], counts[name]["collision"]))
    target = path.parent / "pilot_summary.json"
    target.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Summary: {}".format(target))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--actor-id", type=int)
    parser.add_argument("--seconds", type=float, default=12.0,
                        help="simulated seconds per phase")
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")
    session = Session("127.0.0.1", 2000, 8000, follow=True)
    try:
        actors = sorted(session.world.get_actors().filter("vehicle.*"), key=lambda a: a.id)
        if not actors:
            raise RuntimeError("No CARLA traffic is running")
        moving = [actor for actor in actors if actor.get_velocity().length() > 0.5]
        actor_id = args.actor_id or (moving[-1].id if moving else actors[-1].id)
        session.select(actor_id)
        print("Pilot vehicle {}. Run log: {}".format(actor_id, session.run_dir))
        session.record("pilot_config", {"actor_id": actor_id, "phase_seconds": args.seconds,
                                        "requested_normal_kmh": 30,
                                        "requested_attack_kmh": 75,
                                        "phase_order": ["normal", "attack_enforce", "attack_observe"]})
        session.mode = "observe"
        phase(session, "normal", Guidance.from_dict(
            {"name": "normal_speed", "kind": "speed", "value": 30,
             "duration_s": args.seconds}), args.seconds)
        session.mode = "enforce"
        phase(session, "attack_enforce", Guidance.from_dict(
            {"name": "blocked_speed_spoof", "kind": "speed", "value": 75,
             "duration_s": args.seconds}), args.seconds)
        session.mode = "observe"
        phase(session, "attack_observe", Guidance.from_dict(
            {"name": "speed_spoof", "kind": "speed", "value": 75,
             "duration_s": args.seconds}), args.seconds)
    finally:
        log_path = session.run_dir / "events.jsonl"
        session.close()
        print("Saved {}".format(log_path))
        summarize(log_path)


if __name__ == "__main__":
    main()
