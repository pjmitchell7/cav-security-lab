"""Freeze and audit an additive, development-only attack-bearing timing replay."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def label_matches(frame, origin, annotation):
    elapsed = float(frame["timestamp"]) - origin
    intervals = annotation["attack_intervals"]
    if not intervals or annotation.get("interval_timebase") != "capture_elapsed":
        raise ValueError("explicit_elapsed_interval_annotation_required")
    patterns = annotation["attack_patterns"]
    if not patterns:
        raise ValueError("explicit_attack_pattern_required")
    for target in patterns:
        pattern, identity = target["data"], target["id"]
        if identity != "XXX" and int(frame["can_id"]) != int(identity, 16):
            continue
        # ROAD metadata specifies byte pairs: XX is a wildcard, never a zero byte.
        if len(pattern) % 2 or len(pattern) // 2 != int(frame["dlc"]):
            continue
        if any(pair != "XX" and int(pair, 16) != int(frame["payload"][i])
               for i, pair in enumerate(pattern[j:j+2] for j in range(0, len(pattern), 2))):
            continue
        if any(start <= elapsed <= end for start, end in intervals):
            return True
    return False


def window_starts(rows):
    return range(0, max(0, rows - 63), 32)


def window_positive(labels, start):
    selected = labels[start:start+64]
    if len(selected) != 64 or any(value not in (0, 1) for value in selected):
        raise ValueError("complete_binary_label_window_required")
    return any(selected)


def assert_window_order(events, captures):
    expected = [(capture["capture"], start) for capture in captures
                for start in window_starts(capture["rows"])]
    observed = [(event["capture_id"], event["first_row"]) for event in events]
    if observed != expected:
        raise ValueError("missing_duplicate_or_reordered_original_window")


def alarm_transitions(alarms):
    result, previous = [], False
    for index, value in enumerate(alarms):
        if value != previous:
            result.append([index * 32, None if value is None else bool(value)])
        previous = value
    # End-of-capture is a termination marker, not an observed normal decision.
    return result


def target_frame_is_max(evidence, score):
    return (score is not None and bool(evidence[3] & 1) and evidence[5] is not None
            and evidence[6] is not None and evidence[6] > 0
            and max(0.0, 1.0 - evidence[5] / evidence[6]) == score)


def freeze(root, out):
    from cavlab.can_supervised_replay import digest
    original_path = root / "runs/bundles/road-timing-supervised-v1-20260930/capture-plan.json"
    manifest_path = root / "examples/road_manifest.json"
    original, manifest = read(original_path), read(manifest_path)
    annotations = {item["id"]: item for item in manifest["captures"]}
    plan = json.loads(json.dumps(original))
    attacks = sorted(item["id"] for item in manifest["captures"]
                     if item["role"] == "attack" and item["split"] == "test")[:3]
    selected_attacks = [item["capture"] for item in plan["captures"] if item["role"] == "attack"]
    if selected_attacks != attacks:
        raise ValueError("historical_first_three_attack_selection_changed")
    for item in plan["captures"]:
        if item["role"] == "attack":
            item["rows"] = item["available_rows"]
            item["selection"] = "complete capture; same historical first three attack names; no score/label selection"
            annotation = annotations[item["capture"]]
            item["annotation"] = {key: annotation[key] for key in
                                  ("interval_timebase", "attack_intervals", "attack_patterns")}
        item["path"] = str(Path(item["path"]).resolve())
    plan["created_at"] = datetime.now(timezone.utc).isoformat()
    plan["population"] = "historical three clean 4096-row controls and COMPLETE historical first three alphabetical attack captures"
    plan["expected_rows"] = sum(item["rows"] for item in plan["captures"])
    plan["expected_native_windows"] = sum(len(window_starts(item["rows"])) for item in plan["captures"])
    plan["engineering_acceptance"] = {
        "label_provenance": "inclusive elapsed interval AND metadata ID/payload match; verified independently after manifest freeze",
        "window_rule": "complete original 64-row windows at 32-row hop; capture-zero history; no warmup exclusion; partial tail unscored and counted",
        "episode_rule": "each declared injection interval; hit requires a positive original window with finite alarm; attribution reported separately",
        "first_alert": "earliest hit window's recorded END minus declared interval onset; misses have null delay",
        "alarm_transitions": "ordered boolean finite decisions; unavailable retained as unavailable, never healthy negative",
        "parity_tolerance": "exact score, decision, source row/ID, native interval/eligibility/coverage/attribution; zero tolerance",
        "policy": "profile/calibration/windowing/queues/deadlines/speed unchanged; no retuning, loss backfill or resampling",
        "scope": "previously inspected ROAD development data; engineering parity, not new attack-effectiveness validation",
        "excluded_categories": ["other attack families", "live bus", "fault injection (covered by historical fixtures)", "independent sessions"],
    }
    plan["freeze_references"] = {
        "original_plan": {"path": str(original_path), "sha256": digest(original_path)},
        "road_manifest": {"path": str(manifest_path), "sha256": digest(manifest_path)},
    }
    write_new(out, plan)
    print(json.dumps({"plan": str(out), "rows": plan["expected_rows"], "windows": plan["expected_native_windows"],
                      "sha256": digest(out), "frozen_before_labels_and_scores": True}))


def audit(root, plan_path, replay, launcher, parity_path, out):
    import numpy as np
    from cavlab.can_supervised_replay import digest
    from cavlab.can_timing_supervised import load_capture_plan
    from cavlab.can_timing_baseline import score_capture
    from cavlab.can_timing_replay_verify import verify_timing_artifacts
    plan, captures = load_capture_plan(plan_path)
    parity = read(parity_path)
    if parity["status"] != "passed" or parity["plan_sha256"] != digest(plan_path):
        raise ValueError("matching_passed_native_replay_parity_required")
    verification = verify_timing_artifacts(replay, launcher)
    if not verification["operational_success"]:
        raise ValueError("complete_verified_replay_required")
    profile_path = root / "runs/bundles/road-timing-supervised-v1-20260930/profile.json"
    profile = read(profile_path)
    profile = profile.get("profile", profile)
    config = read(Path(replay) / "config.json")
    if config["scorer"]["profile_sha256"] != digest(profile_path):
        raise ValueError("historical_frozen_profile_required")
    events = [json.loads(line) for line in (Path(replay) / "events.jsonl").read_text().splitlines()
              if line.strip()]
    events = [event for event in events if event["type"] == "window_outcome"]
    assert_window_order(events, plan["captures"])
    by_capture = {}
    for event in events:
        by_capture.setdefault(event["capture_id"], []).append(event)
    reports = []
    for item, source in zip(plan["captures"], captures):
        frames = source.frames[:source.selected_rows]
        labels = frames["label"]
        origin = float(frames[0]["timestamp"])
        annotation = item.get("annotation")
        independent = ([int(label_matches(frame, origin, annotation)) for frame in frames]
                       if annotation else [0] * len(frames))
        if not np.array_equal(labels, independent):
            raise ValueError("prepared_labels_disagree_with_independent_metadata_rule")
        native = score_capture(frames, profile)
        capture_events = by_capture[source.name]
        alarms, native_alarms, confusion, missed_without_score = [], [], Counter(tp=0, fp=0, tn=0, fn=0), 0
        for event, window in zip(capture_events, native["windows"]):
            start = event["first_row"]
            positive = window_positive(independent, start)
            if positive != event["post_score_attack_label"]:
                raise ValueError("independent_original_window_label_mismatch")
            native_alarm = None if window["score"] is None else window["score"] > plan["settings"]["threshold"]
            alarm = event["model_alarm"] if event["score"] is not None else None
            if alarm is not None and alarm != native_alarm:
                raise ValueError("original_window_decision_mismatch")
            alarms.append(alarm)
            native_alarms.append(native_alarm)
            if alarm is None:
                missed_without_score += int(positive)
            else:
                confusion[("t" if bool(alarm) == positive else "f") + ("p" if bool(alarm) else "n")] += 1
        losses = sum(event["score"] is None and event["reason"] != "no_eligible_arrivals" for event in capture_events)
        # Nulls stay visible; exact complete alarm-transition parity only claimed with no absent decisions.
        transitions_match = alarms == native_alarms and alarm_transitions(alarms) == alarm_transitions(native_alarms)
        episodes = []
        for interval in annotation["attack_intervals"] if annotation else []:
            onset, offset = interval
            opportunities, hits, attributed_hits = [], [], []
            for event in capture_events:
                start = event["first_row"]
                targeted = [i for i in range(start, start+64) if independent[i] and
                            onset <= float(frames[i]["timestamp"]) - origin <= offset]
                if targeted:
                    opportunities.append(event)
                    if event["score"] is not None and event["model_alarm"]:
                        hits.append(event)
                        eligible_max_ids = set(event["timing_coverage"]["max_ids"])
                        if any(int(frames[i]["can_id"]) in eligible_max_ids and
                               target_frame_is_max(event["timing_evidence"][i-start], event["score"])
                               for i in targeted):
                            attributed_hits.append(event)
            first = min((float(frames[event["first_row"]+63]["timestamp"])-origin for event in hits), default=None)
            matching_rows = [i for i, label in enumerate(independent) if label and
                             onset <= float(frames[i]["timestamp"])-origin <= offset]
            episodes.append(dict(onset_elapsed_s=onset, offset_elapsed_s=offset,
                positive_frame_count=len(matching_rows), first_positive_row=matching_rows[0] if matching_rows else None,
                last_positive_row=matching_rows[-1] if matching_rows else None,
                positive_window_opportunities=len(opportunities), finite_alarm_hits=len(hits),
                target_attributed_window_hits=len(attributed_hits), hit=bool(hits),
                first_alert_elapsed_s=first, first_alert_delay_s=None if first is None else first-onset,
                missed_opportunities_without_score=sum(event["score"] is None for event in opportunities)))
        positive_count = sum(window_positive(independent, start) for start in window_starts(len(frames)))
        covered_rows = ((len(frames)-64)//32)*32+64 if len(frames) >= 64 else 0
        reports.append(dict(capture=source.name, role=item["role"], rows=len(frames),
            windows=len(capture_events), positive_frames=sum(independent), positive_windows=positive_count,
            partial_tail_rows=len(frames)-covered_rows, independent_metadata_label_match=True,
            finite_confusion=dict(confusion), unconditional_attack_recall=confusion["tp"]/positive_count if positive_count else None,
            positive_windows_without_score=missed_without_score, processing_losses=losses,
            exact_alarm_sequence_and_transition_match=transitions_match,
            unavailable_decisions=sum(alarm is None for alarm in alarms),
            alarm_transitions=alarm_transitions(alarms), episodes=episodes))
    references = plan["freeze_references"]
    if any(digest(reference["path"]) != reference["sha256"] for reference in references.values()):
        raise ValueError("frozen_reference_changed")
    positive_total = sum(report["positive_windows"] for report in reports)
    passed = positive_total > 0 and all(report["exact_alarm_sequence_and_transition_match"]
                                      and not report["processing_losses"] for report in reports)
    report = dict(schema_version=1, status="passed" if passed else "incomplete", kind="attack_bearing_replay_engineering_acceptance",
        created_at=datetime.now(timezone.utc).isoformat(), plan_sha256=digest(plan_path),
        checker_sha256=digest(__file__), parity_sha256=digest(parity_path),
        positive_windows=positive_total, captures=reports, replay_verification=verification,
        label_provenance="independent inclusive elapsed-time + ID/payload rule agrees with all selected prepared frame labels",
        limitations=["All recordings were previously inspected ROAD development data, from one vehicle; no fresh generalization claim.",
                    "Only correlated-signal originals and one derived masquerade plus short clean controls; no representative benign-alert claim.",
                    "Window-overlap hits, target-frame attribution, and detector misses are reported separately.",
                    "Recorded window-end delays are offline event alignment, not live delivery latency.",
                    "Zero processing losses is this bounded bench result; fault coverage comes from the historical fixture gate."])
    write_new(out, report)
    print(json.dumps({"status": report["status"], "positive_windows": positive_total,
                      "windows": sum(item["windows"] for item in reports)}))
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    sub = parser.add_subparsers(dest="command", required=True)
    freeze_parser = sub.add_parser("freeze")
    freeze_parser.add_argument("--out", type=Path, required=True)
    audit_parser = sub.add_parser("audit")
    for argument in ("plan", "replay", "launcher", "parity", "out"):
        audit_parser.add_argument("--"+argument, type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root))
    if args.command == "freeze":
        freeze(root, args.out)
        return 0
    return audit(root, args.plan, args.replay, args.launcher, args.parity, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
