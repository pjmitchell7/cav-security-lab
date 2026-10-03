"""Frozen, offline stable-bit observability study on exposed ROAD recordings."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import platform
import shutil
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from cavlab.can_payload_invariants import (
    FLAG_ELIGIBLE, fit_payload_profile, score_payload_capture,
)
from cavlab.can_synthetic_mechanisms import plan_event
from cavlab.can_timing_baseline import calibrate_threshold, positive_decision


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def code_hashes():
    root = Path(__file__).resolve().parents[1]
    return {name: sha(root / name) for name in ["cavlab/can_payload_invariants.py",
        "cavlab/can_timing_baseline.py", "cavlab/can_synthetic_mechanisms.py",
        "scripts/evaluate_can_payload_invariants.py", "tests/test_can_payload_invariants.py"]}


def window_values(scored):
    return np.array([np.nan if x["score"] is None else x["score"] for x in scored["windows"]], dtype=np.float64)


def window_bounds(scored):
    return np.array([[w["start_frame"], w["end_frame"]] for w in scored["windows"]], dtype=np.int64).reshape(-1, 2)


def mutation(frames, target_id, position, mask, event):
    if position not in {"first", "last"} or mask not in {1, 128, 255}:
        raise ValueError("mutation outside frozen mask/position grid")
    copied = np.empty(len(frames), dtype=frames.dtype)
    copied.view(np.uint8).reshape(len(frames), frames.dtype.itemsize)[:] = np.frombuffer(frames.tobytes(), dtype=np.uint8).reshape(len(frames), frames.dtype.itemsize)
    changed = np.zeros(len(frames), bool)
    if event["status"] == "planned":
        elapsed = frames["timestamp"] - frames["timestamp"][0]
        changed = ((frames["can_id"] == target_id) & (frames["dlc"] > 0)
                   & (elapsed >= event["onset_s"]) & (elapsed < event["end_s"]))
    indexes = np.flatnonzero(changed)
    byte_indexes = np.zeros(len(indexes), dtype=np.int64) if position == "first" else frames["dlc"][indexes].astype(np.int64) - 1
    copied["payload"][indexes, byte_indexes] ^= np.uint8(mask)
    assert np.array_equal(np.any(copied["payload"] != frames["payload"], axis=1), changed)
    for name in frames.dtype.names:
        if name != "payload":
            assert copied[name].tobytes() == frames[name].tobytes(), name
    return copied, changed


def merge_spans(spans):
    merged = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def burden(frames, bounds, alarms, gap_s=1.0):
    times = frames["timestamp"]
    differences = np.diff(times)
    observed = float(differences[differences <= gap_s].sum())
    gaps = [(float(times[i]), float(times[i+1])) for i in np.flatnonzero(differences > gap_s)]
    merged = merge_spans([(float(times[a]), float(times[b-1])) for (a,b), flag in zip(bounds, alarms) if flag])
    occupied = sum(b-a for a,b in merged) - sum(max(0.0, min(b,d)-max(a,c)) for a,b in merged for c,d in gaps)
    return {"observed_support_s": observed, "connected_episodes": len(merged), "occupied_support_s": occupied,
            "occupied_fraction": occupied/observed if observed>0 else None,
            "episodes_per_observed_hour": len(merged)*3600/observed if observed>0 else None,
            "definition": "union of flagged native-window spans without debounce; occupancy excludes source gaps; retrospective, not delivered alerts"}


def classify(values, threshold):
    finite = np.isfinite(values)
    if threshold is None:
        return np.zeros(len(values), bool), {"status": "threshold_unavailable", "all_windows": len(values),
            "finite_scores": int(finite.sum()), "unavailable_decisions": len(values), "flagged_windows": None,
            "flag_fraction_all": None, "flag_fraction_finite": None}
    alarm = finite & (values > threshold)
    return alarm, {"status": "scored", "all_windows": len(values), "finite_scores": int(finite.sum()),
        "unavailable_decisions": int((~finite).sum()), "flagged_windows": int(alarm.sum()),
        "flag_fraction_all": float(alarm.mean()) if len(alarm) else None,
        "flag_fraction_finite": float(alarm[finite].mean()) if finite.any() else None}


def arrays_and_counts(frames, scored, baseline, changed, primary_threshold, target_id):
    fs, bf = scored["frame_scores"], baseline["frame_scores"]
    eligible = (fs["flags"] & FLAG_ELIGIBLE) != 0
    clean_eligible = (bf["flags"] & FLAG_ELIGIBLE) != 0
    threshold = primary_threshold if primary_threshold is not None else np.inf
    crosses = eligible & (fs["score"] > threshold)
    clean_crosses = clean_eligible & (bf["score"] > threshold)
    newly = changed & crosses & clean_eligible & ~clean_crosses
    unknown = changed & crosses & ~clean_eligible
    nonedited = ~changed
    assert fs[nonedited].tobytes() == bf[nonedited].tobytes(), "unedited frame output changed"
    bounds = window_bounds(scored)
    assert np.array_equal(bounds, window_bounds(baseline)), "payload changed window membership"
    values, clean_values = window_values(scored), window_values(baseline)
    opportunity = np.array([changed[a:b].any() for a,b in bounds], dtype=bool)
    eligible_edited_opportunity = np.array([(changed[a:b] & eligible[a:b]).any() for a,b in bounds], dtype=bool)
    has_complete_window = np.zeros(len(frames),bool)
    for a,b in bounds:
        has_complete_window[a:b] = True
    attribution = np.array([newly[a:b].any() for a,b in bounds], dtype=bool)
    alarms, decision = classify(values, primary_threshold)
    clean_alarms, clean_decision = classify(clean_values, primary_threshold)
    newly_flagged = opportunity & alarms & np.isfinite(clean_values) & ~clean_alarms if primary_threshold is not None else np.zeros(len(values), bool)
    changed_indexes = np.flatnonzero(changed)
    # The XOR equals the actual altered real bits; stable-mask intersection is
    # reconstructed from the frozen profile by the caller, without selecting edits.
    arrays = {"frame_scores": fs, "changed": changed, "timestamps": frames["timestamp"], "can_ids": frames["can_id"],
              "dlc": frames["dlc"], "native_bounds": bounds, "window_scores": values, "clean_window_scores": clean_values,
              "positive_opportunity": opportunity, "attributed_window": attribution, "new_frame_crossing": newly,
              "unknown_counterfactual_crossing": unknown, "primary_alarms": alarms, "primary_clean_alarms": clean_alarms,
              "new_window_alarm": newly_flagged, "changed_indexes": changed_indexes,
              "has_complete_window":has_complete_window,
              "eligible_edited_opportunity":eligible_edited_opportunity}
    target = frames["can_id"] == target_id if target_id is not None else np.zeros(len(frames), bool)
    target_opportunity = np.array([target[a:b].any() for a,b in bounds], dtype=bool)
    clean_target_window = np.array([bool((clean_crosses[a:b] & target[a:b]).any()) for a,b in bounds], dtype=bool)
    arrays.update(clean_target_window=clean_target_window, clean_target_opportunity=target_opportunity)
    counts = {"frames": len(frames), "eligible_frames": int(eligible.sum()), "unavailable_frames": int((~eligible).sum()),
              "edited_rows": int(changed.sum()), "eligible_edited_rows": int((changed & eligible).sum()),
              "unavailable_edited_rows": int((changed & ~eligible).sum()), "edited_crossings": int((changed & crosses).sum()),
              "new_attributed_frame_crossings": int(newly.sum()), "unknown_counterfactual_crossings": int(unknown.sum()),
              "positive_opportunities": int(opportunity.sum()), "unavailable_positive_opportunities": int((opportunity & ~np.isfinite(values)).sum()) if primary_threshold is not None else int(opportunity.sum()),
              "opportunities_with_eligible_edited_target":int(eligible_edited_opportunity.sum()),
              "opportunities_without_eligible_edited_target":int((opportunity & ~eligible_edited_opportunity).sum()),
              "edited_rows_without_complete_window":int((changed & ~has_complete_window).sum()),
              "global_overlap_hits": int((opportunity & alarms).sum()), "attributed_opportunity_hits": int((opportunity & attribution).sum()),
              "background_only_overlap_hits": int((opportunity & alarms & ~attribution).sum()),
              "new_whole_detector_window_alarms": int(newly_flagged.sum()),
              "clean_finite_nonflagged_positive_opportunities": int((opportunity & np.isfinite(clean_values) & ~clean_alarms).sum()) if primary_threshold is not None else 0,
              "clean_target_crossing_windows": int(clean_target_window.sum()), "clean_target_opportunity_windows": int(target_opportunity.sum()),
              "primary_whole_detector": decision, "primary_clean_whole_detector": clean_decision,
              "complete_windows": len(bounds), "fully_covered_windows": sum(w["fully_covered"] for w in scored["windows"]),
              "source_gap_crossing_windows":sum(w["crosses_source_gap"] for w in scored["windows"]),
              "unwindowed_tail_rows": len(frames)-int(bounds[-1,1]) if len(bounds) else len(frames)}
    return arrays, counts


def export_case(folder, arrays, summary):
    folder.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(folder/"scores.npz", **arrays)
    with np.load(folder/"scores.npz", allow_pickle=False) as saved:
        for key, expected in arrays.items():
            actual = saved[key]
            if actual.dtype.names:
                assert actual.tobytes() == expected.tobytes(), key
            else:
                assert np.array_equal(actual, expected, equal_nan=True), key
    write_json(folder/"summary.json", summary)


def accept(config_path, receipt_path):
    initial_code, initial_config = code_hashes(), sha(config_path)
    root = Path(__file__).resolve().parents[1]
    suite = unittest.defaultTestLoader.discover(str(root/"tests"), pattern="test_can_payload_invariants.py")
    def case_ids(group):
        return [item.id() for item in group if isinstance(item, unittest.TestCase)] + [name for item in group if not isinstance(item, unittest.TestCase) for name in case_ids(item)]
    ids = case_ids(suite)
    required = {"test_fit_uses_all_rows_and_ignores_labels", "test_stable_bit_edits_have_exact_byte_and_bit_evidence",
                "test_variable_bit_edits_are_missed_by_design", "test_padding_does_not_fit_or_score",
                "test_unknown_id_and_unseen_dlc_never_inherit_mask", "test_exclusion_is_explicit_and_source_specific",
                "test_scoring_label_isolation_determinism_and_no_input_mutation",
                "test_chunks_and_capture_order_have_identical_fit_and_distinct_capture_count",
                "test_all_unavailable_window_is_none_and_has_all_reason_counts",
                "test_gap_window_retains_finite_maximum_but_is_not_fully_covered", "test_malformed_profile_is_refused_before_scoring"}
    if not required.issubset({name.rsplit(".",1)[-1] for name in ids}):
        raise RuntimeError("required payload fixture missing")
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if not result.wasSuccessful() or result.skipped or result.testsRun < 12:
        raise RuntimeError("payload fixture acceptance failed or incomplete")
    dtype = [("timestamp","f8"),("can_id","u4"),("dlc","u1"),("payload","u1",(8,)),("label","u1")]
    frames = np.zeros(128,dtype=dtype); frames["timestamp"] = np.arange(128)*.01; frames["can_id"] = 10; frames["dlc"] = 2
    frames["payload"][:,0] = np.arange(128,dtype=np.uint8)%2
    profile = fit_payload_profile([frames],minimum_frames=100)
    baseline = score_payload_capture(frames,profile)
    plan = plan_event(frames)
    first, first_mask = mutation(frames,10,"first",128,plan)
    last, last_mask = mutation(frames,10,"last",1,plan)
    assert first_mask.any() and np.array_equal(first_mask,last_mask)
    assert np.all(first["payload"][first_mask,0] == (frames["payload"][first_mask,0] ^ 128))
    assert np.all(last["payload"][last_mask,1] == (frames["payload"][last_mask,1] ^ 1))
    changed = score_payload_capture(first,profile)
    arrays, summary = arrays_and_counts(first,changed,baseline,first_mask,0.0,10)
    assert summary["new_attributed_frame_crossings"] == int(first_mask.sum())
    assert summary["attributed_opportunity_hits"] > 0
    mixed = frames.copy(); mixed["can_id"][1::2] = 20
    mixed_base = score_payload_capture(mixed,profile)
    mixed_edit, mixed_mask = mutation(mixed,20,"first",128,plan)
    mixed_arrays,mixed_counts = arrays_and_counts(mixed_edit,score_payload_capture(mixed_edit,profile),mixed_base,mixed_mask,0.0,20)
    assert mixed_counts["positive_opportunities"] > 0
    assert mixed_counts["opportunities_with_eligible_edited_target"] == 0
    assert mixed_counts["opportunities_without_eligible_edited_target"] == mixed_counts["positive_opportunities"]
    assert np.isfinite(mixed_arrays["window_scores"]).all() and mixed_counts["attributed_opportunity_hits"] == 0
    labels = first.copy(); labels["label"] = 255
    assert score_payload_capture(labels,profile)["frame_scores"].tobytes() == changed["frame_scores"].tobytes()
    assert not positive_decision(.5,.5)
    assert calibrate_threshold([1.,1.],quantile=.995)["threshold"] == 1.
    with tempfile.TemporaryDirectory() as tmp:
        export_case(Path(tmp)/"fixture",arrays,summary)
    assert initial_code == code_hashes() and initial_config == sha(config_path)
    write_json(receipt_path,{"status":"passed","verified_at_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
        "fixture_tests":result.testsRun,"fixture_case_ids":ids,"failures":len(result.failures),"errors":len(result.errors),"skips":len(result.skipped),
        "additional_checks":["first/last actual-byte XOR with identical timing and other fields","new-frame attribution and window export",
                              "unsupported edited-target coverage despite finite unrelated-window score",
                              "scoring label isolation","strict cutoff equality","saturated calibration","saved-array round trip"],
        "code_sha256":initial_code,"config_sha256":initial_config,"python":platform.python_version(),"numpy":np.__version__,
        "actual_capture_scoring":False})


def fit_inventory(profile):
    groups = list(profile["groups"].values())
    return {"groups":len(groups),"supported_groups":sum(g["supported"] for g in groups),
        "stable_real_bits_across_groups":sum(g["stable_bit_count"] for g in groups),
        "fit_frames_in_supported_groups":sum(g["fit_frame_count"] for g in groups if g["supported"]),
        "interpretation":"observed invariant masks from exposed benign fitting recordings, not a vehicle specification or authentication"}


def run(config_path,source,receipt_path,out):
    started = time.perf_counter()
    if out.exists():raise FileExistsError("output exists; preserve it and use a fresh directory")
    config=json.loads(config_path.read_text(encoding="utf-8")); receipt=json.loads(receipt_path.read_text(encoding="utf-8")); receipt_hash=sha(receipt_path)
    assert receipt["status"]=="passed" and receipt["code_sha256"]==code_hashes() and receipt["config_sha256"]==sha(config_path)
    assert config["window_size"]==64 and config["hop_size"]==32
    for record in config["input_hashes"].values():assert sha(source/record["path"])==record["sha256"],record["path"]
    for capture in config["captures"]:
        for path_key,hash_key in [("prepared_path","prepared_sha256"),("raw_path","raw_sha256")]:assert sha(source/capture[path_key])==capture[hash_key],capture[path_key]
    out.mkdir(parents=True)
    write_json(out/"frozen_config.json",config);write_json(out/"fixture_acceptance.json",receipt)
    root=Path(__file__).resolve().parents[1]
    for name in receipt["code_sha256"]:
        p=out/"source_snapshot"/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/name,p)
    manifest={"status":"running","started_at_utc":dt.datetime.now(dt.timezone.utc).isoformat(),"phase":"fit",
        "source_commit":config["source_commit"],"source_has_existing_uncommitted_work":True,"code_sha256":code_hashes(),"config_sha256":sha(config_path),
        "python":platform.python_version(),"numpy":np.__version__,"completed_cases":[],"runtime_scope":"offline CPU fitting, calibration, mutation scoring, analysis and IO; no neural training or end-to-end monitor validation"}
    write_json(out/"manifest.json",manifest)
    def load(capture):
        frames=np.load(source/capture["prepared_path"],mmap_mode="r",allow_pickle=False)
        assert len(frames)==capture["rows"]
        for offset in range(0,len(frames),config["chunk_size"]):
            assert np.all(frames["label"][offset:offset+config["chunk_size"]]==0),"assigned benign source contains attack labels"
        return frames
    try:
        tick=time.perf_counter()
        profile=fit_payload_profile((load(c) for c in config["captures"] if c["split"]=="train"),
            minimum_frames=config["minimum_fit_frames_per_id_dlc"],excluded_ids={int(k):v for k,v in config["excluded_ids"].items()},chunk_size=config["chunk_size"])
        write_json(out/"profile.json",profile)
        manifest.update(phase="calibration",fit_wall_s=time.perf_counter()-tick,profile_saved_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                        profile_sha256=sha(out/"profile.json"),fit_inventory=fit_inventory(profile));write_json(out/"manifest.json",manifest)
        calibration=[];cal_by_capture=[]
        for capture in (c for c in config["captures"] if c["split"]=="cal"):
            frames=load(capture);tick=time.perf_counter();scored=score_payload_capture(frames,profile)
            values=window_values(scored);calibration.extend(values.tolist())
            cal_flags=scored["frame_scores"]["flags"]
            coverage={"frames":len(frames),"eligible_frames":int(((cal_flags & FLAG_ELIGIBLE)!=0).sum()),
                      "fully_covered_windows":sum(w["fully_covered"] for w in scored["windows"]),
                      "reason_counts":{name:int(((cal_flags & flag)!=0).sum()) for name,flag in [
                          ("excluded_id",2),("unknown_id",4),("unseen_id_dlc",8),("low_support",16),("no_active_payload",32),("no_invariants",64)]}}
            cal_by_capture.append((capture,values,coverage))
            folder=out/"calibration";folder.mkdir(exist_ok=True)
            np.savez_compressed(folder/(capture["capture"]+".npz"),window_scores=values,
                native_bounds=window_bounds(scored),frame_flags=scored["frame_scores"]["flags"])
        thresholds={str(q):calibrate_threshold(calibration,quantile=q,minimum_windows=config["minimum_calibration_windows"])
                    for q in config["calibration_quantiles"]}
        frozen={"thresholds":thresholds,"primary_quantile":config["primary_quantile"],"profile_sha256":sha(out/"profile.json"),
                "saved_before_evaluation_frame_loading":True,"saved_at_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
                "calibration_capture_metrics":{capture["capture"]:{"coverage":coverage,"operating_points":{q:classify(values,t["threshold"])[1] for q,t in thresholds.items()}} for capture,values,coverage in cal_by_capture}}
        write_json(out/"frozen_thresholds.json",frozen)
        primary=thresholds[str(config["primary_quantile"])]["threshold"]
        manifest.update(phase="evaluation",thresholds_saved_at_utc=frozen["saved_at_utc"],thresholds_sha256=sha(out/"frozen_thresholds.json"));write_json(out/"manifest.json",manifest)
        del calibration,cal_by_capture,scored,frames
        summaries=[]
        for capture in (c for c in config["captures"] if c["split"]=="test"):
            original=load(capture)[capture["clip_start_row"]:capture["clip_end_row"]].copy()
            assert len(original)==capture["clip_end_row"]-capture["clip_start_row"]
            original_hash=hashlib.sha256(original.tobytes()).hexdigest()
            tick=time.perf_counter();baseline=score_payload_capture(original,profile);control_s=time.perf_counter()-tick
            event=plan_event(original,**config["event"])
            cases=[(None,None,None)] + [(t["target_id"],position,mask) for t in config["targets"] for position in config["byte_positions"] for mask in config["xor_masks"]]
            for target,position,mask in cases:
                identifier=capture["capture"]+("--control" if target is None else f"--id{target}-{position}-xor{mask}")
                if target is None:frames=original;changed=np.zeros(len(original),bool);scored=baseline;score_s=control_s
                else:
                    frames,changed=mutation(original,target,position,mask,event);tick=time.perf_counter();scored=score_payload_capture(frames,profile);score_s=time.perf_counter()-tick
                arrays,summary=arrays_and_counts(frames,scored,baseline,changed,primary,target)
                intersects=np.zeros(len(frames),dtype=np.uint8)
                for idx in np.flatnonzero(changed):
                    key=f"{int(original['can_id'][idx])}:{int(original['dlc'][idx])}"
                    group=profile["groups"].get(key)
                    if group is not None and group["supported"]:
                        delta=original["payload"][idx] ^ frames["payload"][idx]
                        intersects[idx]=sum(int(value).bit_count() for value in delta & np.asarray(group["stable_mask"],dtype=np.uint8))
                arrays["edited_stable_bit_intersections"]=intersects
                summary.update(case_id=identifier,capture=capture["capture"],target_id=target,position=position,xor_mask=mask,
                    mechanism="control" if target is None else "payload",status="complete",event=event,
                    perturbation_status="control" if target is None else "effective" if changed.any() else "no_mutable_rows",
                    original_frames_sha256=original_hash,transformed_frames_sha256=hashlib.sha256(frames.tobytes()).hexdigest(),
                    changed_rows_with_supported_stable_bit_edits=int((intersects>0).sum()),score_wall_s=score_s,
                    changed_rows_with_single_byte_dlc=int((changed & (frames["dlc"]==1)).sum()),
                    first_last_transform_identical_if_all_changed_dlc_one=bool(changed.any() and np.all(frames["dlc"][changed]==1)),
                    score_runtime_scope="CPU score_payload_capture whole prefix, frame/window construction; excludes transforms, analysis and IO",
                    operating_points={q:classify(arrays["window_scores"],t["threshold"])[1] for q,t in thresholds.items()})
                where=np.flatnonzero(arrays["new_frame_crossing"]);elapsed=frames["timestamp"]-frames["timestamp"][0]
                in_event=where[(elapsed[where]>=event["onset_s"]) & (elapsed[where]<event["end_s"]) & arrays["has_complete_window"][where]]
                summary.update(event_has_new_attributed_crossing=bool(len(in_event)),
                    recorded_clock_first_frame_evidence_offset_s=float(elapsed[in_event[0]]-event["onset_s"]) if len(in_event) else None)
                qualifying=np.flatnonzero(arrays["attributed_window"] & arrays["positive_opportunity"] & arrays["primary_alarms"])
                summary["recorded_clock_first_attributed_window_end_offset_s"]=float(elapsed[arrays["native_bounds"][qualifying[0],1]-1]-event["onset_s"]) if len(qualifying) else None
                if target is None:
                    summary["clean_burden_by_operating_point"]={q:burden(frames,arrays["native_bounds"],classify(arrays["window_scores"],t["threshold"])[0]) if t["threshold"] is not None else None for q,t in thresholds.items()}
                export_case(out/identifier,arrays,summary);summaries.append(summary)
                manifest["completed_cases"].append(identifier);write_json(out/"manifest.json",manifest)
            assert hashlib.sha256(original.tobytes()).hexdigest()==original_hash
            print("completed",capture["capture"],flush=True)
        assert len(summaries)==config["expected_cases"]
        assert code_hashes()==receipt["code_sha256"] and sha(config_path)==receipt["config_sha256"] and sha(receipt_path)==receipt_hash
        for record in config["input_hashes"].values():assert sha(source/record["path"])==record["sha256"]
        for capture in config["captures"]:
            for path_key,hash_key in [("prepared_path","prepared_sha256"),("raw_path","raw_sha256")]:assert sha(source/capture[path_key])==capture[hash_key]
        assert sha(out/"profile.json")==manifest["profile_sha256"] and sha(out/"frozen_thresholds.json")==manifest["thresholds_sha256"]
        write_json(out/"summary.json",{"scope":config["scope"],"case_count":len(summaries),"primary_threshold":primary,"cases":summaries})
        manifest.update(status="complete",phase="complete",completed_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),total_wall_s=time.perf_counter()-started,
            case_count=len(summaries),effective_payload_cases=sum(c["perturbation_status"]=="effective" for c in summaries),noop_payload_cases=sum(c["perturbation_status"]=="no_mutable_rows" for c in summaries))
        write_json(out/"manifest.json",manifest)
        files=sorted(p for p in out.rglob("*") if p.is_file())
        (out/"checksums.sha256").write_text("".join(sha(p)+"  "+p.relative_to(out).as_posix()+"\n" for p in files),encoding="utf-8")
        print(json.dumps({"status":"complete","case_count":len(summaries),"wall_s":manifest["total_wall_s"]}),flush=True)
    except BaseException as exc:
        manifest.update(status="failed",error_type=type(exc).__name__,error=str(exc));write_json(out/"manifest.json",manifest);raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True);parser.add_argument("--receipt",type=Path,required=True)
    parser.add_argument("--source-root",type=Path);parser.add_argument("--out",type=Path);parser.add_argument("--accept-only",action="store_true")
    args=parser.parse_args()
    if args.accept_only:accept(args.config,args.receipt)
    elif args.source_root is None or args.out is None:parser.error("--source-root and --out required for scoring")
    else:run(args.config,args.source_root,args.receipt,args.out)


if __name__=="__main__":main()
