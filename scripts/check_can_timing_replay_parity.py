"""Check frozen timing arithmetic and saved replay outcomes on declared exposed prefixes."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from cavlab.can_supervised_replay import digest
from cavlab.can_timing_supervised import load_capture_plan, adapter_hashes
from cavlab.can_timing_worker import _artifact
from cavlab.can_timing_adapter import NativeTimingAssembler, score_timing_window
from cavlab.can_timing_baseline import score_capture
from cavlab.can_timing_replay_verify import verify_timing_artifacts
from scripts.check_can_timing_replay_acceptance import identities

def check(plan_path,profile_path,gate_path,replay=None,launcher=None):
    gate = json.loads((Path(gate_path)/'tests.json').read_bytes())
    gate_launcher = json.loads((Path(gate_path)/'launcher.json').read_bytes())
    root = Path(__file__).resolve().parents[1]
    if (gate['status'] != 'passed' or gate_launcher['exit_code'] != 0
            or gate_launcher['timed_out'] or identities(root) != gate['source_sha256']):
        raise ValueError('matching_passed_fixture_gate_required_before_recorded_parity')
    started = datetime.now(timezone.utc).isoformat()
    profile_hash,plan_hash = digest(profile_path),digest(plan_path)
    wrapped = _artifact(profile_path,profile_hash)
    profile = wrapped.get('profile',wrapped)
    plan,captures = load_capture_plan(plan_path)
    frozen = adapter_hashes()
    events = {}
    verification = None
    if replay:
        verification = verify_timing_artifacts(replay,launcher)
        if not verification['operational_success']:
            raise ValueError('verified_completed_replay_required')
        config = json.loads((Path(replay)/'config.json').read_bytes())
        if (config['scorer'].get('capture_plan_sha256') != plan_hash
                or config['scorer']['profile_sha256'] != profile_hash
                or config['timing_adapter']['code_sha256'] != frozen):
            raise ValueError('replay_parity_frozen_identity_mismatch')
        for line in (Path(replay)/'events.jsonl').read_bytes().splitlines():
            event = json.loads(line)
            if event['type'] == 'window_outcome':
                events[(event['capture_id'],event['first_row'])] = event
    reports = []
    for source in captures:
        frames = source.frames[:source.selected_rows]
        baseline = score_capture(frames,profile)
        assembler = NativeTimingAssembler(profile)
        windows = []
        matched_rows = 0
        for row in range(source.selected_rows):
            result = assembler.ingest(source.frame(row),row)
            observed = result.observed
            reference = baseline['frame_scores'][row]
            if observed.flags != int(reference['flags']):
                raise ValueError('native_arrival_flag_mismatch')
            if not observed.flags & 2 and observed.dt_id != float(reference['interval_s']):
                raise ValueError('native_predecessor_interval_mismatch')
            matched_rows += 1
            if result.window is not None:
                windows.append((result.first_row,result.window,score_timing_window(result.window,profile)))
        if len(windows) != len(baseline['windows']):
            raise ValueError('native_window_count_mismatch')
        returned,unscored,lost,positive,alarms = 0,0,0,0,0
        for (start,window,actual),expected in zip(windows,baseline['windows']):
            if start != expected['start_frame'] or any(actual[key] != expected[key] for key in actual):
                raise ValueError('native_timing_arithmetic_or_coverage_mismatch')
            if replay:
                event = events[(source.name,start)]
                if event['post_score_attack_label'] != source.attack(start,start+64):
                    raise ValueError('replay_post_score_label_mismatch')
                for i,item in enumerate(event['timing_evidence']):
                    original = frames[start+i]
                    if item[:3] != [start+i,float(original['timestamp']),int(original['can_id'])]:
                        raise ValueError('replay_source_row_evidence_mismatch')
                if event['score'] is not None:
                    returned += 1
                    if event['score'] != expected['score'] or event['timing_coverage'] != {k:v for k,v in actual.items() if k!='score'}:
                        raise ValueError('returned_replay_score_or_coverage_mismatch')
                    if event['model_alarm'] != (expected['score'] > plan['settings']['threshold']):
                        raise ValueError('replay_frozen_cutoff_decision_mismatch')
                    alarms += int(event['model_alarm'])
                elif event['reason']=='no_eligible_arrivals':
                    unscored += 1
                    if expected['score'] is not None:
                        raise ValueError('healthy_ineligible_disagrees_with_baseline')
                else:
                    lost += 1
                positive += int(event['post_score_attack_label'])
        if not source.verify():
            raise ValueError('capture_changed_during_parity')
        reports.append(dict(capture=source.name,rows=matched_rows,native_windows=len(windows),
            returned_exact=returned,healthy_ineligible=unscored,processing_losses=lost,
            post_score_positive_windows=positive,finite_alarms=alarms))
    if adapter_hashes()!=frozen or digest(profile_path)!=profile_hash or digest(plan_path)!=plan_hash:
        raise ValueError('frozen_parity_inputs_changed')
    return dict(schema_version=1,status='passed',created_at=started,
        finished_at=datetime.now(timezone.utc).isoformat(),fixture_gate=str(Path(gate_path).resolve()),
        fixture_gate_sha256=digest(Path(gate_path)/'tests.json'),
        plan_sha256=plan_hash,profile_sha256=profile_hash,timing_code_sha256=frozen,
        native_windows=sum(r['native_windows'] for r in reports),rows=sum(r['rows'] for r in reports),
        captures=reports,replay_verification=verification,
        limits=['Exposed recorded prefixes selected by fixed rule; engineering parity only.',
                'No fitting, threshold tuning, CARLA, hardware, fleet or vehicle-safety evaluation.',
                'Processing losses remain in the original opportunity denominator; no backfill.'])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('plan','profile','gate','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--replay',type=Path)
    parser.add_argument('--launcher',type=Path)
    args=parser.parse_args()
    if args.out.exists():
        raise ValueError('fresh_parity_output_required')
    report=check(args.plan,args.profile,args.gate,args.replay,args.launcher)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x',encoding='utf-8') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(status=report['status'],rows=report['rows'],windows=report['native_windows'])))

if __name__=='__main__':
    main()
