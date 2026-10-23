"""Reconcile timing evidence separately from the generic delivery ledger."""
import math
from pathlib import Path

from .can_replay_verify import _json, verify_artifacts
from .can_supervised_replay import RowSet, digest
from .can_timing_baseline import _validated_profile
from .can_timing_worker import _artifact


def verify_timing_artifacts(directory, launcher=None):
    import numpy as np
    directory = Path(directory).resolve()
    result = verify_artifacts(directory, launcher)
    config = _json((directory/'config.json').read_bytes())
    summary = _json((directory/'summary.json').read_bytes())
    identity = config.get('timing_adapter')
    if (type(identity) is not dict or identity != summary.get('timing_adapter')
            or identity.get('name') != 'native_timing_v1'
            or not config['window_assembly'].get('native_row_alignment')
            or config['window_assembly'].get('gap_resets_window') is not False):
        raise ValueError('timing_adapter_identity')
    spec = config['scorer']
    if spec.get('capture_plan') and digest(spec['capture_plan']) != spec['capture_plan_sha256']:
        raise ValueError('timing_capture_plan_identity')
    if (identity['profile_sha256'] != spec['profile_sha256']
            or identity['calibration_sha256'] != spec['calibration_sha256']
            or digest(spec['profile']) != spec['profile_sha256']
            or digest(spec['calibration']) != spec['calibration_sha256']):
        raise ValueError('timing_frozen_artifact_identity')
    wrapped = _artifact(spec['profile'], spec['profile_sha256'])
    profile = wrapped.get('profile', wrapped)
    _, gap, ids, excluded, scale = _validated_profile(profile)
    cal = _artifact(spec['calibration'], spec['calibration_sha256'])
    if (scale is not None or gap != 1.0 or len(ids) > 4096
            or cal['threshold'] != summary['threshold']
            or cal['profile_sha256'] != spec['profile_sha256']):
        raise ValueError('timing_profile_calibration_contract')
    reports = {record['capture']: record for record in summary['captures']}
    rows = {name: {} for name in reports}
    events, resets = [], {name: [] for name in reports}
    with (directory/'events.jsonl').open('rb') as stream:
        for line in stream:
            event = _json(line)
            if event['type'] == 'source_reset':
                resets[event['capture_id']].append(event)
            if event['type'] != 'window_outcome':
                continue
            proof = event.get('timing_evidence')
            if (type(proof) is not list or len(proof) != 64 or event['first_row'] % 32
                    or event['after_last_row'] != event['first_row']+64):
                raise ValueError('native_timing_window_evidence')
            for index, item in enumerate(proof):
                if (type(item) is not list or len(item) != 7
                        or type(item[0]) is not int or item[0] != event['first_row']+index
                        or type(item[1]) not in (int,float) or not math.isfinite(item[1])
                        or type(item[2]) is not int or not 0 <= item[2] <= 0x1FFFFFFF
                        or type(item[3]) is not int or not 0 <= item[3] <= 127
                        or type(item[4]) is not bool
                        or any(value is not None and (type(value) not in (int,float)
                               or not math.isfinite(value) or value < 0) for value in item[5:7])):
                    raise ValueError('timing_arrival_proof_shape')
                prior = rows[event['capture_id']].setdefault(item[0], item)
                if prior != item:
                    raise ValueError('inconsistent_overlapping_timing_arrival')
            events.append(event)
    epochs = {name: {} for name in rows}
    for name, report in reports.items():
        starts = [event['first_row'] for event in events if event['capture_id'] == name]
        expected_starts = list(range(0, max(0, report['consumed_rows']-63), 32))
        if sorted(starts) != expected_starts or report['generated_windows'] != len(expected_starts):
            raise ValueError('missing_or_duplicate_native_timing_opportunity')
    for name, observed in rows.items():
        previous, last_stamp, epoch, seen = {}, None, 0, set()
        for row, item in sorted(observed.items()):
            if row != len(epochs[name]):
                raise ValueError('noncontiguous_native_timing_evidence')
            _, stamp, can_id, flags, gap_before, interval, reference = item
            gap_now = last_stamp is not None and stamp-last_stamp > gap
            if last_stamp is not None and (stamp < last_stamp or not math.isfinite(stamp-last_stamp)):
                raise ValueError('timing_source_order')
            if gap_now:
                previous.clear()
                epoch += 1
            expected_interval = None if can_id not in previous else stamp-previous[can_id]
            if expected_interval is not None and not math.isfinite(expected_interval):
                raise ValueError('timing_interval_not_finite')
            record = ids.get(can_id)
            expected_reference = None if record is None else record['median_interval_s']
            supported = record is not None and record['supported']
            expected_flags = (1 if expected_interval is not None and supported else 0)
            expected_flags |= 2 if expected_interval is None else 0
            expected_flags |= 4 if expected_interval == 0 else 0
            expected_flags |= 8 if not supported and can_id not in excluded else 0
            expected_flags |= 16 if row == 0 else 0
            expected_flags |= 32 if gap_now else 0
            expected_flags |= 64 if can_id in excluded else 0
            if (flags != expected_flags or gap_before != gap_now or interval != expected_interval
                    or reference != expected_reference):
                raise ValueError('timing_predecessor_profile_evidence')
            seen.add(can_id)
            if len(seen) > 4096:
                raise ValueError('timing_history_capacity_exceeded')
            previous[can_id] = stamp
            last_stamp = stamp
            epochs[name][row] = epoch
        reset_rows = [item['source_row'] for item in resets[name]]
        if (reset_rows != sorted(set(reset_rows))
                or any(type(row) is not int or not 0 <= row < reports[name]['consumed_rows'] for row in reset_rows)
                or any(item['reason'] != 'source_gap_reset' or item['accepted'] is not True
                       or type(item['epoch']) is not int or item['epoch'] != i+1
                       for i,item in enumerate(resets[name]))
                or reports[name]['source_resets'] != ({'source_gap_reset': len(reset_rows)} if reset_rows else {})
                or [row for row in reset_rows if row in observed] !=
                   [row for row,item in sorted(observed.items()) if item[4]]):
            raise ValueError('timing_source_gap_reset_reconciliation')
    derived = {name: dict(ineligible=0, responses=0,
        finite=RowSet(report['selected_rows']), timely=RowSet(report['selected_rows']))
        for name, report in reports.items()}
    for event in events:
        proof, coverage = event['timing_evidence'], event['timing_coverage']
        flags = [item[3] for item in proof]
        count = lambda bit: sum(bool(flag & bit) for flag in flags)
        eligible, excluded_count = count(1), count(64)
        gaps = sum(item[4] for item in proof[1:])
        expected = dict(eligible_arrival_count=eligible, covered_frame_count=eligible,
            first_observation_count=count(2), unsupported_id_count=count(8),
            semantically_excluded_id_count=excluded_count, identifiable_frame_count=64-excluded_count,
            gap_reset_first_count=count(32), timestamp_tie_count=count(4),
            source_gap_count=gaps, crosses_source_gap=bool(gaps),
            fully_covered=eligible == 64 and gaps == 0, coverage_ratio=eligible/64)
        if (any(type(coverage.get(key)) is not type(value) or coverage.get(key) != value for key,value in expected.items())
                or event['epoch'] != epochs[event['capture_id']][event['after_last_row']-1]):
            raise ValueError('timing_coverage_or_epoch_reconciliation')
        arrival_ids = np.array([item[2] for item in proof if item[3] & 1], dtype=np.int64)
        intervals = np.array([item[5] for item in proof if item[3] & 1], dtype=np.float64)
        references = np.array([item[6] for item in proof if item[3] & 1], dtype=np.float64)
        values = np.maximum(0.0, 1.0-intervals/references) if eligible else np.array([])
        maximum = float(values.max()) if eligible else None
        max_ids = list(map(int, np.unique(arrival_ids[values == maximum]))) if eligible else []
        response = event.get('timing_response')
        accepted = response is not None and response['accepted_before_deadline'] is True
        item = derived[event['capture_id']]
        finite = event['category'] in ('timely_finite','delayed_finite')
        if response is not None:
            at = response['response_received_at']
            if (type(at) not in (int,float) or not math.isfinite(at)
                    or event['dispatch_at'] is None or at < event['dispatch_at']
                    or response['response_age_s'] != at-event['ready_at']
                    or response['accepted_before_deadline'] !=
                       (at <= event['dispatch_at']+config['settings']['hard_timeout_s'])
                    or type(response['accepted_before_deadline']) is not bool
                    or at != event['terminal_at']
                    or finite and at != event['received_at']
                    or type(response['compute_s']) not in (int,float)
                    or not math.isfinite(response['compute_s']) or response['compute_s'] < 0
                    or accepted and response['compute_s'] != event['worker_elapsed_s']
                    or response['coverage'] != dict(expected, max_ids=max_ids)
                    or coverage['max_ids'] != max_ids):
                raise ValueError('timing_response_reconciliation')
            item['responses'] += int(accepted)
        elif coverage['max_ids'] is not None:
            raise ValueError('lost_timing_attribution_must_be_null')
        if finite:
            if not accepted or event['score'] != maximum or event['scorer_health'] != 'healthy':
                raise ValueError('timing_score_arithmetic')
            for row in proof:
                if row[3] & 1:
                    item['finite'].mark(row[0],row[0]+1)
                    if event['category'] == 'timely_finite':
                        item['timely'].mark(row[0],row[0]+1)
        elif event['reason'] == 'no_eligible_arrivals':
            if (eligible or not accepted or event['category'] != 'unavailable'
                    or event['score'] is not None or event['model_alarm'] is not None
                    or event['scorer_health'] != 'healthy'):
                raise ValueError('healthy_ineligible_timing_response')
            item['ineligible'] += 1
    for name, item in derived.items():
        report = reports[name]
        if (report['healthy_ineligible_windows'] != item['ineligible']
                or report['accepted_timing_responses'] != item['responses']
                or report['unique_eligible_finite_arrivals'] != item['finite'].count
                or report['unique_eligible_timely_arrivals'] != item['timely'].count
                or report['unique_eligible_acknowledged_arrivals'] != item['finite'].count):
            raise ValueError('eligible_timing_arrival_union_reconciliation')
    return dict(result, timing_evidence_consistent=True,
                verified_timing_windows=len(events),
                healthy_ineligible_windows=sum(item['ineligible'] for item in derived.values()),
                timing_verification_scope='saved predecessor arithmetic/profile, coverage, attribution and eligible row unions; source bytes and ACK clocks require separate evidence')
