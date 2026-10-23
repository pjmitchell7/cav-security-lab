"""Additive timing adapter for the frozen passive replay supervisor."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

from .can_supervised_replay import ReplaySupervisor, CaptureEvidence, ArrayCapture, RowSet, digest
from .can_supervision import SupervisorConfig
from .can_replay_verify import _json
from .can_timing_baseline import _validated_profile
from .can_worker import ProtocolError
from .can_timing_adapter import NativeTimingAssembler, serialize_window
from .can_timing_worker import TimingChildPeer, timing_scorer_main, _artifact

ADAPTER_FILES = ('can_timing_adapter.py', 'can_timing_worker.py', 'can_timing_supervised.py',
                 'can_timing_replay_verify.py', 'can_timing_baseline.py')


def adapter_hashes():
    root = Path(__file__).parent
    return {name: digest(root / name) for name in ADAPTER_FILES}


def window_coverage(frames):
    """Describe observed eligibility without performing model arithmetic."""
    flags = [f.flags for f in frames]
    count = lambda mask: sum(bool(value & mask) for value in flags)
    eligible, excluded = count(1), count(64)
    gaps = sum(f.gap_before for f in frames[1:])
    return dict(eligible_arrival_count=eligible, covered_frame_count=eligible,
                first_observation_count=count(2), unsupported_id_count=count(8),
                semantically_excluded_id_count=excluded, identifiable_frame_count=64-excluded,
                gap_reset_first_count=count(32), timestamp_tie_count=count(4),
                source_gap_count=gaps, crosses_source_gap=bool(gaps),
                fully_covered=eligible == 64 and gaps == 0, coverage_ratio=eligible/64)


class TimingCaptureEvidence(CaptureEvidence):
    def __init__(self, source):
        super().__init__(source)
        self.ineligible = self.responses = 0
        self.eligible_finite = RowSet(source.selected_rows)
        self.eligible_timely = RowSet(source.selected_rows)
        self.eligible_acknowledged = RowSet(source.selected_rows)

    def report(self):
        return dict(super().report(), healthy_ineligible_windows=self.ineligible,
                    accepted_timing_responses=self.responses,
                    unique_eligible_finite_arrivals=self.eligible_finite.count,
                    unique_eligible_timely_arrivals=self.eligible_timely.count,
                    unique_eligible_acknowledged_arrivals=self.eligible_acknowledged.count,
                    finite_support_scope='all rows in finite window supports; eligibility is separate')


class TimingReplaySupervisor(ReplaySupervisor):
    def __init__(self, captures, output, profile, calibration, config=None, *, fixture=None, writer_spec=None):
        profile, calibration = Path(profile).resolve(), Path(calibration).resolve()
        wrapped = _artifact(profile, digest(profile))
        self.profile = wrapped.get('profile', wrapped)
        _, gap, self.profile_ids, _, scale = _validated_profile(self.profile)
        if scale is not None or gap != 1.0 or len(self.profile_ids) > 4096:
            raise ValueError('v1_requires_float_seconds_one_second_gap_bounded_profile')
        cal = _artifact(calibration, digest(calibration))
        threshold = cal.get('threshold')
        if (cal.get('schema_version') != 1 or cal.get('kind') != 'timing_replay_calibration'
                or cal.get('profile_sha256') != digest(profile)
                or type(threshold) not in (float, int) or not math.isfinite(threshold)
                or not 0 <= threshold <= 1 or not cal.get('historical_reference')):
            raise ValueError('invalid_frozen_timing_calibration')
        config = config or SupervisorConfig(threshold=threshold, terminal_record_bytes=16384)
        if config.threshold != threshold or config.terminal_record_bytes < 16384:
            raise ValueError('frozen_threshold_or_timing_evidence_budget_mismatch')
        spec = dict(kind='timing', profile=str(profile), calibration=str(calibration),
                    profile_sha256=digest(profile), calibration_sha256=digest(calibration),
                    threshold=threshold)
        if fixture:
            spec.update(fixture)
        super().__init__(captures, output, spec, config, writer_spec)
        self.records = [TimingCaptureEvidence(source) for source in self.captures]
        self.by_name = {record.source.name: record for record in self.records}
        self.adapter_sources = adapter_hashes()
        self.timing_responses = {}

    def new_assembler(self):
        return NativeTimingAssembler(self.profile, max_id_history=4096)

    def launch_scorer(self):
        self.scorer = TimingChildPeer(timing_scorer_main, (self.scorer_spec,), self.run_id,
                                      self.restart_count + 1, self.config.startup_timeout_s,
                                      self.config.max_messages_per_turn, self.clock)

    def _adapter_info(self):
        return dict(schema_version=1, name='native_timing_v1',
                    profile_sha256=self.scorer_spec['profile_sha256'],
                    calibration_sha256=self.scorer_spec['calibration_sha256'],
                    code_sha256=self.adapter_sources, timestamp_representation='float_seconds',
                    max_source_gap_s=1.0, max_id_history=4096,
                    windows='native complete 64/32 spans anchored at capture row zero',
                    gap_policy='reset predecessor history; retain row windows',
                    no_evidence_policy='null decision; healthy response; no scorer restart')

    def envelope(self, peer, kind, **fields):
        if kind == 'FINAL':
            fields['config']['timing_adapter'] = self._adapter_info()
            fields['config']['window_assembly'].update(native_row_alignment=True,
                gap_resets_window=False, history_capacity_policy='fail closed; no eviction')
        return super().envelope(peer, kind, **fields)

    def write_event(self, event, reservation=None, job=None, positive=False):
        if job is not None:
            response = self.timing_responses.pop(job.window_id, None)
            info = window_coverage(job.frames)
            info['max_ids'] = None if response is None else response['coverage']['max_ids']
            event = dict(event, timing_coverage=info, timing_response=response,
                         scorer_health='healthy' if response and response['accepted_before_deadline'] else
                         ('not_dispatched' if event['category'] == 'discarded' else 'not_confirmed'),
                         timing_evidence=[
                [job.first_row+i, f.timestamp_s, f.can_id, f.flags, f.gap_before,
                 None if f.flags & 2 else f.dt_id,
                 self.profile_ids.get(f.can_id, {}).get('median_interval_s')]
                for i, f in enumerate(job.frames)])
        return super().write_event(event, reservation, job, positive)

    def terminal(self, outcome):
        record = self.by_name[outcome.job.capture_id]
        finite = outcome.category in ('timely_finite', 'delayed_finite')
        record.ineligible += int(outcome.reason == 'no_eligible_arrivals')
        response = self.timing_responses.get(outcome.job.window_id)
        record.responses += int(bool(response and response['accepted_before_deadline']))
        if finite:
            for i, f in enumerate(outcome.job.frames):
                if f.flags & 1:
                    row = outcome.job.first_row+i
                    record.eligible_finite.mark(row, row+1)
                    if outcome.category == 'timely_finite':
                        record.eligible_timely.mark(row, row+1)
        return super().terminal(outcome)

    def acknowledge(self, seq, received_at):
        # Snapshot only bounded outstanding ACK obligations before the base removes them.
        candidates = [job for number,(job,_) in self.unacked.items()
                      if type(seq) is int and number <= seq and job is not None
                      and self.delivery[number]['finite']]
        result = super().acknowledge(seq, received_at)
        for job in candidates:
            record = self.by_name[job.capture_id]
            for i, f in enumerate(job.frames):
                if f.flags & 1:
                    record.eligible_acknowledged.mark(job.first_row+i, job.first_row+i+1)
        return result

    def service_scorer(self, now):
        if self.scorer.closed:
            return
        messages, _ = self.scorer.service()
        for message, received_at in messages:
            kind = message['type']
            if kind == 'READY':
                expected = {key: self.scorer_spec[key] for key in ('profile_sha256', 'calibration_sha256')}
                if (message['threshold'] != self.config.threshold or message['timing_artifacts'] != expected
                        or message['bundle_manifest_sha256'] is not None
                        or message['vocabulary'] != sorted(self.profile_ids)):
                    raise ProtocolError('frozen_timing_identity_mismatch')
                self.vocabulary = frozenset(message['vocabulary'])
            elif kind in ('TIMING_RESULT', 'ERROR'):
                active = self.ledger.active
                if (self.scorer.stop_at is not None or active is None
                        or any(message[key] != value for key, value in (
                            ('window_id', active.job.window_id), ('request_id', active.request_id),
                            ('generation', active.generation)))):
                    raise ProtocolError('unknown_or_post_terminal_timing_reply')
                if kind == 'ERROR':
                    self.terminal(self.ledger.fail_active(message['reason'], received_at))
                    self.scorer_fault(message['reason'], self.clock())
                    continue
                expected = window_coverage(active.job.frames)
                if any(message['coverage'][key] != value for key, value in expected.items()):
                    raise ProtocolError('timing_coverage_disagreement')
                eligible_ids = {f.can_id for f in active.job.frames if f.flags & 1}
                if any(can_id not in eligible_ids for can_id in message['coverage']['max_ids']):
                    raise ProtocolError('unrelated_timing_attribution')
                self.timing_responses[active.job.window_id] = dict(
                    response_received_at=received_at, response_age_s=received_at-active.job.ready_at,
                    compute_s=message['compute_s'], accepted_before_deadline=received_at <= active.deadline,
                    coverage=message['coverage'])
                if message['score'] is None and received_at <= active.deadline:
                    outcome = replace(self.ledger.fail_active('no_eligible_arrivals', received_at),
                                      worker_elapsed_s=message['compute_s'])
                else:
                    outcome = self.ledger.receive(message['run_id'], message['generation'],
                        message['window_id'], message['request_id'], message['score'], received_at,
                        message['compute_s'])
                self.terminal(outcome)
                if outcome.category == 'unavailable' and outcome.reason != 'no_eligible_arrivals':
                    self.scorer_fault(outcome.reason, self.clock())
            elif kind == 'STARTUP_ERROR':
                self.fail('scorer_startup_error', now)
            else:
                raise ProtocolError('unexpected_timing_scorer_message')

    def dispatch(self, now):
        if self.failed or self.scorer.ready is None or self.scorer.stop_at is not None:
            return
        for outcome in self.ledger.expire_pending(now):
            self.terminal(outcome)
        request = self.ledger.dispatch(now, self.scorer.generation)
        if request is not None:
            self.ages['queue_wait'].add(now-request.job.ready_at)
            self.scorer.send(self.envelope(self.scorer, 'TIMING_SCORE',
                window_id=request.job.window_id, request_id=request.request_id,
                frames=serialize_window(request.job.frames)))

    def summary(self):
        if (adapter_hashes() != self.adapter_sources
                or digest(self.scorer_spec['profile']) != self.scorer_spec['profile_sha256']
                or digest(self.scorer_spec['calibration']) != self.scorer_spec['calibration_sha256']):
            raise ValueError('timing_adapter_or_artifacts_changed')
        if self.scorer_spec.get('capture_plan') and digest(self.scorer_spec['capture_plan']) != self.scorer_spec['capture_plan_sha256']:
            raise ValueError('timing_capture_plan_changed')
        result = super().summary()
        result['kind'] = 'supervised_passive_timing_replay_v1'
        result['timing_adapter'] = self._adapter_info()
        result['limitations'] += [
            'Unavailable/no_eligible_arrivals is a healthy completed timing response with no score; it does not restart the scorer.',
            'Finite frame support includes partially covered windows; unique eligible-arrival counts are separate.',
            'Float-seconds ROAD scope only; exact timestamp tick artifacts are refused.',
            'Timing evidence observes early arrivals, not payload integrity or valid vehicle commands.']
        return result


def load_capture_plan(plan_path):
    import numpy as np
    from .can_data import FRAME
    plan_path = Path(plan_path).resolve()
    plan = _json(plan_path.read_bytes())
    if plan.get('schema_version') != 1 or plan.get('scope') != 'exposed_recording_engineering_parity':
        raise ValueError('explicit_development_capture_plan_required')
    captures = []
    for row in plan['captures']:
        path = (plan_path.parent / row['path']).resolve()
        if digest(path) != row['sha256']:
            raise ValueError('frozen_prepared_capture_hash_mismatch')
        frames = np.load(path, mmap_mode='r', allow_pickle=False)
        if (frames.ndim != 1 or frames.dtype != FRAME
                or type(row['rows']) is not int or not 0 <= row['rows'] <= len(frames)
                or not np.isin(frames['label'][:row['rows']], [0, 1]).all()):
            raise ValueError('prepared_classical_float_capture_contract_mismatch')
        captures.append(ArrayCapture(row['capture'], frames, row['sha256'], row['rows'], path))
    return plan, captures


def main():
    parser = argparse.ArgumentParser(description='Passive timing replay on a frozen recorded capture plan')
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    plan, captures = load_capture_plan(args.plan)
    settings = SupervisorConfig(**plan['settings'])
    supervisor = TimingReplaySupervisor(captures, args.out, args.profile, args.calibration, settings)
    supervisor.scorer_spec.update(capture_plan=str(args.plan.resolve()), capture_plan_sha256=digest(args.plan))
    result = supervisor.run()
    print(json.dumps(result, allow_nan=False))
    raise SystemExit(result['exit_code'])


if __name__ == '__main__':
    main()
