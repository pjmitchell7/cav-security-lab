"""Supervised, passive offline inference with explicit delivery and coverage evidence."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import time
import uuid

from .can_peer import ChildPeer
from .can_supervision import SupervisorConfig, WindowJob, OutcomeLedger, EvidenceCredits
from .can_windowing import Frame, MonitorConfig, WindowAssembler
from .can_worker import ProtocolError, scorer_main, writer_main


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def source_hashes():
    parent = Path(__file__).parent
    return {name: digest(parent / name) for name in
            ('can_windowing.py', 'can_monitor.py', 'can_supervision.py',
             'can_worker.py', 'can_peer.py', 'can_supervised_replay.py',
             'can_bundle.py', 'can_data.py', 'can_models.py', 'can_diagnostics.py', 'can_replay.py')}


class AgeHistogram:
    """Fixed-bin parent-clock ages; no retained latency list."""
    edges = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1., 2., 10.)

    def __init__(self):
        self.count, self.maximum, self.total = 0, 0., 0.
        self.bins = [0] * (len(self.edges) + 1)

    def add(self, value):
        if not math.isfinite(value) or value < 0:
            raise ValueError('invalid_parent_age')
        self.count += 1
        self.maximum = max(self.maximum, value)
        self.total += value
        index = next((i for i, edge in enumerate(self.edges) if value <= edge), len(self.edges))
        self.bins[index] += 1

    def snapshot(self):
        return dict(count=self.count, max_s=self.maximum if self.count else None,
                    mean_s=self.total / self.count if self.count else None,
                    upper_edges_s=list(self.edges), bins=list(self.bins),
                    quantiles='not computed; fixed-bin distribution is approximate')


class ArrayCapture:
    """Trusted prepared source; worker receives observations without labels or paths."""
    def __init__(self, name, frames, source_sha256, selected_rows=None, path=None):
        self.name, self.frames, self.source_sha256 = name, frames, source_sha256
        self.selected_rows = len(frames) if selected_rows is None else min(selected_rows, len(frames))
        self.path = Path(path) if path is not None else None

    def frame(self, row):
        raw = self.frames[row]
        if isinstance(raw, Frame):
            return raw
        dlc = int(raw['dlc'])
        return Frame(float(raw['timestamp']), int(raw['can_id']), dlc,
                     tuple(map(int, raw['payload'][:dlc])))

    def attack(self, first, after_last):
        return any(bool(row['label']) for row in self.frames[first:after_last])

    def verify(self):
        return self.path is None or digest(self.path) == self.source_sha256


class SyntheticCapture(ArrayCapture):
    def __init__(self, name, frames, labels=None):
        self.labels = tuple(False for _ in frames) if labels is None else tuple(labels)
        if len(self.labels) != len(frames) or any(type(label) is not bool for label in self.labels):
            raise ValueError('synthetic_binary_labels_required')
        data = json.dumps([asdict(frame) for frame in frames], allow_nan=False).encode()
        super().__init__(name, tuple(frames), hashlib.sha256(data).hexdigest())

    def attack(self, first, after_last):
        return any(self.labels[first:after_last])


class RowSet:
    """One bounded bit per original selected row, with an incremental union count."""
    def __init__(self, rows):
        self.rows, self.count = rows, 0
        self.bits = bytearray((rows+7)//8)

    def mark(self, first, last):
        if not 0 <= first <= last <= self.rows:
            raise ValueError('row_support_outside_selection')
        for byte in range(first//8, (last+7)//8):
            low, high = max(first-byte*8,0), min(last-byte*8,8)
            mask = ((1 << high)-1) ^ ((1 << low)-1)
            prior = self.bits[byte]
            updated = prior | mask
            self.count += updated.bit_count()-prior.bit_count()
            self.bits[byte] = updated


class CaptureEvidence:
    def __init__(self, source):
        self.source = source
        self.consumed = self.accepted = self.rejected = 0
        self.generated = 0
        self.categories, self.reasons = Counter(), Counter()
        self.confusion = dict(tp=0, fp=0, tn=0, fn=0)
        self.positive = self.positive_finite_alarm = self.positive_delivered_alarm = 0
        self.lost_positive = 0
        self.unknown_id_windows = 0
        self.finite = RowSet(source.selected_rows)
        self.timely = RowSet(source.selected_rows)
        self.acked_finite = RowSet(source.selected_rows)
        self.windowed = RowSet(source.selected_rows)
        self.source_resets = Counter()

    def report(self):
        return dict(capture=self.source.name, source_sha256=self.source.source_sha256,
                    available_rows=len(self.source.frames), selected_rows=self.source.selected_rows,
                    consumed_rows=self.consumed, unread_rows=self.source.selected_rows-self.consumed,
                    accepted_rows=self.accepted, rejected_rows=self.rejected,
                    generated_windows=self.generated, outcomes=dict(self.categories),
                    reasons=dict(self.reasons), finite_model_confusion=self.confusion,
                    generated_positive_windows=self.positive,
                    positive_windows_without_finite_result=self.lost_positive,
                    positive_windows_with_finite_alarm=self.positive_finite_alarm,
                    positive_windows_with_delivered_alarm=self.positive_delivered_alarm,
                    windows_with_unknown_ids=self.unknown_id_windows,
                    unconditional_attack_window_recall=(self.positive_finite_alarm/self.positive
                                                       if self.positive else None),
                    delivery_deadline_attack_window_recall=(self.positive_delivered_alarm/self.positive
                                                           if self.positive else None),
                    unique_finite_frames=self.finite.count, unique_timely_frames=self.timely.count,
                    unique_acknowledged_finite_frames=self.acked_finite.count,
                    accepted_frames_outside_generated_windows=self.accepted-self.windowed.count,
                    source_resets=dict(self.source_resets))


class ReplaySupervisor:
    def __init__(self, captures, output, scorer_spec, config=None, writer_spec=None,
                 clock=time.perf_counter):
        self.config = config or SupervisorConfig(threshold=scorer_spec.get('threshold', .5))
        self.clock, self.scorer_spec = clock, dict(scorer_spec)
        self.writer_spec = dict(writer_spec or {'kind': 'normal'})
        self.output = Path(output).resolve()
        if self.output.exists():
            raise ValueError('fresh_output_directory_required')
        self.bundle_manifest_sha256 = None
        self.bundle_inputs_sha256 = {}
        if self.scorer_spec.get('kind') == 'bundle':
            bundle = Path(self.scorer_spec['bundle']).resolve()
            if self.output == bundle or bundle in self.output.parents:
                raise ValueError('output_inside_bundle_directory')
            for name in ('manifest.json','model.pt','config.json','calibration.json',
                         'scaler.npz','vocabulary.npy','acceptance.json','parity_report.json'):
                self.bundle_inputs_sha256[name] = digest(bundle/name)
            self.bundle_manifest_sha256 = self.bundle_inputs_sha256['manifest.json']
        self.captures = list(captures)
        if (not self.captures or len(self.captures) > self.config.max_captures
                or len({source.name for source in self.captures}) != len(self.captures)):
            raise ValueError('distinct_bounded_captures_required')
        for source in self.captures:
            if (type(source.name) is not str or not re.fullmatch(r'[A-Za-z0-9_.:-]{1,128}',source.name)
                    or not re.fullmatch(r'[0-9a-f]{64}',source.source_sha256)):
                raise ValueError('invalid_capture_identity')
            if (not 0 <= source.selected_rows <= self.config.max_rows_per_capture
                    or not source.verify()):
                raise ValueError('source_budget_or_hash_mismatch')
            if source.path is not None and (self.output == source.path.parent
                                           or source.path.parent in self.output.parents):
                raise ValueError('output_inside_input_directory')
        self.run_id = uuid.uuid4().hex
        self.frozen_sources = source_hashes()
        self.records = [CaptureEvidence(source) for source in self.captures]
        self.by_name = {record.source.name: record for record in self.records}
        self.ledger = OutcomeLedger(self.config, self.run_id)
        self.credits = EvidenceCredits(self.config, generation=1)
        self.reservations = {}
        self.unacked = {}
        self.ages = {key: AgeHistogram() for key in
                     ('queue_wait', 'worker_round_trip', 'result_age', 'flush_ack_age',
                      'producer_lateness', 'loop_service')}
        self.capture_index = self.cursor = 0
        self.next_window = 1
        self.restart_count = 0
        self.scorer = self.writer = None
        self.scorer_exits = []
        self.writer_exit = None
        self.failed = None
        self.final_sent = self.final_acked = False
        self.writer_healthy = True
        self.writer_obligation_at = None
        self.paused_at = None
        self.pause_s = 0.
        self.pause_episodes = 0
        self.source_clock_start = self.source_stamp_start = None
        self.assembler = None
        self.started_at = clock()
        self.final_summary = None
        self.final_report_index = 0
        self.lifecycle_dropped = 0
        self.vocabulary = None

    def new_assembler(self):
        return WindowAssembler(MonitorConfig(
            threshold=self.config.threshold, max_gap_s=1., stale_after_s=.25,
            max_score_latency_s=self.config.soft_age_s, max_id_history=4096))

    def launch_scorer(self):
        self.scorer = ChildPeer(scorer_main, (self.scorer_spec,), self.run_id,
                                self.restart_count + 1, self.config.startup_timeout_s,
                                self.config.max_messages_per_turn, self.clock)

    def envelope(self, peer, kind, **fields):
        return peer.message(kind, **fields)

    def write_event(self, event, reservation=None, job=None, positive=False):
        if not self.writer_healthy:
            if reservation is not None:
                self.credits.cancel(reservation)
            return
        reservation = reservation or self.credits.reserve(lifecycle=True)
        if reservation is None:
            self.lifecycle_dropped += 1
            return
        event = dict(event, run_id=self.run_id, evidence_sequence=self.credits.produced + 1)
        size = len(json.dumps(event, allow_nan=False, separators=(',', ':')).encode()) + 1
        seq = self.credits.produce(reservation, size)
        self.writer.send(self.envelope(self.writer, 'RECORD', seq=seq, event=event), tag=seq)
        self.unacked[seq] = (job, positive)
        if self.writer_obligation_at is None:
            self.writer_obligation_at = self.clock()

    def lifecycle(self, reason, **fields):
        self.write_event(dict(type='lifecycle', reason=reason, monotonic_s=self.clock(), **fields))

    def terminal(self, outcome):
        event = outcome.as_dict()
        job = outcome.job
        record = self.by_name[job.capture_id]
        positive = record.source.attack(job.first_row, job.after_last_row)
        unknown = None if self.vocabulary is None else sum(frame.can_id not in self.vocabulary for frame in job.frames)
        record.unknown_id_windows += int(bool(unknown))
        record.categories[outcome.category] += 1
        record.reasons[outcome.reason] += 1
        record.positive += int(positive)
        finite = outcome.category in ('timely_finite', 'delayed_finite')
        if finite:
            alarm = event['model_alarm']
            record.confusion[('t' if alarm == positive else 'f') + ('p' if alarm else 'n')] += 1
            record.positive_finite_alarm += int(positive and alarm)
            record.finite.mark(job.first_row,job.after_last_row)
            if outcome.category == 'timely_finite':
                record.timely.mark(job.first_row,job.after_last_row)
            self.ages['result_age'].add(event['received_at'] - job.ready_at)
            self.ages['worker_round_trip'].add(event['received_at'] - event['dispatch_at'])
        else:
            record.lost_positive += int(positive)
        event.update(type='window_outcome', post_score_attack_label=positive,
                     unknown_id_frames=unknown,
                     coverage='unconfigured' if unknown is None else ('unknown_ids' if unknown else 'known_ids'))
        reservation = self.reservations.pop(job.window_id)
        self.write_event(event, reservation, job, positive)

    def cancel_all(self, reason, now):
        outcome = self.ledger.fail_active(reason, now)
        if outcome is not None:
            self.terminal(outcome)
        for outcome in self.ledger.discard_pending(reason, now):
            self.terminal(outcome)

    def fail(self, reason, now, writer=False):
        if writer:
            self.writer_healthy = False
        if self.failed is None:
            self.failed = reason
            self.cancel_all('run_failure', now)
            if self.writer_healthy:
                self.lifecycle('run_failure', failure=reason)
        if self.scorer is not None:
            self.scorer.begin_stop(now)
        if not self.writer_healthy and self.writer is not None:
            self.writer.begin_stop(now, graceful=False)

    def scorer_fault(self, reason, now):
        self.cancel_all(reason, now)
        self.lifecycle('scorer_fault', fault=reason, worker_generation=self.scorer.generation)
        self.scorer.begin_stop(now, graceful=False)
        if self.restart_count >= self.config.max_restarts:
            self.fail('scorer_restart_budget_exhausted', now)

    def acknowledge(self, seq, received_at):
        acked = self.credits.acknowledge(seq, self.writer.generation)
        for sequence in acked:
            job, positive = self.unacked.pop(sequence)
            if job is not None:
                age = received_at - job.ready_at
                self.ages['flush_ack_age'].add(age)
                # Only finite outcomes count toward delivered scoring coverage.
                record = self.by_name[job.capture_id]
                event_info = self.delivery.pop(sequence)
                if event_info['finite']:
                    record.acked_finite.mark(job.first_row,job.after_last_row)
                    record.positive_delivered_alarm += int(
                        positive and event_info['alarm'] and age <= self.config.delivery_age_s)
        if acked:
            self.writer_obligation_at = received_at if self.unacked else None

    def service_writer(self, now):
        if self.writer.closed:
            return
        messages, sent = self.writer.service()
        for seq in sent:
            if type(seq) is int:
                self.credits.mark_sent(seq)
        for message, received_at in messages:
            kind = message['type']
            if kind == 'READY':
                if self.writer.ready != message or message.get('last_seq') != 0:
                    raise ProtocolError('invalid_writer_ready')
            elif kind == 'ACK':
                self.acknowledge(message['last_seq'], received_at)
            elif kind == 'FINAL_ACK':
                if not self.final_sent or self.final_acked or message['last_seq'] != self.credits.produced:
                    raise ProtocolError('invalid_final_ack')
                self.final_acked = True
                self.writer_obligation_at = None
                self.writer.begin_stop(received_at, graceful=False)
            elif kind == 'STARTUP_ERROR':
                self.fail('writer_startup_error', now, writer=True)
            else:
                raise ProtocolError('unexpected_writer_message')

    def service_scorer(self, now):
        if self.scorer.closed:
            return
        messages, _ = self.scorer.service()
        for message, received_at in messages:
            kind = message['type']
            if kind == 'READY':
                if message['threshold'] != self.config.threshold:
                    raise ProtocolError('frozen_threshold_mismatch')
                if message.get('bundle_manifest_sha256') != self.bundle_manifest_sha256:
                    raise ProtocolError('frozen_bundle_manifest_mismatch')
                self.vocabulary = None if message['vocabulary'] is None else frozenset(message['vocabulary'])
            elif kind in ('RESULT', 'ERROR'):
                if self.scorer.stop_at is not None:
                    raise ProtocolError('post_terminal_reply')
                active = self.ledger.active
                if active is None or any(message[name] != value for name, value in (
                    ('window_id', active.job.window_id), ('request_id', active.request_id),
                    ('generation', active.generation))):
                    raise ProtocolError('unknown_reply')
                if kind == 'RESULT':
                    outcome = self.ledger.receive(message['run_id'], message['generation'],
                                                  message['window_id'], message['request_id'],
                                                  message['score'], received_at, message['compute_s'])
                    self.terminal(outcome)
                    if outcome.category == 'unavailable':
                        self.scorer_fault(outcome.reason, self.clock())
                else:
                    self.terminal(self.ledger.fail_active(message['reason'], received_at))
                    self.scorer_fault(message['reason'], self.clock())
            elif kind == 'STARTUP_ERROR':
                self.fail('scorer_startup_error', now)
            else:
                raise ProtocolError('unexpected_scorer_message')

    def produce_rows(self, now):
        if self.failed is not None or self.scorer.stop_at is not None:
            return
        if self.scorer.ready is None or self.writer.ready is None:
            return
        blocked = False
        for _ in range(self.config.max_source_per_turn):
            if self.capture_index >= len(self.captures):
                break
            source = self.captures[self.capture_index]
            record = self.records[self.capture_index]
            if self.assembler is None:
                self.assembler = self.new_assembler()
                self.source_clock_start = self.clock()
                self.source_stamp_start = source.frame(0).timestamp_s if source.selected_rows else 0.
            if self.cursor >= source.selected_rows:
                if self.ledger.pending or self.ledger.active is not None:
                    blocked = True
                    break
                self.capture_index += 1
                self.cursor = 0
                self.assembler = None
                continue
            if self.config.mode == 'backpressured' and len(self.ledger.pending) >= self.config.pending_capacity:
                blocked = True
                break
            reservation = self.credits.reserve()
            if reservation is None:
                if self.credits.reservation_block_reason() == 'output_budget_exhausted':
                    self.fail('output_budget_exhausted', self.clock())
                blocked = True
                break
            reset_reservation = self.credits.reserve(lifecycle=True)
            if reset_reservation is None:
                self.credits.cancel(reservation)
                if self.credits.reservation_block_reason(lifecycle=True) == 'output_budget_exhausted':
                    self.fail('lifecycle_output_budget_exhausted', self.clock())
                blocked = True
                break
            frame = source.frame(self.cursor)
            now = self.clock()
            if self.config.mode == 'paced_stress':
                due = self.source_clock_start + max(0., frame.timestamp_s-self.source_stamp_start)/self.config.replay_speed
                if now < due:
                    self.credits.cancel(reservation)
                    self.credits.cancel(reset_reservation)
                    break
                self.ages['producer_lateness'].add(now-due)
            result = self.assembler.ingest(frame, self.cursor)
            record.consumed += 1
            record.accepted += int(result.accepted)
            record.rejected += int(not result.accepted)
            if result.reset:
                record.source_resets[result.reason] += 1
                self.write_event(dict(type='source_reset', capture_id=source.name,
                                      source_row=self.cursor, epoch=result.epoch,
                                      reason=result.reason, accepted=result.accepted,
                                      monotonic_s=self.clock()), reset_reservation)
            else:
                self.credits.cancel(reset_reservation)
            self.cursor += 1
            if result.window is None:
                self.credits.cancel(reservation)
                continue
            job = WindowJob(self.next_window, source.name, source.source_sha256,
                            result.epoch, result.first_row, result.after_last_row,
                            result.window, self.clock())
            self.next_window += 1
            self.reservations[job.window_id] = reservation
            record.generated += 1
            record.windowed.mark(job.first_row,job.after_last_row)
            outcome = self.ledger.generate(job)
            if outcome is not None:
                self.terminal(outcome)
        if blocked and self.paused_at is None:
            self.paused_at = self.clock()
            self.pause_episodes += 1
        elif not blocked and self.paused_at is not None:
            self.pause_s += self.clock()-self.paused_at
            self.paused_at = None

    def dispatch(self, now):
        if self.failed or self.scorer.ready is None or self.scorer.stop_at is not None:
            return
        for outcome in self.ledger.expire_pending(now):
            self.terminal(outcome)
        request = self.ledger.dispatch(now, self.scorer.generation)
        if request is None:
            return
        job = request.job
        self.ages['queue_wait'].add(now-job.ready_at)
        self.scorer.send(self.envelope(self.scorer, 'SCORE', window_id=job.window_id,
                                      request_id=request.request_id, frames=[
            [f.timestamp_s, f.can_id, f.dlc, list(f.payload), f.dt_bus, f.dt_id] for f in job.frames]))

    def summary(self):
        counts = self.ledger.snapshot()
        reports = [record.report() for record in self.records]
        if counts['generated'] != sum(record.generated for record in self.records):
            raise ValueError('capture_generation_disagreement')
        for report in reports:
            if (report['selected_rows'] != report['consumed_rows']+report['unread_rows']
                    or report['consumed_rows'] != report['accepted_rows']+report['rejected_rows']
                    or report['generated_windows'] != sum(report['outcomes'].values())):
                raise ValueError('capture_accounting_disagreement')
        return dict(schema_version=2, kind='supervised_passive_recorded_replay',
                    run_id=self.run_id, status='failed' if self.failed else 'completed',
                    failure=self.failed, created_at=datetime.now(timezone.utc).isoformat(),
                    wall_elapsed_s=self.clock()-self.started_at,
                    counts=counts, captures=reports, scorer_restarts=self.restart_count,
                    scorer_exits=self.scorer_exits,
                    writer_exit_verification='requires_launcher_receipt_after_artifact_commit',
                    evidence=dict(produced=self.credits.produced, acknowledged=self.credits.acknowledged,
                                  undelivered=self.credits.produced-self.credits.acknowledged,
                                  terminal_outcomes_not_emitted=counts['generated']-self.credits.snapshot()['window_records_produced'],
                                  terminal_outcomes_not_acknowledged=counts['generated']-self.credits.snapshot()['window_records_acknowledged'],
                                  lifecycle_records_not_emitted=self.lifecycle_dropped),
                    parent_clock_ages={key: value.snapshot() for key, value in self.ages.items()},
                    replay_pauses=dict(episodes=self.pause_episodes, total_s=self.pause_s),
                    threshold=self.config.threshold, decision='score > threshold',
                    bundle_manifest_sha256=self.bundle_manifest_sha256,
                    bundle_inputs_sha256=dict(self.bundle_inputs_sha256),
                    source_code_sha256=self.frozen_sources,
                    limitations=['Exploratory offline recorded or synthetic traffic only.',
                                 'No live hardware, CARLA, vehicle safety, fleet or end-to-end validation.',
                                 'Application record bounds do not bound model/native/OS memory.',
                                 'A flushed line ACK is not power-loss durability.',
                                 'Selected prefixes and generated-window denominators are explicit.',
                                 'Artifact marker alone does not verify child shutdown.'])

    def run(self):
        self.delivery = {}
        # Interpose only bookkeeping; records themselves remain immutable.
        original_write = self.write_event
        def write(event, reservation=None, job=None, positive=False):
            before = self.credits.produced
            original_write(event, reservation, job, positive)
            if job is not None and self.credits.produced > before:
                self.delivery[self.credits.produced] = dict(
                    finite=event['category'] in ('timely_finite', 'delayed_finite'),
                    alarm=event['model_alarm'])
        self.write_event = write
        self.writer_spec.setdefault('max_output_bytes', self.config.output_budget_bytes)
        self.writer_spec['output_budget_bytes'] = self.config.output_budget_bytes
        self.writer = ChildPeer(writer_main, (str(self.output), self.writer_spec), self.run_id, 1,
                                self.config.startup_timeout_s, self.config.max_messages_per_turn, self.clock)
        try:
            self.launch_scorer()
            previous_loop = self.clock()
            while True:
                now = self.clock()
                self.ages['loop_service'].add(now-previous_loop)
                previous_loop = now
                try:
                    self.service_writer(now)
                except (ProtocolError, OSError, ValueError):
                    self.fail('writer_protocol_or_transport_failure', self.clock(), writer=True)
                try:
                    self.service_scorer(now)
                except OSError as error:
                    if (self.scorer.terminate_at is not None and self.scorer.stop_at is not None
                            and (isinstance(error, ConnectionResetError)
                                 or getattr(error, 'winerror', None) in (10053, 10054, 10058))):
                        self.scorer.close_transport()
                    else:
                        self.fail('scorer_protocol_or_transport_failure', self.clock())
                except (ProtocolError, ValueError):
                    self.fail('scorer_protocol_or_transport_failure', self.clock())
                now = self.clock()
                for peer, role in ((self.writer, 'writer'), (self.scorer, 'scorer')):
                    if peer.ready is None and peer.stop_at is None and now > peer.startup_deadline:
                        self.fail(role+'_startup_timeout', now, writer=role == 'writer')
                if (self.writer_obligation_at is not None
                        and now-self.writer_obligation_at > self.config.writer_timeout_s):
                    self.fail('writer_ack_timeout', now, writer=True)
                outcome = self.ledger.timeout(now)
                if outcome is not None:
                    self.terminal(outcome)
                    self.scorer_fault('hard_timeout', now)
                if self.scorer.stop_at is None and self.scorer.observed_exit_code is not None:
                    if self.scorer.ready is None:
                        self.fail('scorer_startup_exit', now)
                    else:
                        self.scorer_fault('process_exit', now)
                scorer_stopped = self.scorer.poll_exit(now, self.config.graceful_stop_s,
                                                      self.config.terminate_reap_s)
                if self.scorer.shutdown_error:
                    self.fail('scorer_exit_unresolved', now)
                    break
                if scorer_stopped:
                    if not any(item['generation'] == self.scorer.generation for item in self.scorer_exits):
                        self.scorer_exits.append(dict(generation=self.scorer.generation,
                                                     exit_code=self.scorer.exit_code,
                                                     forced=self.scorer.terminate_at is not None))
                    if (self.failed is None and self.capture_index < len(self.captures)
                            and self.scorer.stop_at is not None):
                        self.restart_count += 1
                        if self.restart_count > self.config.max_restarts:
                            self.fail('scorer_restart_budget_exhausted', now)
                        else:
                            self.launch_scorer()
                            self.lifecycle('scorer_restart', worker_generation=self.restart_count)
                            scorer_stopped = False
                if self.failed is None and not scorer_stopped:
                    self.produce_rows(now)
                    self.dispatch(self.clock())
                    if self.capture_index == len(self.captures) and not self.ledger.pending and self.ledger.active is None:
                        self.scorer.begin_stop(self.clock())
                if (self.writer.eof or self.writer.observed_exit_code is not None) and not self.final_acked:
                    # A premature exit cannot establish that queued evidence was persisted.
                    self.fail('writer_premature_exit', now, writer=True)
                if scorer_stopped and not self.final_sent and self.writer_healthy and not self.unacked:
                    try:
                        unchanged = (source_hashes() == self.frozen_sources
                                     and all(source.verify() for source in self.captures))
                        if self.bundle_inputs_sha256:
                            bundle = Path(self.scorer_spec['bundle']).resolve()
                            unchanged = unchanged and all(digest(bundle/name) == saved
                                                          for name,saved in self.bundle_inputs_sha256.items())
                    except OSError:
                        unchanged = False
                    if not unchanged:
                        self.fail('source_changed_during_replay', now)
                    if self.unacked:
                        continue
                    while self.final_report_index < len(self.records):
                        reservation = self.credits.reserve(lifecycle=True)
                        if reservation is None:
                            if self.credits.reservation_block_reason(lifecycle=True) == 'output_budget_exhausted':
                                self.fail('capture_report_budget_exhausted', self.clock(), writer=True)
                            break
                        report = self.records[self.final_report_index].report()
                        self.write_event(dict(type='capture_summary', capture_id=report['capture'],
                                              report=report), reservation)
                        self.final_report_index += 1
                    if self.unacked or self.final_report_index < len(self.records):
                        continue
                    if self.paused_at is not None:
                        self.pause_s += self.clock()-self.paused_at
                        self.paused_at = None
                    self.final_summary = self.summary()
                    config = dict(schema_version=2, run_id=self.run_id, settings=asdict(self.config),
                                  window_assembly=dict(window_frames=64,hop_frames=32,max_gap_s=1.,
                                                       max_id_history=4096, observer_silence_resets=False),
                                  source_code_sha256=self.frozen_sources,
                                  bundle_manifest_sha256=self.bundle_manifest_sha256,
                                  bundle_inputs_sha256=dict(self.bundle_inputs_sha256),
                                  sources=[dict(capture=s.name, sha256=s.source_sha256,
                                                selected_rows=s.selected_rows) for s in self.captures],
                                  scorer={k:v for k,v in self.scorer_spec.items() if k != 'token'},
                                  writer_kind=self.writer_spec.get('kind', 'normal'))
                    wire_summary = dict(self.final_summary)
                    wire_summary.pop('captures')
                    wire_summary.update(capture_summaries_in_events=True, capture_count=len(self.records))
                    self.writer.send(self.envelope(self.writer, 'FINAL',
                                                   last_seq=self.credits.produced,
                                                   summary=wire_summary, config=config))
                    self.final_sent = True
                    self.writer_obligation_at = self.clock()
                writer_stopped = self.writer.poll_exit(now, self.config.graceful_stop_s,
                                                      self.config.terminate_reap_s)
                if self.writer.shutdown_error:
                    self.fail('writer_exit_unresolved', now, writer=True)
                    break
                if writer_stopped and scorer_stopped:
                    self.writer_exit = self.writer.exit_code
                    break
                time.sleep(.001)
        except KeyboardInterrupt:
            self.fail('interrupted', self.clock())
            self.cleanup()
        except BaseException:
            self.fail('supervisor_exception', self.clock(), writer=True)
            self.cleanup()
        finally:
            self.cleanup()
        self.writer_exit = self.writer.exit_code
        if self.scorer is not None and self.scorer.exit_code is not None and not any(
                item['generation'] == self.scorer.generation for item in self.scorer_exits):
            self.scorer_exits.append(dict(generation=self.scorer.generation,
                                         exit_code=self.scorer.exit_code,
                                         forced=self.scorer.terminate_at is not None))
        success = (self.failed is None and self.final_acked and self.writer_exit == 0
                   and self.writer.terminate_at is None
                   and bool(self.scorer_exits) and self.scorer_exits[-1]['exit_code'] == 0
                   and not self.scorer_exits[-1]['forced'])
        if not success and self.failed is None:
            self.failed = 'child_shutdown_or_final_ack_failure'
        return dict(schema_version=2, run_id=self.run_id, operational_success=success,
                    exit_code=0 if success else 1, failure=self.failed,
                    artifact_commit_acknowledged=self.final_acked,
                    writer_exit_code=self.writer_exit, writer_forced=self.writer.terminate_at is not None,
                    scorer_exits=self.scorer_exits,
                    unresolved_children=[dict(pid=peer.pid, generation=peer.generation)
                                         for peer in (self.scorer,self.writer)
                                         if peer is not None and peer.exit_code is None],
                    summary=self.final_summary or self.summary())

    def cleanup(self):
        peers = [peer for peer in (self.scorer, self.writer) if peer is not None]
        for peer in peers:
            peer.begin_stop(self.clock(), graceful=False)
        budget = self.config.graceful_stop_s + 2*self.config.terminate_reap_s + .1
        deadline = self.clock()+budget
        while self.clock() <= deadline:
            now = self.clock()
            exited = [peer.poll_exit(now, self.config.graceful_stop_s,
                                    self.config.terminate_reap_s) for peer in peers]
            if all(exited):
                break
            time.sleep(.001)
        for peer in peers:
            if peer.exit_code is None:
                peer.shutdown_error = 'child_exit_unresolved'
                self.failed = self.failed or 'child_exit_unresolved'
            peer.close_transport()


def prepared_captures(bundle, data, names, max_frames):
    """Verify training-time identities without importing/deserializing the model in parent."""
    import numpy as np
    from .can_data import FRAME
    from .can_diagnostics import _dataset_identity
    data, bundle = Path(data).resolve(), Path(bundle).resolve()
    metadata_bytes = (data/'metadata.json').read_bytes()
    metadata = json.loads(metadata_bytes)
    config = json.loads((bundle/'config.json').read_bytes())
    identity, _ = _dataset_identity(config, data, metadata, metadata_bytes)
    if not identity['verified_against_training']:
        raise ValueError('training_hash_verification_required')
    segments = {row['capture']: row for row in metadata['segments'] if row['split']=='test'}
    if not names or len(names) != len(set(names)) or any(name not in segments for name in names):
        raise ValueError('distinct_known_test_captures_required')
    result = []
    for name in names:
        segment = segments[name]
        path = data/segment['file']
        frames = np.load(path, mmap_mode='r', allow_pickle=False)
        if (frames.ndim != 1 or frames.dtype != FRAME or len(frames)!=segment['rows']
                or np.any(frames['label'] > 1)):
            raise ValueError('prepared_frame_contract_mismatch')
        result.append(ArrayCapture(name, frames, identity['current_sha256'][segment['file']], max_frames, path))
    return result


def main():
    parser = argparse.ArgumentParser(description='Supervise passive offline CAN scoring and evidence delivery')
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--captures', nargs='+', required=True)
    parser.add_argument('--max-frames', type=int, default=4096)
    parser.add_argument('--mode', choices=('backpressured','paced_stress'), default='backpressured')
    parser.add_argument('--replay-speed', type=float, default=1.)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if not 64 <= args.max_frames <= 2_000_000:
        parser.error('--max-frames must be between 64 and 2000000')
    manifest = json.loads((args.bundle/'manifest.json').read_bytes())
    config = SupervisorConfig(threshold=manifest['threshold'], mode=args.mode,
                              replay_speed=args.replay_speed, threads=args.threads)
    captures = prepared_captures(args.bundle,args.data,args.captures,args.max_frames)
    result = ReplaySupervisor(captures,args.out,dict(kind='bundle',bundle=str(args.bundle.resolve()),
                                                   threads=args.threads),config).run()
    print(json.dumps(result,allow_nan=False,separators=(',',':')),flush=True)
    raise SystemExit(result['exit_code'])


if __name__ == '__main__':
    main()
