"""Bounded, label-free accounting for supervised recorded CAN scoring.

The parent owns these objects. They do not start processes, read labels, or do
file I/O. Terminal outcomes are streamed to a separately supervised writer;
only outstanding jobs and unacknowledged evidence are retained here.
"""

from collections import deque
from dataclasses import dataclass
import math
import re

from .can_monitor import ObservedFrame


class ProtocolError(ValueError):
    """A reply or acknowledgement contradicts the outstanding identity."""


class CapacityError(ValueError):
    """A caller attempted work without the declared capacity reservation."""


def _number(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return float(value)


def _integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in {low}..{high}")


def _identity(value, name):
    if type(value) is not str or not 1 <= len(value) <= 128:
        raise ValueError(f"{name} must be a bounded string")
    if not re.fullmatch(r"[A-Za-z0-9_.:-]+", value):
        raise ValueError(f"{name} contains unsupported characters")


@dataclass(frozen=True)
class SupervisorConfig:
    threshold: float = 0.0
    mode: str = "backpressured"
    pending_capacity: int = 32
    soft_age_s: float = 0.05
    hard_timeout_s: float = 0.5
    queued_max_age_s: float = 0.25
    startup_timeout_s: float = 30.0
    graceful_stop_s: float = 1.0
    terminate_reap_s: float = 2.0
    writer_timeout_s: float = 2.0
    delivery_age_s: float = 0.25
    loop_target_s: float = 0.01
    replay_speed: float = 1.0
    max_restarts: int = 1
    window_credits: int = 256
    lifecycle_credits: int = 32
    terminal_record_bytes: int = 4096
    lifecycle_record_bytes: int = 4096
    output_budget_bytes: int = 256 * 1024 * 1024
    final_reserve_bytes: int = 4 * 1024 * 1024
    final_artifact_reserve_bytes: int = 512 * 1024
    max_rows_per_capture: int = 2_000_000
    max_captures: int = 64
    max_source_per_turn: int = 128
    max_messages_per_turn: int = 32
    threads: int = 2

    def __post_init__(self):
        _number(self.threshold, "threshold")
        for name in ("soft_age_s", "hard_timeout_s", "queued_max_age_s",
                     "startup_timeout_s", "graceful_stop_s", "terminate_reap_s",
                     "writer_timeout_s", "delivery_age_s", "loop_target_s", "replay_speed"):
            _number(getattr(self, name), name, positive=True)
        if self.replay_speed > 1000:
            raise ValueError("replay_speed exceeds 1000")
        if self.mode not in ("backpressured", "paced_stress"):
            raise ValueError("unsupported replay mode")
        for name, low, high in (
            ("pending_capacity", 1, 254), ("max_restarts", 0, 1),
            ("window_credits", 3, 256), ("lifecycle_credits", 1, 32),
            ("terminal_record_bytes", 1024, 64 * 1024),
            ("lifecycle_record_bytes", 1024, 64 * 1024),
            ("output_budget_bytes", 8192, 256 * 1024 * 1024),
            ("final_reserve_bytes", 4096, 4 * 1024 * 1024),
            ("final_artifact_reserve_bytes", 512, 4 * 1024 * 1024),
            ("max_rows_per_capture", 1, 2_000_000), ("max_captures", 1, 64),
            ("max_source_per_turn", 1, 128), ("max_messages_per_turn", 1, 128),
            ("threads", 1, 64),
        ):
            _integer(getattr(self, name), name, low, high)
        if self.window_credits <= self.pending_capacity + 1:
            raise ValueError("window credits must exceed pending jobs plus the active job")
        if self.final_reserve_bytes >= self.output_budget_bytes:
            raise ValueError("output budget must exceed final/lifecycle reserve")
        if self.final_artifact_reserve_bytes >= self.final_reserve_bytes:
            raise ValueError("final artifact reserve must leave lifecycle event capacity")
        if self.lifecycle_record_bytes > self.final_reserve_bytes - self.final_artifact_reserve_bytes:
            raise ValueError("lifecycle record allowance exceeds its reserved budget")
        if self.terminal_record_bytes > self.output_budget_bytes - self.final_reserve_bytes:
            raise ValueError("terminal record allowance exceeds the event output budget")


@dataclass(frozen=True)
class WindowJob:
    window_id: int
    capture_id: str
    source_sha256: str
    epoch: int
    first_row: int
    after_last_row: int
    frames: tuple[ObservedFrame, ...]
    ready_at: float

    def __post_init__(self):
        _integer(self.window_id, "window_id", 1, 128_000_000)
        _identity(self.capture_id, "capture_id")
        if type(self.source_sha256) is not str or not re.fullmatch(r"[0-9a-f]{64}", self.source_sha256):
            raise ValueError("source_sha256 must be lowercase SHA-256")
        _integer(self.epoch, "epoch", 0, 128_000_000)
        _integer(self.first_row, "first_row", 0, 2_000_000)
        _integer(self.after_last_row, "after_last_row", 1, 2_000_000)
        if self.after_last_row - self.first_row != 64:
            raise ValueError("window support must contain exactly 64 contiguous source rows")
        if type(self.frames) is not tuple or len(self.frames) != 64:
            raise ValueError("frames must be an immutable 64-frame tuple")
        for frame in self.frames:
            if not isinstance(frame, ObservedFrame) or type(frame.payload) not in (bytes, tuple):
                raise ValueError("window contains mutable or unobserved frames")
            if (isinstance(frame.timestamp_s, bool) or not isinstance(frame.timestamp_s, (int, float))
                    or not math.isfinite(frame.timestamp_s)):
                raise ValueError("window contains an invalid source timestamp")
            _integer(frame.can_id, "CAN ID", 0, 0x1FFFFFFF)
            _integer(frame.dlc, "DLC", 0, 8)
            if len(frame.payload) != frame.dlc or any(type(value) is not int or not 0 <= value <= 255
                                                     for value in frame.payload):
                raise ValueError("window contains an invalid payload")
            _number(frame.dt_bus, "dt_bus")
            _number(frame.dt_id, "dt_id")
        _number(self.ready_at, "ready_at")


@dataclass(frozen=True)
class ActiveRequest:
    job: WindowJob
    request_id: int
    generation: int
    dispatched_at: float
    deadline: float


@dataclass(frozen=True)
class TerminalOutcome:
    run_id: str
    job: WindowJob
    category: str
    reason: str
    score: float | None
    model_alarm: bool | None
    generation: int | None
    request_id: int | None
    dispatch_at: float | None
    received_at: float
    worker_elapsed_s: float | None = None

    def as_dict(self):
        return dict(
            type="outcome", run_id=self.run_id, window_id=self.job.window_id,
            capture_id=self.job.capture_id, source_sha256=self.job.source_sha256,
            epoch=self.job.epoch, first_row=self.job.first_row,
            after_last_row=self.job.after_last_row, ready_at=self.job.ready_at,
            dispatch_at=self.dispatch_at, terminal_at=self.received_at,
            received_at=None if self.score is None else self.received_at,
            generation=self.generation, request_id=self.request_id,
            category=self.category, reason=self.reason, score=self.score,
            model_alarm=self.model_alarm, worker_elapsed_s=self.worker_elapsed_s,
            queue_wait_s=None if self.dispatch_at is None else self.dispatch_at - self.job.ready_at,
            result_age_s=None if self.score is None else self.received_at - self.job.ready_at,
            worker_round_trip_s=None if self.dispatch_at is None else self.received_at - self.dispatch_at,
        )


class OutcomeLedger:
    """One outstanding scorer request and a bounded FIFO of immutable jobs."""

    CATEGORIES = ("timely_finite", "delayed_finite", "discarded", "unavailable")

    def __init__(self, config: SupervisorConfig, run_id: str):
        _identity(run_id, "run_id")
        self.config, self.run_id = config, run_id
        self.pending: deque[WindowJob] = deque()
        self.active: ActiveRequest | None = None
        self.generated = 0
        self.counts = {category: 0 for category in self.CATEGORIES}
        self._last_window_id = 0
        self._request_id = 0
        self._last_now = 0.0
        self._source_hashes: dict[str, str] = {}

    def _now(self, now):
        now = _number(now, "parent clock")
        if now < self._last_now:
            raise ValueError("parent clock moved backwards")
        self._last_now = now
        return now

    def _outcome(self, job, category, reason, now, *, active=None, score=None, worker_elapsed_s=None):
        _identity(reason, "reason")
        self.counts[category] += 1
        return TerminalOutcome(
            self.run_id, job, category, reason, score,
            None if score is None else score > self.config.threshold,
            None if active is None else active.generation,
            None if active is None else active.request_id,
            None if active is None else active.dispatched_at,
            now, worker_elapsed_s,
        )

    def generate(self, job: WindowJob):
        if not isinstance(job, WindowJob):
            raise TypeError("job must be a WindowJob")
        if job.window_id != self._last_window_id + 1:
            raise ProtocolError("window identity is not the next generated opportunity")
        if job.after_last_row > self.config.max_rows_per_capture:
            raise CapacityError("source support exceeds the selected capture row cap")
        prior = self._source_hashes.get(job.capture_id)
        if prior is not None and prior != job.source_sha256:
            raise ProtocolError("capture source hash changed within a run")
        if prior is None and len(self._source_hashes) >= self.config.max_captures:
            raise CapacityError("capture count cap exceeded")
        now = self._now(job.ready_at)
        self._source_hashes[job.capture_id] = job.source_sha256
        self._last_window_id = job.window_id
        self.generated += 1
        if len(self.pending) >= self.config.pending_capacity:
            return self._outcome(job, "discarded", "queue_full", now)
        self.pending.append(job)
        return None

    def expire_pending(self, now):
        now = self._now(now)
        expired = []
        while self.pending and now - self.pending[0].ready_at > self.config.queued_max_age_s:
            expired.append(self._outcome(self.pending.popleft(), "discarded", "queue_expired", now))
        return tuple(expired)

    def dispatch(self, now, generation):
        now = self._now(now)
        _integer(generation, "generation", 1, 2)
        if self.active is not None or not self.pending:
            return None
        if now - self.pending[0].ready_at > self.config.queued_max_age_s:
            raise CapacityError("expired queued work must be terminalized before dispatch")
        self._request_id += 1
        self.active = ActiveRequest(self.pending.popleft(), self._request_id, generation,
                                    now, now + self.config.hard_timeout_s)
        return self.active

    def receive(self, run_id, generation, window_id, request_id, score, now, worker_elapsed_s=None):
        active = self.active
        if (active is None or run_id != self.run_id or type(generation) is not int
                or generation != active.generation or type(window_id) is not int
                or window_id != active.job.window_id or type(request_id) is not int
                or request_id != active.request_id):
            raise ProtocolError("reply does not match the outstanding scorer request")
        now = self._now(now)
        if now > active.deadline:
            self.active = None
            return self._outcome(active.job, "unavailable", "hard_timeout", now, active=active)
        try:
            score = _number(score, "score")
            if worker_elapsed_s is not None:
                worker_elapsed_s = _number(worker_elapsed_s, "worker_elapsed_s")
        except ValueError:
            self.active = None
            return self._outcome(active.job, "unavailable", "invalid_score", now, active=active)
        self.active = None
        category = "timely_finite" if now - active.job.ready_at <= self.config.soft_age_s else "delayed_finite"
        return self._outcome(active.job, category, "score_received", now, active=active,
                             score=score, worker_elapsed_s=worker_elapsed_s)

    def timeout(self, now):
        now = self._now(now)
        if self.active is None or now <= self.active.deadline:
            return None
        return self.fail_active("hard_timeout", now)

    def fail_active(self, reason, now):
        _identity(reason, "reason")
        now = self._now(now)
        if self.active is None:
            return None
        active, self.active = self.active, None
        return self._outcome(active.job, "unavailable", reason, now, active=active)

    def discard_pending(self, reason, now):
        _identity(reason, "reason")
        now = self._now(now)
        outcomes = tuple(self._outcome(job, "discarded", reason, now) for job in self.pending)
        self.pending.clear()
        return outcomes

    def snapshot(self):
        terminal = sum(self.counts.values())
        active = int(self.active is not None)
        if self.generated != terminal + len(self.pending) + active:
            raise AssertionError("generated opportunity conservation failed")
        return dict(generated=self.generated, terminal=terminal, pending=len(self.pending),
                    active=active, **self.counts)


@dataclass(frozen=True)
class Reservation:
    token: int
    kind: str
    max_bytes: int


@dataclass
class _EvidenceEntry:
    reservation: Reservation
    sequence: int | None = None
    encoded_line_bytes: int | None = None


class EvidenceCredits:
    """Bound both outstanding evidence and lifetime persisted byte budgets.

    Reserve before generating work. An ACK releases retained-memory credits but
    never refunds bytes already allocated to the output. The caller marks a
    sequence sent only after its entire protocol record has been transmitted.
    """

    def __init__(self, config: SupervisorConfig, generation=1):
        _integer(generation, "writer generation", 1, 1)
        self.config, self.generation = config, generation
        self._next_token = 0
        self._entries: dict[int, _EvidenceEntry] = {}
        self._sequences: dict[int, int] = {}
        self.produced = 0
        self.sent = 0
        self.acknowledged = 0
        self.persisted_bytes = 0
        self._persisted_by_kind = {"window": 0, "lifecycle": 0}
        self._produced_by_kind = {"window": 0, "lifecycle": 0}
        self._acknowledged_by_kind = {"window": 0, "lifecycle": 0}

    def _reserved_bytes(self, kind):
        return sum(entry.reservation.max_bytes for entry in self._entries.values()
                   if entry.reservation.kind == kind and entry.sequence is None)

    def _bounds(self, lifecycle):
        if type(lifecycle) is not bool:
            raise ValueError("lifecycle must be a boolean")
        kind = "lifecycle" if lifecycle else "window"
        slots = self.config.lifecycle_credits if lifecycle else self.config.window_credits
        allowance = self.config.lifecycle_record_bytes if lifecycle else self.config.terminal_record_bytes
        kind_budget = (self.config.final_reserve_bytes - self.config.final_artifact_reserve_bytes
                       if lifecycle else self.config.output_budget_bytes - self.config.final_reserve_bytes)
        return kind, slots, allowance, kind_budget

    def reservation_block_reason(self, lifecycle=False):
        kind, slots, allowance, kind_budget = self._bounds(lifecycle)
        if self._persisted_by_kind[kind] + allowance > kind_budget:
            return "output_budget_exhausted"
        if sum(entry.reservation.kind == kind for entry in self._entries.values()) >= slots:
            return "retained_credit_capacity"
        if self._persisted_by_kind[kind] + self._reserved_bytes(kind) + allowance > kind_budget:
            return "reserved_output_capacity"
        return None

    def reserve(self, lifecycle=False):
        if self.reservation_block_reason(lifecycle) is not None:
            return None
        kind, _, allowance, _ = self._bounds(lifecycle)
        self._next_token += 1
        reservation = Reservation(self._next_token, kind, allowance)
        self._entries[reservation.token] = _EvidenceEntry(reservation)
        return reservation

    def _entry(self, reservation):
        if not isinstance(reservation, Reservation):
            raise CapacityError("evidence requires a reservation")
        entry = self._entries.get(reservation.token)
        if entry is None or entry.reservation != reservation:
            raise CapacityError("evidence reservation is unknown or released")
        return entry

    def cancel(self, reservation):
        entry = self._entry(reservation)
        if entry.sequence is not None:
            raise CapacityError("produced evidence cannot be canceled")
        del self._entries[reservation.token]

    def produce(self, reservation, encoded_line_bytes):
        entry = self._entry(reservation)
        if entry.sequence is not None:
            raise CapacityError("reservation already has its terminal evidence")
        _integer(encoded_line_bytes, "encoded line bytes", 1, reservation.max_bytes)
        self.produced += 1
        entry.sequence, entry.encoded_line_bytes = self.produced, encoded_line_bytes
        self._sequences[self.produced] = reservation.token
        self.persisted_bytes += encoded_line_bytes
        self._persisted_by_kind[reservation.kind] += encoded_line_bytes
        self._produced_by_kind[reservation.kind] += 1
        return self.produced

    def mark_sent(self, sequence):
        if type(sequence) is not int or sequence != self.sent + 1 or sequence > self.produced:
            raise ProtocolError("fully sent evidence sequence must advance contiguously")
        self.sent = sequence

    def acknowledge(self, sequence, generation):
        if type(generation) is not int or generation != self.generation:
            raise ProtocolError("ACK writer generation does not match")
        if type(sequence) is not int or sequence < self.acknowledged or sequence > self.sent:
            raise ProtocolError("ACK regressed or exceeds completely transmitted evidence")
        released = tuple(range(self.acknowledged + 1, sequence + 1))
        for value in released:
            token = self._sequences.pop(value)
            self._acknowledged_by_kind[self._entries[token].reservation.kind] += 1
            del self._entries[token]
        self.acknowledged = sequence
        return released

    def snapshot(self):
        unproduced = sum(entry.sequence is None for entry in self._entries.values())
        undelivered = self.produced - self.acknowledged
        if len(self._entries) != unproduced + undelivered:
            raise AssertionError("evidence credit conservation failed")
        retained = sum(entry.reservation.max_bytes if entry.sequence is None else entry.encoded_line_bytes
                       for entry in self._entries.values())
        return dict(produced=self.produced, sent=self.sent, acknowledged=self.acknowledged,
                    undelivered=undelivered, reserved_unproduced=unproduced,
                    retained_records=len(self._entries), retained_bytes=retained,
                    persisted_bytes=self.persisted_bytes,
                    allocated_output_bytes=self.persisted_bytes,
                    window_records_produced=self._produced_by_kind["window"],
                    window_records_acknowledged=self._acknowledged_by_kind["window"],
                    lifecycle_records_produced=self._produced_by_kind["lifecycle"],
                    lifecycle_records_acknowledged=self._acknowledged_by_kind["lifecycle"],
                    window_output_bytes=self._persisted_by_kind["window"],
                    lifecycle_output_bytes=self._persisted_by_kind["lifecycle"])
