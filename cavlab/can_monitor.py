"""Label-free, bounded Classic CAN ingress and observational anomaly monitoring."""

from collections import deque
from dataclasses import dataclass
import math
import time
from typing import Callable


@dataclass(frozen=True)
class Frame:
    timestamp_s: float
    can_id: int
    dlc: int
    payload: tuple[int, ...] | bytes


@dataclass(frozen=True)
class ObservedFrame(Frame):
    """Accepted frame with timing derived before overlapping window assembly."""

    dt_bus: float
    dt_id: float


@dataclass(frozen=True)
class MonitorConfig:
    threshold: float
    max_gap_s: float
    stale_after_s: float
    max_score_latency_s: float
    window_size: int = 64
    hop_size: int = 32
    max_id_history: int = 4096
    known_ids: frozenset[int] | None = None

    def __post_init__(self):
        for name in ("threshold", "max_gap_s", "stale_after_s", "max_score_latency_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be numeric")
            if not math.isfinite(value) or value < 0 or (name != "threshold" and value == 0):
                raise ValueError(f"{name} must be finite and {'nonnegative' if name == 'threshold' else 'positive'}")
        for name, maximum in (("window_size", 64), ("hop_size", self.window_size), ("max_id_history", 4096)):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f"{name} must be an integer in 1..{maximum}")
        if self.known_ids is not None:
            if not isinstance(self.known_ids, (set, frozenset)) or len(self.known_ids) > self.max_id_history:
                raise ValueError("known_ids must be a finite set bounded by max_id_history")
            if any(type(value) is not int or not 0 <= value <= 0x1FFFFFFF for value in self.known_ids):
                raise ValueError("known_ids contains an invalid CAN ID")
            object.__setattr__(self, "known_ids", frozenset(self.known_ids))


@dataclass(frozen=True)
class MonitorEvent:
    sequence: int
    status: str
    reason: str
    score: float | None
    model_alarm: bool | None
    coverage: str
    unknown_id_frames: int | None
    source_timestamp_s: float | None
    window_start_s: float | None
    window_end_s: float | None
    window_count: int
    monotonic_s: float
    processing_latency_s: float
    scoring_latency_s: float | None
    counters: dict[str, int]


class CANMonitor:
    """Single-owner synchronous observer; emits evidence and never sends CAN frames.

    ``scorer`` consumes immutable accepted frames without attack labels. A score
    strictly greater than the threshold is an alarm. Deadlines are measured after
    callback completion, not enforced by interrupting execution.
    """

    def __init__(self, scorer: Callable[[tuple[ObservedFrame, ...]], float],
                 config: MonitorConfig, clock: Callable[[], float] = time.perf_counter):
        if not callable(scorer) or not callable(clock):
            raise TypeError("scorer and clock must be callable")
        self.config, self._scorer, self._clock = config, scorer, clock
        self._window: deque[ObservedFrame] = deque(maxlen=config.window_size)
        self._id_times: dict[int, float] = {}
        self._last_source: float | None = None
        self._last_ingress: float | None = None
        self._last_clock: float | None = None
        self._created_monotonic = self._now()
        self._last_event: MonitorEvent | None = None
        self._since_score = 0
        self._has_scored = False
        self._sequence = 0
        self._silence_reset = False
        self._counts = dict(ingress=0, accepted=0, invalid=0, scored=0,
                            scoring_errors=0, deadline_misses=0, resets=0,
                            gaps=0, history_exhaustions=0, stale_episodes=0)

    def _now(self, supplied: float | None = None) -> float:
        raw = self._clock() if supplied is None else supplied
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
            raise ValueError("monotonic clock must return a finite number")
        value = float(raw)
        if self._last_clock is not None and value < self._last_clock:
            raise ValueError("monotonic clock moved backwards")
        self._last_clock = value
        return value

    def _reset(self):
        self._window.clear()
        self._id_times.clear()
        self._last_source = None
        self._since_score = 0
        self._has_scored = False
        self._counts["resets"] += 1

    @staticmethod
    def _validate(frame: Frame) -> Frame:
        if not isinstance(frame, Frame):
            raise ValueError("input_is_not_a_frame")
        timestamp = frame.timestamp_s
        if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp):
            raise ValueError("invalid_timestamp")
        if type(frame.can_id) is not int or not 0 <= frame.can_id <= 0x1FFFFFFF:
            raise ValueError("invalid_can_id")
        if type(frame.dlc) is not int or not 0 <= frame.dlc <= 8:
            raise ValueError("invalid_classic_can_dlc")
        if not isinstance(frame.payload, (bytes, bytearray, tuple, list)) or len(frame.payload) != frame.dlc:
            raise ValueError("payload_length_does_not_match_dlc")
        if any(type(value) is not int or not 0 <= value <= 255 for value in frame.payload):
            raise ValueError("invalid_payload_byte")
        return Frame(float(timestamp), frame.can_id, frame.dlc, tuple(frame.payload))

    def _emit(self, status: str, reason: str, start: float, *, score=None,
              alarm=None, scoring_latency=None, source_timestamp=None, end=None) -> MonitorEvent:
        end = self._now() if end is None else end
        known = self.config.known_ids
        unknown = None if known is None else sum(frame.can_id not in known for frame in self._window)
        coverage = "unconfigured" if known is None else ("unknown_ids" if unknown else "known_ids")
        self._sequence += 1
        event = MonitorEvent(
            sequence=self._sequence, status=status, reason=reason, score=score,
            model_alarm=alarm, coverage=coverage, unknown_id_frames=unknown,
            source_timestamp_s=self._last_source if source_timestamp is None else source_timestamp,
            window_start_s=self._window[0].timestamp_s if self._window else None,
            window_end_s=self._window[-1].timestamp_s if self._window else None,
            window_count=len(self._window), monotonic_s=end,
            processing_latency_s=end - start, scoring_latency_s=scoring_latency,
            counters=dict(self._counts))
        self._last_event = event
        return event

    def ingest(self, frame: Frame) -> MonitorEvent:
        start = self._now()
        boundary = None
        previous_arrival = self._created_monotonic if self._last_ingress is None else self._last_ingress
        if start - previous_arrival > self.config.stale_after_s:
            if not self._silence_reset:
                self._counts["stale_episodes"] += 1
                self._reset()
            boundary = "ingress_silence_reset"
        self._last_ingress = start
        self._silence_reset = False
        self._counts["ingress"] += 1
        try:
            frame = self._validate(frame)
            if self._last_source is not None and frame.timestamp_s < self._last_source:
                raise ValueError("backward_source_timestamp")
        except (TypeError, ValueError, OverflowError) as exc:
            self._counts["invalid"] += 1
            self._reset()
            timestamp = getattr(frame, "timestamp_s", None)
            if type(timestamp) not in (int, float):
                timestamp = None
            else:
                try:
                    timestamp = float(timestamp) if math.isfinite(timestamp) else None
                except OverflowError:
                    timestamp = None
            return self._emit("degraded", str(exc), start, source_timestamp=timestamp)

        if self._last_source is not None and frame.timestamp_s - self._last_source > self.config.max_gap_s:
            self._counts["gaps"] += 1
            self._reset()
            boundary = "source_gap_reset"
        if frame.can_id not in self._id_times and len(self._id_times) >= self.config.max_id_history:
            self._counts["history_exhaustions"] += 1
            self._reset()
            boundary = "timing_history_capacity_reset"
        observed = ObservedFrame(
            frame.timestamp_s, frame.can_id, frame.dlc, frame.payload,
            0.0 if self._last_source is None else frame.timestamp_s - self._last_source,
            frame.timestamp_s - self._id_times.get(frame.can_id, frame.timestamp_s))
        if not math.isfinite(observed.dt_bus) or not math.isfinite(observed.dt_id):
            self._counts["invalid"] += 1
            self._reset()
            return self._emit("degraded", "timing_difference_overflow", start,
                              source_timestamp=frame.timestamp_s)
        self._last_source = frame.timestamp_s
        self._id_times[frame.can_id] = frame.timestamp_s
        self._window.append(observed)
        self._counts["accepted"] += 1
        self._since_score += 1
        if boundary:
            return self._emit("degraded", boundary, start)
        if len(self._window) < self.config.window_size:
            return self._emit("warmup", "collecting_window", start)
        if self._has_scored and self._since_score < self.config.hop_size:
            return self._emit("warmup", "awaiting_scoring_hop", start)

        self._since_score = 0
        self._has_scored = True
        scoring_start = self._now()
        score = None
        error = None
        try:
            raw_score = self._scorer(tuple(self._window))
            if isinstance(raw_score, (bool, str, bytes)):
                raise ValueError("score must be numeric")
            score = float(raw_score)
            if not math.isfinite(score) or score < 0:
                score = None
                raise ValueError("score must be finite and nonnegative")
        except Exception as exc:
            error = type(exc).__name__
            self._counts["scoring_errors"] += 1
        scoring_end = self._now()
        elapsed = scoring_end - scoring_start
        late = elapsed > self.config.max_score_latency_s
        if late:
            self._counts["deadline_misses"] += 1
        if error is not None:
            reason = f"scorer_error:{error}" + (";score_deadline_exceeded" if late else "")
            return self._emit("fault", reason, start, scoring_latency=elapsed)
        self._counts["scored"] += 1
        alarm = score > self.config.threshold
        unknown = self.config.known_ids is not None and any(f.can_id not in self.config.known_ids for f in self._window)
        if late:
            status, reason = "degraded", "score_deadline_exceeded"
        elif alarm:
            status, reason = "alert", "model_threshold_exceeded"
        elif unknown:
            status, reason = "degraded", "unknown_id_coverage"
        else:
            status, reason = "no_alert", "score_at_or_below_threshold"
        return self._emit(status, reason, start, score=score, alarm=alarm, scoring_latency=elapsed)

    def poll_health(self, now_monotonic: float | None = None) -> MonitorEvent:
        """Call between arrivals; source timestamps never establish freshness."""
        now = self._now(now_monotonic)
        previous_arrival = self._created_monotonic if self._last_ingress is None else self._last_ingress
        if now - previous_arrival > self.config.stale_after_s:
            last_source = self._last_source
            if last_source is None and self._last_event is not None:
                last_source = self._last_event.source_timestamp_s
            if not self._silence_reset:
                self._counts["stale_episodes"] += 1
                self._reset()
                self._silence_reset = True
            return self._emit("stale", "ingress_silence", now, source_timestamp=last_source, end=now)
        if self._last_ingress is None:
            return self._emit("warmup", "no_frames_received", now, end=now)
        previous = self._last_event
        return self._emit(previous.status, previous.reason, now, score=previous.score,
                          alarm=previous.model_alarm, scoring_latency=None, end=now)
