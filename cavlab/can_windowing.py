"""Label-free Classic CAN validation, timing, and original-row window assembly."""

from collections import deque
from dataclasses import dataclass
import math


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
class AssemblyResult:
    """One ingress disposition and, when eligible, an immutable scoring window."""

    accepted: bool
    reason: str
    reset: bool
    epoch: int
    observed: ObservedFrame | None
    window: tuple[ObservedFrame, ...] | None
    first_row: int | None
    after_last_row: int | None


class WindowAssembler:
    """Own source continuity and bounded timing history without a wall clock.

    Source rows are original zero-based ordinals. A missing row establishes a
    fresh baseline; a repeated or decreasing row is rejected. An accepted reset
    boundary never creates an opportunity on that same call, matching the
    synchronous monitor's original behavior for one-frame fixture windows.
    """

    def __init__(self, config: MonitorConfig):
        if not isinstance(config, MonitorConfig):
            raise TypeError("config must be MonitorConfig")
        self.config = config
        self._window: deque[ObservedFrame] = deque(maxlen=config.window_size)
        self._rows: deque[int] = deque(maxlen=config.window_size)
        self._id_times: dict[int, float] = {}
        self._last_source: float | None = None
        self._last_row: int | None = None
        self._since_window = 0
        self._has_window = False
        self._epoch = 0
        self._counts = dict(ingress=0, accepted=0, invalid=0, resets=0, gaps=0,
                            history_exhaustions=0, ordinal_discontinuities=0)

    @property
    def window(self) -> tuple[ObservedFrame, ...]:
        return tuple(self._window)

    @property
    def last_source(self) -> float | None:
        return self._last_source

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def counts(self) -> dict[str, int]:
        return dict(self._counts)

    @property
    def history_size(self) -> int:
        return len(self._id_times)

    def reset(self, reason: str = "explicit_reset") -> None:
        """Declare a continuity break without changing ingress dispositions."""
        self._window.clear()
        self._rows.clear()
        self._id_times.clear()
        self._last_source = None
        self._last_row = None
        self._since_window = 0
        self._has_window = False
        self._epoch += 1
        self._counts["resets"] += 1

    @staticmethod
    def validate(frame: Frame) -> Frame:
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

    def _rejected(self, reason: str) -> AssemblyResult:
        self._counts["invalid"] += 1
        self.reset(reason)
        return AssemblyResult(False, reason, True, self._epoch, None, None, None, None)

    def ingest(self, frame: Frame, row: int) -> AssemblyResult:
        self._counts["ingress"] += 1
        try:
            if type(row) is not int or row < 0:
                raise ValueError("invalid_source_row")
            frame = self.validate(frame)
            if self._last_row is not None and row <= self._last_row:
                raise ValueError("nonincreasing_source_row")
            if self._last_source is not None and frame.timestamp_s < self._last_source:
                raise ValueError("backward_source_timestamp")
        except (TypeError, ValueError, OverflowError) as exc:
            return self._rejected(str(exc))

        boundary = None
        if self._last_row is not None and row != self._last_row + 1:
            self._counts["ordinal_discontinuities"] += 1
            self.reset("source_ordinal_gap_reset")
            boundary = "source_ordinal_gap_reset"
        if self._last_source is not None and frame.timestamp_s - self._last_source > self.config.max_gap_s:
            self._counts["gaps"] += 1
            self.reset("source_gap_reset")
            boundary = "source_gap_reset"
        if frame.can_id not in self._id_times and len(self._id_times) >= self.config.max_id_history:
            self._counts["history_exhaustions"] += 1
            self.reset("timing_history_capacity_reset")
            boundary = "timing_history_capacity_reset"

        observed = ObservedFrame(
            frame.timestamp_s, frame.can_id, frame.dlc, frame.payload,
            0.0 if self._last_source is None else frame.timestamp_s - self._last_source,
            frame.timestamp_s - self._id_times.get(frame.can_id, frame.timestamp_s))
        if not math.isfinite(observed.dt_bus) or not math.isfinite(observed.dt_id):
            return self._rejected("timing_difference_overflow")
        self._last_source = frame.timestamp_s
        self._last_row = row
        self._id_times[frame.can_id] = frame.timestamp_s
        self._window.append(observed)
        self._rows.append(row)
        self._counts["accepted"] += 1
        self._since_window += 1
        if boundary:
            return AssemblyResult(True, boundary, True, self._epoch, observed, None, None, None)
        if len(self._window) < self.config.window_size:
            return AssemblyResult(True, "collecting_window", False, self._epoch, observed, None, None, None)
        if self._has_window and self._since_window < self.config.hop_size:
            return AssemblyResult(True, "awaiting_scoring_hop", False, self._epoch, observed, None, None, None)

        first, after_last = self._rows[0], self._rows[-1] + 1
        if after_last - first != self.config.window_size:
            raise RuntimeError("assembled_window_rows_are_not_contiguous")
        self._since_window = 0
        self._has_window = True
        return AssemblyResult(True, "window_ready", False, self._epoch, observed,
                              tuple(self._window), first, after_last)
