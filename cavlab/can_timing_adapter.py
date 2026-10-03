"""Native 64/32 timing windows for supervised, label-free passive replay.

The parent derives timing once, before any scoring opportunities can be lost.
The scorer consumes only these immutable observations and a frozen profile;
it has no predecessor history of its own. Source gaps clear predecessor history
while preserving the native capture-row window alignment.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from . import can_timing_baseline as baseline
from .can_windowing import AssemblyResult, Frame, ObservedFrame, WindowAssembler


WINDOW_SIZE = 64
HOP_SIZE = 32
MAX_ID_HISTORY = 4096
FLAG_ELIGIBLE = baseline.FLAG_ELIGIBLE
FLAG_FIRST_OBSERVATION = baseline.FLAG_FIRST_OBSERVATION
FLAG_TIMESTAMP_TIE = baseline.FLAG_TIMESTAMP_TIE
FLAG_UNSUPPORTED_ID = baseline.FLAG_UNSUPPORTED_ID
FLAG_CAPTURE_START = baseline.FLAG_CAPTURE_START
FLAG_GAP_RESET_FIRST = baseline.FLAG_GAP_RESET_FIRST
FLAG_SEMANTICALLY_EXCLUDED_ID = baseline.FLAG_SEMANTICALLY_EXCLUDED_ID
_ALL_FLAGS = (FLAG_ELIGIBLE | FLAG_FIRST_OBSERVATION | FLAG_TIMESTAMP_TIE
              | FLAG_UNSUPPORTED_ID | FLAG_CAPTURE_START | FLAG_GAP_RESET_FIRST
              | FLAG_SEMANTICALLY_EXCLUDED_ID)


@dataclass(frozen=True)
class TimingObservedFrame(ObservedFrame):
    """A timing observation whose flags distinguish missing history from ties."""

    flags: int
    gap_before: bool


def _profile(profile: Mapping[str, Any]) -> tuple[float, dict[int, dict[str, Any]], dict[int, str]]:
    _minimum, gap, ids, excluded, scale = baseline._validated_profile(profile)
    if scale is not None or profile.get("timestamp_representation", "float_seconds") != "float_seconds":
        raise ValueError("timing replay v1 requires float_seconds; integer-tick profiles are unsupported")
    return gap, ids, excluded


def _validated_frame(frame: Frame) -> Frame:
    try:
        return WindowAssembler.validate(frame)
    except (TypeError, OverflowError) as exc:
        raise ValueError("malformed_frame") from exc


class NativeTimingAssembler:
    """Derive timing and fixed capture-row windows with bounded ID history.

    A caller creates a new assembler for each capture. Rows must begin at zero
    and remain contiguous. Invalid frames, timestamp backsteps, and capacity
    exhaustion raise before changing accepted stream state; they never create
    a replacement timing baseline or skip a source row.
    """

    def __init__(self, profile: Mapping[str, Any], max_id_history: int = MAX_ID_HISTORY):
        self.max_source_gap_s, self._profile_ids, self._excluded_ids = _profile(profile)
        if type(max_id_history) is not int or not 1 <= max_id_history <= MAX_ID_HISTORY:
            raise ValueError("max_id_history must be an integer in 1..4096")
        self.max_id_history = max_id_history
        self._window: deque[TimingObservedFrame] = deque(maxlen=WINDOW_SIZE)
        self._id_times: dict[int, float] = {}
        self._seen_ids: set[int] = set()
        self._last_source: float | None = None
        self._last_row: int | None = None
        self._epoch = 0
        self._counts = dict(ingress=0, accepted=0, invalid=0, resets=0, gaps=0,
                            history_exhaustions=0, ordinal_discontinuities=0)

    @property
    def window(self) -> tuple[TimingObservedFrame, ...]:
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
        """Number of distinct IDs seen across the entire capture, including gaps."""
        return len(self._seen_ids)

    def ingest(self, frame: Frame, row: int) -> AssemblyResult:
        self._counts["ingress"] += 1
        try:
            if type(row) is not int or row < 0:
                raise ValueError("invalid_source_row")
            expected_row = 0 if self._last_row is None else self._last_row + 1
            if row != expected_row:
                self._counts["ordinal_discontinuities"] += 1
                raise ValueError("source_rows_must_start_at_zero_and_be_contiguous")
            frame = _validated_frame(frame)
            if self._last_source is not None and frame.timestamp_s < self._last_source:
                raise ValueError("backward_source_timestamp")
            dt_bus = 0.0 if self._last_source is None else frame.timestamp_s - self._last_source
            if not math.isfinite(dt_bus):
                raise ValueError("timing_difference_overflow")
            gap_before = dt_bus > self.max_source_gap_s
            predecessor = None if gap_before else self._id_times.get(frame.can_id)
            dt_id = 0.0 if predecessor is None else frame.timestamp_s - predecessor
            if not math.isfinite(dt_id) or dt_id < 0:
                raise ValueError("timing_difference_overflow")
            if frame.can_id not in self._seen_ids and len(self._seen_ids) >= self.max_id_history:
                self._counts["history_exhaustions"] += 1
                raise ValueError("timing_history_capacity_exhausted")
        except (TypeError, ValueError, OverflowError):
            self._counts["invalid"] += 1
            raise

        flags = 0
        supported = self._profile_ids.get(frame.can_id, {}).get("supported", False)
        excluded = frame.can_id in self._excluded_ids
        if predecessor is None:
            flags |= FLAG_FIRST_OBSERVATION
        else:
            if supported and not excluded:
                flags |= FLAG_ELIGIBLE
            if dt_id == 0.0:
                flags |= FLAG_TIMESTAMP_TIE
        if not supported and not excluded:
            flags |= FLAG_UNSUPPORTED_ID
        if excluded:
            flags |= FLAG_SEMANTICALLY_EXCLUDED_ID
        if row == 0:
            flags |= FLAG_CAPTURE_START
        if gap_before:
            flags |= FLAG_GAP_RESET_FIRST
            self._id_times.clear()
            self._epoch += 1
            self._counts["resets"] += 1
            self._counts["gaps"] += 1

        observed = TimingObservedFrame(frame.timestamp_s, frame.can_id, frame.dlc,
                                       frame.payload, dt_bus, dt_id, flags, gap_before)
        self._last_source = frame.timestamp_s
        self._last_row = row
        self._seen_ids.add(frame.can_id)
        self._id_times[frame.can_id] = frame.timestamp_s
        self._window.append(observed)
        self._counts["accepted"] += 1
        if row + 1 >= WINDOW_SIZE and (row + 1 - WINDOW_SIZE) % HOP_SIZE == 0:
            reason = "source_gap_reset" if gap_before else "window_ready"
            return AssemblyResult(True, reason, gap_before, self._epoch,
                                  observed, tuple(self._window), row + 1 - WINDOW_SIZE, row + 1)
        reason = ("source_gap_reset" if gap_before else
                  "collecting_window" if row + 1 < WINDOW_SIZE else "awaiting_scoring_hop")
        return AssemblyResult(True, reason, gap_before, self._epoch, observed, None, None, None)


def _interval(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be finite and nonnegative")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be finite and nonnegative") from exc
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return result


def _normalize_window(frames: Any, parsed_profile: tuple | None) -> tuple[TimingObservedFrame, ...]:
    if (not isinstance(frames, Sequence) or isinstance(frames, (str, bytes, bytearray))
            or len(frames) != WINDOW_SIZE):
        raise ValueError("timing window must contain exactly 64 observations")
    normalized: list[TimingObservedFrame] = []
    id_times: dict[int, float] = {}
    sealed_history = False
    gap_limit, profile_ids, excluded_ids = parsed_profile if parsed_profile is not None else (None, None, None)
    for index, raw in enumerate(frames):
        if isinstance(raw, TimingObservedFrame):
            observation = raw
        elif (isinstance(raw, (list, tuple)) and len(raw) == 8):
            observation = TimingObservedFrame(*raw)
        else:
            raise ValueError("timing observation must be TimingObservedFrame or an eight-field wire row")
        validated = _validated_frame(observation)
        dt_bus = _interval(observation.dt_bus, "dt_bus")
        dt_id = _interval(observation.dt_id, "dt_id")
        flags = observation.flags
        if type(flags) is not int or flags < 0 or flags & ~_ALL_FLAGS:
            raise ValueError("timing observation contains an invalid flags mask")
        if type(observation.gap_before) is not bool:
            raise ValueError("gap_before must be boolean")
        first = bool(flags & FLAG_FIRST_OBSERVATION)
        eligible = bool(flags & FLAG_ELIGIBLE)
        tie = bool(flags & FLAG_TIMESTAMP_TIE)
        unsupported = bool(flags & FLAG_UNSUPPORTED_ID)
        excluded = bool(flags & FLAG_SEMANTICALLY_EXCLUDED_ID)
        capture_start = bool(flags & FLAG_CAPTURE_START)
        if first and (dt_id != 0.0 or eligible or tie):
            raise ValueError("first observations require zero dt_id and cannot be eligible or timestamp ties")
        if not first and tie != (dt_id == 0.0):
            raise ValueError("timestamp-tie flag disagrees with predecessor interval")
        if unsupported and excluded or eligible and (unsupported or excluded):
            raise ValueError("timing flags contain contradictory ID support")
        if bool(flags & FLAG_GAP_RESET_FIRST) != observation.gap_before:
            raise ValueError("gap-reset flag disagrees with gap_before")
        if observation.gap_before and not first:
            raise ValueError("source gaps require a first observation")
        if capture_start and (index != 0 or not first or dt_bus != 0.0 or observation.gap_before):
            raise ValueError("capture-start flag contradicts window position or timing")
        if gap_limit is not None:
            if observation.gap_before != (dt_bus > gap_limit):
                raise ValueError("gap_before disagrees with the profile source-gap threshold")
            expected_excluded = validated.can_id in excluded_ids
            expected_supported = profile_ids.get(validated.can_id, {}).get("supported", False)
            if (excluded != expected_excluded or unsupported != (not expected_supported and not expected_excluded)
                    or eligible != (not first and expected_supported and not expected_excluded)):
                raise ValueError("timing flags disagree with profile support or exclusions")
        if index:
            adjacent = validated.timestamp_s - normalized[-1].timestamp_s
            if not math.isfinite(adjacent) or adjacent < 0 or dt_bus != adjacent:
                raise ValueError("dt_bus disagrees with adjacent source timestamps")
        if observation.gap_before or capture_start:
            id_times.clear()
            sealed_history = True
        previous = id_times.get(validated.can_id)
        if previous is not None:
            interval = validated.timestamp_s - previous
            if first or dt_id != interval:
                raise ValueError("dt_id or first-observation flag disagrees with the local predecessor")
        elif sealed_history:
            if not first:
                raise ValueError("missing predecessor after a capture start or source gap")
        elif not first and index and dt_id < validated.timestamp_s - normalized[0].timestamp_s:
            raise ValueError("dt_id implies an unreported predecessor inside the window")
        id_times[validated.can_id] = validated.timestamp_s
        normalized.append(TimingObservedFrame(validated.timestamp_s, validated.can_id, validated.dlc,
                                              validated.payload, dt_bus, dt_id, flags, observation.gap_before))
    return tuple(normalized)


def validate_timing_window(frames: Any, profile: Mapping[str, Any] | None = None) -> tuple[TimingObservedFrame, ...]:
    """Validate the 64-row contract and return immutable, normalized observations.

    With a profile, also validate support, exclusions, and source-gap masks.
    Predecessor timing is checked whenever the predecessor is in the window or
    a visible capture start/source gap guarantees that prior history is empty.
    """
    return _normalize_window(frames, None if profile is None else _profile(profile))


def serialize_window(frames: Any) -> list[list[Any]]:
    """Return the bounded eight-field, label-free wire representation."""
    return [[f.timestamp_s, f.can_id, f.dlc, list(f.payload), f.dt_bus, f.dt_id,
             f.flags, f.gap_before] for f in validate_timing_window(frames)]


def score_timing_window(frames: Any, profile: Mapping[str, Any]) -> dict[str, Any]:
    """Score one native window without owning state, matching NumPy baseline math."""
    parsed = _profile(profile)
    observations = _normalize_window(frames, parsed)
    profile_ids = parsed[1]
    flags = np.asarray([f.flags for f in observations], dtype=np.uint8)
    eligible = (flags & FLAG_ELIGIBLE) != 0
    count = int(np.count_nonzero(eligible))
    if count:
        intervals = np.asarray([f.dt_id for f in observations], dtype=np.float64)
        references = np.asarray([profile_ids[f.can_id]["median_interval_s"]
                                 for f in observations if f.flags & FLAG_ELIGIBLE], dtype=np.float64)
        values = np.maximum(0.0, 1.0 - intervals[eligible] / references)
        score = float(np.max(values))
        eligible_ids = np.asarray([f.can_id for f in observations], dtype=np.uint32)[eligible]
        max_ids = [int(value) for value in np.unique(eligible_ids[values == score])]
    else:
        score, max_ids = None, []
    source_gaps = sum(f.gap_before for f in observations[1:])
    excluded = (flags & FLAG_SEMANTICALLY_EXCLUDED_ID) != 0
    return {
        "score": score,
        "max_ids": max_ids,
        "eligible_arrival_count": count,
        "covered_frame_count": count,
        "first_observation_count": int(np.count_nonzero(flags & FLAG_FIRST_OBSERVATION)),
        "unsupported_id_count": int(np.count_nonzero(flags & FLAG_UNSUPPORTED_ID)),
        "semantically_excluded_id_count": int(np.count_nonzero(excluded)),
        "identifiable_frame_count": int(np.count_nonzero(~excluded)),
        "gap_reset_first_count": int(np.count_nonzero(flags & FLAG_GAP_RESET_FIRST)),
        "timestamp_tie_count": int(np.count_nonzero(flags & FLAG_TIMESTAMP_TIE)),
        "source_gap_count": source_gaps,
        "crosses_source_gap": bool(source_gaps),
        "fully_covered": bool(count == WINDOW_SIZE and source_gaps == 0),
        "coverage_ratio": float(count / WINDOW_SIZE),
    }
