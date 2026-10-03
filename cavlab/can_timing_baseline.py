"""Label-blind per-CAN-ID interarrival timing baseline.

The input convention matches ``cavlab.can_data``: one-dimensional structured
NumPy arrays with numeric ``timestamp`` and integer ``can_id`` fields. The
``label`` field, if present, is never read. Capture boundaries are represented
by separate arrays passed to :func:`fit_profile`; :func:`score_capture` scores
one capture at a time.

``frame_scores`` is a compact NumPy structured array. Its ``flags`` byte uses
these exported bit constants: eligible, first observation, timestamp tie,
unsupported ID, capture start, and first observation after a source-gap reset.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np


SCHEMA_VERSION = 1
DEFAULT_MINIMUM_INTERVALS = 100
DEFAULT_MAX_SOURCE_GAP_S = 1.0
DEFAULT_WINDOW_SIZE = 64
DEFAULT_HOP_SIZE = 32
MAX_CAN_ID = 0x1FFFFFFF

FLAG_ELIGIBLE = 1 << 0
FLAG_FIRST_OBSERVATION = 1 << 1
FLAG_TIMESTAMP_TIE = 1 << 2
FLAG_UNSUPPORTED_ID = 1 << 3
FLAG_CAPTURE_START = 1 << 4
FLAG_GAP_RESET_FIRST = 1 << 5
FLAG_SEMANTICALLY_EXCLUDED_ID = 1 << 6

# Packed, stable-size records avoid one Python dictionary per frame on large
# captures. NaN denotes an unavailable numeric field; flags distinguish why.
FRAME_SCORE_DTYPE = np.dtype([
    ("frame_index", "<u4"),
    ("can_id", "<u4"),
    ("interval_s", "<f8"),
    ("reference_interval_s", "<f8"),
    ("score", "<f8"),
    ("flags", "u1"),
], align=False)


def _positive_finite(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("{} must be a positive finite number".format(name))
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("{} must be a positive finite number".format(name)) from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError("{} must be a positive finite number".format(name))
    return number


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError("{} must be a positive integer".format(name))
    return int(value)


def _is_frame_array(value: Any) -> bool:
    names = getattr(getattr(value, "dtype", None), "names", None) or ()
    return isinstance(value, np.ndarray) and {"timestamp", "can_id"}.issubset(names)


def _capture_sequence(captures: Any) -> Iterable[Any]:
    if _is_frame_array(captures):
        return (captures,)
    try:
        return iter(captures)
    except TypeError as exc:
        raise ValueError("captures must be a frame array or iterable of frame arrays") from exc


def _validated_capture(capture: Any, *, timing_ticks: Any | None = None,
                       ticks_per_second: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frames = np.asarray(capture)
    names = frames.dtype.names or ()
    if frames.ndim != 1 or not {"timestamp", "can_id"}.issubset(names):
        raise ValueError("capture must be a one-dimensional structured array with timestamp and can_id")

    timestamp_dtype = frames.dtype.fields["timestamp"][0]
    can_id_dtype = frames.dtype.fields["can_id"][0]
    if (not (np.issubdtype(timestamp_dtype, np.integer)
             or np.issubdtype(timestamp_dtype, np.floating))
            or not np.issubdtype(can_id_dtype, np.integer)
            or np.issubdtype(can_id_dtype, np.bool_)):
        raise ValueError("timestamp must be numeric and can_id must be an integer")

    timestamps = np.asarray(frames["timestamp"], dtype=np.float64)
    can_ids = np.asarray(frames["can_id"])
    if not np.isfinite(timestamps).all():
        raise ValueError("capture timestamps must be finite")
    if np.issubdtype(can_id_dtype, np.signedinteger) and np.any(can_ids < 0):
        raise ValueError("CAN IDs must be nonnegative")
    if len(can_ids) and np.any(can_ids > MAX_CAN_ID):
        raise ValueError("CAN IDs must be between 0 and 0x1FFFFFFF")
    if len(timestamps) > 1:
        with np.errstate(over="ignore", invalid="ignore"):
            bus_intervals = np.diff(timestamps)
        if not np.isfinite(bus_intervals).all() or np.any(bus_intervals < 0):
            raise ValueError("capture timestamps must be finite and nondecreasing")
    if timing_ticks is not None:
        if ticks_per_second is None:
            raise ValueError("exact timestamp ticks require ticks_per_second")
        scale = _positive_int(ticks_per_second, "ticks_per_second")
        ticks = np.asarray(timing_ticks)
        if (ticks.ndim != 1 or len(ticks) != len(frames)
                or not np.issubdtype(ticks.dtype, np.integer)
                or np.issubdtype(ticks.dtype, np.bool_)):
            raise ValueError("timing_ticks must be a row-aligned integer array")
        if np.issubdtype(ticks.dtype, np.signedinteger) and np.any(ticks < 0):
            raise ValueError("timing_ticks must be nonnegative")
        if len(ticks) and np.any(ticks > np.iinfo(np.int64).max):
            raise ValueError("timing_ticks exceed int64 range")
        ticks = ticks.astype(np.int64, copy=False)
        if len(ticks) > 1 and np.any(np.diff(ticks) < 0):
            raise ValueError("timing_ticks must be nondecreasing")
        relative = ticks - (int(ticks[0]) if len(ticks) else 0)
        timestamps = relative.astype(np.float64) / scale
    elif ticks_per_second is not None:
        raise ValueError("ticks_per_second requires timing_ticks")
    return frames, timestamps, can_ids


def _previous_occurrences(can_ids: np.ndarray, timestamps: np.ndarray,
                          max_source_gap_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Return prior same-ID frame indexes and the source-gap-before mask."""
    count = len(can_ids)
    previous = np.full(count, -1, dtype=np.int64)
    gap_before = np.zeros(count, dtype=np.bool_)
    if count < 2:
        return previous, gap_before

    bus_intervals = np.diff(timestamps)
    gap_before[1:] = bus_intervals > max_source_gap_s
    segment = np.cumsum(gap_before, dtype=np.int64)

    # Stable sorting groups IDs while retaining each ID's arrival order.
    order = np.argsort(can_ids, kind="stable")
    ordered_ids = can_ids[order]
    same_id = ordered_ids[1:] == ordered_ids[:-1]
    if same_id.any():
        prior_index = order[:-1][same_id]
        current_index = order[1:][same_id]
        same_segment = segment[prior_index] == segment[current_index]
        previous[current_index[same_segment]] = prior_index[same_segment]
    return previous, gap_before


def fit_profile(captures: Iterable[Any], *,
                minimum_intervals: int = DEFAULT_MINIMUM_INTERVALS,
                max_source_gap_s: float = DEFAULT_MAX_SOURCE_GAP_S,
                excluded_ids: Mapping[int, str] | None = None,
                ticks_per_second: int | None = None) -> dict[str, Any]:
    """Fit a JSON-compatible profile from benign training captures only.

    Callers must pass benign training captures. Labels are intentionally ignored
    so this function cannot use labels to select, fit, or score arrivals. Each
    array is a separate capture and therefore begins with empty ID history.
    Measured equal-timestamp intervals are retained as zero-valued observations.
    """
    minimum_intervals = _positive_int(minimum_intervals, "minimum_intervals")
    max_source_gap_s = _positive_finite(max_source_gap_s, "max_source_gap_s")
    excluded = _validated_exclusions(excluded_ids or {})
    exact_scale = None if ticks_per_second is None else _positive_int(ticks_per_second, "ticks_per_second")

    interval_counts: dict[int, int] = {}
    interval_chunks: dict[int, list[np.ndarray]] = {}

    observed_mode = None
    for item in _capture_sequence(captures):
        if exact_scale is None:
            if isinstance(item, tuple):
                raise ValueError("exact timing captures require ticks_per_second")
            capture, ticks = item, None
            mode = "float_seconds"
        else:
            if not isinstance(item, tuple) or len(item) != 2:
                raise ValueError("exact timing captures must be (frames, integer_ticks) pairs")
            capture, ticks = item
            mode = "relative_integer_ticks"
        if observed_mode is None:
            observed_mode = mode
        elif observed_mode != mode:
            raise ValueError("cannot mix float and exact timestamp captures in one profile")
        _frames, timestamps, can_ids = _validated_capture(capture, timing_ticks=ticks,
                                                          ticks_per_second=exact_scale)
        for can_id in np.unique(can_ids):
            interval_counts.setdefault(int(can_id), 0)

        previous, _gap_before = _previous_occurrences(can_ids, timestamps, max_source_gap_s)
        current = np.flatnonzero((previous >= 0) & ~np.isin(can_ids, np.fromiter(excluded, dtype=np.int64)))
        if not len(current):
            continue

        with np.errstate(over="ignore", invalid="ignore"):
            intervals = timestamps[current] - timestamps[previous[current]]
        if not np.isfinite(intervals).all() or np.any(intervals < 0):
            raise ValueError("inter-ID intervals must be finite and nonnegative")

        interval_ids = can_ids[current]
        order = np.argsort(interval_ids, kind="stable")
        sorted_ids = interval_ids[order]
        sorted_intervals = intervals[order]
        boundaries = np.flatnonzero(np.r_[True, sorted_ids[1:] != sorted_ids[:-1], True])
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            can_id = int(sorted_ids[start])
            values = sorted_intervals[start:end].copy()
            interval_counts[can_id] = interval_counts.get(can_id, 0) + len(values)
            interval_chunks.setdefault(can_id, []).append(values)

    profile_ids: dict[str, dict[str, Any]] = {}
    for can_id in sorted(interval_counts):
        count = interval_counts[can_id]
        median: float | None = None
        if count:
            values = np.concatenate(interval_chunks[can_id])
            # Store medians only when the profile has enough evidence to estimate
            # one; zero medians are retained but are deliberately unsupported.
            if count >= minimum_intervals:
                median = float(np.median(values))
        supported = (count >= minimum_intervals and median is not None
                     and math.isfinite(median) and median > 0)
        profile_ids[str(can_id)] = {
            "interval_count": int(count),
            "median_interval_s": median,
            "supported": bool(supported),
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "minimum_intervals": minimum_intervals,
        "max_source_gap_s": max_source_gap_s,
        "ids": profile_ids,
        "excluded_ids": {str(key): excluded[key] for key in sorted(excluded)},
        "timestamp_representation": ("relative_integer_ticks" if exact_scale is not None else "float_seconds"),
        "ticks_per_second": exact_scale,
    }


def _validated_exclusions(excluded_ids: Mapping[int, str]) -> dict[int, str]:
    if not isinstance(excluded_ids, Mapping):
        raise ValueError("excluded_ids must map numeric CAN IDs to reasons")
    result: dict[int, str] = {}
    for raw_id, reason in excluded_ids.items():
        if isinstance(raw_id, (bool, np.bool_)) or not isinstance(raw_id, (int, np.integer)):
            raise ValueError("excluded CAN IDs must be integers")
        can_id = int(raw_id)
        if not 0 <= can_id <= MAX_CAN_ID or not isinstance(reason, str) or not reason.strip():
            raise ValueError("excluded ID needs a valid CAN ID and nonempty reason")
        result[can_id] = reason.strip()
    return result


def _validated_profile(profile: Mapping[str, Any]) -> tuple[int, float, dict[int, dict[str, Any]], dict[int, str], int | None]:
    if not isinstance(profile, Mapping) or profile.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("profile has an unsupported schema_version")
    minimum_intervals = _positive_int(profile.get("minimum_intervals"), "profile minimum_intervals")
    max_source_gap_s = _positive_finite(profile.get("max_source_gap_s"), "profile max_source_gap_s")
    id_rows = profile.get("ids")
    if not isinstance(id_rows, Mapping):
        raise ValueError("profile ids must be a mapping")

    raw_excluded = profile.get("excluded_ids", {})
    if not isinstance(raw_excluded, Mapping):
        raise ValueError("profile excluded_ids must be a mapping")
    excluded = _validated_exclusions({int(key): value for key, value in raw_excluded.items()})
    if any(str(can_id) != key for key in raw_excluded for can_id in [int(key)]):
        raise ValueError("profile excluded ID keys must be canonical decimal strings")
    representation = profile.get("timestamp_representation", "float_seconds")
    if representation not in {"float_seconds", "relative_integer_ticks"}:
        raise ValueError("profile timestamp_representation is unsupported")
    scale = profile.get("ticks_per_second")
    if representation == "relative_integer_ticks":
        scale = _positive_int(scale, "profile ticks_per_second")
    elif scale is not None:
        raise ValueError("float-seconds profiles cannot declare ticks_per_second")

    parsed: dict[int, dict[str, Any]] = {}
    for key, row in id_rows.items():
        if not isinstance(key, str):
            raise ValueError("profile ID keys must be decimal strings")
        try:
            can_id = int(key, 10)
        except (TypeError, ValueError) as exc:
            raise ValueError("profile ID keys must be decimal strings") from exc
        if str(can_id) != key or not 0 <= can_id <= MAX_CAN_ID or can_id in parsed:
            raise ValueError("profile contains a noncanonical or invalid CAN ID")
        if not isinstance(row, Mapping):
            raise ValueError("profile ID entries must be mappings")
        count = row.get("interval_count")
        if (isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer))
                or count < 0):
            raise ValueError("profile interval_count must be a nonnegative integer")
        count = int(count)
        raw_median = row.get("median_interval_s")
        median = None
        if raw_median is not None:
            if isinstance(raw_median, (bool, np.bool_)):
                raise ValueError("profile median_interval_s must be numeric or null")
            try:
                median = float(raw_median)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("profile median_interval_s must be numeric or null") from exc
            if not math.isfinite(median) or median < 0:
                raise ValueError("profile median_interval_s must be finite and nonnegative")
        supported = row.get("supported")
        if not isinstance(supported, (bool, np.bool_)):
            raise ValueError("profile supported must be boolean")
        expected_support = (can_id not in excluded and count >= minimum_intervals
                            and median is not None and median > 0)
        if bool(supported) != expected_support:
            raise ValueError("profile support flag disagrees with interval count and median")
        if count >= minimum_intervals and median is None:
            raise ValueError("supported-count profile entries need a median interval")
        parsed[can_id] = {
            "interval_count": count,
            "median_interval_s": median,
            "supported": bool(supported),
        }
    if any(can_id not in parsed or parsed[can_id]["supported"] for can_id in excluded):
        raise ValueError("excluded IDs must have unsupported profile entries")
    return minimum_intervals, max_source_gap_s, parsed, excluded, scale


def score_capture(frames: Any, profile: Mapping[str, Any], *,
                  window_size: int = DEFAULT_WINDOW_SIZE,
                  hop_size: int = DEFAULT_HOP_SIZE,
                  timing_ticks: Any | None = None,
                  ticks_per_second: int | None = None) -> dict[str, Any]:
    """Score one unlabeled capture and its frozen-alignment windows.

    ``frame_scores`` is a ``FRAME_SCORE_DTYPE`` array. Numeric fields that do
    not apply are NaN. The flag bits are exported as ``FLAG_*`` constants.
    Window ``start_frame`` is inclusive and ``end_frame`` is exclusive. Only
    complete windows are returned, matching the existing 64/32 window dataset.
    A source gap resets history before the first frame after the gap; a window
    crosses a gap only when it contains frames on both sides of that boundary.
    """
    window_size = _positive_int(window_size, "window_size")
    hop_size = _positive_int(hop_size, "hop_size")
    if hop_size > window_size:
        raise ValueError("hop_size cannot exceed window_size")
    _minimum_intervals, max_source_gap_s, profile_ids, excluded_ids, profile_scale = _validated_profile(profile)
    if profile_scale != ticks_per_second:
        raise ValueError("capture timestamp representation differs from fitted profile")
    _frames, timestamps, can_ids = _validated_capture(frames, timing_ticks=timing_ticks,
                                                      ticks_per_second=ticks_per_second)
    count = len(can_ids)
    if count > np.iinfo(np.uint32).max:
        raise ValueError("capture is too long for compact frame indexes")

    previous, gap_before = _previous_occurrences(can_ids, timestamps, max_source_gap_s)
    has_previous = previous >= 0
    intervals = np.full(count, np.nan, dtype=np.float64)
    current = np.flatnonzero(has_previous)
    if len(current):
        with np.errstate(over="ignore", invalid="ignore"):
            intervals[current] = timestamps[current] - timestamps[previous[current]]
        if not np.isfinite(intervals[current]).all() or np.any(intervals[current] < 0):
            raise ValueError("inter-ID intervals must be finite and nonnegative")

    unique_ids, inverse_ids = np.unique(can_ids, return_inverse=True)
    supported_for_id = np.zeros(len(unique_ids), dtype=np.bool_)
    reference_for_id = np.full(len(unique_ids), np.nan, dtype=np.float64)
    for index, can_id in enumerate(unique_ids):
        row = profile_ids.get(int(can_id))
        if row is None:
            continue
        median = row["median_interval_s"]
        if median is not None:
            reference_for_id[index] = median
        supported_for_id[index] = row["supported"]
    supported = supported_for_id[inverse_ids] if count else np.empty(0, dtype=np.bool_)
    references = reference_for_id[inverse_ids] if count else np.empty(0, dtype=np.float64)
    excluded_frame = np.isin(can_ids, np.fromiter(excluded_ids, dtype=np.int64))
    eligible = has_previous & supported & ~excluded_frame
    frame_values = np.full(count, np.nan, dtype=np.float64)
    if eligible.any():
        frame_values[eligible] = np.maximum(
            0.0, 1.0 - intervals[eligible] / references[eligible])

    frame_scores = np.zeros(count, dtype=FRAME_SCORE_DTYPE)
    if count:
        frame_scores["frame_index"] = np.arange(count, dtype=np.uint32)
        frame_scores["can_id"] = can_ids.astype(np.uint32, copy=False)
        frame_scores["interval_s"] = intervals
        frame_scores["reference_interval_s"] = references
        frame_scores["score"] = frame_values
        flags = frame_scores["flags"]
        flags[eligible] |= FLAG_ELIGIBLE
        flags[~has_previous] |= FLAG_FIRST_OBSERVATION
        tied = has_previous & (intervals == 0.0)
        flags[tied] |= FLAG_TIMESTAMP_TIE
        flags[~supported & ~excluded_frame] |= FLAG_UNSUPPORTED_ID
        flags[excluded_frame] |= FLAG_SEMANTICALLY_EXCLUDED_ID
        flags[0] |= FLAG_CAPTURE_START
        flags[gap_before] |= FLAG_GAP_RESET_FIRST

    # The structured output owns the scores, so release the temporary float and
    # lookup arrays before building the per-window records for a large capture.
    del previous, has_previous, intervals, current, unique_ids, inverse_ids
    del supported_for_id, reference_for_id, supported, references, eligible, frame_values

    window_records: list[dict[str, Any]] = []
    if count >= window_size:
        flags = frame_scores["flags"]
        eligible_mask = (flags & FLAG_ELIGIBLE) != 0
        first_mask = (flags & FLAG_FIRST_OBSERVATION) != 0
        unsupported_mask = (flags & FLAG_UNSUPPORTED_ID) != 0
        excluded_mask = (flags & FLAG_SEMANTICALLY_EXCLUDED_ID) != 0
        tie_mask = (flags & FLAG_TIMESTAMP_TIE) != 0
        gap_first_mask = (flags & FLAG_GAP_RESET_FIRST) != 0
        eligible_prefix = np.r_[0, np.cumsum(eligible_mask, dtype=np.int64)]
        first_prefix = np.r_[0, np.cumsum(first_mask, dtype=np.int64)]
        unsupported_prefix = np.r_[0, np.cumsum(unsupported_mask, dtype=np.int64)]
        excluded_prefix = np.r_[0, np.cumsum(excluded_mask, dtype=np.int64)]
        identifiable_prefix = np.r_[0, np.cumsum(~excluded_mask, dtype=np.int64)]
        tie_prefix = np.r_[0, np.cumsum(tie_mask, dtype=np.int64)]
        gap_first_prefix = np.r_[0, np.cumsum(gap_first_mask, dtype=np.int64)]
        gap_positions = np.flatnonzero(gap_before)

        for start in range(0, count - window_size + 1, hop_size):
            end = start + window_size
            segment_flags = flags[start:end]
            eligible_count = int(eligible_prefix[end] - eligible_prefix[start])
            gap_left = int(np.searchsorted(gap_positions, start, side="right"))
            gap_right = int(np.searchsorted(gap_positions, end, side="left"))
            source_gap_count = gap_right - gap_left
            if eligible_count:
                local_eligible = (segment_flags & FLAG_ELIGIBLE) != 0
                local_scores = frame_scores["score"][start:end]
                maximum = float(np.max(local_scores[local_eligible]))
                tied_ids = np.unique(
                    can_ids[start:end][local_eligible & (local_scores == maximum)])
                score: float | None = maximum
                max_ids = [int(can_id) for can_id in tied_ids]
            else:
                score = None
                max_ids = []

            window_records.append({
                "start_frame": start,
                "end_frame": end,
                "start_s": float(timestamps[start]),
                "end_s": float(timestamps[end - 1]),
                "score": score,
                "max_ids": max_ids,
                "eligible_arrival_count": eligible_count,
                "covered_frame_count": eligible_count,
                "first_observation_count": int(first_prefix[end] - first_prefix[start]),
                "unsupported_id_count": int(unsupported_prefix[end] - unsupported_prefix[start]),
                "semantically_excluded_id_count": int(excluded_prefix[end] - excluded_prefix[start]),
                "identifiable_frame_count": int(identifiable_prefix[end] - identifiable_prefix[start]),
                "gap_reset_first_count": int(gap_first_prefix[end] - gap_first_prefix[start]),
                "timestamp_tie_count": int(tie_prefix[end] - tie_prefix[start]),
                "source_gap_count": source_gap_count,
                "crosses_source_gap": bool(source_gap_count),
                "fully_covered": bool(eligible_count == window_size and source_gap_count == 0),
                "coverage_ratio": float(eligible_count / window_size),
            })

    return {"frame_scores": frame_scores, "windows": window_records}


def _score_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        if "score" not in value:
            raise ValueError("window record is missing score")
        return value["score"]
    if isinstance(value, np.void) and value.dtype.names and "score" in value.dtype.names:
        return value["score"]
    return value


def calibrate_threshold(window_scores: Iterable[Any], *, quantile: float = 0.99,
                        minimum_windows: int = 1) -> dict[str, Any]:
    """Calibrate on every finite score supplied, including partial/gap windows.

    A window-record iterable is accepted directly. Coverage flags are not used
    as filters: the caller's complete calibration list contributes every finite
    score, as required by the experiment protocol. ``minimum_windows`` exposes
    inadequate support as an explicit state without inventing a study floor.
    """
    minimum_windows = _positive_int(minimum_windows, "minimum_windows")
    if isinstance(quantile, (bool, np.bool_)):
        raise ValueError("quantile must be between zero and one")
    try:
        quantile_value = float(quantile)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("quantile must be between zero and one") from exc
    if not math.isfinite(quantile_value) or not 0 <= quantile_value <= 1:
        raise ValueError("quantile must be between zero and one")

    values: list[float] = []
    for raw_value in window_scores:
        value = _score_value(raw_value)
        if value is None:
            continue
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("window scores must be numeric or unavailable")
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("window scores must be numeric or unavailable") from exc
        if not math.isfinite(numeric):
            continue
        if not 0 <= numeric <= 1:
            raise ValueError("finite window scores must be between zero and one")
        values.append(numeric)

    count = len(values)
    if count == 0:
        status = "unavailable_no_scorable_windows"
        threshold = None
    elif count < minimum_windows:
        status = "insufficient_calibration_support"
        threshold = None
    else:
        status = "ok"
        threshold = float(np.quantile(np.asarray(values, dtype=np.float64),
                                      quantile_value, method="higher"))
    saturated = threshold is not None and threshold >= 1.0
    return {
        "status": status,
        "threshold": threshold,
        "calibration_window_count": count,
        "quantile": quantile_value,
        "method": "higher",
        "minimum_windows": minimum_windows,
        "saturated": bool(saturated),
        "all_off": bool(saturated),
    }


def positive_decision(score: Any, threshold: Any) -> bool | None:
    """Return strict-greater positive decision, preserving unavailable scores."""
    if isinstance(threshold, (bool, np.bool_)):
        raise ValueError("threshold must be a finite number in [0, 1]")
    try:
        threshold_value = float(threshold)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("threshold must be a finite number in [0, 1]") from exc
    if not math.isfinite(threshold_value) or not 0 <= threshold_value <= 1:
        raise ValueError("threshold must be a finite number in [0, 1]")
    if score is None:
        return None
    if isinstance(score, (bool, np.bool_)):
        raise ValueError("score must be numeric or unavailable")
    try:
        score_value = float(score)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("score must be numeric or unavailable") from exc
    if not math.isfinite(score_value):
        return None
    if not 0 <= score_value <= 1:
        raise ValueError("score must be between zero and one")
    return bool(score_value > threshold_value)
