"""Pure, deterministic perturbations for a bounded synthetic CAN study.

Event bounds are elapsed seconds from the first original timestamp. Target
selection accepts a profile fitted on benign training captures only; callers
own that provenance. Labels are opaque preserved fields, except that added
frames receive label zero. No detector scores enter these functions.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np


MAX_CAN_ID = 0x1FFFFFFF
SOURCE_GAP_S = 1.0
TRANSFORM_FIELDS = {"timestamp", "can_id", "dlc", "payload", "label", "dt_bus", "dt_id"}


def _finite(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number) or (positive and number <= 0):
        raise ValueError(f"{name} must be {'positive and ' if positive else ''}finite")
    return number


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer)) or value < minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _identity(value: Any) -> int:
    identity = _integer(value, "target_id")
    if identity > MAX_CAN_ID:
        raise ValueError("target_id must be between 0 and 0x1FFFFFFF")
    return identity


def _profile_identity(value: Any) -> int:
    if isinstance(value, str):
        try:
            identity = int(value, 10)
        except ValueError as exc:
            raise ValueError("profile ID keys must be canonical decimal IDs") from exc
        if str(identity) != value:
            raise ValueError("profile ID keys must be canonical decimal IDs")
        return _identity(identity)
    return _identity(value)


def _frames(frames: Any, *, payload: bool = False) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(frames, np.ndarray) or frames.ndim != 1 or frames.dtype.hasobject:
        raise ValueError("frames must be a one-dimensional structured array without object fields")
    names = set(frames.dtype.names or ())
    required = TRANSFORM_FIELDS if payload else {"timestamp", "can_id"}
    if not required.issubset(names):
        raise ValueError("frames are missing required fields: " + ", ".join(sorted(required - names)))
    stamp_type = frames.dtype.fields["timestamp"][0]
    id_type = frames.dtype.fields["can_id"][0]
    if not (np.issubdtype(stamp_type, np.integer) or np.issubdtype(stamp_type, np.floating)):
        raise ValueError("timestamp must be a scalar numeric field")
    if not np.issubdtype(id_type, np.integer) or np.issubdtype(id_type, np.bool_):
        raise ValueError("can_id must be a scalar integer field")
    stamps = np.asarray(frames["timestamp"], dtype=np.float64)
    if not np.isfinite(stamps).all():
        raise ValueError("timestamps must be finite")
    with np.errstate(over="ignore", invalid="ignore"):
        differences = np.diff(stamps)
    if not np.isfinite(differences).all() or np.any(differences < 0):
        raise ValueError("timestamps must be finite and nondecreasing in source order")
    identities = frames["can_id"]
    if np.any(identities < 0) or np.any(identities > MAX_CAN_ID):
        raise ValueError("CAN IDs must be between 0 and 0x1FFFFFFF")
    if payload:
        dlc_type = frames.dtype.fields["dlc"][0]
        payload_type = frames.dtype.fields["payload"][0]
        if not np.issubdtype(dlc_type, np.integer) or np.issubdtype(dlc_type, np.bool_):
            raise ValueError("dlc must be a scalar integer field")
        if np.any(frames["dlc"] < 0) or np.any(frames["dlc"] > 8):
            raise ValueError("Classic CAN DLC must be between 0 and 8")
        if payload_type.subdtype != (np.dtype("u1"), (8,)):
            raise ValueError("payload must contain eight uint8 bytes per frame")
        for name in ("label", "dt_bus", "dt_id"):
            field_type = frames.dtype.fields[name][0]
            if not (np.issubdtype(field_type, np.integer) or np.issubdtype(field_type, np.floating)):
                raise ValueError(f"{name} must be a scalar numeric field")
    return frames, stamps


def _raw_copy(frames: np.ndarray) -> np.ndarray:
    copied = np.empty(len(frames), dtype=frames.dtype)
    copied.view(np.uint8).reshape(len(frames), frames.dtype.itemsize)[:] = np.frombuffer(
        frames.tobytes(), dtype=np.uint8).reshape(len(frames), frames.dtype.itemsize)
    return copied


def _elapsed(stamps: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        elapsed = stamps - (stamps[0] if len(stamps) else 0.0)
    if not np.isfinite(elapsed).all():
        raise ValueError("capture elapsed time must be finite")
    return elapsed


def _overlapping_gap(elapsed: np.ndarray, onset: float, end: float, gap: float) -> bool:
    # The unobserved open interval between adjacent source rows may not overlap
    # the half-open event. Touching the gap's right endpoint is allowed.
    return bool(np.any((np.diff(elapsed) > gap)
                       & (elapsed[:-1] < end) & (elapsed[1:] > onset)))


def select_targets(profile: Mapping[str, Any], count: int = 2,
                   minimum_median_s: float = 0.005) -> list[dict[str, Any]]:
    """Select supported, nonexcluded IDs using benign-fit evidence only."""
    count = _integer(count, "count")
    floor = _finite(minimum_median_s, "minimum_median_s", positive=True)
    if not isinstance(profile, Mapping) or not isinstance(profile.get("ids"), Mapping):
        raise ValueError("profile must contain an ids mapping")
    raw_excluded = profile.get("excluded_ids", {})
    if not isinstance(raw_excluded, Mapping):
        raise ValueError("profile excluded_ids must be a mapping")
    excluded = {_profile_identity(key) for key in raw_excluded}
    candidates = []
    seen = set()
    for key, row in profile["ids"].items():
        identity = _profile_identity(key)
        if identity in seen or not isinstance(row, Mapping):
            raise ValueError("profile has duplicate IDs or malformed ID entries")
        seen.add(identity)
        interval_count = _integer(row.get("interval_count"), "interval_count")
        supported = row.get("supported")
        if not isinstance(supported, (bool, np.bool_)):
            raise ValueError("profile supported must be boolean")
        raw_median = row.get("median_interval_s")
        median = None if raw_median is None else _finite(raw_median, "median_interval_s")
        if median is not None and median < 0:
            raise ValueError("median_interval_s must be nonnegative")
        if supported and (interval_count == 0 or median is None or median <= 0):
            raise ValueError("supported ID requires positive interval evidence")
        if supported and identity not in excluded and median >= floor:
            candidates.append({"target_id": identity, "median_interval_s": median,
                               "interval_count": interval_count})
    candidates.sort(key=lambda row: (-row["interval_count"], row["target_id"]))
    return candidates[:count]


def plan_event(frames: np.ndarray, onset_fraction: float = 1 / 3,
               duration_s: float = 2.0, max_duration_fraction: float = 0.2,
               gap_s: float = SOURCE_GAP_S) -> dict[str, Any]:
    """Plan once from clip duration, reporting unavailable plans without retries."""
    _, stamps = _frames(frames)
    fraction = _finite(onset_fraction, "onset_fraction")
    maximum_fraction = _finite(max_duration_fraction, "max_duration_fraction", positive=True)
    requested_duration = _finite(duration_s, "duration_s", positive=True)
    gap = _finite(gap_s, "gap_s", positive=True)
    if not 0 <= fraction < 1 or maximum_fraction > 1:
        raise ValueError("onset_fraction must be in [0, 1) and max_duration_fraction in (0, 1]")
    elapsed = _elapsed(stamps)
    span = float(elapsed[-1]) if len(elapsed) else 0.0
    onset = fraction * span
    duration = min(requested_duration, maximum_fraction * span)
    end = onset + duration
    result = {"status": "planned", "onset_s": onset, "end_s": end,
              "duration_s": duration, "gap_s": gap}
    if span <= 0 or duration <= 0:
        result.update(status="unavailable", reason="clip_has_no_positive_span")
    elif end > span:
        result.update(status="unavailable", reason="event_exceeds_clip")
    elif _overlapping_gap(elapsed, onset, end, gap):
        result.update(status="unavailable", reason="source_gap_overlaps_event")
    return result


def _event(event: Mapping[str, Any], elapsed: np.ndarray) -> tuple[str, float, float]:
    if (not isinstance(event, Mapping) or not isinstance(event.get("status"), str)
            or event.get("status") not in {"planned", "unavailable"}):
        raise ValueError("event must have status planned or unavailable")
    onset = _finite(event.get("onset_s"), "event onset_s")
    end = _finite(event.get("end_s"), "event end_s")
    duration = _finite(event.get("duration_s"), "event duration_s")
    if onset < 0 or end < onset or duration < 0 or not math.isclose(
            end - onset, duration, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("event bounds and duration must agree and be nonnegative")
    if event["status"] == "planned" and (
            duration <= 0 or not len(elapsed) or end > elapsed[-1]):
        raise ValueError("planned event must have positive duration within the clip")
    return event["status"], onset, end


def _unchanged(frames: np.ndarray, mechanism: str, target: int, reason: str) -> dict[str, Any]:
    return {"frames": _raw_copy(frames), "origins": np.arange(len(frames), dtype=np.int64),
            "synthetic": np.zeros(len(frames), dtype=np.bool_),
            "predecessor_injected": np.zeros(len(frames), dtype=np.bool_),
            "metadata": {"status": "unavailable", "mechanism": mechanism,
                         "target_id": target, "reason": reason,
                         "added_count": 0, "changed_count": 0}}


def insert_messages(frames: np.ndarray, target_id: int, reference_s: float,
                    rate_multiplier: float, event: Mapping[str, Any]) -> dict[str, Any]:
    """Merge an independent periodic schedule, preserving all source row bytes."""
    frames, stamps = _frames(frames, payload=True)
    target = _identity(target_id)
    reference = _finite(reference_s, "reference_s", positive=True)
    multiplier = _finite(rate_multiplier, "rate_multiplier", positive=True)
    period = reference / multiplier
    if not math.isfinite(period) or period <= 0:
        raise ValueError("reference_s / rate_multiplier must be positive and finite")
    if not np.issubdtype(frames.dtype.fields["timestamp"][0], np.floating):
        raise ValueError("insertion requires a floating timestamp field")
    elapsed = _elapsed(stamps)
    status, onset, end = _event(event, elapsed)
    if status != "planned":
        return _unchanged(frames, "insertion", target, "event_unavailable")
    if _overlapping_gap(elapsed, onset, end, SOURCE_GAP_S):
        return _unchanged(frames, "insertion", target, "source_gap_overlaps_event")
    templates = np.flatnonzero(frames["can_id"] == target)
    if not len(templates):
        return _unchanged(frames, "insertion", target, "target_absent")
    ratio = (end - onset) / period
    if not math.isfinite(ratio) or ratio > np.iinfo(np.intp).max - len(frames):
        raise ValueError("insertion schedule exceeds array indexing capacity")
    candidates = onset + (np.arange(math.ceil(ratio), dtype=np.float64) + 0.5) * period
    offsets = candidates[candidates < end]
    additions = np.empty(len(offsets), dtype=frames.dtype)
    if len(additions):
        raw_template = np.frombuffer(frames[int(templates[0])].tobytes(), dtype=np.uint8)
        additions.view(np.uint8).reshape(len(additions), frames.dtype.itemsize)[:] = raw_template
        additions["timestamp"] = stamps[0] + offsets
        additions["label"] = 0
        additions["dt_bus"] = 0
        additions["dt_id"] = 0
        recorded_offsets = additions["timestamp"].astype(np.float64) - stamps[0]
        if (not np.isfinite(recorded_offsets).all() or np.any(recorded_offsets < onset)
                or np.any(recorded_offsets >= end)):
            raise ValueError("timestamp precision cannot represent the planned schedule inside the event")
    combined = np.empty(len(frames) + len(additions), dtype=frames.dtype)
    raw_combined = combined.view(np.uint8).reshape(len(combined), frames.dtype.itemsize)
    raw_combined[:len(frames)] = np.frombuffer(frames.tobytes(), dtype=np.uint8).reshape(
        len(frames), frames.dtype.itemsize)
    raw_combined[len(frames):] = additions.view(np.uint8).reshape(len(additions), frames.dtype.itemsize)
    origins = np.concatenate((np.arange(len(frames), dtype=np.int64),
                              np.full(len(additions), -1, dtype=np.int64)))
    # Original rows precede additions before stable sorting, including all ties.
    order = np.argsort(combined["timestamp"], kind="stable")
    augmented = np.empty(len(combined), dtype=frames.dtype)
    augmented.view(np.uint8).reshape(len(augmented), frames.dtype.itemsize)[:] = raw_combined[order]
    origins = origins[order]
    synthetic = origins == -1
    predecessor = np.zeros(len(augmented), dtype=np.bool_)
    last_by_id: dict[int, bool] = {}
    previous_stamp = None
    for index, row in enumerate(augmented):
        stamp = float(row["timestamp"])
        if previous_stamp is not None and stamp - previous_stamp > SOURCE_GAP_S:
            last_by_id.clear()
        identity = int(row["can_id"])
        if not synthetic[index] and identity == target:
            predecessor[index] = last_by_id.get(identity, False)
        last_by_id[identity] = bool(synthetic[index])
        previous_stamp = stamp
    duration = end - onset
    metadata = {"status": "applied", "mechanism": "insertion", "target_id": target,
                "reference_s": reference, "rate_multiplier": multiplier,
                "period_s": period, "nominal_rate_hz": 1.0 / period,
                "realized_rate_hz": len(additions) / duration,
                "onset_s": onset, "end_s": end, "duration_s": duration,
                "added_count": len(additions), "changed_count": 0,
                "timestamp_ties_with_original": int(np.isin(
                    additions["timestamp"], frames["timestamp"]).sum()),
                "affected_original_successors": int(predecessor.sum()),
                "source_gap_s": SOURCE_GAP_S}
    return {"frames": augmented, "origins": origins, "synthetic": synthetic,
            "predecessor_injected": predecessor, "metadata": metadata}


def mutate_payload(frames: np.ndarray, target_id: int,
                   event: Mapping[str, Any]) -> dict[str, Any]:
    """Flip one real payload bit, preserving every other byte and row identity."""
    frames, stamps = _frames(frames, payload=True)
    target = _identity(target_id)
    elapsed = _elapsed(stamps)
    status, onset, end = _event(event, elapsed)
    if status != "planned":
        return _unchanged(frames, "payload", target, "event_unavailable")
    if _overlapping_gap(elapsed, onset, end, SOURCE_GAP_S):
        return _unchanged(frames, "payload", target, "source_gap_overlaps_event")
    if not np.any(frames["can_id"] == target):
        return _unchanged(frames, "payload", target, "target_absent")
    copied = _raw_copy(frames)
    changed = ((frames["can_id"] == target) & (elapsed >= onset)
               & (elapsed < end) & (frames["dlc"] > 0))
    copied["payload"][changed, 0] ^= np.uint8(0x80)
    return {"frames": copied, "origins": np.arange(len(frames), dtype=np.int64),
            "synthetic": changed, "predecessor_injected": np.zeros(len(frames), dtype=np.bool_),
            "metadata": {"status": "applied", "mechanism": "payload", "target_id": target,
                         "onset_s": onset, "end_s": end, "duration_s": end - onset,
                         "added_count": 0, "changed_count": int(changed.sum()),
                         "payload_byte": 0, "xor_mask": 0x80}}


def paired_bounds(origins: np.ndarray, window_size: int = 64,
                  hop_size: int = 32) -> np.ndarray:
    """Return complete windows anchored on original rows, as four int64 bounds.

    Rows are original_start, original_end (exclusive), augmented_start, and
    augmented_end (exclusive). Additions outside the two original anchors are
    excluded, including additions tied after the last original anchor.
    """
    window = _integer(window_size, "window_size", minimum=1)
    hop = _integer(hop_size, "hop_size", minimum=1)
    values = np.asarray(origins)
    if (values.ndim != 1 or not np.issubdtype(values.dtype, np.integer)
            or np.issubdtype(values.dtype, np.bool_) or np.any(values < -1)):
        raise ValueError("origins must be a one-dimensional integer array containing -1 or original rows")
    if len(values) and np.any(values > np.iinfo(np.int64).max):
        raise ValueError("origins exceed int64 range")
    values = values.astype(np.int64, copy=False)
    positions = np.flatnonzero(values >= 0)
    if not np.array_equal(values[positions], np.arange(len(positions), dtype=np.int64)):
        raise ValueError("original rows must be present exactly once in increasing order from zero")
    starts = np.arange(0, max(0, len(positions) - window + 1), hop, dtype=np.int64)
    if not len(starts):
        return np.empty((0, 4), dtype=np.int64)
    ends = starts + window
    return np.column_stack((starts, ends, positions[starts], positions[ends - 1] + 1)).astype(
        np.int64, copy=False)
