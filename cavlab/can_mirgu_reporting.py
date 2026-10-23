"""Pure, label-aware reporting for already scored CAN-MIRGU fixtures.

These helpers never fit a detector, read captures, or alter score decisions.
Labels are used only for confusion counts and crossing attribution. Window
indexes are inclusive at the start and exclusive at the end.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import numpy as np

from cavlab.can_timing_baseline import FLAG_ELIGIBLE, MAX_CAN_ID


def _vector(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array")
    return array


def _mask(value: Any, name: str) -> np.ndarray:
    array = _vector(value, name)
    if not len(array):
        return array.astype(bool)
    if not np.issubdtype(array.dtype, np.bool_):
        raise ValueError(f"{name} must contain booleans")
    return array


def _numbers(value: Any, name: str) -> np.ndarray:
    array = _vector(value, name)
    if not (np.issubdtype(array.dtype, np.integer)
            or np.issubdtype(array.dtype, np.floating)):
        raise ValueError(f"{name} must contain numeric values")
    return array


def _integers(value: Any, name: str) -> np.ndarray:
    array = _vector(value, name)
    if not len(array):
        return array.astype(np.int64)
    if (not np.issubdtype(array.dtype, np.integer)
            or np.issubdtype(array.dtype, np.bool_)):
        raise ValueError(f"{name} must contain integer values")
    if len(array) and (np.any(array < np.iinfo(np.int64).min)
                       or np.any(array > np.iinfo(np.int64).max)):
        raise ValueError(f"{name} values must fit int64")
    return array.astype(np.int64, copy=False)


def _labels(value: Any) -> np.ndarray:
    array = _vector(value, "labels")
    if not (np.issubdtype(array.dtype, np.bool_)
            or np.issubdtype(array.dtype, np.integer)
            or np.issubdtype(array.dtype, np.floating)):
        raise ValueError("labels must contain binary numeric values")
    if np.any((array != 0) & (array != 1)):
        raise ValueError("labels must contain only 0 or 1")
    return array.astype(bool, copy=False)


def _same_length(*arrays: np.ndarray) -> None:
    if len({len(array) for array in arrays}) > 1:
        raise ValueError("inputs must be row-aligned arrays of equal length")


def condition_coverage(condition: str, per_id_full: Any, crosses_gap: Any,
                       scores: Any) -> np.ndarray:
    """Return finite, non-gap full coverage for the requested condition.

    Density needs a usable scalar span, whereas per-ID timing also needs every
    arrival to be eligible. The returned mask belongs to this condition only.
    """
    if not isinstance(condition, str) or condition not in {"per_id_timing", "whole_bus_density"}:
        raise ValueError("unknown scoring condition")
    full = _mask(per_id_full, "per_id_full")
    gap = _mask(crosses_gap, "crosses_gap")
    values = _numbers(scores, "scores")
    _same_length(full, gap, values)
    eligible = full if condition == "per_id_timing" else np.ones(len(full), dtype=bool)
    return np.isfinite(values) & ~gap & eligible


def _event_tick(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer tick")
    tick = int(value)
    if not np.iinfo(np.int64).min <= tick <= np.iinfo(np.int64).max:
        raise ValueError(f"{name} must fit int64")
    return tick


def interval_context(start_ticks: Any, end_ticks: Any,
                     events: Any) -> np.ndarray:
    """Mark windows whose closed time support overlaps any expanded event.

    An event can fall between two observed frames. Prefix maxima of event ends
    avoid materializing a windows-by-events matrix.
    """
    starts = _integers(start_ticks, "start_ticks")
    ends = _integers(end_ticks, "end_ticks")
    _same_length(starts, ends)
    if np.any(starts > ends):
        raise ValueError("window end tick precedes its start tick")
    event_starts = []
    event_ends = []
    for event in events:
        if not isinstance(event, Mapping) or not {"start_tick", "end_tick"}.issubset(event):
            raise ValueError("events must contain start_tick and end_tick")
        start = _event_tick(event["start_tick"], "event start_tick")
        end = _event_tick(event["end_tick"], "event end_tick")
        if start > end:
            raise ValueError("event end tick precedes its start tick")
        event_starts.append(start)
        event_ends.append(end)
    if not event_starts:
        return np.zeros(len(starts), dtype=bool)
    order = np.argsort(np.asarray(event_starts, dtype=np.int64), kind="stable")
    ordered_starts = np.asarray(event_starts, dtype=np.int64)[order]
    latest_ends = np.maximum.accumulate(np.asarray(event_ends, dtype=np.int64)[order])
    last = np.searchsorted(ordered_starts, ends, side="right") - 1
    overlap = last >= 0
    overlap[overlap] = latest_ends[last[overlap]] >= starts[overlap]
    return overlap


def constant_control_metrics(labels: Any, *, always_positive: bool) -> dict[str, Any]:
    """Decide every supplied complete window, regardless of detector coverage."""
    if not isinstance(always_positive, (bool, np.bool_)):
        raise ValueError("always_positive must be a boolean")
    positive = _labels(labels)
    count = len(positive)
    positives = int(np.count_nonzero(positive))
    negatives = count - positives
    tp = positives if always_positive else 0
    fp = negatives if always_positive else 0
    fn = positives - tp
    tn = negatives - fp
    return {
        "windows": count,
        "positive_windows": positives,
        "negative_windows": negatives,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall_unconditional": tp / positives if positives else None,
        "fpr": fp / negatives if negatives else None,
        "finite_score_windows": count,
        "unavailable_windows": 0,
        "availability": "control_defined",
    }


def _id_counts_json(ids: np.ndarray) -> str:
    unique, counts = np.unique(ids, return_counts=True)
    return json.dumps({str(int(can_id)): int(count)
                       for can_id, count in zip(unique, counts)}, separators=(",", ":"))


def crossing_evidence(frame_scores: Any, labels: Any, starts: Any, ends: Any,
                      cutoff: Any, population: str) -> dict[str, Any]:
    """Attribute existing eligible threshold crossings within original rows.

    Total ID counts include the entire capture, including trailing frames.
    Window evidence uses only its [start, end) rows. Suspension exports total
    crossings but no label-based injection attribution.
    """
    if not isinstance(population, str) or population not in {"benign", "real", "masquerade", "suspension"}:
        raise ValueError("unknown reporting population")
    if isinstance(cutoff, (bool, np.bool_)):
        raise ValueError("cutoff must be a finite numeric value")
    try:
        threshold = float(cutoff)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("cutoff must be a finite numeric value") from exc
    if not np.isfinite(threshold):
        raise ValueError("cutoff must be a finite numeric value")
    records = _vector(frame_scores, "frame_scores")
    if not {"score", "flags", "can_id"}.issubset(records.dtype.names or ()):
        raise ValueError("frame_scores requires score, flags, and can_id fields")
    values = _numbers(records["score"], "frame scores")
    flags = _integers(records["flags"], "frame flags")
    ids = _integers(records["can_id"], "frame CAN IDs")
    if np.any(flags < 0):
        raise ValueError("frame flags must be nonnegative")
    if np.any((ids < 0) | (ids > MAX_CAN_ID)):
        raise ValueError("frame CAN IDs are outside the CAN identifier range")
    positive = _labels(labels)
    _same_length(records, positive)
    first = _integers(starts, "starts")
    after = _integers(ends, "ends")
    _same_length(first, after)
    if np.any((first < 0) | (after <= first) | (after > len(records))):
        raise ValueError("window indexes must satisfy 0 <= start < end <= frame count")

    raised = ((flags & FLAG_ELIGIBLE) != 0) & np.isfinite(values) & (values > threshold)
    result = {
        "status": "not_applicable_suspension" if population == "suspension" else "available",
        "crossing_frame_count": int(np.count_nonzero(raised)),
        "crossing_frame_ids_json": _id_counts_json(ids[raised]),
        "positive_crossing_windows": None,
        "background_crossing_windows": None,
        "positive_only_crossing_window_count": None,
        "background_only_crossing_window_count": None,
        "mixed_crossing_window_count": None,
        "positive_crossing_frame_count": None,
        "background_crossing_frame_count": None,
        "positive_crossing_frame_ids_json": None,
        "background_crossing_frame_ids_json": None,
    }
    if population == "suspension":
        return result

    positive_raised = raised & positive
    background_raised = raised & ~positive
    positive_prefix = np.r_[0, np.cumsum(positive_raised, dtype=np.int64)]
    background_prefix = np.r_[0, np.cumsum(background_raised, dtype=np.int64)]
    positive_windows = (positive_prefix[after] - positive_prefix[first]) > 0
    background_windows = (background_prefix[after] - background_prefix[first]) > 0
    result.update({
        "positive_crossing_windows": positive_windows,
        "background_crossing_windows": background_windows,
        "positive_only_crossing_window_count": int(np.count_nonzero(positive_windows & ~background_windows)),
        "background_only_crossing_window_count": int(np.count_nonzero(background_windows & ~positive_windows)),
        "mixed_crossing_window_count": int(np.count_nonzero(positive_windows & background_windows)),
        "positive_crossing_frame_count": int(np.count_nonzero(positive_raised)),
        "background_crossing_frame_count": int(np.count_nonzero(background_raised)),
        "positive_crossing_frame_ids_json": _id_counts_json(ids[positive_raised]),
        "background_crossing_frame_ids_json": _id_counts_json(ids[background_raised]),
    })
    return result