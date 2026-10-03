"""Pure, label-blind payload invariant fitting and capture scoring.

Each supplied array is a separate capture. The caller supplies only benign
fitting captures; this module does not inspect labels or derived timing fields.
For each (CAN ID, DLC), bits constant across every fitting row are learned.
Only active DLC bytes contribute. Changes confined to varying bits therefore
remain undetected by design. Scores describe invariant violations, not a
calibrated attack decision. Coverage flags describe why a score is unavailable.

Capture validation and grouping use bounded chunks. Fitting retains only small
group accumulators, while scoring necessarily returns one compact row per
frame. No files, capture discovery, threshold fitting, or truth joins occur here.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np


SCHEMA_VERSION = 1
DEFAULT_MINIMUM_FRAMES = 100
DEFAULT_CHUNK_SIZE = 262144
DEFAULT_WINDOW_SIZE = 64
DEFAULT_HOP_SIZE = 32
MAX_SOURCE_GAP_S = 1.0
MAX_CAN_ID = 0x1FFFFFFF
MAX_FRAME_COUNT = int(np.iinfo(np.uint32).max)

FLAG_ELIGIBLE = 1
FLAG_EXCLUDED_ID = 2
FLAG_UNKNOWN_ID = 4
FLAG_UNSEEN_ID_DLC = 8
FLAG_LOW_SUPPORT = 16
FLAG_NO_ACTIVE_PAYLOAD = 32
FLAG_NO_INVARIANTS = 64

FRAME_SCORE_DTYPE = np.dtype([
    ("frame_index", "<u4"),
    ("can_id", "<u4"),
    ("dlc", "u1"),
    ("score", "<f8"),
    ("flags", "u1"),
    ("stable_bit_count", "<u2"),
    ("violating_bit_count", "<u2"),
    ("violated_mask", "u1", (8,)),
], align=False)

_REASONS = (
    ("excluded_id", FLAG_EXCLUDED_ID),
    ("unknown_id", FLAG_UNKNOWN_ID),
    ("unseen_id_dlc", FLAG_UNSEEN_ID_DLC),
    ("low_support", FLAG_LOW_SUPPORT),
    ("no_active_payload", FLAG_NO_ACTIVE_PAYLOAD),
    ("no_invariants", FLAG_NO_INVARIANTS),
)
_POPCOUNT = np.asarray([value.bit_count() for value in range(256)], dtype=np.uint8)
_PROFILE_KEYS = {"schema_version", "minimum_frames", "max_source_gap_s", "excluded_ids", "groups"}
_GROUP_KEYS = {"fit_frame_count", "capture_count", "stable_mask", "stable_value",
               "stable_bit_count", "supported"}


def _positive_int(value: Any, name: str) -> int:
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer)) or value <= 0):
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _capture_array(capture: Any) -> np.ndarray:
    if (not isinstance(capture, np.ndarray) or capture.ndim != 1
            or not {"timestamp", "can_id", "dlc", "payload"}.issubset(capture.dtype.names or ())):
        raise ValueError("capture must be a one-dimensional structured NumPy array with "
                         "timestamp, can_id, dlc, and payload")
    if len(capture) > MAX_FRAME_COUNT:
        raise ValueError("capture is too long for compact uint32 frame indexes")
    timestamp_type = capture.dtype.fields["timestamp"][0]
    id_type = capture.dtype.fields["can_id"][0]
    dlc_type = capture.dtype.fields["dlc"][0]
    payload_type = capture.dtype.fields["payload"][0]
    if timestamp_type.kind not in "iuf" or timestamp_type.subdtype is not None:
        raise ValueError("timestamp must be a scalar numeric field")
    if id_type.kind not in "iu" or id_type.subdtype is not None:
        raise ValueError("can_id must be a scalar integer field")
    if dlc_type.kind not in "iu" or dlc_type.subdtype is not None:
        raise ValueError("dlc must be a scalar integer field")
    if payload_type.subdtype != (np.dtype("u1"), (8,)):
        raise ValueError("payload must contain exactly eight uint8 bytes per frame")
    return capture


def _capture_sequence(captures: Any) -> Iterable[np.ndarray]:
    if isinstance(captures, np.ndarray):
        return (captures,)
    try:
        return iter(captures)
    except TypeError as exc:
        raise ValueError("captures must be a capture array or iterable of capture arrays") from exc


def _validated_chunks(frames: np.ndarray, chunk_size: int):
    previous_timestamp = None
    for start in range(0, len(frames), chunk_size):
        end = min(start + chunk_size, len(frames))
        chunk = frames[start:end]
        timestamps = chunk["timestamp"]
        ids = chunk["can_id"]
        dlcs = chunk["dlc"]
        # Keep native comparisons: coercing large integer timestamps to floats
        # first could conceal an actual decrease through rounding.
        if not np.isfinite(timestamps).all():
            raise ValueError("capture timestamps must be finite")
        if (previous_timestamp is not None and timestamps[0] < previous_timestamp
                or np.any(timestamps[1:] < timestamps[:-1])):
            raise ValueError("capture timestamps must be nondecreasing")
        with np.errstate(over="ignore", invalid="ignore"):
            finite_seconds = np.asarray(timestamps, dtype=np.float64)
        if not np.isfinite(finite_seconds).all():
            raise ValueError("capture timestamps must be representable as finite float64 seconds")
        if np.any(ids < 0) or np.any(ids > MAX_CAN_ID):
            raise ValueError("CAN IDs must be between 0 and 0x1FFFFFFF")
        if np.any(dlcs < 0) or np.any(dlcs > 8):
            raise ValueError("DLC must be between zero and eight")
        previous_timestamp = timestamps[-1]
        yield start, end, chunk


def _group_chunks(chunk: np.ndarray):
    codes = chunk["can_id"].astype(np.uint64, copy=False) * 9 + chunk["dlc"]
    order = np.argsort(codes, kind="stable")
    sorted_codes = codes[order]
    boundaries = np.flatnonzero(np.r_[True, sorted_codes[1:] != sorted_codes[:-1], True])
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        code = int(sorted_codes[start])
        yield code // 9, code % 9, order[start:end]


def _validated_exclusions(excluded_ids: Any, *, from_profile: bool = False) -> dict[int, str]:
    if not isinstance(excluded_ids, Mapping):
        raise ValueError("excluded_ids must map CAN IDs to nonempty reasons")
    result = {}
    for raw_id, reason in excluded_ids.items():
        if from_profile:
            can_id = _decimal_key(raw_id, "excluded ID")
        else:
            if (isinstance(raw_id, (bool, np.bool_))
                    or not isinstance(raw_id, (int, np.integer))):
                raise ValueError("excluded CAN IDs must be integers")
            can_id = int(raw_id)
        if not 0 <= can_id <= MAX_CAN_ID or not isinstance(reason, str) or not reason.strip():
            raise ValueError("excluded ID needs a valid CAN ID and nonempty reason")
        if from_profile and reason != reason.strip():
            raise ValueError("profile exclusion reasons must be trimmed nonempty strings")
        result[can_id] = reason.strip()
    return result


def fit_payload_profile(captures: Iterable[Any], *, minimum_frames: int = DEFAULT_MINIMUM_FRAMES,
                        excluded_ids: Mapping[int, str] | None = None,
                        chunk_size: int = DEFAULT_CHUNK_SIZE) -> dict[str, Any]:
    """Fit invariant bits across all caller-supplied benign fitting rows.

    Every supplied array is a capture; a group contributes at most one to its
    capture_count per array, even across many chunks. Excluded IDs retain their
    observed inventory counts but receive no learned masks. The returned strict
    version-one profile is JSON safe, deterministic, and independent of labels.
    """
    minimum_frames = _positive_int(minimum_frames, "minimum_frames")
    chunk_size = _positive_int(chunk_size, "chunk_size")
    excluded = _validated_exclusions({} if excluded_ids is None else excluded_ids)
    aggregates = {}
    for raw_capture in _capture_sequence(captures):
        frames = _capture_array(raw_capture)
        seen_groups = set()
        for _start, _end, chunk in _validated_chunks(frames, chunk_size):
            for can_id, dlc, indices in _group_chunks(chunk):
                key = (can_id, dlc)
                if key not in aggregates:
                    aggregates[key] = {"count": 0, "captures": 0, "and": None, "or": None}
                row = aggregates[key]
                row["count"] += len(indices)
                if key not in seen_groups:
                    row["captures"] += 1
                    seen_groups.add(key)
                if dlc == 0 or can_id in excluded:
                    continue
                active = chunk["payload"][indices, :dlc]
                bit_and = np.bitwise_and.reduce(active, axis=0)
                bit_or = np.bitwise_or.reduce(active, axis=0)
                if row["and"] is None:
                    row["and"], row["or"] = bit_and, bit_or
                else:
                    row["and"] &= bit_and
                    row["or"] |= bit_or

    groups = {}
    for (can_id, dlc), row in sorted(aggregates.items()):
        mask = np.zeros(8, dtype=np.uint8)
        value = np.zeros(8, dtype=np.uint8)
        if dlc > 0 and can_id not in excluded:
            mask[:dlc] = np.bitwise_not(np.bitwise_xor(row["or"], row["and"]))
            value[:dlc] = row["and"] & mask[:dlc]
        stable_count = int(_POPCOUNT[mask].sum())
        groups[f"{can_id}:{dlc}"] = {
            "fit_frame_count": int(row["count"]),
            "capture_count": int(row["captures"]),
            "stable_mask": mask.tolist(),
            "stable_value": value.tolist(),
            "stable_bit_count": stable_count,
            "supported": bool(row["count"] >= minimum_frames and dlc > 0 and stable_count > 0),
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "minimum_frames": minimum_frames,
        "max_source_gap_s": MAX_SOURCE_GAP_S,
        "excluded_ids": {str(key): excluded[key] for key in sorted(excluded)},
        "groups": groups,
    }


def _decimal_key(raw_key: Any, name: str) -> int:
    if not isinstance(raw_key, str):
        raise ValueError(f"profile {name} keys must be canonical decimal strings")
    try:
        value = int(raw_key, 10)
    except ValueError as exc:
        raise ValueError(f"profile {name} keys must be canonical decimal strings") from exc
    if str(value) != raw_key:
        raise ValueError(f"profile {name} keys must be canonical decimal strings")
    return value


def _profile_integer(value: Any, name: str, minimum: int, maximum: int | None = None) -> int:
    # Exact JSON scalar types prevent bool-as-int and silent string coercions.
    if type(value) is not int or value < minimum or maximum is not None and value > maximum:
        raise ValueError(f"profile {name} must be an integer in its allowed range")
    return value


def _byte_list(value: Any, name: str) -> np.ndarray:
    if not isinstance(value, list) or len(value) != 8:
        raise ValueError(f"profile {name} must be a list of eight uint8 integers")
    for byte in value:
        _profile_integer(byte, name, 0, 255)
    return np.asarray(value, dtype=np.uint8)


def _validated_profile(profile: Any):
    if not isinstance(profile, Mapping) or set(profile) != _PROFILE_KEYS:
        raise ValueError("profile fields differ from the payload invariant schema")
    if type(profile["schema_version"]) is not int or profile["schema_version"] != SCHEMA_VERSION:
        raise ValueError("profile has an unsupported schema_version")
    minimum = _profile_integer(profile["minimum_frames"], "minimum_frames", 1)
    source_gap = profile["max_source_gap_s"]
    if type(source_gap) not in (int, float) or source_gap != MAX_SOURCE_GAP_S:
        raise ValueError("profile max_source_gap_s must equal the fixed 1.0 second contract")
    excluded = _validated_exclusions(profile["excluded_ids"], from_profile=True)
    if not isinstance(profile["groups"], Mapping):
        raise ValueError("profile groups must be a mapping")
    groups = {}
    for raw_key, row in profile["groups"].items():
        if not isinstance(raw_key, str) or raw_key.count(":") != 1:
            raise ValueError("profile group keys must have canonical decimal ID:DLC form")
        id_text, dlc_text = raw_key.split(":")
        can_id = _decimal_key(id_text, "group ID")
        dlc = _decimal_key(dlc_text, "group DLC")
        if not 0 <= can_id <= MAX_CAN_ID or not 0 <= dlc <= 8:
            raise ValueError("profile contains an invalid CAN ID or DLC")
        if not isinstance(row, Mapping) or set(row) != _GROUP_KEYS:
            raise ValueError("profile group fields differ from the payload invariant schema")
        count = _profile_integer(row["fit_frame_count"], "fit_frame_count", 1)
        captures = _profile_integer(row["capture_count"], "capture_count", 1, count)
        mask = _byte_list(row["stable_mask"], "stable_mask")
        value = _byte_list(row["stable_value"], "stable_value")
        stable_count = _profile_integer(row["stable_bit_count"], "stable_bit_count", 0, 64)
        if np.any(mask[dlc:]) or np.any(value[dlc:]):
            raise ValueError("profile padding bytes must have zero mask and value")
        if np.any(value & np.bitwise_not(mask)):
            raise ValueError("profile stable_value contains bits outside stable_mask")
        if stable_count != int(_POPCOUNT[mask].sum()):
            raise ValueError("profile stable_bit_count disagrees with stable_mask")
        if can_id in excluded and (stable_count or np.any(value)):
            raise ValueError("excluded profile IDs cannot contain learned invariants")
        expected_support = count >= minimum and dlc > 0 and stable_count > 0
        if type(row["supported"]) is not bool or row["supported"] != expected_support:
            raise ValueError("profile supported disagrees with count, DLC, and invariant count")
        groups[(can_id, dlc)] = {
            "fit_frame_count": count, "capture_count": captures,
            "stable_mask": mask, "stable_value": value,
            "stable_bit_count": stable_count, "supported": expected_support,
        }
    return minimum, excluded, groups


def score_payload_capture(frames: Any, profile: Mapping[str, Any], *,
                          window_size: int = DEFAULT_WINDOW_SIZE,
                          hop_size: int = DEFAULT_HOP_SIZE) -> dict[str, Any]:
    """Score a capture without reading labels or using predecessor state.

    Eligible frame scores are the fraction of learned stable bits violated.
    Unavailable scores are NaN with explicit coverage flags. Existing groups may
    combine low_support with no_active_payload or no_invariants. DLC-zero groups
    use no_active_payload alone for their empty mask. Unknown IDs and known IDs
    with unseen DLCs do not inherit masks and are not negative examples.

    Windows are complete only; start_frame is inclusive and end_frame exclusive.
    Their score is the eligible-frame maximum, or None when none are eligible.
    Every CAN ID tied at the maximum is listed in increasing numeric order.
    Consecutive source-bus gaps greater than the fixed 1.0 second limit inside
    a window are reported separately and make fully_covered false. Gaps do not
    reset or alter payload scores and do not suppress a finite window maximum.
    Profile/schema errors raise ValueError, separate from frame coverage flags.
    """
    window_size = _positive_int(window_size, "window_size")
    hop_size = _positive_int(hop_size, "hop_size")
    if hop_size > window_size:
        raise ValueError("hop_size cannot exceed window_size")
    minimum, excluded, groups = _validated_profile(profile)
    capture = _capture_array(frames)
    count = len(capture)
    frame_scores = np.zeros(count, dtype=FRAME_SCORE_DTYPE)
    frame_scores["score"] = np.nan
    known_ids = {can_id for can_id, _dlc in groups}

    for start, end, chunk in _validated_chunks(capture, DEFAULT_CHUNK_SIZE):
        output = frame_scores[start:end]
        output["frame_index"] = np.arange(start, end, dtype=np.uint32)
        output["can_id"] = chunk["can_id"]
        output["dlc"] = chunk["dlc"]
        for can_id, dlc, indices in _group_chunks(chunk):
            row = groups.get((can_id, dlc))
            if can_id in excluded:
                flags = FLAG_EXCLUDED_ID
            elif can_id not in known_ids:
                flags = FLAG_UNKNOWN_ID
            elif row is None:
                flags = FLAG_UNSEEN_ID_DLC
            else:
                output["stable_bit_count"][indices] = row["stable_bit_count"]
                flags = 0
                if row["fit_frame_count"] < minimum:
                    flags |= FLAG_LOW_SUPPORT
                if dlc == 0:
                    flags |= FLAG_NO_ACTIVE_PAYLOAD
                elif row["stable_bit_count"] == 0:
                    flags |= FLAG_NO_INVARIANTS
                if row["supported"]:
                    flags = FLAG_ELIGIBLE
                    violated = ((chunk["payload"][indices] ^ row["stable_value"])
                                & row["stable_mask"])
                    violations = _POPCOUNT[violated].sum(axis=1, dtype=np.uint16)
                    output["violated_mask"][indices] = violated
                    output["violating_bit_count"][indices] = violations
                    output["score"][indices] = violations / row["stable_bit_count"]
            output["flags"][indices] = flags

    windows = []
    for start in range(0, count - window_size + 1, hop_size):
        end = start + window_size
        local = frame_scores[start:end]
        eligible = (local["flags"] & FLAG_ELIGIBLE) != 0
        eligible_count = int(np.count_nonzero(eligible))
        if eligible_count:
            score = float(np.max(local["score"][eligible]))
            max_ids = np.unique(local["can_id"][eligible & (local["score"] == score)]).tolist()
        else:
            score, max_ids = None, []
        timestamps = capture["timestamp"][start:end]
        if timestamps.dtype.kind in "iu":
            # Python integer subtraction preserves source gaps even near the
            # limits where signed subtraction overflows or floats round ties.
            source_gap_count = sum(int(right) - int(left) > MAX_SOURCE_GAP_S
                                   for left, right in zip(timestamps[:-1], timestamps[1:]))
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                source_gap_count = int(np.count_nonzero(np.diff(timestamps) > MAX_SOURCE_GAP_S))
        windows.append({
            "start_frame": start,
            "end_frame": end,
            "start_s": float(capture["timestamp"][start]),
            "end_s": float(capture["timestamp"][end - 1]),
            "score": score,
            "max_ids": max_ids,
            "eligible_arrival_count": eligible_count,
            "unavailable_count": window_size - eligible_count,
            "source_gap_count": source_gap_count,
            "crosses_source_gap": bool(source_gap_count),
            "fully_covered": bool(eligible_count == window_size and source_gap_count == 0),
            "reason_counts": {name: int(np.count_nonzero(local["flags"] & bit))
                              for name, bit in _REASONS},
        })
    return {"frame_scores": frame_scores, "windows": windows}
