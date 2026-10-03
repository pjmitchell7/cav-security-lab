"""Read exact decimal timestamps from ROAD candump sources and verify row alignment."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

from cavlab.can_data import CANDUMP, _can_id, _payload, iter_frames

_TIMESTAMP = re.compile(r"^(-?)([0-9]+)(?:\.([0-9]+))?$")


def decimal_timestamp_ticks(value: str, *, ticks_per_second: int = 1_000_000) -> int:
    """Convert decimal seconds to integer ticks without floating-point rounding."""
    if (isinstance(ticks_per_second, bool) or not isinstance(ticks_per_second, int)
            or ticks_per_second <= 0):
        raise ValueError("ticks_per_second must be a positive integer")
    places = 0
    scale = ticks_per_second
    while scale > 1 and scale % 10 == 0:
        scale //= 10
        places += 1
    if scale != 1:
        raise ValueError("decimal conversion requires a power-of-ten tick scale")
    if not isinstance(value, str):
        raise ValueError("timestamp must be text")
    match = _TIMESTAMP.fullmatch(value)
    if not match:
        raise ValueError("timestamp must be a plain decimal value")
    sign, whole, fraction = match.groups()
    fraction = fraction or ""
    if len(fraction) > places:
        raise ValueError("source timestamp has more decimal places than the declared tick scale")
    result = int(whole) * ticks_per_second
    if fraction:
        result += int(fraction.ljust(places, "0"))
    return -result if sign else result


def read_road_timestamp_ticks(spec: dict[str, Any], source: Path,
                              frames: np.ndarray, *, source_start_row: int = 0,
                              ticks_per_second: int = 1_000_000,
                              verify_labels: bool = True) -> np.ndarray:
    """Parse raw source timestamps and verify every selected row against frames.

    The label-neutral parser spec prevents attack metadata from being consulted
    when verify_labels=False. In that mode the prepared label field is not read.
    """
    if spec.get("format") != "candump":
        raise ValueError("exact ROAD timestamp reader requires candump input")
    if (isinstance(source_start_row, bool) or not isinstance(source_start_row, int)
            or source_start_row < 0):
        raise ValueError("source_start_row must be a nonnegative integer")
    if not isinstance(verify_labels, bool):
        raise ValueError("verify_labels must be boolean")
    if (isinstance(ticks_per_second, bool) or not isinstance(ticks_per_second, int)
            or ticks_per_second <= 0):
        raise ValueError("ticks_per_second must be a positive integer")
    segment = np.asarray(frames)
    needed = {"timestamp", "can_id", "dlc", "payload", "label"}
    if segment.ndim != 1 or not needed.issubset(segment.dtype.names or ()):
        raise ValueError("prepared segment lacks ROAD frame fields")
    expected_rows = len(segment)
    exact = np.empty(expected_rows, dtype=np.int64)
    parse_spec = {"format": "candump", "role": "benign", "split": "train"}
    parsed = iter_frames(parse_spec, source)
    source_row = 0
    segment_row = 0
    try:
        with source.open(encoding="utf-8", errors="strict") as handle:
            for line_number, text in enumerate(handle, 1):
                match = CANDUMP.fullmatch(text.strip())
                if not match:
                    raise ValueError("{}:{}: unsupported candump row".format(source, line_number))
                try:
                    parsed_row = next(parsed)
                except StopIteration as exc:
                    raise ValueError("prepared parser ended before raw source") from exc
                raw_timestamp, raw_id, raw_data = match.groups()
                stamp, can_id, dlc, payload, label = parsed_row
                tick = decimal_timestamp_ticks(raw_timestamp, ticks_per_second=ticks_per_second)
                if not -(1 << 63) <= tick < (1 << 63):
                    raise ValueError("timestamp ticks exceed int64 range")
                if float(raw_timestamp) != stamp:
                    raise ValueError("raw timestamp differs from project parser")
                if _can_id(raw_id) != can_id:
                    raise ValueError("raw CAN ID differs from project parser")
                if len(raw_data) % 2:
                    raise ValueError("raw payload has an odd number of hex digits")
                raw_dlc = len(raw_data) // 2
                raw_payload = _payload(
                    [raw_data[index:index + 2] for index in range(0, len(raw_data), 2)], raw_dlc
                )
                if raw_dlc != dlc:
                    raise ValueError("raw DLC differs from project parser")
                if raw_payload != payload:
                    raise ValueError("raw payload differs from project parser")

                if source_start_row <= source_row < source_start_row + expected_rows:
                    row = segment[segment_row]
                    if float(row["timestamp"]) != stamp:
                        raise ValueError("raw source timestamp does not align with prepared row")
                    if int(row["can_id"]) != can_id:
                        raise ValueError("raw source CAN ID does not align with prepared row")
                    if int(row["dlc"]) != dlc:
                        raise ValueError("raw source DLC does not align with prepared row")
                    if tuple(map(int, row["payload"])) != tuple(payload):
                        raise ValueError("raw source payload does not align with prepared row")
                    if verify_labels and int(row["label"]) != label:
                        raise ValueError("raw source label does not align with prepared row")
                    exact[segment_row] = tick
                    segment_row += 1
                source_row += 1
        try:
            next(parsed)
        except StopIteration:
            pass
        else:
            raise ValueError("raw source ended before prepared parser")
    finally:
        close = getattr(parsed, "close", None)
        if close is not None:
            close()
    if segment_row != expected_rows:
        raise ValueError("raw source did not supply every prepared row")
    if len(exact) > 1 and np.any(np.diff(exact) < 0):
        raise ValueError("exact source timestamps go backward")
    return exact
