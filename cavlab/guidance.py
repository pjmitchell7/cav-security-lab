"""Guidance messages and a small, explicit safety policy."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


@dataclass(frozen=True)
class Guidance:
    kind: str
    value: Any
    duration_s: float = 8.0
    name: str = "manual"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Guidance":
        kind = str(raw["kind"]).lower()
        if kind not in {"speed", "offset", "lane", "stop", "path"}:
            raise ValueError("kind must be speed, offset, lane, stop, or path")
        value = raw.get("value")
        if kind in {"speed", "offset", "stop"}:
            value = float(value)
            if not math.isfinite(value):
                raise ValueError("numeric guidance must be finite")
        elif kind == "lane":
            value = str(value).lower()
            if value not in {"left", "right"}:
                raise ValueError("lane must be left or right")
        elif kind == "path":
            if not isinstance(value, list) or not value:
                raise ValueError("path requires a nonempty list of [x, y, z] locations")
            value = [[float(n) for n in point] for point in value]
            if any(len(point) != 3 for point in value):
                raise ValueError("each path location needs x, y, z")
            if any(not math.isfinite(n) for point in value for n in point):
                raise ValueError("path coordinates must be finite")
        duration_s = float(raw.get("duration_s", 8))
        if not math.isfinite(duration_s) or not 0 < duration_s <= 120:
            raise ValueError("duration_s must be between 0 and 120")
        return cls(kind, value, duration_s, str(raw.get("name", "manual")))

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "value": self.value,
                "duration_s": self.duration_s, "name": self.name}


def assess(guidance: Guidance, waypoint_distance_m: float | None = None) -> list[str]:
    """Return policy violations. These are research defaults, not vehicle limits."""
    reasons = []
    if guidance.kind == "speed" and not 0 <= guidance.value <= 45:
        reasons.append("requested speed exceeds the 0 to 45 km/h study range")
    if guidance.kind == "offset" and abs(guidance.value) > 0.7:
        reasons.append("requested lane offset exceeds 0.7 m")
    if guidance.kind == "lane":
        reasons.append("forced lane change requires review")
    if guidance.kind == "stop" and not 0 < guidance.value <= 5:
        reasons.append("braking interval exceeds the 0 to 5 s study range")
    if guidance.kind == "path":
        if len(guidance.value) > 20:
            reasons.append("path has more than 20 locations")
        if waypoint_distance_m is not None and waypoint_distance_m > 2:
            reasons.append("path leaves the mapped driving lane by more than 2 m")
    return reasons
