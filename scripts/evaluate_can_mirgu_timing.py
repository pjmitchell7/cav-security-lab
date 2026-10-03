"""Run the frozen, exploratory CAN-MIRGU timing comparison.

The detector view contains only relative timestamp ticks and numeric CAN ID.
Labels and annotations serve input verification and reporting; they never
enter scoring or cutoff selection. Cutoffs are frozen before attack scoring.
Raw payload bytes are parsed for source validation and never retained.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
import ctypes
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cavlab.can_timing_baseline import (
    FLAG_ELIGIBLE, FLAG_FIRST_OBSERVATION, FLAG_TIMESTAMP_TIE,
    FLAG_UNSUPPORTED_ID, score_capture, fit_profile, calibrate_threshold,
)
from cavlab.can_mirgu_reporting import (
    condition_coverage, constant_control_metrics, crossing_evidence,
    interval_context as window_interval_context,
)
from cavlab.capture_inventory import parse_can_mirgu_metadata
from cavlab.road_timing_sources import decimal_timestamp_ticks
from scripts.audit_can_mirgu_label_alignment import METADATA_KEY_TO_FILE_STEM, all_interval_pairs

CONFIG_DEFAULT = Path("examples/can_mirgu_timing_v1.json")
FRAME_DTYPE = np.dtype([("timestamp", "<i8"), ("can_id", "<u4"), ("label", "u1")], align=False)
ROW = re.compile(
    rb"^\(([0-9]+\.[0-9]{6})\)\s+([A-Za-z0-9_.:-]+)\s+"
    rb"([0-9A-Fa-f]{1,8})#([0-9A-Fa-f]*)(?:\s+([01]))$"
)
TICKS = 1_000_000
WINDOW = 64
HOP = 32
GAP_TICKS = 1_000_000
QUANTILES = (0.99, 0.995, 0.999)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="raise")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def atomic_savez(path: Path, **arrays) -> None:
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if set(saved.files) != set(arrays):
                raise ValueError("saved score archive schema changed: " + str(path))
            for name, expected in arrays.items():
                expected = np.asarray(expected)
                value = saved[name]
                equal_nan = np.issubdtype(expected.dtype, np.floating)
                if (value.dtype != expected.dtype or value.shape != expected.shape
                        or not np.array_equal(value, expected, equal_nan=equal_nan)):
                    raise ValueError("saved score archive differs from recomputed evidence: " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def process_alive(pid: object) -> bool:
    try:
        value=int(pid)
        if value<=0:return False
        if os.name == "nt":
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_bool, ctypes.c_uint32]
            kernel.OpenProcess.restype = ctypes.c_void_p
            kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            kernel.WaitForSingleObject.restype = ctypes.c_uint32
            kernel.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel.CloseHandle.restype = ctypes.c_bool
            handle = kernel.OpenProcess(0x00100000, False, value)  # SYNCHRONIZE
            if not handle:
                return ctypes.get_last_error() == 5  # access denied means it exists
            try:
                return kernel.WaitForSingleObject(handle, 0) == 0x00000102  # WAIT_TIMEOUT
            finally:
                kernel.CloseHandle(handle)
        os.kill(value,0)
        return True
    except (TypeError,ValueError,ProcessLookupError,PermissionError,OSError):
        return False


def relative_path(value: str) -> Path:
    p = Path(value)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError("protocol input path must remain relative to repository")
    return ROOT / p


def source_records(config: dict) -> tuple[dict, dict, dict]:
    for rel, expected in config["input_sha256"].items():
        p = relative_path(rel)
        if not p.is_file() or sha256(p) != expected:
            raise ValueError("pinned input hash mismatch: " + rel)
    evidence_rel = "data/manifests/can-mirgu-protocol-evidence-20260930.json"
    evidence = read_json(relative_path(evidence_rel))
    manifest = read_json(relative_path("data/manifests/can-mirgu-author-drive-20260930.json"))
    structure = read_json(relative_path("runs/reports/can-mirgu-drive-intake-20260930/full-audit-v2.json"))
    labels = read_json(relative_path("runs/reports/can-mirgu-drive-intake-20260930/label-alignment-v2.json"))
    if structure.get("status") != "source_structure_complete" or labels.get("status") != "label_interval_review_complete":
        raise ValueError("completed pinned source audits are required")
    if labels["source_identity"]["structure_report_sha256"] != config["input_sha256"]["runs/reports/can-mirgu-drive-intake-20260930/full-audit-v2.json"]:
        raise ValueError("label alignment report references a different structure report")
    if len(config.get("captures", [])) != 48 or len({r["capture_id"] for r in config["captures"]}) != 48:
        raise ValueError("protocol must enumerate 48 unique captures")
    source_by_id = {r["capture_id"]: r for r in structure["captures"]}
    manifest_by_id = {r["capture_id"]: r for r in manifest["captures"]}
    ledger_path = relative_path("runs/reports/can-mirgu-drive-intake-20260930/acquisition-ledger.jsonl")
    ledger = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ledger_by_file = {r["drive_file_id"]: r for r in ledger}
    if len(ledger_by_file) != len(ledger):
        raise ValueError("duplicate acquisition ledger IDs")
    if set(source_by_id) != {r["capture_id"] for r in config["captures"]} or set(manifest_by_id) != set(source_by_id):
        raise ValueError("protocol/source inventory capture IDs differ")
    for row in config["captures"]:
        audit, listed = source_by_id[row["capture_id"]], manifest_by_id[row["capture_id"]]
        acquired = ledger_by_file.get(row["drive_file_id"])
        if acquired is None or acquired.get("status") != "acquired":
            raise ValueError("capture acquisition ledger is incomplete: " + row["capture_id"])
        for key in ("source_group", "sha256", "bytes", "frame_rows", "path"):
            expected_key = "path" if key == "path" else key
            if row.get(key) != audit.get(expected_key):
                raise ValueError("frozen capture contract differs from structural audit: " + row["capture_id"])
        if listed["drive_file_id"] != row["drive_file_id"] or listed["name"] != Path(row["path"]).name:
            raise ValueError("frozen capture contract differs from Drive manifest: " + row["capture_id"])
        for key, value in (("sha256", row["sha256"]), ("bytes", row["bytes"]), ("relative_path", row["path"])):
            if acquired.get(key) != value:
                raise ValueError("acquisition ledger differs from protocol: " + row["capture_id"])
    return manifest, structure, labels


def prepare_capture(row: dict, cache_dir: Path, *, reuse: bool) -> tuple[Path, dict]:
    source = relative_path(row["path"])
    target = cache_dir / (re.sub(r"[^A-Za-z0-9_.-]+", "_", row["capture_id"]) + ".npy")
    if target.exists():
        if not reuse:
            raise FileExistsError("prepared capture exists; pass --reuse-prepared only to reuse a hash-verified cache")
        frames = np.load(target, mmap_mode="r", allow_pickle=False)
        if (frames.dtype != FRAME_DTYPE or len(frames) != row["frame_rows"]
                or sha256(target) != row.get("prepared_sha256")):
            raise ValueError("prepared cache failed hash/schema verification: " + row["capture_id"])
        if sha256(source) != row["sha256"]:
            raise ValueError("raw source hash changed: " + row["capture_id"])
        return target, {"prepared_sha256": sha256(target), "source_sha256": row["sha256"],
                        "frames": len(frames), "timestamp_origin_tick": row["timestamp_origin_tick"], "reused": True}
    if not source.is_file() or source.stat().st_size != row["bytes"]:
        raise ValueError("missing source or byte-size mismatch: " + row["capture_id"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames = np.lib.format.open_memmap(target, mode="w+", dtype=FRAME_DTYPE, shape=(row["frame_rows"],))
    digest = hashlib.sha256()
    origin = None
    previous = None
    channel = None
    count = blanks = 0
    try:
        with source.open("rb", buffering=1024 * 1024) as f:
            for line_no, raw in enumerate(f, 1):
                digest.update(raw)
                stripped = raw.strip()
                if not stripped:
                    blanks += 1
                    continue
                match = ROW.fullmatch(stripped)
                if match is None:
                    raise ValueError(f"{row['capture_id']}:{line_no}: candump row or binary label differs from frozen schema")
                stamp_text, raw_channel, raw_id, payload, raw_label = match.groups()
                if channel is None:
                    channel = raw_channel.decode("ascii")
                elif raw_channel.decode("ascii") != channel:
                    raise ValueError("channel changed within capture: " + row["capture_id"])
                if len(payload) % 2 or len(payload) // 2 > 8:
                    raise ValueError("invalid CAN payload length: " + row["capture_id"])
                tick = decimal_timestamp_ticks(stamp_text.decode("ascii"), ticks_per_second=TICKS)
                if not -(1 << 63) <= tick < (1 << 63):
                    raise ValueError("timestamp tick is outside int64 range")
                if previous is not None and tick < previous:
                    raise ValueError("timestamp backstep detected: " + row["capture_id"])
                if origin is None:
                    origin = tick
                can_id = int(raw_id, 16)
                if not 0 <= can_id <= 0x1FFFFFFF:
                    raise ValueError("CAN identifier is out of range")
                if count >= len(frames):
                    raise ValueError("source has more frames than pinned row count")
                frames[count] = (tick - origin, can_id, int(raw_label))
                count += 1
                previous = tick
        frames.flush()
        frames = None
        if digest.hexdigest() != row["sha256"]:
            raise ValueError("source SHA-256 differs from the pinned acquisition: " + row["capture_id"])
        if count != row["frame_rows"] or target.stat().st_size < count * FRAME_DTYPE.itemsize:
            raise ValueError("prepared frame count or file size differs from contract: " + row["capture_id"])
        if channel != "can0":
            raise ValueError("source channel differs from audited can0 schema: " + row["capture_id"])
        return target, {"prepared_sha256": sha256(target), "source_sha256": digest.hexdigest(),
                        "frames": count, "blank_lines": blanks, "channel": channel,
                        "timestamp_origin_tick": origin, "reused": False}
    except Exception:
        frames = None
        target.unlink(missing_ok=True)
        raise


def tick_intervals(metadata_bytes: bytes) -> dict[str, dict]:
    document = parse_can_mirgu_metadata(metadata_bytes, allow_repair=True)["document"]
    result = {}
    for name, record in document:
        intervals, duplicates, malformed = all_interval_pairs(record)
        if malformed or not intervals:
            raise ValueError("invalid or missing metadata intervals: " + name)
        result[name] = {"intervals": intervals, "duplicates": duplicates}
    return result


def union_events(record_data: dict, origin_tick: int) -> list[dict]:
    def metadata_tick(value: object) -> int:
        scaled = Decimal(str(value)) * TICKS
        integral = scaled.to_integral_value()
        if abs(scaled - integral) > Decimal("0.000001"):
            raise ValueError("metadata timestamp is not representable at the source tick resolution")
        return int(integral)

    items = []
    occurrences = Counter()
    for field, start, end in record_data["intervals"]:
        occurrences[field] += 1
        start_ticks = metadata_tick(start)
        end_ticks = metadata_tick(end)
        if end_ticks < start_ticks:
            raise ValueError("metadata interval end precedes start")
        lo = start_ticks - origin_tick - 1
        hi = end_ticks - origin_tick + 1
        if hi < lo:
            raise ValueError("metadata interval end precedes start")
        items.append({"start_tick": lo, "end_tick": hi,
                      "onset_tick": start_ticks - origin_tick,
                      "fields": [field], "interval_occurrences": [{
                          "field": field, "occurrence_index": occurrences[field],
                          "original_start_tick": start_ticks - origin_tick,
                          "original_end_tick": end_ticks - origin_tick,
                      }]})
    items.sort(key=lambda x: (x["start_tick"], x["end_tick"], x["fields"]))
    merged = []
    for event in items:
        if merged and event["start_tick"] <= merged[-1]["end_tick"]:
            merged[-1]["end_tick"] = max(merged[-1]["end_tick"], event["end_tick"])
            merged[-1]["onset_tick"] = min(merged[-1]["onset_tick"], event["onset_tick"])
            merged[-1]["fields"].extend(event["fields"])
            merged[-1]["interval_occurrences"].extend(event["interval_occurrences"])
        else:
            merged.append(event.copy())
    return merged


def rate_profile(train_arrays: list[np.ndarray]) -> dict:
    spans = []
    for frames in train_arrays:
        ticks = frames["timestamp"]
        count = len(frames)
        starts = np.arange(0, count - WINDOW + 1, HOP, dtype=np.int64)
        ends = starts + WINDOW
        rel = (ticks - ticks[0]).astype(np.float64) / TICKS
        gap_before = np.r_[False, np.diff(rel) > 1.0]
        gap_prefix = np.r_[0, np.cumsum(gap_before, dtype=np.int64)]
        internal_gaps = gap_prefix[ends] - gap_prefix[starts + 1]
        no_gap = internal_gaps == 0
        if no_gap.any():
            spans.append(rel[ends[no_gap] - 1] - rel[starts[no_gap]])
    values = np.concatenate(spans) if spans else np.empty(0, dtype=np.float64)
    if len(values) < 100:
        return {"status": "insufficient_fit_support", "window_count": int(len(values)), "median_span_s": None}
    median = float(np.median(values))
    return {"status": "ok" if math.isfinite(median) and median > 0 else "unavailable_nonpositive_reference",
            "window_count": int(len(values)), "median_span_s": median if math.isfinite(median) else None}


def score_pair(frames: np.ndarray, profile: dict, rate: dict, *,
               perid_enabled: bool = True, rate_enabled: bool = True) -> dict:
    ticks = frames["timestamp"]
    perid = None
    if perid_enabled:
        view = frames[["timestamp", "can_id"]]
        perid = score_capture(view, profile, window_size=WINDOW, hop_size=HOP,
                              timing_ticks=ticks, ticks_per_second=TICKS)
        windows = perid["windows"]
        starts = np.asarray([r["start_frame"] for r in windows], dtype=np.int64)
        ends = np.asarray([r["end_frame"] for r in windows], dtype=np.int64)
    else:
        starts = np.arange(0, max(0, len(frames)-WINDOW+1), HOP, dtype=np.int64)
        ends = starts+WINDOW
        windows = []
    rel = (ticks - ticks[0]).astype(np.float64) / TICKS
    spans = rel[ends - 1] - rel[starts] if len(starts) else np.empty(0)
    gap_before = np.r_[False, np.diff(rel) > 1.0]
    gap_prefix = np.r_[0, np.cumsum(gap_before, dtype=np.int64)]
    gap_count = gap_prefix[ends] - gap_prefix[starts + 1]
    rate_scores = np.full(len(starts), np.nan, dtype=np.float64)
    if rate_enabled and rate.get("status") == "ok":
        ref = float(rate["median_span_s"])
        rate_scores = np.maximum(0.0, 1.0 - spans / ref)
    perid_scores = (np.asarray([np.nan if r["score"] is None else float(r["score"]) for r in windows])
                    if perid is not None else np.full(len(starts),np.nan,dtype=np.float64))
    full = (np.asarray([bool(r["fully_covered"]) for r in windows], dtype=bool)
            if perid is not None else np.zeros(len(starts), dtype=bool))
    return {"windows": windows, "perid": perid, "starts": starts, "ends": ends,
            "perid_scores": perid_scores, "rate_scores": rate_scores,
            "cross_gap": gap_count > 0, "fully_covered": full, "spans": spans}


def calibrate_conditions(config: dict, cached: dict[str, Path], capture_rows: dict[str, dict], *,
                         archive_dir: Path | None = None) -> tuple[dict, dict, dict]:
    fit_rows = [r for r in config["captures"] if r["partition"] == "fit"]
    cal_rows = [r for r in config["captures"] if r["partition"] == "calibration"]
    fit_arrays = [np.load(cached[r["capture_id"]], mmap_mode="r", allow_pickle=False) for r in fit_rows]
    if any(np.any(array["label"] != 0) for array in fit_arrays):
        raise ValueError("benign fit capture contains an attack label")
    views = [(a[["timestamp", "can_id"]], a["timestamp"]) for a in fit_arrays]
    baseline = config["baseline"]
    profile = fit_profile(views, minimum_intervals=int(baseline["minimum_intervals"]),
                          max_source_gap_s=float(baseline["source_gap_reset_s"]),
                          ticks_per_second=TICKS)
    rate = rate_profile(fit_arrays)
    if rate.get("status") != "ok":
        raise ValueError("whole-bus fit profile failed its frozen support rule")
    del views
    cal_scores = {"per_id_timing": [], "whole_bus_density": []}
    cal_rows_detail = []
    for row in cal_rows:
        frames = np.load(cached[row["capture_id"]], mmap_mode="r", allow_pickle=False)
        if np.any(frames["label"] != 0):
            raise ValueError("benign calibration capture contains an attack label")
        scored = score_pair(frames, profile, rate)
        cal_scores["per_id_timing"].extend(scored["perid_scores"][np.isfinite(scored["perid_scores"])].tolist())
        cal_scores["whole_bus_density"].extend(scored["rate_scores"][np.isfinite(scored["rate_scores"])].tolist())
        cal_rows_detail.append((row, frames, scored))
    cal_spec = config["calibration"]
    frozen = {"schema_version": 1, "calibrated_at_utc": datetime.now(timezone.utc).isoformat(),
              "protocol_sha256": sha256(relative_path(config["protocol"].replace("docs/", "docs/"))),
              "minimum_finite_windows": cal_spec["minimum_finite_windows"], "conditions": {}}
    for condition, values in cal_scores.items():
        if len(values) < int(cal_spec["minimum_finite_windows"]):
            raise ValueError(f"{condition}: calibration finite-window count below frozen minimum")
        frozen["conditions"][condition] = {}
        for q in QUANTILES:
            cutoff = calibrate_threshold(values, quantile=q, minimum_windows=int(cal_spec["minimum_finite_windows"]))
            frozen["conditions"][condition][str(q)] = cutoff
    detail = []
    controls = []
    for row, frames, scored in cal_rows_detail:
        labels = np.asarray(frames["label"], dtype=np.uint8)
        starts, ends = scored["starts"], scored["ends"]
        prefix = np.r_[0, np.cumsum(labels, dtype=np.int64)]
        win_labels = (prefix[ends] - prefix[starts]) > 0
        if win_labels.any():
            raise ValueError("benign calibration capture contains an attack label")
        full_masks = {
            condition: condition_coverage(condition, scored["fully_covered"], scored["cross_gap"], values)
            for condition, values in (("per_id_timing", scored["perid_scores"]),
                                      ("whole_bus_density", scored["rate_scores"]))
        }
        if archive_dir is not None:
            exposure = capture_interval_metrics(
                np.zeros(len(starts), dtype=bool), scored["windows"], scored["cross_gap"],
                frames["timestamp"], np.ones(len(starts), dtype=bool), starts, ends,
            )["observed_exposure_s"]
            atomic_savez(archive_dir / (re.sub(r"[^A-Za-z0-9_.-]+", "_", row["capture_id"]) + ".npz"),
                per_id_scores=scored["perid_scores"], whole_bus_scores=scored["rate_scores"],
                labels=win_labels.astype(np.uint8),
                per_id_fully_covered=full_masks["per_id_timing"],
                whole_bus_fully_covered=full_masks["whole_bus_density"],
                crosses_gap=scored["cross_gap"], start_tick=frames["timestamp"][starts],
                end_tick=frames["timestamp"][ends-1], start_frame=starts, end_frame=ends,
                observed_exposure_s=np.array(exposure),
            )
        for name, always_positive in (("always_negative", False), ("always_positive", True)):
            controls.append({
                "partition": "calibration", "aggregation": "capture",
                "capture_id": row["capture_id"], "source_group": row["source_group"],
                "population": "benign_calibration", "control": name, "quantile": None,
                **constant_control_metrics(win_labels, always_positive=always_positive),
                "per_id_finite_windows": int(np.isfinite(scored["perid_scores"]).sum()),
                "whole_bus_finite_windows": int(np.isfinite(scored["rate_scores"]).sum()),
                "per_id_full_coverage_windows": int(full_masks["per_id_timing"].sum()),
                "whole_bus_full_coverage_windows": int(full_masks["whole_bus_density"].sum()),
                **capture_interval_metrics(
                    np.full(len(starts), always_positive, dtype=bool), scored["windows"],
                    scored["cross_gap"], frames["timestamp"],
                    np.ones(len(starts), dtype=bool), starts, ends,
                    full_mask=~scored["cross_gap"],
                ),
            })
        for condition, values in (("per_id_timing", scored["perid_scores"]),
                                  ("whole_bus_density", scored["rate_scores"])):
            for q in QUANTILES:
                cutoff = frozen["conditions"][condition][str(q)]
                flags = np.isfinite(values) & (values > float(cutoff["threshold"]))
                finite = np.isfinite(values)
                detail.append({"capture_id": row["capture_id"], "condition": condition, "quantile": q,
                               "finite_windows": int(finite.sum()), "false_alerts": int(flags.sum()),
                               "calibration_fpr": float(flags.sum()/finite.sum()) if finite.any() else None,
                               "full_coverage_windows": int(full_masks[condition].sum()),
                               "full_coverage_false_alerts": int(np.count_nonzero(flags & full_masks[condition])),
                               "full_coverage_fpr": (float(np.count_nonzero(flags & full_masks[condition]) / full_masks[condition].sum())
                                                     if full_masks[condition].any() else None),
                               "threshold_equal_windows": int(np.count_nonzero(finite & (values == float(cutoff["threshold"])))),
                               "score_one_windows": int(np.count_nonzero(finite & (values == 1.0))),
                               "gap_crossing_windows": int(scored["cross_gap"].sum())})
    return profile, rate, {"thresholds": frozen, "detail": detail, "controls": controls, "fit_arrays": fit_arrays}


def confusion(scores: np.ndarray, labels: np.ndarray, threshold: float, *,
              full: np.ndarray, gap: np.ndarray, interval_context: np.ndarray) -> dict:
    available = np.isfinite(scores)
    flagged = available & (scores > threshold)
    positive = labels.astype(bool)
    tp = int(np.count_nonzero(flagged & positive))
    fp = int(np.count_nonzero(flagged & ~positive))
    tn = int(np.count_nonzero(available & ~positive & ~flagged))
    fn = int(np.count_nonzero(available & positive & ~flagged))
    total_pos = int(positive.sum())
    neg = ~positive
    return {"windows": int(len(labels)), "positive_windows": total_pos,
            "negative_windows": int(neg.sum()), "finite_score_windows": int(available.sum()),
            "unavailable_windows": int((~available).sum()), "tp": tp, "fp": fp,
            "tn": tn, "fn_scored": fn, "unavailable_positive_windows": int(np.count_nonzero(~available & positive)),
            "precision": tp/(tp+fp) if tp+fp else None,
            "recall_available": tp/(tp+fn) if tp+fn else None,
            "recall_unconditional": tp/total_pos if total_pos else None,
            "fpr": fp/(fp+tn) if fp+tn else None,
            "full_coverage_windows": int(full.sum()),
            "full_coverage_fpr": (int(np.count_nonzero(flagged & neg & full))/int(np.count_nonzero(neg & available & full))
                                  if np.count_nonzero(neg & available & full) else None),
            "gap_crossing_windows": int(gap.sum()),
            "flagged_gap_crossing_windows": int(np.count_nonzero(flagged & gap)),
            "negative_inside_interval_windows": int(np.count_nonzero(neg & interval_context)),
            "negative_inside_interval_fp": int(np.count_nonzero(flagged & neg & interval_context)),
            "negative_inside_interval_fpr": (int(np.count_nonzero(flagged & neg & interval_context))/int(np.count_nonzero(neg & available & interval_context))
                                              if np.count_nonzero(neg & available & interval_context) else None),
            "negative_outside_interval_windows": int(np.count_nonzero(neg & ~interval_context)),
            "negative_outside_interval_fp": int(np.count_nonzero(flagged & neg & ~interval_context)),
            "negative_outside_interval_fpr": (int(np.count_nonzero(flagged & neg & ~interval_context))/int(np.count_nonzero(neg & available & ~interval_context))
                                               if np.count_nonzero(neg & available & ~interval_context) else None),
            "flags": flagged, "available": available}


def union_ticks(intervals: list[tuple[int, int]]) -> tuple[int, int]:
    if not intervals:
        return 0, 0
    intervals = sorted(intervals)
    duration = 0
    components = 0
    start, end = intervals[0]
    components = 1
    for next_start, next_end in intervals[1:]:
        if next_start <= end:
            end = max(end, next_end)
        else:
            duration += max(0, end-start)
            components += 1
            start, end = next_start, next_end
    duration += max(0, end-start)
    return duration, components


def capture_interval_metrics(flags: np.ndarray, windows: list[dict], cross_gap: np.ndarray,
                             ticks: np.ndarray, available_mask: np.ndarray,
                             starts: np.ndarray | None = None, ends: np.ndarray | None = None, *,
                             full_mask: np.ndarray | None = None) -> dict:
    if starts is None:
        starts = np.asarray([int(w["start_frame"]) for w in windows],dtype=np.int64)
    if ends is None:
        ends = np.asarray([int(w["end_frame"]) for w in windows],dtype=np.int64)
    observed_delta = np.diff(ticks)
    observed_ticks = int(observed_delta[(observed_delta >= 0) & (observed_delta <= GAP_TICKS)].sum())
    if full_mask is None:
        full_mask = available_mask & ~cross_gap
    all_support = [(int(ticks[a]), int(ticks[b-1])) for a,b,g in zip(starts,ends,cross_gap) if not g]
    alert_support = [(int(ticks[a]), int(ticks[b-1])) for a,b,g,f in zip(starts,ends,cross_gap,flags) if not g and f]
    finite_support = [(int(ticks[a]), int(ticks[b-1])) for a,b,g,f in zip(starts,ends,cross_gap,available_mask) if not g and f]
    full_support = [(int(ticks[a]), int(ticks[b-1])) for a,b,g,f in zip(starts,ends,cross_gap,full_mask) if not g and f]
    support_ticks, _ = union_ticks(all_support)
    occupied_ticks, _ = union_ticks(alert_support)
    episode_count = union_ticks(alert_support)[1]
    return {"observed_exposure_s": observed_ticks/TICKS,
            "complete_non_gap_window_support_s": support_ticks/TICKS,
            "finite_non_gap_window_support_s": union_ticks(finite_support)[0]/TICKS,
            "fully_covered_window_support_s": union_ticks(full_support)[0]/TICKS,
            "exposure_without_complete_non_gap_support_s": (observed_ticks-support_ticks)/TICKS,
            "excluded_source_gap_s": int(observed_delta[observed_delta > GAP_TICKS].sum())/TICKS,
            "source_gap_resets": int(np.count_nonzero(observed_delta > GAP_TICKS)),
            "zero_duration_non_gap_windows": sum(a == b for a,b in all_support),
            "flagged_zero_duration_non_gap_windows": sum(a == b for a,b in alert_support),
            "flagged_non_gap_window_support_s": occupied_ticks/TICKS,
            "retrospective_occupancy": occupied_ticks/support_ticks if support_ticks else None,
            "false_alert_episodes": episode_count,
            "false_alert_episodes_per_recorded_hour": episode_count/(observed_ticks/TICKS/3600) if observed_ticks else None,
            "gap_crossing_flagged_windows": int(np.count_nonzero(flags & cross_gap)),
            "unavailable_windows": int(np.count_nonzero(~available_mask))}


def event_metrics(capture_id: str, family: str, scored: dict, frames: np.ndarray,
                  events: list[dict], threshold: float, condition: str, q: float) -> list[dict]:
    labels = np.asarray(frames["label"], dtype=np.uint8)
    ticks = frames["timestamp"]
    starts = scored["starts"]
    ends = scored["ends"]
    score = scored["perid_scores"] if condition == "per_id_timing" else scored["rate_scores"]
    flags = np.isfinite(score) & (score > threshold)
    positive_idx = np.flatnonzero(labels == 1)
    result = []
    ambiguous = capture_id == "real/Multiple_attacks_2"
    suspension = family == "suspension"
    for ei, event in enumerate(events, 1):
        if suspension:
            overlaps = ((ticks[starts] <= event["end_tick"]) & (ticks[ends-1] >= event["start_tick"])) if len(starts) else np.zeros(0,dtype=bool)
            hits = np.flatnonzero(overlaps & flags)
            result.append({"capture_id":capture_id,"family":family,"condition":condition,"quantile":q,
                           "event_index":ei,"event_fields":";".join(event["fields"]),
                           "positive_frames":None,"positive_windows":None,
                           "overlap_hit":bool(len(hits)),"available_during_event":None,
                           "delay_s":None,"first_alert_end_s":None,
                           "diagnostic":"flagged_window_time_support_overlaps_suspension_interval_only"})
            continue
        local = positive_idx[(ticks[positive_idx] >= event["start_tick"]) & (ticks[positive_idx] <= event["end_tick"])]
        if not len(local):
            result.append({"capture_id":capture_id,"family":family,"condition":condition,"quantile":q,
                           "event_index":ei,"event_fields":";".join(event["fields"]),"positive_frames":0,
                           "positive_windows":0,"overlap_hit":False,"available_during_event":False,
                           "delay_s":None,"first_alert_end_s":None})
            continue
        at = np.searchsorted(local, starts, side="left")
        valid = at < len(local)
        first = np.minimum(at, len(local)-1)
        support = valid & (local[first] < ends)
        candidate = np.flatnonzero(support & flags)
        overlap = bool(len(candidate))
        during = candidate[(ticks[ends[candidate]-1] <= event["end_tick"])] if overlap else np.empty(0,dtype=np.int64)
        alert_end = int(ticks[ends[int(during[0])]-1]) if len(during) else None
        delay = (alert_end-event["onset_tick"])/TICKS if alert_end is not None else None
        result.append({"capture_id":capture_id,"family":family,"condition":condition,"quantile":q,
                       "event_index":ei,"event_fields":";".join(event["fields"]),
                       "positive_frames":int(len(local)),"positive_windows":int(support.sum()),
                       "overlap_hit":overlap,"available_during_event":bool(len(during)),
                       "delay_s":max(0.0,delay) if delay is not None and delay >= -1/TICKS else delay,
                       "first_alert_end_s":alert_end/TICKS if alert_end is not None else None})
    if ambiguous:
        return [{"capture_id":capture_id,"family":family,"condition":condition,"quantile":q,
                 "event_index":"capture_union","event_fields":"metadata_interval_union",
                 "positive_frames":sum(row["positive_frames"] or 0 for row in result),
                 "positive_windows":None,
                 "overlap_hit":any(row["overlap_hit"] for row in result),
                 "available_during_event":any(row["available_during_event"] for row in result),
                 "delay_s":None,"first_alert_end_s":None,
                 "interval_occurrences_json":json.dumps([
                     occurrence for event in events for occurrence in event.get("interval_occurrences", [])
                 ], separators=(",", ":"))}]
    for line, event in zip(result, events):
        line["interval_occurrences_json"] = json.dumps(event.get("interval_occurrences", []), separators=(",", ":"))
    return result


RUN_DIR: Path | None = None


def main() -> None:
    global RUN_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_DEFAULT)
    parser.add_argument("--out", type=Path, required=True, help="New run directory; existing output is never overwritten.")
    parser.add_argument("--resume-existing", action="store_true", help="Resume an incomplete run only when its frozen inputs and artifacts match exactly.")
    parser.add_argument("--reuse-prepared-from", type=Path,
                        help="Reuse only hash-verified prepared arrays from a preserved failed run in a fresh output directory.")
    args = parser.parse_args()
    config_path = args.config if args.config.is_absolute() else ROOT/args.config
    config_path=config_path.resolve()
    if config_path != relative_path("examples/can_mirgu_timing_v1.json"):
        raise ValueError("only the frozen CAN-MIRGU v1 contract is accepted")
    out=args.out if args.out.is_absolute() else ROOT/args.out
    out=out.resolve()
    resume = bool(out.exists())
    if resume and not args.resume_existing:
        raise FileExistsError("run output already exists; use --resume-existing only for this incomplete, matching run")
    if resume and not out.is_dir():
        raise ValueError("existing run output is not a directory")
    if not out.is_relative_to(ROOT):
        raise ValueError("run output must remain inside repository")
    from scripts.check_can_mirgu_acceptance import run_acceptance_checks
    acceptance = run_acceptance_checks()
    if acceptance["status"] != "passed":
        raise RuntimeError("synthetic implementation acceptance failed; capture data was not opened")
    tested_hashes = acceptance["source_sha256"]
    for name, expected in tested_hashes.items():
        if sha256(relative_path(name)) != expected:
            raise ValueError("tested implementation changed before input verification: " + name)
    config_bytes = config_path.read_bytes()
    config_hash = hashlib.sha256(config_bytes).hexdigest()
    config = json.loads(config_bytes.decode("utf-8"))
    if config.get("status") != "design_frozen_implementation_pending":
        raise ValueError("frozen protocol status mismatch")
    manifest, structure, label_report=source_records(config)
    metadata_path=relative_path("data/raw/can-mirgu-author-drive-20260930/Attack/Attacks_metadata.json")
    intervals_by_name=tick_intervals(metadata_path.read_bytes())
    label_by_id={r["capture_id"]:r for r in label_report["captures"]}
    row_by_id={r["capture_id"]:r for r in config["captures"]}
    result_dir=out
    cache_dir=out/"prepared"
    prior=None
    reuse_manifest=None
    reuse_root=None
    if resume:
        if args.reuse_prepared_from is not None:
            raise ValueError("--reuse-prepared-from is only valid for a fresh output directory")
        if not args.resume_existing or not (out/"run_manifest.json").is_file():
            raise ValueError("resume requires an existing run_manifest.json")
        prior=read_json(out/"run_manifest.json")
        if prior.get("state")=="completed" or prior.get("config_sha256")!=config_hash:
            raise ValueError("completed or different-protocol output cannot be resumed")
        if process_alive(prior.get("process_id")):
            raise ValueError("the recorded study process is still active; do not launch a duplicate")
        if prior.get("evaluator_sha256")!=sha256(Path(__file__).resolve()):
            raise ValueError("evaluator changed since partial run; preserve it and start a new run directory")
        if prior.get("input_sha256")!=config["input_sha256"]:
            raise ValueError("partial run pinned different inputs")
        for filename, digest_key in (("fitted_profiles.json", "fitted_profiles_sha256"),
                                     ("calibration_by_capture.csv", "calibration_report_sha256"),
                                     ("frozen_thresholds.json", "thresholds_sha256")):
            locked = out / filename
            expected = prior.get(digest_key)
            if locked.exists() and (not expected or sha256(locked) != expected):
                raise ValueError("saved frozen artifact checksum changed: " + filename)
            if expected and not locked.is_file():
                raise ValueError("saved frozen artifact is missing: " + filename)
        previous_receipt = out / prior.get("acceptance_checks_path", "acceptance_checks.json")
        if (not previous_receipt.resolve().is_relative_to(out) or not previous_receipt.is_file()
                or sha256(previous_receipt) != prior.get("acceptance_checks_sha256")):
            raise ValueError("saved acceptance receipt is missing or changed")
        for cid,row in row_by_id.items():
            item=prior.get("prepared",{}).get(cid)
            if item:
                row["prepared_sha256"]=item["prepared_sha256"]
                row["timestamp_origin_tick"]=item["timestamp_origin_tick"]
    else:
        if args.reuse_prepared_from is not None:
            reuse_root=args.reuse_prepared_from if args.reuse_prepared_from.is_absolute() else ROOT/args.reuse_prepared_from
            reuse_root=reuse_root.resolve()
            if not reuse_root.is_relative_to(ROOT) or not (reuse_root/"run_manifest.json").is_file():
                raise ValueError("prepared cache source must be an existing run inside the repository")
            reuse_manifest=read_json(reuse_root/"run_manifest.json")
            if (reuse_manifest.get("state") not in ("failed_or_interrupted", "preparing", "fitting_calibrating", "calibration_artifacts_ready", "evaluating")
                    or reuse_manifest.get("study_id")!=config["study_id"]
                    or reuse_manifest.get("config_sha256")!=config_hash
                    or reuse_manifest.get("input_sha256")!=config["input_sha256"]):
                raise ValueError("prepared cache source does not match this frozen protocol and input contract")
            if process_alive(reuse_manifest.get("process_id")):
                raise ValueError("prepared cache source belongs to an active process; do not read it concurrently")
            if set(reuse_manifest.get("prepared",{})) != set(row_by_id):
                raise ValueError("prepared cache source is incomplete")
        out.mkdir(parents=True)
    RUN_DIR=out
    git_args=["git","-c",f"safe.directory={ROOT.as_posix()}"]
    source_head=subprocess.check_output(git_args+["rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    source_status=subprocess.check_output(git_args+["status","--porcelain","--untracked-files=normal"],cwd=ROOT,text=True)
    implementation_files=["cavlab/can_timing_baseline.py","cavlab/can_mirgu_reporting.py","cavlab/capture_inventory.py",
                          "cavlab/road_timing_sources.py","scripts/audit_can_mirgu_label_alignment.py",
                          "scripts/check_can_mirgu_acceptance.py",
                          "tests/test_can_timing_baseline.py","tests/test_can_mirgu_reporting.py",
                          "tests/test_can_mirgu_timing_eval.py","tests/test_can_mirgu_evaluator_integration.py",
                          "docs/CAN_MIRGU_EVALUATION_PROTOCOL.md"]
    implementation_hashes={name:tested_hashes.get(name) or sha256(relative_path(name)) for name in implementation_files}
    if prior and prior.get("implementation_sha256")!=implementation_hashes:
        raise ValueError("implementation dependencies changed since the partial run; preserve it and start a fresh run")
    for name, expected in tested_hashes.items():
        if sha256(relative_path(name)) != expected:
            raise ValueError("tested implementation changed before evaluation: " + name)
    if sha256(config_path) != config_hash:
        raise ValueError("config changed after its exact bytes were parsed")
    for name in implementation_files+["scripts/evaluate_can_mirgu_timing.py", "examples/can_mirgu_timing_v1.json"]:
        target=out/"source_snapshot"/name
        target.parent.mkdir(parents=True,exist_ok=True)
        expected_snapshot_hash = (config_hash if name == "examples/can_mirgu_timing_v1.json" else
                                  tested_hashes.get(name) or implementation_hashes[name])
        if target.exists():
            if sha256(target)!=expected_snapshot_hash:
                raise ValueError("saved implementation snapshot changed: "+name)
        else:
            shutil.copy2(relative_path(name),target)
            if sha256(target)!=expected_snapshot_hash:
                raise ValueError("implementation changed while copying snapshot: " + name)
    acceptance_path = (out / "acceptance_checks.json" if not prior else
                       out / "acceptance_receipts" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json"))
    write_json(acceptance_path, acceptance)
    run={**(prior or {}),"schema_version":1,"study_id":config["study_id"],"state":"preparing",
         "started_at_utc":prior.get("started_at_utc") if prior else datetime.now(timezone.utc).isoformat(),
         "source_head":source_head,"source_worktree_dirty":bool(source_status.strip()),
         "source_status_sha256":hashlib.sha256(source_status.encode()).hexdigest(),
         "implementation_sha256":implementation_hashes,
         "reporting_revision":"post_v1_acceptance_and_coverage_corrections",
         "acceptance_checks_path":acceptance_path.relative_to(out).as_posix(),
         "acceptance_checks_sha256":sha256(acceptance_path),
         "config_sha256":config_hash,"evaluator_sha256":tested_hashes["scripts/evaluate_can_mirgu_timing.py"],
         "baseline_sha256":tested_hashes["cavlab/can_timing_baseline.py"],
         "process_id":os.getpid(),
         "python_version":sys.version,"numpy_version":np.__version__,"input_sha256":config["input_sha256"],
         "prepared":(prior.get("prepared",{}) if prior else {})}
    if prior:
        run["resume_history"]=prior.get("resume_history",[])+[{
            "previous_state":prior.get("state"),"previous_error":prior.get("last_error"),
            "resumed_at_utc":datetime.now(timezone.utc).isoformat()}]
    write_json(out/"run_manifest.json",run)
    prepared={}
    prepare_start=time.perf_counter()
    prepare_cpu_start=time.process_time()
    for i,row in enumerate(config["captures"],1):
        if reuse_manifest is not None:
            old=reuse_manifest["prepared"][row["capture_id"]]
            if old.get("source_sha256")!=row["sha256"] or old.get("frames")!=row["frame_rows"]:
                raise ValueError("preserved cache metadata differs from the frozen capture contract: "+row["capture_id"])
            row["prepared_sha256"]=old["prepared_sha256"]
            row["timestamp_origin_tick"]=old["timestamp_origin_tick"]
            old_path=(reuse_root/old["cache_path"]).resolve()
            if not old_path.is_relative_to(reuse_root) or not old_path.is_file():
                raise ValueError("preserved prepared cache path is missing or unsafe: "+row["capture_id"])
            cache_dir.mkdir(parents=True,exist_ok=True)
            new_path=cache_dir/old_path.name
            if not new_path.exists():
                try:
                    os.link(old_path,new_path)
                except OSError:
                    temporary=new_path.with_suffix(new_path.suffix+".reuse.tmp")
                    shutil.copyfile(old_path,temporary)
                    os.replace(temporary,new_path)
            cache,info=prepare_capture(row,cache_dir,reuse=True)
        else:
            cache,info=prepare_capture(row,cache_dir,reuse=bool(row.get("prepared_sha256")))
        prepared[row["capture_id"]]=cache
        run["prepared"][row["capture_id"]]={**info,"cache_path":cache.relative_to(out).as_posix()}
        run["progress"]={"stage":"preparing","completed_captures":i,"total_captures":48,"current_capture":row["capture_id"]}
        write_json(out/"run_manifest.json",run)
    run["prepare_seconds"]=time.perf_counter()-prepare_start
    run["prepare_cpu_seconds"]=time.process_time()-prepare_cpu_start
    run["state"]="fitting_calibrating"
    run["progress"]={"stage":"fitting_calibrating"}
    write_json(out/"run_manifest.json",run)
    fit_start=time.perf_counter()
    fit_cpu_start=time.process_time()
    profile,rate,cal=calibrate_conditions(config,prepared,row_by_id,archive_dir=out/"calibration_window_scores")
    run["fit_calibration_seconds"]=time.perf_counter()-fit_start
    run["fit_calibration_cpu_seconds"]=time.process_time()-fit_cpu_start
    fit_hashes={r["capture_id"]:run["prepared"][r["capture_id"]]["prepared_sha256"] for r in config["captures"] if r["partition"] in ("fit","calibration")}
    profile_doc={"schema_version":1,"profile":profile,"whole_bus_profile":rate,
                 "fit_capture_prepared_sha256":{k:v for k,v in fit_hashes.items() if row_by_id[k]["partition"]=="fit"},
                 "calibration_capture_prepared_sha256":{k:v for k,v in fit_hashes.items() if row_by_id[k]["partition"]=="calibration"}}
    if prior and out.joinpath("fitted_profiles.json").exists():
        if prior.get("fitted_profiles_sha256")!=sha256(out/"fitted_profiles.json"):
            raise ValueError("saved fit profile checksum changed; partial artifacts preserved")
        saved_profile=read_json(out/"fitted_profiles.json")
        if saved_profile!=profile_doc:
            raise ValueError("recomputed fit profile differs from saved partial run")
    else:
        write_json(out/"fitted_profiles.json",profile_doc)
    profile_hash=sha256(out/"fitted_profiles.json")
    if prior and out.joinpath("calibration_by_capture.csv").exists():
        if prior.get("calibration_report_sha256")!=sha256(out/"calibration_by_capture.csv"):
            raise ValueError("saved calibration report checksum changed; partial artifacts preserved")
    else:
        write_csv(out/"calibration_by_capture.csv",cal["detail"])
    calibration_hash=sha256(out/"calibration_by_capture.csv")
    run["fitted_profiles_sha256"]=profile_hash
    run["calibration_report_sha256"]=calibration_hash
    run["state"]="calibration_artifacts_ready"
    write_json(out/"run_manifest.json",run)
    thresholds=cal["thresholds"]
    thresholds["profile_sha256"]=profile_hash
    thresholds["calibration_report_sha256"]=calibration_hash
    thresholds["thresholds_locked_before_evaluation_label_join"] = True
    for condition in list(thresholds["conditions"]):
        if all(item["saturated"] for item in thresholds["conditions"][condition].values()):
            thresholds["conditions"][condition+"_evaluation_action"]="stopped_all_off_after_calibration"
        else:
            thresholds["conditions"][condition+"_evaluation_action"]="evaluate_all_fixed_quantiles"
    if prior and out.joinpath("frozen_thresholds.json").exists():
        if prior.get("thresholds_sha256") != sha256(out/"frozen_thresholds.json"):
            raise ValueError("saved cutoff checksum changed; partial artifacts preserved")
        saved_thresholds=read_json(out/"frozen_thresholds.json")
        if saved_thresholds.get("conditions")!=thresholds.get("conditions"):
            raise ValueError("recomputed cutoffs differ from the saved run; partial artifacts preserved")
        if saved_thresholds.get("profile_sha256")!=profile_hash or saved_thresholds.get("calibration_report_sha256")!=calibration_hash:
            raise ValueError("saved cutoff provenance differs; partial artifacts preserved")
        thresholds=saved_thresholds
    else:
        write_json(out/"frozen_thresholds.json",thresholds)
    run["state"]="evaluating"
    run["thresholds_sha256"]=sha256(out/"frozen_thresholds.json")
    run["fitted_profiles_sha256"]=profile_hash
    run["calibration_report_sha256"]=calibration_hash
    run["progress"]={"stage":"evaluating","completed_captures":0,"total_captures":45}
    write_json(out/"run_manifest.json",run)

    capture_results=[]
    event_results=[]
    control_rows=list(cal["controls"])
    coverage_rows=[]
    execution_rows=[]
    aggregate=defaultdict(lambda:Counter())
    label_counts=defaultdict(Counter)
    score_start=time.perf_counter()
    score_cpu_start=time.process_time()
    eval_rows=[r for r in config["captures"] if r["partition"]=="evaluation"]
    for capture_index,row in enumerate(eval_rows,1):
        if sha256(prepared[row["capture_id"]]) != run["prepared"][row["capture_id"]]["prepared_sha256"]:
            raise ValueError("prepared cache hash changed before evaluation: " + row["capture_id"])
        frames=np.load(prepared[row["capture_id"]],mmap_mode="r",allow_pickle=False)
        if frames.dtype != FRAME_DTYPE or len(frames)!=row["frame_rows"]:
            raise ValueError("prepared cache schema/rows changed before evaluation")
        original_tick=np.asarray(frames["timestamp"],dtype=np.int64)
        label_info=label_by_id.get(row["capture_id"])
        metadata_record=label_info.get("metadata_record") if label_info else None
        md=intervals_by_name.get(metadata_record) if metadata_record else None
        events=union_events(md,run["prepared"][row["capture_id"]]["timestamp_origin_tick"]) if md else []
        perid_enabled=thresholds["conditions"].get("per_id_timing_evaluation_action")!="stopped_all_off_after_calibration"
        rate_enabled=thresholds["conditions"].get("whole_bus_density_evaluation_action")!="stopped_all_off_after_calibration"
        scored=score_pair(frames,profile,rate,perid_enabled=perid_enabled,rate_enabled=rate_enabled)
        labels=np.asarray(frames["label"],dtype=np.uint8)
        starts,ends=scored["starts"],scored["ends"]
        label_prefix=np.r_[0,np.cumsum(labels,dtype=np.int64)]
        window_labels=((label_prefix[ends]-label_prefix[starts])>0).astype(np.uint8)
        label_counts[row["population"]]["windows"] += int(len(window_labels))
        label_counts[row["population"]]["positive_windows"] += int(window_labels.sum())
        label_counts[row["population"]]["negative_windows"] += int(len(window_labels)-window_labels.sum())
        interval_window=window_interval_context(original_tick[starts],original_tick[ends-1],events)
        all_score={"per_id_timing":scored["perid_scores"],"whole_bus_density":scored["rate_scores"]}
        full_masks={condition:condition_coverage(condition,scored["fully_covered"],scored["cross_gap"],values)
                    for condition,values in all_score.items()}
        for condition,values in all_score.items():
            stopped=thresholds["conditions"].get(condition+"_evaluation_action")=="stopped_all_off_after_calibration"
            execution_rows.append({"capture_id":row["capture_id"],"condition":condition,
                "status":"stopped_all_off_after_calibration" if stopped else "scored",
                "complete_windows":len(starts),"finite_windows":int(np.isfinite(values).sum())})
            coverage={"capture_id":row["capture_id"],"population":row["population"],
                "source_group":row["source_group"],"condition":condition,"frame_rows":len(frames),
                "complete_windows":len(starts),"trailing_unwindowed_frames":len(frames)-int(ends[-1]) if len(ends) else len(frames),
                "finite_windows":int(np.isfinite(values).sum()),"full_coverage_windows":int(full_masks[condition].sum()),
                "partial_finite_windows":int(np.count_nonzero(np.isfinite(values)&~full_masks[condition])),
                **capture_interval_metrics(np.zeros(len(starts),dtype=bool),scored["windows"],scored["cross_gap"],
                    original_tick,np.isfinite(values),starts,ends,full_mask=full_masks[condition])}
            if condition=="per_id_timing" and scored["perid"] is not None:
                frame_flags=scored["perid"]["frame_scores"]["flags"]
                for name,bit in (("first_arrival_frames",FLAG_FIRST_OBSERVATION),
                                 ("timestamp_tie_frames",FLAG_TIMESTAMP_TIE),("unsupported_id_frames",FLAG_UNSUPPORTED_ID)):
                    coverage[name]=int(np.count_nonzero(frame_flags&bit))
                known=np.fromiter((int(key) for key in profile["ids"]),dtype=np.uint32)
                coverage["unknown_id_frames"]=int(np.count_nonzero(~np.isin(frames["can_id"],known)))
            coverage_rows.append(coverage)
        for name,always_positive in (("always_negative",False),("always_positive",True)):
            control={"partition":"evaluation","aggregation":"capture","capture_id":row["capture_id"],
                "source_group":row["source_group"],"population":row["population"],"control":name,"quantile":None,
                **constant_control_metrics(window_labels,always_positive=always_positive),
                "per_id_finite_windows":int(np.isfinite(scored["perid_scores"]).sum()),
                "whole_bus_finite_windows":int(np.isfinite(scored["rate_scores"]).sum()),
                "per_id_full_coverage_windows":int(full_masks["per_id_timing"].sum()),
                "whole_bus_full_coverage_windows":int(full_masks["whole_bus_density"].sum())}
            if row["population"]=="benign":
                control.update(capture_interval_metrics(np.full(len(starts),always_positive,dtype=bool),
                    scored["windows"],scored["cross_gap"],original_tick,np.ones(len(starts),dtype=bool),
                    starts,ends,full_mask=~scored["cross_gap"]))
            control_rows.append(control)
        threshold_arrays={}
        for condition,values in all_score.items():
            if thresholds["conditions"].get(condition+"_evaluation_action")=="stopped_all_off_after_calibration":
                continue
            threshold_arrays[condition]=np.asarray([float(thresholds["conditions"][condition][str(q)]["threshold"]) for q in QUANTILES])
        atomic_savez(out/"window_scores"/(re.sub(r"[^A-Za-z0-9_.-]+","_",row["capture_id"])+".npz"),
                     per_id_scores=scored["perid_scores"].astype(np.float64),
                     whole_bus_scores=scored["rate_scores"].astype(np.float64),
                     labels=window_labels, fully_covered=full_masks["per_id_timing"],
                     per_id_fully_covered=full_masks["per_id_timing"],
                     whole_bus_fully_covered=full_masks["whole_bus_density"],
                     crosses_gap=scored["cross_gap"], start_tick=original_tick[starts],end_tick=original_tick[ends-1],
                     in_attack_interval=interval_window)
        is_attack=row["population"]!="benign"
        for condition,values in all_score.items():
            if condition not in threshold_arrays:
                continue
            for q in QUANTILES:
                cutoff=float(thresholds["conditions"][condition][str(q)]["threshold"])
                metrics=confusion(values,window_labels,cutoff,full=full_masks[condition],
                                  gap=scored["cross_gap"],interval_context=interval_window)
                flags=metrics.pop("flags"); metrics.pop("available")
                line={"capture_id":row["capture_id"],"source_group":row["source_group"],
                      "population":row["population"],"condition":condition,"quantile":q,
                      "threshold":cutoff,**metrics}
                common=np.isfinite(scored["perid_scores"]) & np.isfinite(scored["rate_scores"])
                common_negative=(window_labels==0) & common
                common_flags=np.isfinite(values) & (values>cutoff) & common
                line.update({"common_finite_windows":int(common.sum()),
                             "common_negative_windows":int(common_negative.sum()),
                             "common_negative_fp":int(np.count_nonzero(common_flags & common_negative)),
                             "common_negative_fpr":(int(np.count_nonzero(common_flags & common_negative))/int(common_negative.sum())
                                                    if common_negative.any() else None)})
                if row["population"]=="benign":
                    line.update(capture_interval_metrics(flags,scored["windows"],scored["cross_gap"],
                                                         original_tick,np.isfinite(values),starts,ends,
                                                         full_mask=full_masks[condition]))
                else:
                    line.update({"observed_exposure_s":None,"complete_non_gap_window_support_s":None,
                                 "flagged_non_gap_window_support_s":None,"retrospective_occupancy":None,
                                 "false_alert_episodes":None,"false_alert_episodes_per_recorded_hour":None})
                capture_results.append(line)
                agg_key=(row["population"],condition,q)
                for key in ("windows","positive_windows","negative_windows","finite_score_windows","unavailable_windows","tp","fp","tn","fn_scored","unavailable_positive_windows"):
                    aggregate[agg_key][key]+=metrics[key]
                if row["population"]=="benign":
                    for metric_key,field in (("recorded_exposure_s","observed_exposure_s"),
                        ("complete_window_support_s","complete_non_gap_window_support_s"),
                        ("flagged_window_support_s","flagged_non_gap_window_support_s"),
                        ("false_alert_episodes","false_alert_episodes"),
                        ("common_finite_windows","common_finite_windows"),
                        ("common_negative_windows","common_negative_windows"),
                        ("common_negative_fp","common_negative_fp")):
                        aggregate[agg_key][metric_key]+=line.get(field,0) or 0
                if is_attack:
                    event_results.extend(event_metrics(row["capture_id"],row["population"],scored,frames,
                                                       events,cutoff,condition,q))
                if condition=="per_id_timing":
                    evidence=crossing_evidence(scored["perid"]["frame_scores"],labels,starts,ends,cutoff,row["population"])
                    line.update({("attribution_status" if key == "status" else key):value
                                 for key,value in evidence.items() if not isinstance(value,np.ndarray)})
                    line["flagged_frame_ids_json"]=evidence["crossing_frame_ids_json"]
                    line["positive_flagged_frame_ids_json"]=evidence["positive_crossing_frame_ids_json"]
                    if evidence["positive_crossing_windows"] is not None:
                        atomic_savez(out/"crossing_evidence"/(re.sub(r"[^A-Za-z0-9_.-]+","_",row["capture_id"])+f"-q{q}.npz"),
                            positive_crossing_windows=evidence["positive_crossing_windows"],
                            background_crossing_windows=evidence["background_crossing_windows"],
                            start_frame=starts,end_frame=ends, window_flagged=flags,
                            finite_score=np.isfinite(values),crosses_gap=scored["cross_gap"])
                else:
                    line["attribution_status"]="unavailable_whole_bus_has_no_frame_score"
        run["progress"]={"stage":"evaluating","completed_captures":capture_index,"total_captures":len(eval_rows),"current_capture":row["capture_id"]}
        write_json(out/"run_manifest.json",run)
        del frames, scored, labels, original_tick, window_labels, label_prefix

    run["scoring_seconds"]=time.perf_counter()-score_start
    run["scoring_cpu_seconds"]=time.process_time()-score_cpu_start
    write_csv(out/"metrics_by_capture.csv",capture_results)
    write_csv(out/"coverage_by_capture.csv",coverage_rows)
    write_csv(out/"condition_execution.csv",execution_rows)
    write_csv(out/"events.csv",event_results)
    totals=[]
    for (population,condition,q),counts in sorted(aggregate.items()):
        tp,fp,tn,fn=(counts[k] for k in ("tp","fp","tn","fn_scored"))
        totals.append({"population":population,"condition":condition,"quantile":q,
            **dict(counts),"precision":tp/(tp+fp) if tp+fp else None,
            "recall_available":tp/(tp+fn) if tp+fn else None,
            "recall_unconditional":tp/counts["positive_windows"] if counts["positive_windows"] else None,
            "fpr":fp/(fp+tn) if fp+tn else None,
            "recorded_exposure_s":counts.get("recorded_exposure_s") if population=="benign" else None,
            "false_alert_episodes":counts.get("false_alert_episodes") if population=="benign" else None,
            "false_alert_episodes_per_recorded_hour":(counts.get("false_alert_episodes",0)/(counts.get("recorded_exposure_s",0)/3600)
                                                        if population=="benign" and counts.get("recorded_exposure_s",0)>0 else None),
            "retrospective_occupancy":(counts.get("flagged_window_support_s",0)/counts.get("complete_window_support_s",0)
                                         if population=="benign" and counts.get("complete_window_support_s",0)>0 else None),
            "common_finite_windows":counts.get("common_finite_windows"),
            "common_negative_windows":counts.get("common_negative_windows"),
            "common_negative_fpr":(counts.get("common_negative_fp",0)/counts.get("common_negative_windows",0)
                                    if counts.get("common_negative_windows",0)>0 else None)})
    write_csv(out/"metrics_by_population.csv",totals)
    by_day=defaultdict(Counter)
    for row in capture_results:
        if row["population"]!="benign":continue
        bucket=by_day[(row["source_group"],row["condition"],row["quantile"])]
        for field in ("tp","fp","tn","fn_scored","positive_windows","negative_windows","finite_score_windows",
                      "unavailable_positive_windows","false_alert_episodes","observed_exposure_s",
                      "complete_non_gap_window_support_s","flagged_non_gap_window_support_s",
                      "common_finite_windows","common_negative_windows","common_negative_fp"):
            bucket[field]+=row.get(field,0) or 0
    day_rows=[]
    for (day,condition,q),counts in sorted(by_day.items()):
        tp,fp,tn,fn=(counts[k] for k in ("tp","fp","tn","fn_scored"))
        exposure=counts["observed_exposure_s"]
        support=counts["complete_non_gap_window_support_s"]
        day_rows.append({"source_group":day,"condition":condition,"quantile":q,**dict(counts),
          "precision":tp/(tp+fp) if tp+fp else None,
          "recall_unconditional":tp/counts["positive_windows"] if counts["positive_windows"] else None,
          "fpr":fp/(fp+tn) if fp+tn else None,
          "false_alert_episodes_per_recorded_hour":counts["false_alert_episodes"]/(exposure/3600) if exposure else None,
          "retrospective_occupancy":counts["flagged_window_support_s"]/support if support else None,
          "common_negative_fpr":counts["common_negative_fp"]/counts["common_negative_windows"] if counts["common_negative_windows"] else None})
    write_csv(out/"metrics_by_day.csv",day_rows)
    for population in sorted({r["population"] for r in eval_rows}):
        positives=label_counts[population]["positive_windows"]
        negatives=label_counts[population]["negative_windows"]
        for control,always_flag in (("always_negative",False),("always_positive",True)):
            tp=positives if always_flag else 0
            fp=negatives if always_flag else 0
            pooled={"partition":"evaluation","aggregation":"population","capture_id":None,
                "population":population,"control":control,"quantile":None,
                "availability":"control_defined","finite_score_windows":positives+negatives,"unavailable_windows":0,
                "windows":positives+negatives,"tp":tp,"fp":fp,"fn":positives-tp,"tn":negatives-fp,
                "precision":tp/(tp+fp) if tp+fp else None,
                "recall_unconditional":tp/positives if positives else None,
                "fpr":fp/negatives if negatives else None}
            captures=[item for item in control_rows if item["partition"]=="evaluation" and item["aggregation"]=="capture"
                      and item["population"]==population and item["control"]==control]
            for key in ("per_id_finite_windows","whole_bus_finite_windows","per_id_full_coverage_windows","whole_bus_full_coverage_windows"):
                pooled[key]=sum(item.get(key,0) for item in captures)
            if population=="benign":
                for key in ("observed_exposure_s","complete_non_gap_window_support_s","flagged_non_gap_window_support_s","false_alert_episodes"):
                    pooled[key]=sum(item.get(key,0) for item in captures)
                pooled["false_alert_episodes_per_recorded_hour"]=(pooled["false_alert_episodes"]/(pooled["observed_exposure_s"]/3600)
                    if pooled["observed_exposure_s"] else None)
                pooled["retrospective_occupancy"]=(pooled["flagged_non_gap_window_support_s"]/pooled["complete_non_gap_window_support_s"]
                    if pooled["complete_non_gap_window_support_s"] else None)
            control_rows.append(pooled)
    write_csv(out/"constant_controls.csv",control_rows)
    paired_rows=[]
    lookup={(row["capture_id"],row["condition"],row["quantile"]):row for row in capture_results}
    for pair in config["known_real_masquerade_pairs"]:
        for condition in ("per_id_timing","whole_bus_density"):
            for q in QUANTILES:
                original=lookup.get((pair["real"],condition,q))
                derivative=lookup.get((pair["masquerade"],condition,q))
                if original is None or derivative is None:
                    continue
                paired_rows.append({"real_capture":pair["real"],"masquerade_capture":pair["masquerade"],
                    "condition":condition,"quantile":q,"real_tp":original["tp"],"real_positive_windows":original["positive_windows"],
                    "masquerade_tp":derivative["tp"],"masquerade_positive_windows":derivative["positive_windows"],
                    "real_recall":original["recall_unconditional"],"masquerade_recall":derivative["recall_unconditional"],
                    "independent_pair":False})
    write_csv(out/"real_masquerade_pairs.csv",paired_rows)
    event_summaries=[]
    event_groups=defaultdict(list)
    for row in event_results:
        if row["event_index"]=="capture_union" or row["family"]=="suspension":
            continue
        event_groups[(row["family"],row["condition"],row["quantile"])].append(row)
    for (family,condition,q),rows in sorted(event_groups.items()):
        n=len(rows)
        hit=sum(bool(r["overlap_hit"]) for r in rows)
        available=sum(bool(r["available_during_event"]) for r in rows)
        delays=[float(r["delay_s"]) for r in rows if r["delay_s"] is not None]
        summary_row={"family":family,"condition":condition,"quantile":q,"events":n,
                     "overlap_hits":hit,"overlap_recall":hit/n if n else None,
                     "available_during_event_hits":available,
                     "available_during_event_recall":available/n if n else None,
                     "unavailable_or_missed_events":n-available,
                     "multiple_attacks_2_excluded":family=="real"}
        for horizon in (0.1,0.5,1.0,5.0):
            timely=sum(r["delay_s"] is not None and r["delay_s"]<=horizon for r in rows)
            summary_row["within_{}_s_all_events".format(str(horizon).replace('.','_'))]=timely/n if n else None
            summary_row["within_{}_s_count".format(str(horizon).replace('.','_'))]=timely
        event_summaries.append(summary_row)
    write_csv(out/"metrics_by_event.csv",event_summaries)
    summary={"schema_version":1,"status":"completed","study_id":config["study_id"],
        "source_head":run["source_head"],"protocol_sha256":config_hash,
        "evaluator_sha256":run["evaluator_sha256"],"baseline_sha256":run["baseline_sha256"],
        "counts":config["expected_counts"],"thresholds_sha256":run["thresholds_sha256"],
        "calibration_false_alerts":cal["detail"],"population_metrics":totals,
        "captures":len(eval_rows),"event_rows":len(event_results),
        "unambiguous_real_capture_count":sum(r["population"]=="real" and r["partition"]=="evaluation"
                                               and r["capture_id"]!="real/Multiple_attacks_2" for r in config["captures"]),
        "ambiguous_event_capture":"real/Multiple_attacks_2",
        "runtime_seconds":{"prepare":run["prepare_seconds"],"fit_and_calibration":run["fit_calibration_seconds"],"evaluation_scoring":run["scoring_seconds"]},
        "runtime_cpu_seconds":{"prepare":run["prepare_cpu_seconds"],"fit_and_calibration":run["fit_calibration_cpu_seconds"],
                               "evaluation_scoring":run["scoring_cpu_seconds"]},
        "acceptance_checks_sha256":run["acceptance_checks_sha256"],
        "reporting_revision":run["reporting_revision"],
        "latency_scope":"offline batch elapsed and process CPU durations only; not per-frame live or end-to-end latency",
        "limitations":["single anonymized vehicle","previously inspected public captures","folder separation does not verify sessions",
          "benign road versus attack proving-ground context may confound scores","no CARLA or live CAN","no vehicle-safety or fleet-generalization validation",
          "positive labels are dataset annotations, not independently verified ground truth","derived masquerade pairs are not independent",
          "one-sided early-arrival timing cannot directly detect absent frames or payload plausibility","Drive usage terms and UCI-byte identity remain unverified"]}
    report=["# CAN-MIRGU timing comparison v1","", "Status: completed exploratory offline scoring. No live CAN, CARLA, or safety validation.",
      "", "## Protocol", "", "The detector fits on Day 2, calibrates on Day 3 only, and evaluates clean Days 1/4/5/6 and the separate attack populations. It compares per-ID early arrivals with a whole-bus frame-density proxy. Thresholds are q99, q99.5, and q99.9 using the higher quantile and strict greater-than decision. See the frozen protocol and JSON contract.",
      "", "## Population metrics", "", "| Population | Condition | q | TP | FP | TN | scored FN | unavailable positive | recall, all positives | FPR | precision |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in totals:
        def pct(v):return "NA" if v is None else f"{100*v:.3f}%"
        report.append(f"| {x['population']} | {x['condition']} | {x['quantile']} | {x['tp']} | {x['fp']} | {x['tn']} | {x['fn_scored']} | {x['unavailable_positive_windows']} | {pct(x['recall_unconditional'])} | {pct(x['fpr'])} | {pct(x['precision'])} |")
    report += ["", "## Interpretation limits", "", "Clean capture results are reported per source folder and pooled; negative background inside attack captures is separate. Window recall for real attacks includes all 26 real captures. Per-event metrics exclude Multiple_attacks_2's unresolved duplicate interval semantics. Masquerade captures are paired derivatives; suspension uses interval-window diagnostics because its positive labels do not indicate malicious frames. The clock is reported seconds, not proven physical microsecond accuracy. Saved scoring times are offline batch durations, not end-to-end latency.",
      "", "The corpus represents one anonymized vehicle. Folder separation and matching file boundaries do not prove independent sessions; source environment differences can confound results. No CARLA, live hardware, actuator, vehicle-safety, fleet-wide, or production-monitor claim follows from this study. The separate Drive copy's terms and byte equivalence to UCI remain unresolved.",
      "", "See metrics_by_capture.csv, metrics_by_day.csv, metrics_by_population.csv, metrics_by_event.csv, events.csv, calibration_by_capture.csv, constant_controls.csv, fitted_profiles.json, frozen_thresholds.json, window_scores/, and run_manifest.json.",""]
    run["state"] = "verifying"
    write_json(out/"run_manifest.json", run)
    verification_start = time.perf_counter()
    verification_cpu_start = time.process_time()
    final_hashes = list(implementation_hashes.items()) + list(tested_hashes.items()) + [
        ("scripts/evaluate_can_mirgu_timing.py", run["evaluator_sha256"]),
        ("examples/can_mirgu_timing_v1.json", run["config_sha256"]),
    ]
    for name,expected_hash in final_hashes:
        if sha256(relative_path(name))!=expected_hash:
            raise ValueError("implementation changed during execution: "+name)
    for filename, expected in (("fitted_profiles.json", profile_hash),
                               ("calibration_by_capture.csv", calibration_hash),
                               ("frozen_thresholds.json", run["thresholds_sha256"]),
                               (run["acceptance_checks_path"], run["acceptance_checks_sha256"])):
        if sha256(out/filename) != expected:
            raise ValueError("frozen artifact changed during execution: " + filename)
    for name, expected in config["input_sha256"].items():
        if sha256(relative_path(name)) != expected:
            raise ValueError("pinned input changed during execution: " + name)
    for row in config["captures"]:
        if sha256(prepared[row["capture_id"]]) != run["prepared"][row["capture_id"]]["prepared_sha256"]:
            raise ValueError("prepared cache changed during execution: " + row["capture_id"])
        if sha256(relative_path(row["path"])) != row["sha256"]:
            raise ValueError("raw source changed during execution: " + row["capture_id"])
    run["final_verification_seconds"] = time.perf_counter() - verification_start
    run["final_verification_cpu_seconds"] = time.process_time() - verification_cpu_start
    summary["runtime_seconds"]["final_verification"] = run["final_verification_seconds"]
    summary["runtime_cpu_seconds"]["final_verification"] = run["final_verification_cpu_seconds"]
    write_json(out/"summary.json", summary)
    (out/"summary.md").write_text("\n".join(report),encoding="utf-8")
    run["state"]="completed";run["finished_at_utc"]=datetime.now(timezone.utc).isoformat()
    run["progress"]={"stage":"completed","completed_captures":len(eval_rows),"total_captures":len(eval_rows)}
    run["summary_sha256"]=sha256(out/"summary.json")
    write_json(out/"run_manifest.json",run)
    checks=[]
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name!="checksums.sha256":
            checks.append(f"{sha256(p)}  {p.relative_to(out).as_posix()}")
    (out/"checksums.sha256").write_text("\n".join(checks)+"\n",encoding="utf-8")
    print(json.dumps({"status":"completed","output":out.relative_to(ROOT).as_posix(),
        "summary":summary,"files":sum(p.is_file() for p in out.rglob('*'))},indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if RUN_DIR is not None and (RUN_DIR/"run_manifest.json").is_file():
            try:
                failed=read_json(RUN_DIR/"run_manifest.json")
                failed["state"]="failed_or_interrupted"
                failed["last_error"]={"type":type(exc).__name__,"message":str(exc),
                                      "recorded_at_utc":datetime.now(timezone.utc).isoformat()}
                write_json(RUN_DIR/"run_manifest.json",failed)
            except Exception:
                pass
        print(f"FAILED: {type(exc).__name__}: {exc}",file=sys.stderr)
        raise
