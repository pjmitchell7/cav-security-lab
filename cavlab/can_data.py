"""Capture-safe CAN data preparation for the thesis comparisons."""

from __future__ import annotations

import bisect
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np


FRAME = np.dtype([
    ("timestamp", "f8"), ("can_id", "u4"), ("dlc", "u1"),
    ("payload", "u1", (8,)), ("label", "u1"),
    ("dt_bus", "f4"), ("dt_id", "f4"),
])
FEATURE_NAMES = ["data{}".format(i) for i in range(8)] + [
    "dlc", "can_id_code", "log_dt_bus", "log_dt_id"]
CANDUMP = re.compile(r"^\(([^)]+)\)\s+\S+\s+([0-9a-fA-F]+)#([0-9a-fA-F]*)$")
WINDOW = 64
HOP = 32
MAX_CAN_ID = 0x1fffffff


def _finite_number(value, name):
    if isinstance(value, bool):
        raise ValueError("{} must be a finite number".format(name))
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("{} must be a finite number".format(name)) from exc
    if not math.isfinite(number):
        raise ValueError("{} must be a finite number".format(name))
    return number


def _can_id(value):
    identity = int(str(value).strip(), 16)
    if not 0 <= identity <= MAX_CAN_ID:
        raise ValueError("CAN ID must be between 0x000 and 0x1FFFFFFF")
    return identity


def _capture_options(spec):
    intervals = spec.get("attack_intervals", [])
    if not isinstance(intervals, list):
        raise ValueError("attack_intervals must be a list")
    checked = []
    for interval in intervals:
        if not isinstance(interval, list) or len(interval) != 2:
            raise ValueError("every attack interval needs start and end timestamps")
        start = _finite_number(interval[0], "attack interval start")
        end = _finite_number(interval[1], "attack interval end")
        if end < start:
            raise ValueError("attack interval ends before it starts")
        checked.append((start, end))
    if spec.get("format") == "candump" and spec.get("role") == "attack" and not checked:
        raise ValueError("attack candump captures require verified attack_intervals")
    end_time = (_finite_number(spec["end_time_s"], "end_time_s")
                if "end_time_s" in spec else None)
    return checked, end_time


def _payload(parts, dlc):
    if not 0 <= dlc <= 8:
        raise ValueError("DLC must be between 0 and 8")
    if len(parts) < dlc:
        raise ValueError("payload is shorter than DLC")
    data = [int(str(value).strip(), 16) for value in parts[:dlc]]
    if any(not 0 <= byte <= 255 for byte in data):
        raise ValueError("payload byte is outside 00–FF")
    return data + [0] * (8 - len(data))


def _flag(value):
    value = str(value).strip().upper()
    if value in {"T", "1", "TRUE", "ATTACK"}:
        return 1
    if value in {"R", "0", "FALSE", "NORMAL", ""}:
        return 0
    raise ValueError("unrecognized label {!r}".format(value))


def iter_frames(spec, path):
    fmt = spec["format"]
    intervals, end_time = _capture_options(spec)
    if fmt == "hcrl":
        with path.open(newline="", encoding="utf-8-sig") as handle:
            for line, row in enumerate(csv.reader(handle), 1):
                if not row or row[0].strip().lower() == "timestamp":
                    continue
                try:
                    stamp = _finite_number(row[0], "timestamp")
                    can_id = _can_id(row[1])
                    dlc = int(row[2])
                    if end_time is not None and stamp > end_time:
                        break
                    has_flag = row[-1].strip().upper() in {"T", "R"}
                    if spec.get("role") == "attack" and not has_flag:
                        raise ValueError("every HCRL attack-capture row requires a T/R flag")
                    flag = row[-1] if has_flag else "R"
                    payload = row[3:-1] if has_flag else row[3:]
                    if len(payload) not in {dlc, 8}:
                        raise ValueError("HCRL row needs DLC payload bytes or eight padded bytes, then optional T/R")
                    # Benign HCRL conversion pads to eight bytes without a label.
                    _payload(payload, len(payload))
                    data = _payload(payload, dlc)
                    yield stamp, can_id, dlc, data, _flag(flag)
                except (ValueError, IndexError) as exc:
                    raise ValueError("{}:{}: {}".format(path, line, exc)) from exc
    elif fmt == "canonical":
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            needed = {"timestamp", "can_id", "dlc", "label"}
            if not needed.issubset(set(reader.fieldnames or [])):
                raise ValueError("canonical CSV needs timestamp, can_id, dlc, label")
            for line, row in enumerate(reader, 2):
                try:
                    dlc = int(row["dlc"])
                    if not 0 <= dlc <= 8:
                        raise ValueError("DLC must be between 0 and 8")
                    payload = [row.get("data{}".format(i)) for i in range(dlc)]
                    if any(value is None or not value.strip() for value in payload):
                        raise ValueError("canonical CSV requires every payload byte within DLC")
                    data = _payload(payload, dlc)
                    label = row["label"]
                    if label is None or not label.strip():
                        raise ValueError("canonical CSV requires an explicit label on every row")
                    can_id = _can_id(row["can_id"])
                    stamp = _finite_number(row["timestamp"], "timestamp")
                    if end_time is not None and stamp > end_time:
                        break
                    yield stamp, can_id, dlc, data, _flag(label)
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError("{}:{}: {}".format(path, line, exc)) from exc
    elif fmt == "candump":
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line, text in enumerate(handle, 1):
                match = CANDUMP.match(text.strip())
                if not match:
                    raise ValueError("{}:{}: unsupported candump line".format(path, line))
                stamp = _finite_number(match.group(1), "timestamp")
                if end_time is not None and stamp > end_time:
                    break
                data_hex = match.group(3)
                if len(data_hex) % 2:
                    raise ValueError("{}:{}: odd payload length".format(path, line))
                dlc = len(data_hex) // 2
                data = _payload([data_hex[i:i + 2] for i in range(0, len(data_hex), 2)], dlc)
                label = int(any(start <= stamp <= end for start, end in intervals))
                yield stamp, _can_id(match.group(2)), dlc, data, label
    else:
        raise ValueError("format must be hcrl, canonical, or candump")


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _segment_ranges(count, role):
    if role == "benign":
        a, b = int(count * 0.6), int(count * 0.8)
        return [("train", 0, a), ("cal", a, b), ("test", b, count)]
    if role == "attack":
        return [("test", 0, count)]
    raise ValueError("role must be benign or attack")


def _id_codes(ids, vocabulary):
    positions = np.searchsorted(vocabulary, ids)
    clipped = np.minimum(positions, len(vocabulary) - 1)
    return np.where((positions < len(vocabulary)) &
                    (vocabulary[clipped] == ids), positions + 1, 0).astype(np.int64)


def frame_features(frames, vocabulary):
    ids = _id_codes(frames["can_id"], vocabulary)
    features = np.column_stack([
        frames["payload"].astype(np.float32),
        frames["dlc"].astype(np.float32),
        ids.astype(np.float32),
        np.log1p(frames["dt_bus"].astype(np.float32)),
        np.log1p(frames["dt_id"].astype(np.float32)),
    ]).astype(np.float32)
    return features, ids


def prepare(manifest_path, output_dir):
    manifest_path = Path(manifest_path).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError("preparation output must be a new or empty directory: {}".format(output_dir))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict) or not isinstance(manifest.get("dataset"), str)
            or not manifest["dataset"].strip() or not isinstance(manifest.get("captures"), list)
            or not manifest["captures"]):
        raise ValueError("manifest needs dataset and captures")
    names = set()
    sources = set()
    hashes = set()
    inspected = []
    for spec in manifest["captures"]:
        if not isinstance(spec, dict):
            raise ValueError("each capture must be an object")
        name = spec.get("id")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in names:
            raise ValueError("capture IDs must be unique and filename-safe")
        names.add(name)
        if spec.get("format") not in {"hcrl", "canonical", "candump"}:
            raise ValueError("format must be hcrl, canonical, or candump")
        if spec.get("role") not in {"benign", "attack"}:
            raise ValueError("role must be benign or attack")
        if not isinstance(spec.get("path"), str) or not spec["path"].strip():
            raise ValueError("each capture needs a source path")
        source = (manifest_path.parent / spec["path"]).resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        if source in sources:
            raise ValueError("source capture is listed more than once: {}".format(source))
        sources.add(source)
        source_hash = _hash(source)
        if source_hash in hashes:
            raise ValueError("capture duplicates another source's content: {}".format(source))
        hashes.add(source_hash)
        count = 0
        attack_count = 0
        prior_stamp = None
        for stamp, _, _, _, label in iter_frames(spec, source):
            if prior_stamp is not None and stamp < prior_stamp:
                raise ValueError("timestamps go backward in {} at frame {}".format(name, count))
            prior_stamp = stamp
            count += 1
            attack_count += label
        if spec["role"] == "benign" and attack_count:
            raise ValueError("benign capture {} contains a labeled attack".format(name))
        if spec["role"] == "attack" and not attack_count:
            raise ValueError("attack capture {} has no attack labels within its retained range".format(name))
        if count < WINDOW:
            raise ValueError("{} has fewer than 64 frames".format(name))
        ranges = _segment_ranges(count, spec["role"])
        if any(last - first < WINDOW for _, first, last in ranges):
            raise ValueError("every split for {} needs at least {} frames".format(name, WINDOW))
        inspected.append((spec, source, source_hash, ranges))
    if not any(spec["role"] == "benign" for spec, _, _, _ in inspected):
        raise ValueError("at least one benign training capture is required")
    output_dir.mkdir(parents=True, exist_ok=True)
    segments = []
    for spec, source, source_hash, ranges in inspected:
        name = spec["id"]
        files = {}
        for split, first, last in ranges:
            target = output_dir / "{}.{}.npy".format(name, split)
            files[split] = np.lib.format.open_memmap(target, mode="w+", dtype=FRAME,
                                                      shape=(last - first,))
            segments.append({"capture": name, "family": spec.get("family", "normal"),
                             "role": spec["role"], "split": split,
                             "file": target.name, "source": str(source),
                             "source_sha256": source_hash,
                             "source_start_row": first, "source_end_row": last,
                             "rows": last - first})
        previous = {split: [None, {}] for split, _, _ in ranges}
        last_stamp = None
        for row_number, (stamp, can_id, dlc, data, label) in enumerate(iter_frames(spec, source)):
            if last_stamp is not None and stamp < last_stamp:
                raise ValueError("timestamps go backward in {} at frame {}".format(name, row_number))
            last_stamp = stamp
            if spec["role"] == "benign" and label:
                raise ValueError("benign capture {} contains a labeled attack".format(name))
            split, first, _ = next(entry for entry in ranges if entry[1] <= row_number < entry[2])
            prior_stamp, prior_id = previous[split]
            dt_bus = 0.0 if prior_stamp is None else stamp - prior_stamp
            dt_id = 0.0 if can_id not in prior_id else stamp - prior_id[can_id]
            if dt_bus < 0 or dt_id < 0:
                raise ValueError("negative interarrival time in {}".format(name))
            files[split][row_number - first] = (stamp, can_id, dlc, data, label,
                                                dt_bus, dt_id)
            previous[split][0] = stamp
            previous[split][1][can_id] = stamp
        for array in files.values():
            array.flush()
    train = [row for row in segments if row["split"] == "train"]
    if not train:
        raise ValueError("at least one benign training capture is required")
    vocabulary = np.unique(np.concatenate([
        np.unique(np.load(output_dir / row["file"], mmap_mode="r")["can_id"])
        for row in train]))
    sums = np.zeros(12, dtype=np.float64)
    squares = np.zeros(12, dtype=np.float64)
    total = 0
    for row in train:
        frames = np.load(output_dir / row["file"], mmap_mode="r")
        for first in range(0, len(frames), 100000):
            values, _ = frame_features(frames[first:first + 100000], vocabulary)
            sums += values.sum(axis=0, dtype=np.float64)
            squares += np.square(values.astype(np.float64)).sum(axis=0)
            total += len(values)
    mean = sums / total
    std = np.sqrt(np.maximum(squares / total - mean ** 2, 0))
    std[std < 1e-8] = 1
    np.save(output_dir / "vocabulary.npy", vocabulary)
    np.savez(output_dir / "scaler.npz", mean=mean.astype(np.float32),
             std=std.astype(np.float32))
    timing_audit = []
    for row in segments:
        frames = np.load(output_dir / row["file"], mmap_mode="r")
        values = frames["dt_bus"]
        timing_audit.append({"capture": row["capture"], "split": row["split"],
                             "largest_gap_s": float(np.max(values)),
                             "p99_gap_s": float(np.percentile(values, 99)),
                             "first_timestamp_s": float(frames["timestamp"][0]),
                             "last_timestamp_s": float(frames["timestamp"][-1]),
                             "labeled_frame_count": int(np.count_nonzero(frames["label"]))})
    metadata = {"dataset": manifest["dataset"], "window": WINDOW, "hop": HOP,
                "feature_names": FEATURE_NAMES, "segments": segments,
                "timing_audit": timing_audit,
                "manifest_sha256": _hash(manifest_path),
                "id_vocabulary_size": int(len(vocabulary)),
                "split_policy": "benign 60/20/20 contiguous before windowing; attacks test only"}
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


class WindowDataset:
    def __init__(self, processed_dir, split, variant):
        self.directory = Path(processed_dir).resolve()
        self.meta = json.loads((self.directory / "metadata.json").read_text(encoding="utf-8"))
        if not isinstance(self.meta, dict):
            raise ValueError("prepared metadata must be an object")
        if self.meta.get("window") != WINDOW or self.meta.get("hop") != HOP:
            raise ValueError("current models require metadata window 64 and hop 32")
        if self.meta.get("feature_names") != FEATURE_NAMES:
            raise ValueError("prepared feature order does not match the current models")
        if split not in {"train", "cal", "test"}:
            raise ValueError("split must be train, cal, or test")
        self.vocabulary = np.load(self.directory / "vocabulary.npy", allow_pickle=False)
        if (self.vocabulary.ndim != 1 or not len(self.vocabulary)
                or not np.issubdtype(self.vocabulary.dtype, np.integer)):
            raise ValueError("training ID vocabulary must be a nonempty integer vector")
        if (np.any(self.vocabulary < 0) or np.any(self.vocabulary > MAX_CAN_ID)
                or np.any(self.vocabulary[1:] <= self.vocabulary[:-1])):
            raise ValueError("training ID vocabulary must contain sorted unique valid CAN IDs")
        if self.meta.get("id_vocabulary_size") != len(self.vocabulary):
            raise ValueError("vocabulary size does not match metadata")
        with np.load(self.directory / "scaler.npz", allow_pickle=False) as scaler:
            if not {"mean", "std"}.issubset(scaler.files):
                raise ValueError("scaler needs mean and std arrays")
            self.mean = scaler["mean"]
            self.std = scaler["std"]
        for name, values in (("mean", self.mean), ("std", self.std)):
            if (values.shape != (len(FEATURE_NAMES),)
                    or not np.issubdtype(values.dtype, np.floating)
                    or not np.all(np.isfinite(values))):
                raise ValueError("scaler {} must contain twelve finite floating values".format(name))
        if np.any(self.std <= 0):
            raise ValueError("scaler standard deviations must be positive")
        if variant not in {"dense", "sequence", "id", "timing", "combined"}:
            raise ValueError("unknown model variant")
        self.variant = variant
        self.segments = []
        self.ends = []
        total = 0
        if not isinstance(self.meta.get("segments"), list) or not self.meta["segments"]:
            raise ValueError("prepared metadata needs a nonempty segments list")
        artifacts = set()
        for row in self.meta["segments"]:
            if not isinstance(row, dict) or row.get("split") not in {"train", "cal", "test"}:
                raise ValueError("each segment needs a valid split")
            if row.get("role") not in {"benign", "attack"}:
                raise ValueError("each segment needs a benign or attack role")
            if row["split"] in {"train", "cal"} and row["role"] != "benign":
                raise ValueError("training and calibration segments must be benign")
            filename = row.get("file")
            if (not isinstance(filename, str)
                    or not re.fullmatch(r"[A-Za-z0-9_.-]+\.npy", filename)):
                raise ValueError("segments need distinct filenames within the prepared dataset")
            target = (self.directory / filename).resolve()
            if target.parent != self.directory or target in artifacts:
                raise ValueError("segment artifacts must be distinct files within the prepared dataset")
            artifacts.add(target)
            if (not isinstance(row.get("rows"), int) or isinstance(row["rows"], bool)
                    or row["rows"] < WINDOW):
                raise ValueError("each segment must declare at least 64 rows")
            if row["split"] != split:
                continue
            frames = np.load(target, mmap_mode="r", allow_pickle=False)
            if frames.ndim != 1 or frames.dtype != FRAME:
                raise ValueError("{} has an incompatible frame shape or dtype".format(filename))
            if len(frames) != row["rows"]:
                raise ValueError("{} row count does not match metadata".format(filename))
            if np.any(frames["label"] > 1):
                raise ValueError("{} contains labels other than zero or one".format(filename))
            if row["role"] == "benign" and np.any(frames["label"]):
                raise ValueError("{} is marked benign but contains attack labels".format(filename))
            count = max(0, (len(frames) - WINDOW) // HOP + 1)
            if count:
                total += count
                self.ends.append(total)
                self.segments.append((row, frames))

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        segment_index = bisect.bisect_right(self.ends, index)
        offset = self.ends[segment_index - 1] if segment_index else 0
        row, frames = self.segments[segment_index]
        start = (index - offset) * HOP
        window = frames[start:start + WINDOW]
        values, ids = frame_features(window, self.vocabulary)
        values = (values - self.mean) / self.std
        if self.variant in {"dense", "sequence"}:
            columns = list(range(10))
        elif self.variant == "id":
            columns = list(range(9))
        elif self.variant == "timing":
            columns = list(range(12))
        else:
            columns = list(range(9)) + [10, 11]
        return {"x": values[:, columns].astype(np.float32),
                "ids": ids, "label": int(window["label"].any()),
                "capture": row["capture"], "family": row["family"],
                "start_s": float(window["timestamp"][0]),
                "end_s": float(window["timestamp"][-1])}
