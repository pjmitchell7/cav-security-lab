"""Validate and prepare AutoHack C-CAN data for the existing CAN study.

The script prepares data and checks the model loaders. It does not train a model.
Existing outputs are never overwritten.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import re
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from cavlab.can_data import HOP, WINDOW, WindowDataset, frame_features, prepare


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = ROOT / "data" / "raw" / "autohack" / "Autohack2025_Dataset.zip"
DEFAULT_STAGING = ROOT / "data" / "raw" / "autohack" / "converted-c-can-window-mask-v1"
DEFAULT_PREPARED = ROOT / "data" / "processed" / "autohack-c-can-window-mask-v1"
ARCHIVE_MEMBERS = {
    "train": "Autohack2025_Dataset/Interface/train/autohack_train_both_interface.csv",
    "test": "Autohack2025_Dataset/Interface/test/autohack_test_both_interface.csv",
}
EXPECTED_ARCHIVE_BYTES = 309_108_946
EXPECTED_ARCHIVE_MD5 = "78193f5f4927d7799952d35044657dc2"
EXPECTED_ARCHIVE_SHA256 = "7b6112b98f775e2b66ca3aea229754ab1eb30b11020343a674f4c5723d570a51"
EXPECTED_TOTAL_ROWS = {"train": 6_922_600, "test": 2_711_497}
EXPECTED_BUS_ROWS = {
    "train": {"C-CAN": 4_026_488, "P-CAN": 2_655_149, "B-CAN": 240_963},
    "test": {"C-CAN": 1_678_489, "P-CAN": 883_323, "B-CAN": 149_685},
}
EXPECTED_C_LABELS = {
    "train": {"Normal": 3_927_087, "DoS": 14_419, "Fuzzing": 38_191,
              "Replay": 24_123, "Spoofing": 22_088, "UDS_Spoofing": 580},
    "test": {"Normal": 1_634_172, "DoS": 8_490, "Fuzzing": 13_147,
             "Replay": 16_876, "Spoofing": 5_384, "UDS_Spoofing": 420},
}
EXPECTED_C_UNIQUE_IDS = {"train": 2_048, "test": 2_046}
HEADER = ["Interface", "Timestamp", "Arbitration_ID", "DLC", "Data", "Label"]
CANONICAL_HEADER = ["timestamp", "can_id", "dlc"] + [
    "data{}".format(index) for index in range(8)
] + ["label"]
SIDECAR_HEADER = [
    "c_can_row", "source_csv_row", "timestamp", "arbitration_id_raw",
    "arbitration_id_hex", "dlc", "payload_hex", "label_raw", "label_family",
]
FIT_FRACTION = 0.8
SOURCE_URL = "https://zenodo.org/records/20321379"
DATASET_URL = "https://mose.kookmin.ac.kr/mose/AutoHackDataset.do"


def _digest(path: Path, algorithm: str) -> str:
    value = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _assert_new_repo_path(path: Path, name: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == ROOT or not resolved.is_relative_to(ROOT):
        raise ValueError("{} must be a new path inside the repository".format(name))
    if resolved.exists():
        raise FileExistsError("{} already exists; choose a fresh path: {}".format(name, resolved))
    return resolved


def _parse_timestamp(raw: str, split: str, source_row: int) -> float:
    try:
        value = float(raw.strip())
    except (AttributeError, ValueError, OverflowError) as exc:
        raise ValueError("{} row {} has an invalid timestamp".format(split, source_row)) from exc
    if not math.isfinite(value):
        raise ValueError("{} row {} has a non-finite timestamp".format(split, source_row))
    return value


def _parse_can_id(raw: str, split: str, source_row: int) -> int:
    value = raw.strip()
    if value.lower().startswith("0x"):
        value = value[2:]
    if not re.fullmatch(r"[0-9a-fA-F]{1,8}", value):
        raise ValueError("{} row {} has an invalid hexadecimal CAN ID".format(split, source_row))
    identity = int(value, 16)
    if not 0 <= identity <= 0x1FFFFFFF:
        raise ValueError("{} row {} has a CAN ID outside the 29-bit range".format(split, source_row))
    return identity


def _label(raw: str, split: str, source_row: int) -> tuple[str, int]:
    value = raw.strip()
    key = value.casefold()
    if key == "normal":
        return "Normal", 0
    if key in {"dos", "fuzzing", "replay", "spoofing"}:
        return {"dos": "DoS", "fuzzing": "Fuzzing", "replay": "Replay",
                "spoofing": "Spoofing"}[key], 1
    if key.startswith("spoofing_uds") or key.startswith("uds_spoofing"):
        return "UDS_Spoofing", 1
    raise ValueError("{} row {} has an unsupported label {!r}".format(split, source_row, value))


def _payload(raw: str, dlc: int, split: str, source_row: int) -> list[int]:
    value = raw.strip()
    parts = re.split(r"[\s,]+", value) if value else []
    if not 0 <= dlc <= 8 or len(parts) != dlc:
        raise ValueError("{} row {} has DLC/Data length mismatch".format(split, source_row))
    result = []
    for part in parts:
        token = part.strip()
        if token.lower().startswith("0x"):
            token = token[2:]
        if not re.fullmatch(r"[0-9a-fA-F]{1,2}", token):
            raise ValueError("{} row {} has an invalid payload byte".format(split, source_row))
        result.append(int(token, 16))
    return result


def _canonical_row(timestamp_raw: str, can_id: int, dlc: int,
                   payload: list[int], attack: int) -> dict[str, str]:
    result = {"timestamp": timestamp_raw.strip(), "can_id": "{:03X}".format(can_id),
              "dlc": str(dlc), "label": "T" if attack else "R"}
    for index in range(8):
        result["data{}".format(index)] = "{:02X}".format(payload[index]) if index < dlc else ""
    return result


def _validate_counts(split: str, total_rows: int, bus_rows: Counter,
                     c_labels: Counter, unique_ids: dict[str, set[int]]) -> None:
    if total_rows != EXPECTED_TOTAL_ROWS[split]:
        raise ValueError("{} total row count {} != expected {}".format(
            split, total_rows, EXPECTED_TOTAL_ROWS[split]))
    if dict(bus_rows) != EXPECTED_BUS_ROWS[split]:
        raise ValueError("{} interface counts differ from the published inventory".format(split))
    if dict(c_labels) != EXPECTED_C_LABELS[split]:
        raise ValueError("{} C-CAN label counts differ from the published inventory: {}".format(
            split, dict(c_labels)))
    if len(unique_ids["C-CAN"]) != EXPECTED_C_UNIQUE_IDS[split]:
        raise ValueError("{} C-CAN unique-ID count differs from the audited inventory".format(split))


def _scan_split(archive: zipfile.ZipFile, split: str, writers: dict) -> dict:
    member = ARCHIVE_MEMBERS[split]
    if member not in archive.namelist():
        raise FileNotFoundError("required AutoHack archive member is absent: {}".format(member))
    total_rows = 0
    bus_rows = Counter()
    labels_by_bus = {name: Counter() for name in ("C-CAN", "P-CAN", "B-CAN")}
    c_labels = Counter()
    unique_ids = {name: set() for name in ("C-CAN", "P-CAN", "B-CAN")}
    previous = {}
    time_ranges = {}
    hex_alpha_example = None
    c_can_row = 0
    fit_boundary = int(EXPECTED_BUS_ROWS["train"]["C-CAN"] * FIT_FRACTION)

    with archive.open(member, "r") as binary:
        with io.TextIOWrapper(binary, encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != HEADER:
                raise ValueError("{} header differs from expected AutoHack schema".format(split))
            for source_csv_row, row in enumerate(reader, start=2):
                total_rows += 1
                if None in row or any(row.get(name) is None for name in HEADER):
                    raise ValueError("{} row {} has missing or extra columns".format(split, source_csv_row))
                interface = row["Interface"].strip()
                if interface not in labels_by_bus:
                    raise ValueError("{} row {} has unknown interface {!r}".format(
                        split, source_csv_row, interface))
                timestamp = _parse_timestamp(row["Timestamp"], split, source_csv_row)
                if interface in previous and timestamp < previous[interface]:
                    raise ValueError("{} timestamp goes backwards on {} at row {}".format(
                        split, interface, source_csv_row))
                previous[interface] = timestamp
                if interface not in time_ranges:
                    time_ranges[interface] = [timestamp, timestamp]
                else:
                    time_ranges[interface][1] = timestamp

                family, attack = _label(row["Label"], split, source_csv_row)
                identity = _parse_can_id(row["Arbitration_ID"], split, source_csv_row)
                if interface == "C-CAN" and re.search(r"[A-Fa-f]", row["Arbitration_ID"]):
                    hex_alpha_example = hex_alpha_example or row["Arbitration_ID"].strip()
                try:
                    dlc = int(row["DLC"].strip())
                except (ValueError, AttributeError) as exc:
                    raise ValueError("{} row {} has invalid DLC".format(split, source_csv_row)) from exc
                payload = _payload(row["Data"], dlc, split, source_csv_row)

                bus_rows[interface] += 1
                labels_by_bus[interface][family] += 1
                unique_ids[interface].add(identity)
                if interface != "C-CAN":
                    continue

                c_labels[family] += 1
                canonical = _canonical_row(row["Timestamp"], identity, dlc, payload, attack)
                if split == "train":
                    destination = "train" if c_can_row < fit_boundary else "cal"
                    writers[destination].writerow(canonical)
                else:
                    writers["test"].writerow(canonical)
                    writers["sidecar"].writerow({
                        "c_can_row": c_can_row,
                        "source_csv_row": source_csv_row,
                        "timestamp": row["Timestamp"].strip(),
                        "arbitration_id_raw": row["Arbitration_ID"].strip(),
                        "arbitration_id_hex": "{:03X}".format(identity),
                        "dlc": dlc,
                        "payload_hex": " ".join("{:02X}".format(value) for value in payload),
                        "label_raw": row["Label"].strip(),
                        "label_family": family,
                    })
                c_can_row += 1

    _validate_counts(split, total_rows, bus_rows, c_labels, unique_ids)
    if hex_alpha_example is None:
        raise ValueError("{} C-CAN IDs contain no alphabetic hex digit to anchor the radix".format(split))
    return {
        "split": split, "archive_member": member, "rows": total_rows,
        "rows_by_interface": dict(bus_rows), "labels_by_interface": {
            bus: dict(counts) for bus, counts in labels_by_bus.items()},
        "c_can_rows": c_can_row, "c_can_label_counts": dict(c_labels),
        "unique_ids_by_interface": {bus: len(ids) for bus, ids in unique_ids.items()},
        "time_range_s_by_interface": time_ranges,
        "hexadecimal_id_example": hex_alpha_example,
    }


def _window_label_counts(frames: np.ndarray) -> dict:
    frame_labels = frames["label"].astype(np.int64, copy=False)
    count = max(0, (len(frame_labels) - WINDOW) // HOP + 1)
    prefix = np.empty(len(frame_labels) + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(frame_labels, dtype=np.int64, out=prefix[1:])
    starts = np.arange(count, dtype=np.int64) * HOP
    positive = prefix[starts + WINDOW] > prefix[starts]
    return {"total": int(count), "positive": int(np.count_nonzero(positive)),
            "negative": int(count - np.count_nonzero(positive)),
            "clean_starts": starts[~positive]}


def _validate_prepared(directory: Path, source_audits: dict) -> dict:
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    segments = metadata["segments"]
    frame_counts = {split: sum(row["rows"] for row in segments if row["split"] == split)
                    for split in ("train", "cal", "test")}
    expected_fit = int(EXPECTED_BUS_ROWS["train"]["C-CAN"] * FIT_FRACTION)
    if frame_counts != {"train": expected_fit, "cal": EXPECTED_BUS_ROWS["train"]["C-CAN"] - expected_fit,
                        "test": EXPECTED_BUS_ROWS["test"]["C-CAN"]}:
        raise ValueError("prepared split frame counts do not match the source row boundary")

    window_counts = {}
    clean_window_counts = {}
    for variant in ("dense", "sequence", "id", "timing", "combined"):
        for split in ("train", "cal", "test"):
            dataset = WindowDataset(directory, split, variant)
            if not len(dataset):
                raise ValueError("{} {} has no usable windows".format(variant, split))
            sample = dataset[0]
            if sample["x"].shape[0] != WINDOW or sample["ids"].shape[0] != WINDOW:
                raise ValueError("{} {} produced an incompatible window shape".format(variant, split))
            if split in {"train", "cal"}:
                for segment_index, (row, frames) in enumerate(dataset.segments):
                    if row["role"] != "mixed" or row.get("exclude_attack_windows") is not True:
                        raise ValueError("{} segment lacks the masked-mixed policy".format(split))
                    starts = dataset.window_starts[segment_index]
                    prefix = np.empty(len(frames) + 1, dtype=np.int64)
                    prefix[0] = 0
                    np.cumsum(frames["label"], dtype=np.int64, out=prefix[1:])
                    if np.any(prefix[starts + WINDOW] != prefix[starts]):
                        raise ValueError("{} loader retained an attack-containing window".format(split))
            window_counts["{}_{}".format(variant, split)] = len(dataset)
            if variant == "dense" and split in {"train", "cal"}:
                clean_window_counts[split] = len(dataset)

    frame_counts_by_split = {}
    window_audits = {}
    for split in ("train", "cal", "test"):
        record = next(row for row in segments if row["split"] == split)
        frames = np.load(directory / record["file"], mmap_mode="r", allow_pickle=False)
        window_audits[split] = _window_label_counts(frames)
        frame_counts_by_split[split] = {
            "total_frames": len(frames), "attack_frames": int(np.count_nonzero(frames["label"])),
            "normal_frames": int(len(frames) - np.count_nonzero(frames["label"])),
        }
    if clean_window_counts["train"] != window_audits["train"]["negative"]:
        raise ValueError("training loader clean-window count differs from label audit")
    if clean_window_counts["cal"] != window_audits["cal"]["negative"]:
        raise ValueError("calibration loader clean-window count differs from label audit")
    if window_audits["test"]["positive"] == 0 or window_audits["test"]["negative"] == 0:
        raise ValueError("official test session must contain positive and negative windows")

    vocabulary = np.load(directory / "vocabulary.npy", allow_pickle=False)
    train_record = next(row for row in segments if row["split"] == "train")
    train_frames = np.load(directory / train_record["file"], mmap_mode="r", allow_pickle=False)
    normal_mask = train_frames["label"] == 0
    expected_vocabulary = np.unique(train_frames["can_id"][normal_mask])
    if not np.array_equal(vocabulary, expected_vocabulary):
        raise ValueError("ID vocabulary includes non-training or attack-only IDs")
    expected_sums = np.zeros(12, dtype=np.float64)
    expected_squares = np.zeros(12, dtype=np.float64)
    expected_rows = 0
    for first in range(0, len(train_frames), 100000):
        batch = train_frames[first:first + 100000]
        batch = batch[batch["label"] == 0]
        if not len(batch):
            continue
        values, _ = frame_features(batch, vocabulary)
        values64 = values.astype(np.float64)
        expected_sums += values.sum(axis=0, dtype=np.float64)
        expected_squares += np.square(values64).sum(axis=0)
        expected_rows += len(values)
    expected_mean = expected_sums / expected_rows
    expected_std = np.sqrt(np.maximum(expected_squares / expected_rows - expected_mean ** 2, 0))
    expected_std[expected_std < 1e-8] = 1
    scaler_clean_rows = frame_counts_by_split["train"]["normal_frames"]
    with np.load(directory / "scaler.npz", allow_pickle=False) as scaler:
        if not np.all(np.isfinite(scaler["mean"])) or not np.all(np.isfinite(scaler["std"])):
            raise ValueError("prepared scaler contains non-finite values")
        if np.any(scaler["std"] <= 0):
            raise ValueError("prepared scaler has a nonpositive standard deviation")
        if not np.allclose(scaler["mean"], expected_mean.astype(np.float32), rtol=1e-6, atol=1e-7):
            raise ValueError("prepared scaler mean does not match Normal-labeled train frames")
        if not np.allclose(scaler["std"], expected_std.astype(np.float32), rtol=1e-6, atol=1e-7):
            raise ValueError("prepared scaler deviation does not match Normal-labeled train frames")

    return {
        "frames": frame_counts_by_split,
        "windows": window_counts,
        "fit_calibration_clean_windows": clean_window_counts,
        "all_candidate_window_labels": {
            split: {key: value for key, value in result.items() if key != "clean_starts"}
            for split, result in window_audits.items()},
        "training_id_vocabulary_size": int(len(vocabulary)),
        "training_scaler_fit_population": "Normal-labeled train frames only",
        "training_scaler_fit_frame_count": int(scaler_clean_rows),
        "positive_train_calibration_windows_retained": 0,
        "test_attack_frame_count": frame_counts_by_split["test"]["attack_frames"],
        "test_label_counts": source_audits["test"]["c_can_label_counts"],
    }


def prepare_autohack(archive_path: Path, staging_path: Path, output_path: Path) -> dict:
    archive_path = archive_path.expanduser().resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)
    if archive_path.stat().st_size != EXPECTED_ARCHIVE_BYTES:
        raise ValueError("AutoHack archive size differs from the verified source record")
    md5 = _digest(archive_path, "md5")
    sha256 = _digest(archive_path, "sha256")
    if md5 != EXPECTED_ARCHIVE_MD5 or sha256 != EXPECTED_ARCHIVE_SHA256:
        raise ValueError("AutoHack archive hash differs from the verified download")

    staging = _assert_new_repo_path(staging_path, "staging directory")
    output = _assert_new_repo_path(output_path, "prepared directory")
    if staging == output or staging in output.parents or output in staging.parents:
        raise ValueError("staging and prepared directories must be separate")
    staging.mkdir(parents=True)
    sidecar_path = staging / "test_frame_labels.csv.gz"
    files = {
        "train": staging / "train_c_can_mixed.csv",
        "cal": staging / "cal_c_can_mixed.csv",
        "test": staging / "test_c_can_mixed.csv",
    }
    handles = {split: path.open("w", encoding="utf-8", newline="")
               for split, path in files.items()}
    writers = {split: csv.DictWriter(handle, fieldnames=CANONICAL_HEADER, lineterminator="\n")
               for split, handle in handles.items()}
    for writer in writers.values():
        writer.writeheader()
    sidecar_handle = gzip.open(sidecar_path, "wt", encoding="utf-8", newline="", compresslevel=6)
    sidecar_writer = csv.DictWriter(sidecar_handle, fieldnames=SIDECAR_HEADER, lineterminator="\n")
    sidecar_writer.writeheader()
    writers["sidecar"] = sidecar_writer
    source_audits = {}

    try:
        with zipfile.ZipFile(archive_path) as archive:
            train_audit = _scan_split(archive, "train", writers)
            test_audit = _scan_split(archive, "test", writers)
        for handle in handles.values():
            handle.close()
        sidecar_handle.close()
        source_audits = {"train": train_audit, "test": test_audit}
    except BaseException:
        for handle in handles.values():
            handle.close()
        sidecar_handle.close()
        raise

    train_spec = {
        "id": "autohack_train_c_can", "path": files["train"].name,
        "format": "canonical", "role": "mixed", "family": "autohack_mixed_train",
        "split": "train", "exclude_attack_windows": True,
    }
    cal_spec = {
        "id": "autohack_cal_c_can", "path": files["cal"].name,
        "format": "canonical", "role": "mixed", "family": "autohack_mixed_cal",
        "split": "cal", "exclude_attack_windows": True,
    }
    test_spec = {
        "id": "autohack_test_c_can", "path": files["test"].name,
        "format": "canonical", "role": "attack", "family": "autohack_all_attack_types",
        "split": "test",
    }
    manifest = {
        "dataset": "autohack_c_can_session_v1",
        "provenance": {
            "source": "AutoHack: A Physically Verified Multi-Bus CAN Dataset for Intrusion Detection System Evaluation",
            "dataset_page": DATASET_URL, "zenodo_record": SOURCE_URL,
            "archive": str(archive_path), "archive_bytes": archive_path.stat().st_size,
            "archive_md5": md5, "archive_sha256": sha256, "license": "CC BY 4.0",
            "id_encoding": "Hexadecimal token convention, supported by alphabetic hex tokens in the same Arbitration_ID column. Numeric-only source examples do not explicitly state radix; this remains a documented assumption.",
        },
        "label_mapping": {"Normal": "R", "DoS": "T", "Fuzzing": "T", "Spoofing": "T",
                          "Replay": "T", "Spoofing_UDS_* / UDS_Spoofing*": "T"},
        "split_policy": {
            "official_test": "Entire official test session, C-CAN only; never used for fitting or threshold calibration.",
            "train_cal": "The official C-CAN train session remains in source order and is partitioned at the 80% source-row boundary: first portion for fit, final portion for calibration.",
            "fit_cutoff_c_can_row": int(EXPECTED_BUS_ROWS["train"]["C-CAN"] * FIT_FRACTION),
            "mixed_window_policy": "Train/cal retain original timestamps and labels. Every 64-frame window containing an attack frame is excluded. Scaler and ID vocabulary use only Normal-labeled train frames.",
            "timing_boundary": "Timing history resets after positive frames in mixed train/cal captures, preventing an attack frame from affecting timing features of later clean windows.",
        },
        "captures": [train_spec, cal_spec, test_spec],
    }
    manifest_path = staging / "manifest.json"
    _write_json(manifest_path, manifest)

    metadata = prepare(manifest_path, output)
    sidecar_target = output / "autohack_test_frame_labels.csv.gz"
    shutil.copyfile(sidecar_path, sidecar_target)
    source_manifest_target = output / "source_manifest.json"
    shutil.copyfile(manifest_path, source_manifest_target)
    validation = _validate_prepared(output, source_audits)
    metadata["external_source"] = manifest["provenance"]
    metadata["autohack_import"] = {
        "interface": "C-CAN",
        "source_audit": source_audits,
        "label_mapping": manifest["label_mapping"],
        "split_policy": manifest["split_policy"],
        "binary_metric_family": "all_attack_types_aggregated",
        "per_frame_label_sidecar": {
            "file": sidecar_target.name, "sha256": _digest(sidecar_target, "sha256"),
            "row_alignment": "row k corresponds to frame k of the official test C-CAN sequence and prepared test segment",
            "fields": SIDECAR_HEADER,
        },
        "source_manifest": {"file": source_manifest_target.name,
                             "sha256": _digest(source_manifest_target, "sha256")},
        "validation": validation,
        "interpretation_limit": "One vehicle and an independent recording session; this preparation does not test cross-vehicle generalization. Family labels are retained per test frame, but the current model report groups by capture-level family and therefore reports only aggregate attack metrics.",
    }
    _write_json(output / "metadata.json", metadata)
    _write_json(output / "import_report.json", {
        "state": "prepared_and_validated_no_training_run",
        "prepared_dir": str(output), "staging_dir": str(staging),
        "archive_md5": md5, "archive_sha256": sha256,
        "validation": validation,
        "source_label_counts": {split: audit["c_can_label_counts"]
                                for split, audit in source_audits.items()},
    })
    return {"prepared_dir": str(output), "staging_dir": str(staging),
            "archive_md5": md5, "archive_sha256": sha256, "validation": validation,
            "source_label_counts": {split: audit["c_can_label_counts"]
                                    for split, audit in source_audits.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--staging", type=Path, default=DEFAULT_STAGING,
                        help="new directory for converted canonical CSVs and source manifest")
    parser.add_argument("--out", type=Path, default=DEFAULT_PREPARED,
                        help="new prepared-data directory; never overwritten")
    args = parser.parse_args()
    result = prepare_autohack(args.archive, args.staging, args.out)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
