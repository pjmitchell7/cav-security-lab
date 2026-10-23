"""Prepare the GEM-CAN v3 release for the existing frozen CAN IDS pipeline."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import re
import zipfile
from collections import Counter
from datetime import datetime, timezone
from itertools import zip_longest
from pathlib import Path

from cavlab.can_data import prepare


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = ROOT / "data" / "raw" / "gem_can" / "GEM_CAN_Dataset_R2.zip"
DEFAULT_METADATA = ROOT / "data" / "raw" / "gem_can" / "GEM_CAN_metadata_v3.json"
DEFAULT_CONVERTED = ROOT / "data" / "raw" / "gem_can" / "converted-v3"
DEFAULT_PROCESSED = ROOT / "data" / "processed" / "gem-can-v3"
ARCHIVE_MD5 = "03f7a86ed05da9ab282f2886bf9b3ca3"
METADATA_MD5 = "68aa81594b2a5efdd02206394f72708b"
MEMBER_ROOT = "GEM_CAN_Dataset_R2/"
NORMAL_MEMBER = MEMBER_ROOT + "GEM_Normal_Driving_Raw_Labeled.csv"
ATTACK_MEMBER = MEMBER_ROOT + "GEM_Attack_Scenario_Raw_Labeled.csv"
NORMAL_RAW_MEMBER = MEMBER_ROOT + "PCAN_Files/GEM_Normal_Driving_Raw.json"
ATTACK_RAW_MEMBER = MEMBER_ROOT + "PCAN_Files/GEM_Attack_Scenario_Raw.trc"
METADATA_MEMBER = MEMBER_ROOT + "GEM_CAN_metadata.json"
EXPECTED_ROWS = {"normal": 100000, "attack": 43444}
EXPECTED_LABELS = {"Normal": 1039, "DoS": 41080,
                   "Brake Tampering": 663, "Steering Tampering": 662}
NORMAL_HEADER = ["timestamp", "arbitration_id", "dlc"] + [
    "data{}".format(index) for index in range(8)] + ["label"]
ATTACK_HEADER = NORMAL_HEADER + ["Attack_Type"]
OUTPUT_HEADER = ["timestamp", "can_id", "dlc"] + [
    "data{}".format(index) for index in range(8)] + ["label"]
ATTACK_PATTERNS = {
    "DoS": (0x000, bytes(8)),
    "Brake Tampering": (0x18FF00F9, bytes.fromhex("05 00 64 5B 0A 00 FF 00")),
    "Steering Tampering": (0x18FF70F9, bytes.fromhex("05 00 C5 85 FA FF 7A 00")),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_csv_rows(archive: zipfile.ZipFile, member: str, expected_header: list[str]):
    with archive.open(member, "r") as binary:
        with io.TextIOWrapper(binary, encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != expected_header:
                raise ValueError("{} header differs from the audited GEM-CAN schema".format(member))
            for source_row, row in enumerate(reader, start=2):
                if None in row or any(row.get(name) is None for name in expected_header):
                    raise ValueError("{} row {} has missing or extra fields".format(member, source_row))
                yield source_row, row


def _raw_normal_rows(archive: zipfile.ZipFile):
    with archive.open(NORMAL_RAW_MEMBER, "r") as binary:
        with io.TextIOWrapper(binary, encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                yield line_number, row


def _raw_attack_rows(archive: zipfile.ZipFile):
    with archive.open(ATTACK_RAW_MEMBER, "r") as binary:
        with io.TextIOWrapper(binary, encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip() or line.lstrip().startswith(";"):
                    continue
                fields = line.split()
                if len(fields) < 14:
                    raise ValueError("attack TRC line {} is malformed".format(line_number))
                try:
                    yield line_number, {
                        "timestamp_ms": float(fields[1]),
                        "can_id": fields[3].upper().removesuffix("H").lstrip("0") or "0",
                        "dlc": int(fields[5]),
                        "payload": [int(value, 16) for value in fields[6:14]],
                    }
                except (TypeError, ValueError) as error:
                    raise ValueError("attack TRC line {} cannot be parsed".format(line_number)) from error


def _parse_frame(row: dict, source_row: int, label_field: str, family_field: str | None):
    try:
        timestamp_ms = float(row["timestamp"])
        if not math.isfinite(timestamp_ms) or timestamp_ms < 0:
            raise ValueError("timestamp is invalid")
        token = row["arbitration_id"].strip()
        if token.lower().startswith("0x"):
            token = token[2:]
        if not re.fullmatch(r"[0-9a-fA-F]{1,8}", token):
            raise ValueError("CAN ID is not a hexadecimal token")
        can_id = int(token, 16)
        if not 0 <= can_id <= 0x1FFFFFFF:
            raise ValueError("CAN ID is outside the 29-bit range")
        dlc = int(row["dlc"])
        if not 0 <= dlc <= 8:
            raise ValueError("DLC is outside 0..8")
        payload = [int(row["data{}".format(index)], 16) for index in range(8)]
        if any(not 0 <= value <= 255 for value in payload):
            raise ValueError("payload byte is outside 00..FF")
        label = int(row[label_field])
        if label not in (0, 1):
            raise ValueError("label must be binary")
        family = (row.get(family_field) or "Normal").strip() if family_field else "Normal"
        if family == "" or (label == 0 and family.casefold() != "normal"):
            raise ValueError("label and attack family disagree")
        if label == 1:
            if family not in ATTACK_PATTERNS:
                raise ValueError("unsupported attack family {!r}".format(family))
            expected_id, expected_payload = ATTACK_PATTERNS[family]
            if can_id != expected_id or bytes(payload) != expected_payload:
                raise ValueError("{} row {} does not match its documented attack ID/payload".format(
                    family, source_row))
        return {
            "source_row": source_row,
            "timestamp_ms": timestamp_ms,
            "timestamp_s": timestamp_ms / 1000.0,
            "can_id": can_id,
            "can_id_raw": row["arbitration_id"].strip(),
            "dlc": dlc,
            "payload": payload,
            "label": label,
            "family": family,
        }
    except (TypeError, KeyError, ValueError, OverflowError) as error:
        raise ValueError("source CSV row {}: {}".format(source_row, error)) from error


def _check_raw_normal(archive: zipfile.ZipFile, rows: list[dict]) -> None:
    count = 0
    sentinel = object()
    for pair in zip_longest(
            _read_csv_rows(archive, NORMAL_MEMBER, NORMAL_HEADER),
            _raw_normal_rows(archive), fillvalue=sentinel):
        if sentinel in pair:
            raise ValueError("normal raw JSON and labeled CSV row counts differ")
        (csv_row, row), (raw_line, raw) = pair
        count += 1
        try:
            same = (
                math.isclose(float(row["timestamp"]), float(raw["Time Offset (ms)"]),
                             rel_tol=0, abs_tol=1e-9)
                and row["arbitration_id"].strip().upper().removeprefix("0X")
                == str(raw["ID (hex)"]).strip().upper().removeprefix("0X")
                and int(row["dlc"]) == int(raw["Data Length"])
                and [int(row["data{}".format(i)], 16) for i in range(8)]
                == [int(value, 16) for value in raw["Data (hex)"].split()]
            )
        except (KeyError, TypeError, ValueError):
            same = False
        if not same:
            raise ValueError("normal CSV row {} differs from raw JSON line {}".format(csv_row, raw_line))
    if count != len(rows):
        raise ValueError("normal raw JSON row count differs from labeled CSV")


def _check_raw_attack(archive: zipfile.ZipFile) -> None:
    count = 0
    sentinel = object()
    for pair in zip_longest(
            _read_csv_rows(archive, ATTACK_MEMBER, ATTACK_HEADER),
            _raw_attack_rows(archive), fillvalue=sentinel):
        if sentinel in pair:
            raise ValueError("attack raw TRC and labeled CSV row counts differ")
        (csv_row, row), (raw_line, raw) = pair
        count += 1
        try:
            same = (
                math.isclose(float(row["timestamp"]), raw["timestamp_ms"],
                             rel_tol=0, abs_tol=1e-9)
                and int(row["arbitration_id"].strip(), 16) == int(raw["can_id"], 16)
                and int(row["dlc"]) == raw["dlc"]
                and [int(row["data{}".format(i)], 16) for i in range(8)] == raw["payload"]
            )
        except (TypeError, ValueError):
            same = False
        if not same:
            raise ValueError("attack CSV row {} differs from raw TRC line {}".format(csv_row, raw_line))
    if count != EXPECTED_ROWS["attack"]:
        raise ValueError("raw attack TRC has {} data rows, expected {}".format(
            count, EXPECTED_ROWS["attack"]))


def _write_canonical(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_HEADER, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            values = {
                "timestamp": "{:.9f}".format(row["timestamp_s"]),
                "can_id": "{:X}".format(row["can_id"]),
                "dlc": row["dlc"],
                "label": "T" if row["label"] else "R",
            }
            for index, value in enumerate(row["payload"]):
                values["data{}".format(index)] = "{:02X}".format(value)
            writer.writerow(values)


def _write_sidecar(path: Path, rows: list[dict]) -> str:
    header = ["test_frame_index", "source_csv_row", "timestamp_ms", "timestamp_s",
              "can_id_raw", "can_id_hex", "dlc", "payload_hex", "label", "attack_type"]
    with path.open("wb") as binary:
        with gzip.GzipFile(filename="", mode="wb", fileobj=binary, mtime=0) as compressed:
            import io
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle, lineterminator="\n")
                writer.writerow(header)
                for index, row in enumerate(rows):
                    writer.writerow([
                        index, row["source_row"], "{:.3f}".format(row["timestamp_ms"]),
                        "{:.9f}".format(row["timestamp_s"]), row["can_id_raw"],
                        "{:X}".format(row["can_id"]), row["dlc"],
                        " ".join("{:02X}".format(value) for value in row["payload"]),
                        row["label"], row["family"],
                    ])
    return _sha256(path)


def _prepare(archive_path: Path, metadata_path: Path,
             converted_dir: Path, processed_dir: Path) -> dict:
    for target, name in ((converted_dir, "converted output"), (processed_dir, "processed output")):
        if target.exists():
            raise FileExistsError("{} already exists; select a new output directory: {}".format(
                name, target))
    archive_path = archive_path.resolve()
    metadata_path = metadata_path.resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)
    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)
    md5 = hashlib.md5(archive_path.read_bytes()).hexdigest()
    if md5 != ARCHIVE_MD5:
        raise ValueError("GEM-CAN archive MD5 differs from the audited v3 release")
    metadata_md5 = hashlib.md5(metadata_path.read_bytes()).hexdigest()
    if metadata_md5 != METADATA_MD5:
        raise ValueError("GEM-CAN metadata MD5 differs from the audited v3 release")
    archive_sha256 = _sha256(archive_path)
    metadata_sha256 = _sha256(metadata_path)
    source_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    converted_dir.mkdir(parents=True)
    normal_rows = []
    attack_rows = []
    with zipfile.ZipFile(archive_path) as archive:
        required = {NORMAL_MEMBER, ATTACK_MEMBER, NORMAL_RAW_MEMBER,
                    ATTACK_RAW_MEMBER, METADATA_MEMBER}
        absent = required.difference(archive.namelist())
        if absent:
            raise ValueError("archive is missing required member(s): {}".format(sorted(absent)))
        embedded_metadata_raw = archive.read(METADATA_MEMBER)
        embedded_metadata = json.loads(embedded_metadata_raw.decode("utf-8"))
        for source_row, row in _read_csv_rows(archive, NORMAL_MEMBER, NORMAL_HEADER):
            parsed = _parse_frame(row, source_row, "label", None)
            if parsed["label"] or parsed["family"].casefold() != "normal":
                raise ValueError("normal capture contains a non-normal row {}".format(source_row))
            normal_rows.append(parsed)
        label_counts = Counter()
        prior_timestamp = None
        reversals = []
        for source_row, row in _read_csv_rows(archive, ATTACK_MEMBER, ATTACK_HEADER):
            parsed = _parse_frame(row, source_row, "label", "Attack_Type")
            label_counts[parsed["family"]] += 1
            if prior_timestamp is not None and parsed["timestamp_ms"] < prior_timestamp:
                reversals.append({"source_csv_row": source_row,
                                  "backstep_ms": prior_timestamp - parsed["timestamp_ms"]})
            prior_timestamp = parsed["timestamp_ms"]
            attack_rows.append(parsed)
        if len(normal_rows) != EXPECTED_ROWS["normal"]:
            raise ValueError("normal row count differs from the audited inventory")
        if len(attack_rows) != EXPECTED_ROWS["attack"] or dict(label_counts) != EXPECTED_LABELS:
            raise ValueError("attack rows or family counts differ from the audited inventory: {} {}".format(
                len(attack_rows), dict(label_counts)))
        _check_raw_normal(archive, normal_rows)
        _check_raw_attack(archive)

    # Both released CSVs retain PCAN's millisecond time offsets. The source
    # TRC header and normal JSON field name independently identify that unit.
    normal_rows.sort(key=lambda row: (row["timestamp_ms"], row["source_row"]))
    attack_rows.sort(key=lambda row: (row["timestamp_ms"], row["source_row"]))
    normal_path = converted_dir / "GEM_Normal_Driving_Raw_Labeled.csv"
    attack_path = converted_dir / "GEM_Attack_Scenario_Raw_Labeled.csv"
    _write_canonical(normal_path, normal_rows)
    _write_canonical(attack_path, attack_rows)
    manifest_path = converted_dir / "manifest.json"
    manifest = {
        "dataset": "gem_can_v3",
        "external_source": {
            "name": "GEM-CAN: A real-world dataset of CAN-bus attack scenarios on an autonomous vehicle",
            "zenodo_record": "https://zenodo.org/records/19161139",
            "article": "https://doi.org/10.1016/j.dib.2026.112805",
            "archive_name": archive_path.name,
            "archive_bytes": archive_path.stat().st_size,
            "archive_md5": md5,
            "archive_sha256": archive_sha256,
            "metadata_name": metadata_path.name,
            "metadata_md5": metadata_md5,
            "metadata_sha256": metadata_sha256,
            "license": "Zenodo marks the record open; no license value was exposed on the record page when captured. Keep source material local and confirm reuse terms before redistribution.",
        },
        "captures": [
            {"id": "gem_normal_driving", "path": normal_path.name,
             "format": "canonical", "role": "benign", "family": "normal_driving"},
            {"id": "gem_attack_scenario", "path": attack_path.name,
             "format": "canonical", "role": "attack", "family": "gem_attack_scenario"},
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    processed = prepare(manifest_path, processed_dir)
    sidecar = processed_dir / "gem_attack_frame_labels.csv.gz"
    sidecar_hash = _write_sidecar(sidecar, attack_rows)

    attack_intervals = {}
    by_family = {}
    for family in EXPECTED_LABELS:
        subset = [row for row in attack_rows if row["family"] == family]
        if subset:
            by_family[family] = {
                "frames": len(subset),
                "start_s": subset[0]["timestamp_s"],
                "end_s": subset[-1]["timestamp_s"],
            }
    attack_intervals = by_family
    import_record = {
        "source_archive": {
            "name": archive_path.name, "bytes": archive_path.stat().st_size,
            "md5": md5, "sha256": archive_sha256,
            "zenodo_record": "https://zenodo.org/records/19161139",
            "article_doi": "10.1016/j.dib.2026.112805",
            "metadata_file": metadata_path.name,
            "metadata_md5": metadata_md5,
            "metadata_sha256": metadata_sha256,
            "license_status": "Record is marked open; explicit license was not visible in the retrieved record. Source stays in ignored data/raw; verify reuse terms before redistribution.",
        },
        "verified_against_raw_captures": {
            "normal_json_rows_match_csv": len(normal_rows),
            "attack_trc_rows_match_csv": len(attack_rows),
        },
        "timestamp_handling": {
            "source_unit": "milliseconds",
            "evidence": ["normal raw JSON field is named Time Offset (ms)",
                         "attack raw TRC declares Time Offset [ms]",
                         "every released labeled CSV row matched its corresponding raw capture timestamp"],
            "conversion": "timestamp_seconds = timestamp_milliseconds / 1000",
            "source_csv_attack_adjacent_time_reversals": len(reversals),
            "max_source_order_backstep_ms": max((r["backstep_ms"] for r in reversals), default=0),
            "ordering": "stable ascending timestamp, then original CSV row; sidecar preserves the original row for each sorted frame",
        },
        "label_handling": {
            "source_labels_preserved": True,
            "positive_id_and_payloads_validated_against_published_patterns": True,
            "source_transition_buffer_reapplied": False,
            "note": "Published labels are retained as supplied; the published article describes its 100 ms transition buffer. It is not applied a second time.",
            "family_counts": dict(label_counts),
            "family_time_ranges_s": attack_intervals,
            "normal_capture_duration_s": (normal_rows[-1]["timestamp_s"]
                                           - normal_rows[0]["timestamp_s"]),
            "attack_capture_duration_s": (attack_rows[-1]["timestamp_s"]
                                           - attack_rows[0]["timestamp_s"]),
        },
        "inventory_discrepancies": [
            "The local v2 archive has 43,444 attack-trace rows and 1,039 normal rows; the published article reports 43,443 and 1,038, respectively.",
            "The latest v3 standalone metadata reports approximately 11 ms tampering intervals; the older metadata embedded in the unchanged ZIP incorrectly says 11,100 ms.",
            "The article describes the released CSV timestamps as seconds, while the raw PCAN source fields and CSV values are milliseconds; the import converts them to seconds.",
            "The article describes the normal capture as 15 minutes; the matched raw timestamps span about 6.14 minutes.",
        ],
        "label_sidecar": {
            "file": sidecar.name, "sha256": sidecar_hash,
            "rows": len(attack_rows),
            "schema": ["test_frame_index", "source_csv_row", "timestamp_ms", "timestamp_s",
                       "can_id_raw", "can_id_hex", "dlc", "payload_hex", "label", "attack_type"],
        },
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "source_metadata_claims": {
            "latest_v3_attack_scenarios": source_metadata.get("attack_scenarios"),
            "embedded_zip_metadata_attack_scenarios": embedded_metadata.get("attack_scenarios"),
            "embedded_zip_metadata_sha256": hashlib.sha256(embedded_metadata_raw).hexdigest(),
            "reconciliation": "The v3 standalone metadata, raw TRC, and published article support about 11 ms tampering intervals. The older metadata embedded inside the otherwise unchanged ZIP says 11,100 ms. The import records this version mismatch; the one-row count and timestamp-unit discrepancies also remain documented.",
        },
    }
    processed["external_source"] = manifest["external_source"]
    processed["gem_can_import"] = import_record
    (processed_dir / "metadata.json").write_text(
        json.dumps(processed, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"processed_dir": str(processed_dir), "normal_frames": len(normal_rows),
            "attack_frames": len(attack_rows), "attack_families": dict(label_counts),
            "attack_order_reversals_sorted": len(reversals),
            "sidecar_sha256": sidecar_hash,
            "metadata_sha256": _sha256(processed_dir / "metadata.json")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit and prepare GEM-CAN v3 without overwriting data")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--converted-out", type=Path, default=DEFAULT_CONVERTED)
    parser.add_argument("--processed-out", type=Path, default=DEFAULT_PROCESSED)
    args = parser.parse_args()
    try:
        result = _prepare(args.archive, args.metadata,
                          args.converted_out, args.processed_out)
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
