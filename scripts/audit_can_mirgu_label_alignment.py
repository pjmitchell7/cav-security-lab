from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
from bisect import bisect_right

from cavlab.capture_inventory import JSONObjectPairs, parse_can_mirgu_metadata

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifests" / "can-mirgu-author-drive-20260930.json"
DATA_ROOT = ROOT / "data" / "raw" / "can-mirgu-author-drive-20260930"
LEDGER = ROOT / "runs" / "reports" / "can-mirgu-drive-intake-20260930" / "acquisition-ledger.jsonl"
STRUCTURE_REPORT = ROOT / "runs" / "reports" / "can-mirgu-drive-intake-20260930" / "full-audit.json"
METADATA_RELATIVE = Path("Attack") / "Attacks_metadata.json"
ATTACK_GROUPS = {"real", "masquerade", "suspension"}
FOLDERS = {
    "real": Path("Attack") / "Real_attacks",
    "masquerade": Path("Attack") / "Masquerade_attacks",
    "suspension": Path("Attack") / "Suspension_attacks",
}
CANDUMP = re.compile(
    rb"^\((\d+(?:\.\d+)?)\)\s+([A-Za-z0-9_.:-]+)\s+"
    rb"([0-9A-Fa-f]{1,8})#([0-9A-Fa-f]*)(?:\s+([^\s]+))?$"
)
# These three pairs are the only non-exact filename joins after the unique
# metadata-key and capture-stem inventories are compared.
METADATA_KEY_TO_FILE_STEM = {
    "Fuzzing_valid_IDs_and_DoS_attack": "Fuzzing_valid_IDs_DoS",
    "Reverse_speedometer_and_fuzzing_attack": "Reverse_speedometer_fuzzing_attack",
    "Steering_angle_replay_attack": "Steering_angle_replay",
}
TIMESTAMP_TOLERANCE = Decimal("0.000001")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def all_interval_pairs(record: JSONObjectPairs):
    """Return every interval occurrence without flattening duplicate keys."""
    found = []
    malformed = []
    counts = Counter()
    for field, value in record:
        if "interval" not in field.casefold():
            continue
        counts[field] += 1
        if not isinstance(value, list) or len(value) != 2:
            malformed.append(field)
            continue
        try:
            start, end = Decimal(str(value[0])), Decimal(str(value[1]))
        except (InvalidOperation, ValueError):
            malformed.append(field)
            continue
        if not start.is_finite() or not end.is_finite() or start > end:
            malformed.append(field)
            continue
        found.append((field, start, end))
    duplicates = {name: count for name, count in sorted(counts.items()) if count > 1}
    return found, duplicates, malformed


def build_metadata_map(document):
    if not isinstance(document, JSONObjectPairs):
        raise SystemExit("Pinned metadata parser did not preserve the top-level object.")
    names = [name for name, _ in document]
    if len(names) != len(set(names)):
        raise SystemExit("Duplicate top-level metadata record names require explicit review.")
    return list(document)


def main():
    parser = argparse.ArgumentParser(
        description="Compare CAN-MIRGU frame-label positions with source metadata intervals without exposing payloads."
    )
    parser.add_argument("--out", required=True, help="New JSON report path; existing files are never overwritten.")
    parser.add_argument("--structure-report", default=str(STRUCTURE_REPORT), help="Completed source-structure JSON report.")
    args = parser.parse_args()
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    if out.exists():
        raise SystemExit("Refusing to overwrite an existing report: " + str(out))

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    structure_report = Path(args.structure_report)
    if not structure_report.is_absolute():
        structure_report = ROOT / structure_report
    structure = json.loads(structure_report.read_text(encoding="utf-8"))
    if structure.get("status") != "source_structure_complete":
        raise SystemExit("The source-structure audit is not complete.")
    structure_by_id = {row["capture_id"]: row for row in structure["captures"]}
    ledger_rows = [json.loads(line) for line in LEDGER.read_text(encoding="utf-8").splitlines() if line.strip()]
    ledger_by_id = {}
    for row in ledger_rows:
        if row["drive_file_id"] in ledger_by_id:
            raise SystemExit("Duplicate acquisition-ledger entry for a Drive file.")
        ledger_by_id[row["drive_file_id"]] = row

    metadata_asset = manifest["metadata_assets"][0]
    metadata_ledger = ledger_by_id.get(metadata_asset["id"])
    if metadata_ledger is None:
        raise SystemExit("Metadata acquisition is missing from the ledger.")
    metadata_path = ROOT / metadata_ledger["relative_path"]
    metadata_bytes = metadata_path.read_bytes()
    metadata = parse_can_mirgu_metadata(metadata_bytes, allow_repair=True)
    if metadata["source_sha256"] != metadata_asset["observed_sha256_from_prior_review"]:
        raise SystemExit("Metadata bytes do not match the exact reviewed hash.")
    metadata_items = build_metadata_map(metadata["document"])

    attack_rows = [row for row in manifest["captures"] if row["source_group"] in ATTACK_GROUPS]
    if len(attack_rows) != len(metadata_items):
        raise SystemExit("Attack capture count and metadata record count differ.")

    stem_to_capture = {Path(row["name"]).stem: row for row in attack_rows}
    if len(stem_to_capture) != len(attack_rows):
        raise SystemExit("Duplicate attack capture stems require manual review.")
    mapped = []
    used_stems = set()
    for metadata_name, record in metadata_items:
        file_stem = METADATA_KEY_TO_FILE_STEM.get(metadata_name, metadata_name)
        capture = stem_to_capture.get(file_stem)
        if capture is None or file_stem in used_stems:
            raise SystemExit("Metadata-to-file mapping is missing or non-unique: " + metadata_name)
        used_stems.add(file_stem)
        mapped.append((metadata_name, file_stem, capture, record))
    if used_stems != set(stem_to_capture):
        raise SystemExit("Some attack files lack metadata records.")

    capture_results = []
    total = Counter()
    for metadata_name, file_stem, capture, record in mapped:
        capture_id = capture["capture_id"]
        structural = structure_by_id.get(capture_id)
        if structural is None:
            raise SystemExit("The structural report lacks an attack capture: " + capture_id)
        expected_path = DATA_ROOT / FOLDERS[capture["source_group"]] / capture["name"]
        if structural["path"] != expected_path.relative_to(ROOT).as_posix():
            raise SystemExit("Capture path differs between manifest and structural report.")
        intervals, duplicate_interval_fields, malformed_intervals = all_interval_pairs(record)
        if malformed_intervals:
            raise SystemExit("Unusable interval structure in metadata record: " + metadata_name)
        intervals = sorted(intervals, key=lambda item: (item[1], item[2], item[0]))
        merged = []
        for _, start, end in intervals:
            start -= TIMESTAMP_TOLERANCE
            end += TIMESTAMP_TOLERANCE
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        starts = [item[0] for item in merged]

        counts = Counter()
        digest = hashlib.sha256()
        previous_stamp = None
        with expected_path.open("rb") as handle:
            for line_number, raw in enumerate(handle, 1):
                digest.update(raw)
                stripped = raw.strip()
                if not stripped:
                    continue
                match = CANDUMP.fullmatch(stripped)
                if match is None:
                    raise SystemExit(f"Malformed row in {capture_id} at line {line_number}.")
                try:
                    stamp = Decimal(match.group(1).decode("ascii"))
                except (InvalidOperation, UnicodeDecodeError) as exc:
                    raise SystemExit(f"Invalid timestamp in {capture_id} at line {line_number}.") from exc
                if previous_stamp is not None and stamp < previous_stamp:
                    raise SystemExit("Timestamp order changed since the source audit: " + capture_id)
                previous_stamp = stamp
                label = match.group(5)
                if label not in (b"0", b"1"):
                    raise SystemExit("Non-binary or missing frame label: " + capture_id)
                key = "label_" + label.decode("ascii")
                counts[key] += 1
                index = bisect_right(starts, stamp) - 1
                inside = index >= 0 and stamp <= merged[index][1]
                counts["inside_interval_" + ("1" if inside else "0")] += 1
                counts[key + "_inside_interval"] += int(inside)
                counts[key + "_outside_interval"] += int(not inside)

        if digest.hexdigest() != structural["sha256"]:
            raise SystemExit("Capture changed after structural audit: " + capture_id)
        if sum(counts[key] for key in ("label_0", "label_1")) != structural["frame_rows"]:
            raise SystemExit("Frame count differs from structural audit: " + capture_id)
        if not intervals:
            alignment = "no_metadata_interval"
        elif counts["label_1"] == 0:
            alignment = "no_positive_labels"
        elif counts["label_1_outside_interval"] == 0:
            alignment = "all_positive_labels_inside_interval_union"
        else:
            alignment = "positive_labels_outside_interval_union"

        item = {
            "capture_id": capture_id,
            "source_group": capture["source_group"],
            "metadata_record": metadata_name,
            "filename_join": "explicit_alias" if metadata_name in METADATA_KEY_TO_FILE_STEM else "exact_stem",
            "interval_occurrences": len(intervals),
            "duplicate_interval_fields_preserved": duplicate_interval_fields,
            "frame_rows": structural["frame_rows"],
            "label_0_rows": counts["label_0"],
            "label_1_rows": counts["label_1"],
            "rows_inside_interval_union": counts["inside_interval_1"],
            "label_0_rows_inside_interval_union": counts["label_0_inside_interval"],
            "label_1_rows_inside_interval_union": counts["label_1_inside_interval"],
            "label_0_rows_outside_interval_union": counts["label_0_outside_interval"],
            "label_1_rows_outside_interval_union": counts["label_1_outside_interval"],
            "positive_label_interval_consistency": alignment,
            "sha256_matches_structural_audit": True,
        }
        capture_results.append(item)
        total.update(counts)

    group_summary = {}
    for group in sorted(ATTACK_GROUPS):
        rows = [row for row in capture_results if row["source_group"] == group]
        group_summary[group] = {
            "capture_files": len(rows),
            "frame_rows": sum(row["frame_rows"] for row in rows),
            "label_0_rows": sum(row["label_0_rows"] for row in rows),
            "label_1_rows": sum(row["label_1_rows"] for row in rows),
            "label_1_rows_outside_interval_union": sum(row["label_1_rows_outside_interval_union"] for row in rows),
            "captures_with_all_positive_labels_inside_interval_union": sum(
                row["positive_label_interval_consistency"] == "all_positive_labels_inside_interval_union"
                for row in rows
            ),
        }

    report = {
        "schema_version": 1,
        "status": "label_interval_review_complete",
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_identity": {
            "author_repository_commit": manifest["author_repository"]["commit"],
            "drive_manifest": MANIFEST.relative_to(ROOT).as_posix(),
            "structure_report": structure_report.relative_to(ROOT).as_posix(),
            "structure_report_sha256": sha256_file(structure_report),
            "metadata_sha256": metadata["source_sha256"],
            "metadata_records": len(metadata_items),
            "metadata_repair_count": len(metadata["removed_comma_offsets"]),
            "metadata_duplicate_key_summary": metadata["duplicate_keys_preserved"],
            "duplicate_interval_occurrences_kept": True,
        },
        "label_semantics": {
            "meaning": "0 denotes a benign frame; 1 denotes an attack frame. Suspension attack windows may be labeled across the interval although frames for the suspended identifier are absent.",
            "evidence": "CAN-MIRGU VehicleSec 2024 paper, Section IV, lines discussing the candump data format and labels.",
            "url": "https://www.ndss-symposium.org/wp-content/uploads/vehiclesec2024-43-paper.pdf",
            "scope": "This is dataset-author documentation, not independent ground-truth validation.",
        },
        "method": {
            "timestamp_match": "Inclusive metadata interval union, retaining every repeated interval occurrence.",
            "tolerance_in_reported_timestamp_coordinates": str(TIMESTAMP_TOLERANCE),
            "filename_aliases_metadata_key_to_file_stem": METADATA_KEY_TO_FILE_STEM,
            "no_raw_can_payloads_in_report": True,
            "not_a_detector_evaluation": True,
        },
        "group_summary": group_summary,
        "captures": capture_results,
        "limitations": [
            "The three explicit aliases are exact metadata-name to source-filename joins after checking the full one-to-one residual mapping; they do not establish recording lineage.",
            "A positive label inside a metadata interval is consistency evidence, not proof that the interval or frame label is physically correct.",
            "The repeated injection_interval_5 properties in Multiple_attacks_2 are both retained and included in the union; this does not resolve their individual attack semantics.",
            "The Drive files have not been proven byte-equivalent to the UCI deposit, whose catalog license evidence is kept separate.",
            "This inspection establishes neither independent sessions nor a frozen fit/calibration/evaluation split.",
            "No model was trained or scored; this is not CARLA, hardware, live monitoring, or vehicle-safety validation.",
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "captures": len(capture_results),
        "groups": group_summary,
        "output": out.relative_to(ROOT).as_posix() if out.is_relative_to(ROOT) else str(out),
    }, sort_keys=True))


if __name__ == "__main__":
    main()