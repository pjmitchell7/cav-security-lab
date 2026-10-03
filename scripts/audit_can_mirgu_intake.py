from __future__ import annotations

import argparse
from collections import Counter, deque
from datetime import datetime, timezone
import hashlib
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

from cavlab.capture_inventory import parse_can_mirgu_metadata

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifests" / "can-mirgu-author-drive-20260930.json"
DATA_ROOT = ROOT / "data" / "raw" / "can-mirgu-author-drive-20260930"
LEDGER = ROOT / "runs" / "reports" / "can-mirgu-drive-intake-20260930" / "acquisition-ledger.jsonl"
FOLDERS = {
    "day1": Path("Benign") / "Day_1",
    "day2": Path("Benign") / "Day_2",
    "day3": Path("Benign") / "Day_3",
    "day4": Path("Benign") / "Day_4",
    "day5": Path("Benign") / "Day_5",
    "day6": Path("Benign") / "Day_6",
    "real": Path("Attack") / "Real_attacks",
    "masquerade": Path("Attack") / "Masquerade_attacks",
    "suspension": Path("Attack") / "Suspension_attacks",
}
CANDUMP = re.compile(rb"^\((\d+(?:\.\d+)?)\)\s+([A-Za-z0-9_.:-]+)\s+([0-9A-Fa-f]{1,8})#([0-9A-Fa-f]*)(?:\s+([^\s]+))?$")
MAX_CAN_ID = 0x1FFFFFFF
BOUNDARY_RECORDS = 256

def inspect_candump(path):
    digest = hashlib.sha256()
    rows = malformed = backwards = equal_times = suffix_count = 0
    first_bad_line = None
    previous = None
    maximum_backstep = Decimal(0)
    minimum = maximum = None
    ids, channels, dlcs, precision, suffix_kinds = set(), set(), Counter(), Counter(), Counter()
    first_hashes = []
    last_hashes = deque(maxlen=BOUNDARY_RECORDS)
    previous_record_hash = None
    adjacent_exact_duplicates = 0
    with path.open("rb") as handle:
        for line_number, raw in enumerate(handle, 1):
            digest.update(raw)
            line = raw.strip()
            if not line:
                continue
            record_hash = hashlib.sha256(line).hexdigest()
            if rows < BOUNDARY_RECORDS:
                first_hashes.append(record_hash)
            last_hashes.append(record_hash)
            if record_hash == previous_record_hash:
                adjacent_exact_duplicates += 1
            previous_record_hash = record_hash

            match = CANDUMP.fullmatch(line)
            if match is None:
                malformed += 1
                if first_bad_line is None:
                    first_bad_line = line_number
                continue
            try:
                stamp = Decimal(match.group(1).decode("ascii"))
                can_id = int(match.group(3), 16)
                data_hex = match.group(4)
                if not stamp.is_finite():
                    raise ValueError("non-finite timestamp")
                if not 0 <= can_id <= MAX_CAN_ID or len(data_hex) % 2 or len(data_hex) > 16:
                    raise ValueError("invalid CAN identifier or payload length")
            except (ValueError, InvalidOperation):
                malformed += 1
                if first_bad_line is None:
                    first_bad_line = line_number
                continue
            rows += 1
            suffix = match.group(5)
            if suffix is not None:
                suffix_count += 1
                if suffix in {b"0", b"1"}:
                    suffix_kinds[suffix.decode("ascii")] += 1
                elif re.fullmatch(rb"[+-]?[0-9]+", suffix):
                    suffix_kinds["other_integer"] += 1
                else:
                    suffix_kinds["other_token"] += 1
            channel = match.group(2).decode("ascii")
            ids.add(can_id)
            channels.add(channel)
            dlcs[str(len(data_hex) // 2)] += 1
            lexeme = match.group(1).decode("ascii")
            precision[str(len(lexeme.partition(".")[2])) if "." in lexeme else "0"] += 1
            minimum = stamp if minimum is None else min(minimum, stamp)
            maximum = stamp if maximum is None else max(maximum, stamp)
            if previous is not None:
                if stamp < previous:
                    backwards += 1
                    maximum_backstep = max(maximum_backstep, previous - stamp)
                elif stamp == previous:
                    equal_times += 1
            previous = stamp

    def signature(records):
        return hashlib.sha256("\n".join(records).encode("ascii")).hexdigest() if len(records) == BOUNDARY_RECORDS else None

    return {
        "path": path.relative_to(ROOT).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
        "candidate_format": "SocketCAN candump text with optional trailing token",
        "format_match": rows > 0 and malformed == 0,
        "nonblank_lines": rows + malformed,
        "frame_rows": rows,
        "malformed_lines": malformed,
        "first_malformed_line_number": first_bad_line,
        "adjacent_exact_duplicate_records": adjacent_exact_duplicates,
        "suffix_token_rows": suffix_count,
        "suffix_token_value_counts": dict(sorted(suffix_kinds.items())),
        "suffix_tokens_are_binary_on_this_file": suffix_count == rows and bool(suffix_kinds) and set(suffix_kinds).issubset({"0", "1"}),
        "timestamp_lexeme_min": str(minimum) if minimum is not None else None,
        "timestamp_lexeme_max": str(maximum) if maximum is not None else None,
        "timestamp_lexeme_span": str(maximum - minimum) if minimum is not None else None,
        "timestamp_decimal_places_histogram": dict(sorted(precision.items())),
        "adjacent_timestamp_backsteps": backwards,
        "largest_adjacent_backstep_lexeme_units": str(maximum_backstep),
        "adjacent_equal_timestamps": equal_times,
        "distinct_can_ids": len(ids),
        "can_id_min_hex": format(min(ids), "03X") if ids else None,
        "can_id_max_hex": format(max(ids), "03X") if ids else None,
        "channels": sorted(channels),
        "dlc_histogram": dict(sorted(dlcs.items(), key=lambda item: int(item[0]))),
        "prefix_256_record_hash": signature(first_hashes),
        "suffix_256_record_hash": signature(list(last_hashes)),
    }

def main():
    parser = argparse.ArgumentParser(description="Audit acquired CAN-MIRGU file structure, source hashes, and boundary overlaps without showing payloads.")
    parser.add_argument("--out", required=True, help="New JSON report path; existing files are never overwritten.")
    args = parser.parse_args()
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    if out.exists():
        raise SystemExit("Refusing to overwrite an existing report: " + str(out))

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    captures = manifest["captures"]
    if len(captures) != 48 or len({row["drive_file_id"] for row in captures}) != len(captures):
        raise SystemExit("The source manifest must contain 48 unique capture file IDs.")
    acquired = [json.loads(line) for line in LEDGER.read_text(encoding="utf-8").splitlines() if line.strip()]
    capture_acquisitions = [item for item in acquired if item["drive_file_id"] in {row["drive_file_id"] for row in captures}]
    by_id = {}
    for item in capture_acquisitions:
        if item["drive_file_id"] in by_id:
            raise SystemExit("The acquisition ledger has duplicate entries for one capture.")
        by_id[item["drive_file_id"]] = item
    if set(by_id) != {row["drive_file_id"] for row in captures}:
        raise SystemExit("The ledger does not yet contain exactly one acquisition for every listed capture.")

    audits = []
    for index, row in enumerate(captures, 1):
        source_id = row["drive_file_id"]
        record = by_id[source_id]
        relative = FOLDERS[row["source_group"]] / row["name"]
        path = DATA_ROOT / relative
        if record["relative_path"] != path.relative_to(ROOT).as_posix():
            raise SystemExit("Acquisition path disagrees with the frozen source manifest.")
        if path.stat().st_size != row["advertised_size_bytes"] or path.stat().st_size != record["bytes"]:
            raise SystemExit("Local file size disagrees with the Drive listing or acquisition ledger: " + row["name"])
        audit = inspect_candump(path)
        if audit["sha256"] != record["sha256"]:
            raise SystemExit("Local file changed after acquisition: " + row["name"])
        audit.update({
            "capture_id": row["capture_id"],
            "source_group": row["source_group"],
            "drive_file_id": source_id,
            "drive_listed_size_bytes": row["advertised_size_bytes"],
        })
        audits.append(audit)
        print(json.dumps({
            "capture": index, "of": len(captures), "name": row["name"],
            "frames": audit["frame_rows"], "malformed": audit["malformed_lines"],
            "backsteps": audit["adjacent_timestamp_backsteps"],
        }, sort_keys=True), flush=True)

    boundary_matches = []
    for left_index, left in enumerate(audits):
        for right in audits[left_index + 1:]:
            if left["prefix_256_record_hash"] == right["prefix_256_record_hash"] and left["prefix_256_record_hash"] is not None:
                boundary_matches.append({"left": left["capture_id"], "right": right["capture_id"], "match": "identical first 256 raw records"})
            if left["suffix_256_record_hash"] == right["prefix_256_record_hash"] and left["suffix_256_record_hash"] is not None:
                boundary_matches.append({"left": left["capture_id"], "right": right["capture_id"], "match": "left last 256 equal right first 256"})
            if right["suffix_256_record_hash"] == left["prefix_256_record_hash"] and right["suffix_256_record_hash"] is not None:
                boundary_matches.append({"left": right["capture_id"], "right": left["capture_id"], "match": "left last 256 equal right first 256"})
            if left["suffix_256_record_hash"] == right["suffix_256_record_hash"] and left["suffix_256_record_hash"] is not None:
                boundary_matches.append({"left": left["capture_id"], "right": right["capture_id"], "match": "identical last 256 raw records"})

    duplicate_hash_groups = {}
    for row in audits:
        duplicate_hash_groups.setdefault(row["sha256"], []).append(row["capture_id"])
    duplicate_hash_groups = [ids for ids in duplicate_hash_groups.values() if len(ids) > 1]

    metadata_asset = manifest["metadata_assets"][0]
    metadata_record = next(item for item in acquired if item["drive_file_id"] == metadata_asset["id"])
    metadata_path = ROOT / metadata_record["relative_path"]
    raw_metadata = metadata_path.read_bytes()
    if hashlib.sha256(raw_metadata).hexdigest() != metadata_asset["observed_sha256_from_prior_review"]:
        raise SystemExit("Attack metadata does not match the pinned source hash.")
    reviewed = parse_can_mirgu_metadata(raw_metadata, allow_repair=True)

    total_frames = sum(row["frame_rows"] for row in audits)
    total_malformed = sum(row["malformed_lines"] for row in audits)
    groups = {}
    for source_group in sorted({row["source_group"] for row in audits}):
        members = [row for row in audits if row["source_group"] == source_group]
        groups[source_group] = {
            "capture_files": len(members),
            "bytes": sum(row["bytes"] for row in members),
            "frame_rows": sum(row["frame_rows"] for row in members),
            "malformed_lines": sum(row["malformed_lines"] for row in members),
            "adjacent_timestamp_backsteps": sum(row["adjacent_timestamp_backsteps"] for row in members),
        }

    report = {
        "schema_version": 1,
        "status": "source_structure_complete" if total_frames > 0 and total_malformed == 0 else "source_structure_review_required",
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": {
            "source_inventory": MANIFEST.relative_to(ROOT).as_posix(),
            "author_repository_commit": manifest["author_repository"]["commit"],
            "listed_capture_count": len(captures),
            "listed_capture_bytes": manifest["advertised_total_bytes"],
            "acquired_capture_count": len(by_id),
            "acquired_capture_bytes": sum(row["bytes"] for row in capture_acquisitions),
            "source_checksum_comparison": "Drive listings provided sizes but no independently published per-file hashes; SHA-256 values below identify the acquired local bytes.",
            "metadata_sha256": reviewed["source_sha256"],
            "metadata_records": len(reviewed["document"]),
            "metadata_pinned_repairs": len(reviewed["removed_comma_offsets"]),
            "metadata_duplicate_keys_preserved": reviewed["duplicate_keys_preserved"],
            "metadata_duplicate_values_interpreted": False,
        },
        "capture_groups": groups,
        "totals": {
            "frame_rows": total_frames,
            "malformed_lines": total_malformed,
            "adjacent_timestamp_backsteps": sum(row["adjacent_timestamp_backsteps"] for row in audits),
            "adjacent_equal_timestamps": sum(row["adjacent_equal_timestamps"] for row in audits),
        },
        "exact_file_hash_duplicates": duplicate_hash_groups,
        "boundary_overlap_checks": {
            "method": "SHA-256 comparisons of the first and last 256 record bodies after stripping surrounding whitespace; timestamp, channel, CAN identifier, payload bytes, and trailing label are included, while line endings are ignored.",
            "matches": boundary_matches,
            "limitation": "A boundary match flags possible shared capture content. No match does not prove independence or rule out internal overlap.",
        },
        "captures": audits,
        "research_status": {
            "all_48_capture_files_acquired": len(by_id) == 48,
            "candump_syntax_validated": total_frames > 0 and total_malformed == 0,
            "raw_timestamp_order_checked_per_file": True,
            "timestamp_unit_epoch_or_clock_accuracy_verified": False,
            "binary_suffix_semantics_verified_from_source": False,
            "attack_intervals_aligned_to_frames": False,
            "capture_session_lineage_resolved": False,
            "evaluation_partition_frozen": False,
            "detector_scored": False,
            "CARLA_or_live_hardware_used": False,
        },
        "limitations": [
            "This scan validates acquisition sizes, local hashes, candump syntax, and within-file timestamp ordering only; it does not establish a timestamp clock, session independence, or labels.",
            "The suffix token distribution is recorded per file, but values are not treated as attack outcomes until label semantics and alignment are verified.",
            "Exact 256-record boundary overlap checks are conservative indicators, not a proof that files are independent.",
            "The Drive release has no independently published per-file checksums in the listing; local SHA-256 hashes are reproducibility identities, not remote expected hashes.",
            "The UCI CC BY 4.0 evidence is for its deposit; byte/version equivalence to the separately acquired author-linked Drive files remains unverified.",
            "One reviewed metadata object contains a duplicate interval key; both occurrences remain preserved and uninterpreted.",
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "capture_count": len(audits), "frame_rows": total_frames, "malformed_lines": total_malformed, "boundary_matches": len(boundary_matches), "report": out.relative_to(ROOT).as_posix()}, indent=2))

if __name__ == "__main__":
    main()