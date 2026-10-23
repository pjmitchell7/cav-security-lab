"""Report intake completeness without opening referenced evidence or traffic."""
import argparse
import json
from pathlib import Path

from cavlab.capture_inventory import InventoryError, parse_reviewed_json, utc_now
from cavlab.recording_intake import audit_recording_intake

MAX_BYTES = 2 * 1024 * 1024


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="fresh output directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output exists; select a fresh directory")
    try:
        with args.inventory.open("rb") as handle:
            raw = handle.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise InventoryError("intake JSON exceeds 2 MiB")
        parsed = parse_reviewed_json(raw)
        audit = audit_recording_intake(parsed["document"])
        args.out.mkdir(parents=True, exist_ok=False)
        report = dict(audit, created_at_utc=utc_now(), input_inventory_sha256=parsed["source_sha256"])
        with (args.out / "audit.json").open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, sort_keys=True)
            handle.write("\n")
    except (OSError, InventoryError) as exc:
        parser.error(str(exc))
    print(audit["completeness_status"] + "; qualification: insufficient_evidence; human/source review required")
    return {"declared_complete_unverified": 0, "inconsistent": 1, "missing": 2}[audit["completeness_status"]]


if __name__ == "__main__":
    raise SystemExit(main())
