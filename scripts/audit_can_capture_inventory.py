"""Audit capture inventory metadata without opening traffic."""
import argparse
import json
from pathlib import Path
from cavlab.capture_inventory import InventoryError, audit_inventory, load_inventory, report_markdown, utc_now


def main():
    parser = argparse.ArgumentParser(description="Audit CAN source lineage and partitions without reading frame data.")
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    try:
        document, digest = load_inventory(args.inventory)
    except (OSError, InventoryError) as exc:
        parser.error(str(exc))
    audit = audit_inventory(document)
    if args.out.exists():
        parser.error("output path already exists; select a fresh path")
    args.out.mkdir(parents=True)
    now = utc_now()
    summary = {**audit, "created_at_utc": now, "input_inventory_sha256": digest,
               "input_inventory_name": args.inventory.name}
    (args.out / "audit.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.out / "report.md").write_text(report_markdown(audit, digest, now), encoding="utf-8")
    print(f"{audit['status']}: {len(audit['errors'])} errors, {len(audit['blockers'])} evidence blockers")
    return 0 if audit["status"] == "ready_for_reserved_evaluation" else 2 if audit["status"] == "not_ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
