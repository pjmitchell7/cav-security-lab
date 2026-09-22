"""Inspect raw HCRL timestamp gaps before using timing features."""

import argparse
import csv
import heapq
import json
from pathlib import Path

from .import_hcrl import EXPECTED


def audit_capture(path):
    largest = []
    previous = None
    first = None
    last_attack = None
    last_attack_row = None
    rows = 0
    backward = 0
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.reader(handle):
            if not row or row[0].strip().lower() == "timestamp":
                continue
            stamp = float(row[0])
            rows += 1
            if first is None:
                first = stamp
            if previous is not None:
                gap = stamp - previous
                if gap < 0:
                    backward += 1
                if len(largest) < 10:
                    heapq.heappush(largest, (gap, rows, previous, stamp))
                elif gap > largest[0][0]:
                    heapq.heapreplace(largest, (gap, rows, previous, stamp))
            if row[-1].strip().upper() == "T":
                last_attack = stamp
                last_attack_row = rows
            previous = stamp
    return {"file": path.name, "rows": rows, "first_timestamp": first,
            "last_timestamp": previous, "backward_timestamps": backward,
            "last_injected_timestamp": last_attack, "last_injected_row": last_attack_row,
            "largest_gaps": [
                {"seconds": round(gap, 6), "following_row": index,
                 "before": before, "after": after,
                 "fraction_through_capture": round(index / rows, 6)}
                for gap, index, before, after in sorted(largest, reverse=True)]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    report = [audit_capture(args.directory / name) for name in EXPECTED]
    target = args.directory / "timing_audit.json"
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for item in report:
        top = item["largest_gaps"][0]
        print("{}: {} rows; largest gap {} s at {:.2%}; last injected row {}".format(
            item["file"], item["rows"], top["seconds"],
            top["fraction_through_capture"], item["last_injected_row"]), flush=True)
    print("Saved {}".format(target))


if __name__ == "__main__":
    main()
