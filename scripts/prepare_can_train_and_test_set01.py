"""Verify and prepare the set_01 cross-vehicle CAN evaluation captures."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from cavlab.can_data import WindowDataset, prepare


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "can_train_test_set01"
SOURCE_MANIFEST = RAW / "source_manifest.json"
MANIFEST = ROOT / "examples" / "can_train_test_set01_manifest.json"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "can-train-test-set01-cross-vehicle-v1"
SOURCE_COMMIT = "2d293b6d0439c9a3d73c2e24b57943f9a6032162"
REORDER_WINDOW_S = 0.001

# Pin the selected raw files as well as the repository revision. This catches
# partial downloads and local edits before they become study inputs.
EXPECTED_FILES = {
    "attack-free-1.csv": (75976161, "ac377ea04cfcc0c742761ff9e6fad2ba80ab9bbeefffc0ff8fdabd0be9c2f05c"),
    "attack-free-2.csv": (49385649, "a78ed1e6e3c2ddd6711584a7806acbdf146ae4c04cc15a2caf4fae83c755671a"),
    "DoS-3.csv": (42431037, "543c7f0f3218657a09fe7bc9fb7c95591725ec3832998323b68d2a9c8e754204"),
    "DoS-4.csv": (26343887, "2f059858b0b25520befd23f00d5558ae2714eba72b540357465608ff6ebbde8c"),
    "force-neutral-3.csv": (17064422, "be45ea3adc7dc010ff83218cf7ccd7f5a615999476f6b40e5946220dca198bc3"),
    "force-neutral-4.csv": (62637610, "2b7b9c19741b51cfb413daeb864cfc50d17a45293066d967e6033ddd4799c94e"),
    "rpm-3.csv": (24085526, "03113c53b5eb6a0876810f7b8937501f56e912d576a2d3259e90b4869c711f72"),
    "rpm-4.csv": (24583034, "f3c5b8f07306598ef0e260fef9b64617fd2a3b02c2db69af0e1e43b67dee55fb"),
    "standstill-3.csv": (24165206, "9956ebfa2702c31c8aebbb57e8b0f270be34535d667d3f2672b18c0197ac4bc9"),
    "standstill-4.csv": (24726257, "5b5e8f61bc9af363b876253cb85584fc46f79676b68f662ddee214f706d24442"),
}

TEST_FILES = {
    "DoS": ("DoS-3.csv", "DoS-4.csv"),
    "force-neutral": ("force-neutral-3.csv", "force-neutral-4.csv"),
    "rpm": ("rpm-3.csv", "rpm-4.csv"),
    "standstill": ("standstill-3.csv", "standstill-4.csv"),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_source_files() -> dict:
    if not SOURCE_MANIFEST.is_file():
        raise FileNotFoundError("Missing source manifest: {}".format(SOURCE_MANIFEST))
    source = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    if source.get("repository_commit") != SOURCE_COMMIT:
        raise ValueError("source manifest is not pinned to the reviewed commit")
    entries = {Path(row["path"]).name: row for row in source.get("files", [])}
    if set(entries) != set(EXPECTED_FILES):
        raise ValueError("source manifest inventory differs from the reviewed ten-file selection")
    for name, (expected_bytes, expected_hash) in EXPECTED_FILES.items():
        path = RAW / name
        if not path.is_file():
            raise FileNotFoundError("Missing selected source capture: {}".format(path))
        actual_hash = _sha256(path)
        entry = entries[name]
        if (path.stat().st_size != expected_bytes
                or actual_hash != expected_hash
                or entry.get("size_bytes") != expected_bytes
                or entry.get("sha256") != expected_hash):
            raise ValueError("size or SHA-256 mismatch for {}".format(name))
    return source


def _relative(path: Path) -> str:
    return Path(os.path.relpath(path, MANIFEST.parent)).as_posix()


def _build_manifest(source: dict) -> dict:
    captures = []
    for index, name in enumerate(("attack-free-1.csv", "attack-free-2.csv"), 1):
        captures.append({
            "id": "impala_normal_{}".format(index),
            "path": _relative(RAW / name),
            "format": "can_train_test",
            "role": "benign",
            "family": "normal",
            "timestamp_reorder_window_s": REORDER_WINDOW_S,
        })
    for family, files in TEST_FILES.items():
        for suffix, name in zip((3, 4), files):
            captures.append({
                "id": "silverado_{}_{}".format(family.replace("-", "_"), suffix),
                "path": _relative(RAW / name),
                "format": "can_train_test",
                "role": "attack",
                "split": "test",
                "family": family,
                "timestamp_reorder_window_s": REORDER_WINDOW_S,
            })
    return {
        "dataset": "can_train_and_test_set01_cross_vehicle_v1",
        "provenance": {
            "dataset_record": "https://doi.org/10.11583/DTU.24805533",
            "dataset_paper": "https://doi.org/10.1016/j.cose.2024.103777",
            "source_repository": "https://bitbucket.org/brooke-lampe/can-train-and-test",
            "source_commit": SOURCE_COMMIT,
            "source_license": "CC BY 4.0",
            "retrieved_date": source.get("retrieved_date"),
            "known_vehicle": "2011 Chevrolet Impala",
            "test_vehicle": "2016 Chevrolet Silverado",
            "study_scope": "Benign-only fitting and calibration on the Impala attack-free training captures; untouched test on the Silverado test_02 captures, which the source defines as unknown vehicle and known attacks.",
            "label_rule": "The source CSV attack column is retained as a binary frame label; a model window is positive if it contains at least one frame labeled 1.",
            "timestamp_rule": "The source contains occasional small timestamp backsteps. Frames are emitted in stable timestamp order using a 1 ms event-time buffer. Any row more than 1 ms behind the greatest timestamp observed so far is rejected.",
            "selected_source_hashes": {
                row["path"]: row["sha256"] for row in source["files"]
            },
        },
        "captures": captures,
    }


def _write_or_check_manifest(manifest: dict) -> None:
    encoded = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    if MANIFEST.exists():
        if MANIFEST.read_text(encoding="utf-8") != encoded:
            raise FileExistsError("Existing manifest differs from this reviewed selection: {}".format(MANIFEST))
        return
    MANIFEST.write_text(encoded, encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT,
                        help="new prepared-data directory")
    args = parser.parse_args()

    source = _verify_source_files()
    manifest = _build_manifest(source)
    _write_or_check_manifest(manifest)
    metadata = prepare(MANIFEST, args.out)
    loaders = {}
    for split in ("train", "cal", "test"):
        loaders[split] = {}
        for variant in ("dense", "sequence", "id", "timing", "combined"):
            dataset = WindowDataset(args.out, split, variant)
            loaders[split][variant] = len(dataset)
    print(json.dumps({
        "prepared_dir": str(args.out.resolve()),
        "manifest": str(MANIFEST.resolve()),
        "source_commit": SOURCE_COMMIT,
        "source_files": len(EXPECTED_FILES),
        "prepared_segments": len(metadata["segments"]),
        "id_vocabulary_size": metadata["id_vocabulary_size"],
        "windows_by_split": {split: next(iter(values.values()))
                             for split, values in loaders.items()},
        "timestamp_order_audits": {
            row["capture"]: row["timestamp_order_audit"]
            for row in metadata["segments"] if "timestamp_order_audit" in row
        },
    }, indent=2))


if __name__ == "__main__":
    main()
