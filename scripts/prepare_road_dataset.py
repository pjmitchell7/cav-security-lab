"""Verify and prepare the public ROAD raw candump files for local studies."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data" / "raw" / "road" / "road.zip"
EXTRACTED = ROOT / "data" / "raw" / "road" / "extracted"
MANIFEST = ROOT / "examples" / "road_manifest.json"
EXPECTED_MD5 = "cab184cfc2fe12c0834bc46188c0f330"
EXPECTED_SHA256 = "0e4fe6ed7f99b5cdabf6b772c91a2025c614a071ba8579c532904d0ef7aea5f6"

AMBIENT_SPLITS = {
    "ambient_dyno_drive_basic_long": "train",
    "ambient_dyno_drive_extended_long": "train",
    "ambient_dyno_drive_extended_short": "train",
    "ambient_dyno_drive_winter": "train",
    "ambient_dyno_exercise_all_bits": "train",
    "ambient_dyno_idle_radio_infotainment": "train",
    "ambient_dyno_reverse": "train",
    "ambient_dyno_drive_basic_short": "cal",
    "ambient_dyno_drive_radio_infotainment": "cal",
    "ambient_highway_street_driving_long": "test",
    "ambient_highway_street_driving_diagnostics": "test",
    "ambient_dyno_drive_benign_anomaly": "test",
}


def _digest(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _selected(member: str) -> bool:
    if member in {
        "road/readme.md",
        "road/data_table.csv",
        "road/ambient/capture_metadata.json",
        "road/attacks/capture_metadata.json",
    }:
        return True
    return (member.startswith("road/ambient/") or member.startswith("road/attacks/")) \
        and member.endswith(".log") and "/" not in member.removeprefix("road/ambient/").removeprefix("road/attacks/")


def _extract_selected(archive: zipfile.ZipFile) -> dict[str, int]:
    copied: dict[str, int] = {}
    for info in archive.infolist():
        member = info.filename
        path = PurePosixPath(member)
        if path.is_absolute() or ".." in path.parts or "\\" in member:
            raise ValueError("unsafe path in ROAD archive: {}".format(member))
        if not _selected(member) or info.is_dir():
            continue
        target = (EXTRACTED / Path(*path.parts)).resolve()
        if not target.is_relative_to(EXTRACTED.resolve()):
            raise ValueError("archive member escaped extraction directory: {}".format(member))
        target.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with archive.open(info, "r") as source, target.open("wb") as output:
            while True:
                block = source.read(1024 * 1024)
                if not block:
                    break
                output.write(block)
                written += len(block)
        if written != info.file_size:
            raise ValueError("size mismatch extracting {}".format(member))
        copied[member] = written
    return copied


def _capture_id(path: Path) -> str:
    return path.stem


def _family(capture_id: str) -> str:
    return capture_id.split("_attack", 1)[0]


def _relative_to_manifest(path: Path) -> str:
    return Path(os.path.relpath(path, MANIFEST.parent)).as_posix()


def _load_metadata(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("capture metadata must be a JSON object: {}".format(path))
    return data


def _build_manifest() -> dict:
    ambient_dir = EXTRACTED / "road" / "ambient"
    attack_dir = EXTRACTED / "road" / "attacks"
    ambient_meta = _load_metadata(ambient_dir / "capture_metadata.json")
    attack_meta = _load_metadata(attack_dir / "capture_metadata.json")
    ambient_logs = sorted(ambient_dir.glob("*.log"))
    attack_logs = sorted(attack_dir.glob("*.log"))
    if set(AMBIENT_SPLITS) != {path.stem for path in ambient_logs}:
        raise ValueError("ambient log inventory differs from the reviewed 12-capture split")
    if set(ambient_meta) != set(AMBIENT_SPLITS):
        raise ValueError("ambient metadata inventory differs from the reviewed split")
    if {path.stem for path in attack_logs} != set(attack_meta):
        raise ValueError("attack log and metadata inventories differ")
    captures = []
    excluded = []
    for path in ambient_logs:
        capture_id = _capture_id(path)
        info = ambient_meta[capture_id]
        captures.append({
            "id": capture_id,
            "path": _relative_to_manifest(path),
            "format": "candump",
            "role": "benign",
            "family": "normal",
            "split": AMBIENT_SPLITS[capture_id],
            "elapsed_sec": info["elapsed_sec"],
            "on_dyno": info["on_dyno"],
            "description": info["description"],
        })
    for path in attack_logs:
        capture_id = _capture_id(path)
        info = attack_meta[capture_id]
        if not info.get("injection_interval") or info.get("injection_id") is None \
                or info.get("injection_data_str") is None:
            excluded.append({
                "id": capture_id,
                "path": _relative_to_manifest(path),
                "family": _family(capture_id),
                "elapsed_sec": info["elapsed_sec"],
                "on_dyno": info["on_dyno"],
                "description": info["description"],
                "reason": "The capture records post-injection vehicle behavior but has no injection interval, CAN ID, or payload pattern for frame-level labels.",
            })
            continue
        identity = info["injection_id"]
        captures.append({
            "id": capture_id,
            "path": _relative_to_manifest(path),
            "format": "candump",
            "role": "attack",
            "family": _family(capture_id),
            "split": "test",
            "interval_timebase": "capture_elapsed",
            "attack_intervals": [info["injection_interval"]],
            "attack_patterns": [{
                "id": "*" if str(identity).upper() == "XXX" else identity,
                "data": info["injection_data_str"],
            }],
            "elapsed_sec": info["elapsed_sec"],
            "modified": info["modified"],
            "on_dyno": info["on_dyno"],
            "description": info["description"],
        })
    if len(captures) != 41 or len(excluded) != 4:
        raise ValueError("expected 12 benign + 29 labeled attack and 4 state-level captures")
    return {
        "dataset": "road_public_capture_level_v1",
        "provenance": {
            "source": "ROAD dataset",
            "paper": "https://doi.org/10.1371/journal.pone.0296879",
            "record": "https://zenodo.org/records/10462796",
            "archive": "data/raw/road/road.zip",
            "archive_bytes": ARCHIVE.stat().st_size,
            "archive_md5": EXPECTED_MD5,
            "archive_sha256": EXPECTED_SHA256,
            "label_rule": "An attack frame must fall within the inclusive capture-elapsed injection interval and match the metadata CAN ID (XXX means any ID) and fixed payload bytes (XX means wildcard).",
        },
        "ambient_split_note": "Whole captures are assigned before windowing. Train: seven dyno captures. Calibration: basic-short and radio/infotainment dyno captures. Test: both on-road captures and the dyno benign-anomaly capture.",
        "excluded_state_level_captures": excluded,
        "label_caveats": [
            "ROAD contains one vehicle; capture-disjoint evaluation is not independent-vehicle validation.",
            "The correlated_signal_attack_3 original has two additional interval-endpoint ID/payload matches compared with its masquerade capture; retain the metadata rule and report the 1,265 versus 1,263 candidate-frame difference.",
            "The ambient ROAD captures are benign-only; attack recall is evaluated only on the separately labeled attack captures.",
        ],
        "captures": captures,
    }


def main() -> None:
    if not ARCHIVE.is_file():
        raise FileNotFoundError("Place the downloaded ROAD archive at {}".format(ARCHIVE))
    md5 = _digest(ARCHIVE, "md5")
    sha256 = _digest(ARCHIVE, "sha256")
    if md5 != EXPECTED_MD5 or sha256 != EXPECTED_SHA256:
        raise ValueError("ROAD archive checksum mismatch: md5={}, sha256={}".format(md5, sha256))
    EXTRACTED.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ARCHIVE) as archive:
        copied = _extract_selected(archive)
    needed = {
        "road/readme.md",
        "road/data_table.csv",
        "road/ambient/capture_metadata.json",
        "road/attacks/capture_metadata.json",
    }
    if not needed.issubset(copied):
        raise ValueError("archive is missing required metadata or documentation")
    ambient_count = sum(name.startswith("road/ambient/") and name.endswith(".log") for name in copied)
    attack_count = sum(name.startswith("road/attacks/") and name.endswith(".log") for name in copied)
    if (ambient_count, attack_count) != (12, 33):
        raise ValueError("expected 12 ambient and 33 attack logs, got {}, {}".format(ambient_count, attack_count))
    manifest = _build_manifest()
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "archive_md5": md5,
        "archive_sha256": sha256,
        "selected_files": len(copied),
        "selected_bytes": sum(copied.values()),
        "ambient_captures": ambient_count,
        "frame_labeled_attack_captures": len(manifest["captures"]) - ambient_count,
        "excluded_state_level_captures": len(manifest["excluded_state_level_captures"]),
        "manifest": str(MANIFEST),
        "extracted_to": str(EXTRACTED),
    }, indent=2))


if __name__ == "__main__":
    main()
