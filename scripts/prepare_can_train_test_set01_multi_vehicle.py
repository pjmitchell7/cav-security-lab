"""Verify or prepare the frozen multi-vehicle set_01 evaluation inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
from pathlib import Path

from cavlab.can_data import prepare


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "examples" / "can_train_test_set01_multi_vehicle_manifest.json"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "can-train-test-set01-multi-vehicle-v1"
SOURCE_COMMIT = "2d293b6d0439c9a3d73c2e24b57943f9a6032162"
SOURCE_BASE = "https://api.bitbucket.org/2.0/repositories/brooke-lampe/can-train-and-test/src"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(source_path: str, target: Path, expected_hash: str) -> None:
    url = "{}/{}/{}".format(SOURCE_BASE, SOURCE_COMMIT, source_path)
    temporary = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "CAVLAB-research-evaluation/1.0"})
    digest = hashlib.sha256()
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(request, timeout=180) as response, temporary.open("wb") as handle:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                handle.write(block)
                digest.update(block)
        if digest.hexdigest() != expected_hash:
            raise ValueError("downloaded SHA-256 differs from the pinned manifest: {}".format(source_path))
        os.replace(temporary, target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def prepare_dataset(manifest_path: Path, output_dir: Path, download_missing: bool) -> dict:
    manifest_path = manifest_path.resolve()
    output_dir = output_dir.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    provenance = manifest.get("provenance", {})
    if provenance.get("source_commit") != SOURCE_COMMIT:
        raise ValueError("manifest source commit differs from the reviewed pinned revision")
    expected = dict(provenance.get("selected_source_hashes", {}))
    expected.update(provenance.get("additional_selected_source_hashes", {}))
    if not expected:
        raise ValueError("manifest does not list selected source hashes")

    checked = []
    for spec in manifest.get("captures", []):
        source_path = spec.get("source_path")
        digest = expected.get(source_path)
        if not source_path or not digest:
            raise ValueError("capture lacks a pinned source path or hash: {}".format(spec.get("id")))
        source = (manifest_path.parent / spec["path"]).resolve()
        if not source.is_file():
            if not download_missing:
                raise FileNotFoundError(
                    "missing {} (rerun with --download-missing to fetch the pinned public source)".format(source))
            _download(source_path, source, digest)
        actual = _sha256(source)
        if actual != digest:
            raise ValueError("source SHA-256 differs from the pinned manifest: {}".format(source_path))
        checked.append({"capture": spec["id"], "source_path": source_path,
                        "size_bytes": source.stat().st_size, "sha256": actual})

    metadata = prepare(manifest_path, output_dir)
    return {
        "prepared_dir": str(output_dir),
        "manifest_sha256": metadata["manifest_sha256"],
        "source_files_verified": len(checked),
        "prepared_segments": len(metadata["segments"]),
        "test_captures": sum(row["split"] == "test" for row in metadata["segments"]),
        "training_id_vocabulary_size": metadata["id_vocabulary_size"],
        "timestamp_audits": {
            row["capture"]: row["timestamp_order_audit"]
            for row in metadata["segments"] if "timestamp_order_audit" in row
        },
        "source_checks": checked,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--download-missing", action="store_true",
                        help="fetch only missing files from the pinned public source revision")
    args = parser.parse_args()
    result = prepare_dataset(args.manifest, args.out, args.download_missing)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
