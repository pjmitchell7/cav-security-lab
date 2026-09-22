"""Import the five HCRL captures from the official public archive."""

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import zipfile
from pathlib import Path


EXPECTED = {
    "DoS_dataset.csv": "09bf3136647b1d846d13c374f26208f06ffeba18369093fc57c8076fc56b795e",
    "Fuzzy_dataset.csv": "a0e78dff6365a1ad3d314973f1ac5879b57f9b80c40eb07b1e3bbe4aeddaecfe",
    "gear_dataset.csv": "b4eba43605fff337117ff30e13c33f63b56eec3b00927c8bccb31192df3bee23",
    "RPM_dataset.csv": "6718c6cb0a5fe6bdf0e966a680f1d6d7d79c063d603254d6118c16aaeb74974d",
    "train_normal.csv": "c57c25f6932a7104eb1ee889fec952062779f14bfd442c1e5d759818db80225d",
}
HEADER = ["Timestamp", "CAN_ID", "DLC"] + ["DATA{}".format(i) for i in range(8)]
SOURCE_URL = "https://ocslab.hksecurity.net/Datasets/car-hacking-dataset"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def convert_normal(source, target):
    written = 0
    skipped = 0
    with io.TextIOWrapper(source, encoding="utf-8", errors="ignore") as lines:
        with target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(HEADER)
            for line in lines:
                tokens = line.strip().split()
                if not tokens:
                    skipped += 1
                    continue
                lower = {token.lower(): index for index, token in enumerate(tokens)}
                try:
                    timestamp = tokens[lower["timestamp:"] + 1]
                    can_id = tokens[lower["id:"] + 1].lower().replace("0x", "")
                    dlc = tokens[lower["dlc:"] + 1]
                    data_tokens = tokens[lower["dlc:"] + 2:]
                except (KeyError, IndexError):
                    skipped += 1
                    continue
                data = [token.lower().zfill(2) for token in data_tokens
                        if re.fullmatch(r"[0-9A-Fa-f]{1,2}", token)][:8]
                data.extend(["00"] * (8 - len(data)))
                writer.writerow([timestamp, can_id, dlc] + data)
                written += 1
    return {"written_rows": written, "skipped_rows": skipped}


def import_archive(archive, output):
    output.mkdir(parents=True, exist_ok=True)
    report = {"source": SOURCE_URL, "archive": str(archive.resolve()), "files": {}}
    with zipfile.ZipFile(archive) as package:
        members = set(package.namelist())
        required = set(EXPECTED) - {"train_normal.csv"}
        required.add("normal_run_data/normal_run_data.txt")
        missing = required - members
        if missing:
            raise ValueError("archive is missing: {}".format(", ".join(sorted(missing))))
        for name in EXPECTED:
            target = output / name
            if target.exists() and sha256(target) == EXPECTED[name]:
                report["files"][name] = {"sha256": EXPECTED[name], "status": "already verified"}
                continue
            if target.exists():
                raise ValueError("existing file has a different hash: {}".format(target))
            partial = output / (name + ".partial")
            if partial.exists():
                partial.unlink()
            if name == "train_normal.csv":
                with package.open("normal_run_data/normal_run_data.txt") as source:
                    conversion = convert_normal(source, partial)
            else:
                with package.open(name) as source, partial.open("wb") as destination:
                    shutil.copyfileobj(source, destination, length=1024 * 1024)
                conversion = None
            actual = sha256(partial)
            if actual != EXPECTED[name]:
                partial.unlink()
                raise ValueError("SHA-256 mismatch for {}: {}".format(name, actual))
            partial.replace(target)
            item = {"sha256": actual, "bytes": target.stat().st_size, "status": "verified"}
            if conversion is not None:
                item.update(conversion)
            report["files"][name] = item
            print("Verified {}".format(name), flush=True)
    (output / "import_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import_archive(args.archive, args.out)


if __name__ == "__main__":
    main()
