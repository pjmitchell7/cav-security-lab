from __future__ import annotations

import argparse
from html.parser import HTMLParser
from http.cookiejar import CookieJar
import hashlib
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode, urlparse, urlparse
from urllib.request import HTTPCookieProcessor, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifests" / "can-mirgu-author-drive-20260930.json"
DATA_ROOT = ROOT / "data" / "raw" / "can-mirgu-author-drive-20260930"
LEDGER = ROOT / "runs" / "reports" / "can-mirgu-drive-intake-20260930" / "acquisition-ledger.jsonl"
LEDGER_LOCK = threading.Lock()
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

class WarningForm(HTMLParser):
    def __init__(self):
        super().__init__()
        self.forms = []
        self.current = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "form":
            self.current = {"action": attrs.get("action"), "fields": {}}
            self.forms.append(self.current)
        elif tag == "input" and self.current is not None and attrs.get("type", "").lower() == "hidden":
            name = attrs.get("name")
            if name:
                self.current["fields"][name] = attrs.get("value", "")

    def handle_endtag(self, tag):
        if tag == "form":
            self.current = None

def open_public_download(file_id):
    cookies = CookieJar()
    opener = build_opener(HTTPCookieProcessor(cookies))
    request = Request(
        "https://drive.google.com/uc?export=download&id=" + file_id,
        headers={"User-Agent": "CAN-MIRGU-research-intake/1.0", "Accept-Encoding": "identity"},
    )
    response = opener.open(request, timeout=90)
    content_type = response.headers.get("Content-Type", "").split(";", 1)[0].lower()
    if content_type in {"text/html", "application/xhtml+xml"}:
        page = response.read(256 * 1024 + 1)
        response.close()
        if len(page) > 256 * 1024:
            raise ValueError("Drive warning page exceeded the bounded parser limit")
        parser = WarningForm()
        parser.feed(page.decode("utf-8", "replace"))
        valid = []
        for form in parser.forms:
            fields = form["fields"]
            action = form.get("action") or ""
            parsed = urlparse(action)
            if (
                parsed.scheme == "https"
                and parsed.hostname in {"drive.usercontent.google.com", "drive.google.com"}
                and parsed.path in {"/download", "/uc"}
                and fields.get("id") == file_id
                and fields.get("export") == "download"
                and re.fullmatch(r"[A-Za-z0-9_-]{1,256}", fields.get("confirm", ""))
            ):
                valid.append((action, fields))
        if len(valid) != 1:
            raise ValueError("Drive warning page did not contain one validated public-download confirmation form")
        action, fields = valid[0]
        query = urlencode({key: fields[key] for key in ("id", "export", "confirm", "uuid") if key in fields})
        separator = "&" if urlparse(action).query else "?"
        response = opener.open(
            Request(action + separator + query, headers={"User-Agent": "CAN-MIRGU-research-intake/1.0", "Accept-Encoding": "identity"}),
            timeout=90,
        )
        content_type = response.headers.get("Content-Type", "").split(";", 1)[0].lower()
    return response, content_type

def acquire(item, relative, expected_hash=None):
    if not re.fullmatch(r"[A-Za-z0-9_-]{10,}", str(item.get("drive_file_id", item.get("id", "")))):
        raise ValueError("Source file ID is malformed")
    name = item.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in {".", ".."}:
        raise ValueError("Source filename is unsafe")
    destination = DATA_ROOT / relative / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    if destination.exists():
        raise FileExistsError("Refusing to overwrite an acquired source file: " + str(destination))
    if partial.exists():
        raise FileExistsError("Partial file already exists; preserve and inspect it: " + str(partial))

    file_id = item.get("drive_file_id", item.get("id"))
    response, content_type = open_public_download(file_id)
    digest = hashlib.sha256()
    written = 0
    with response:
        if response.status != 200:
            raise OSError("Drive returned HTTP " + str(response.status))
        if content_type in {"text/html", "application/xhtml+xml"}:
            raise ValueError("Drive confirmation flow did not return a raw source file")
        advertised_length = response.headers.get("Content-Length")
        if advertised_length is not None and int(advertised_length) != int(item["advertised_size_bytes"]):
            raise ValueError("HTTP content length differs from the Drive listing")
        first = response.read(1024 * 1024)
        if not first:
            raise ValueError("Drive returned an empty response")
        if first.lstrip().lower().startswith((b"<!doctype html", b"<html")):
            raise ValueError("Drive returned an HTML confirmation/error page")
        with partial.open("xb") as output:
            for block in (first,):
                output.write(block)
                digest.update(block)
                written += len(block)
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                written += len(block)
                if written > int(item["advertised_size_bytes"]):
                    raise ValueError("Download exceeded the Drive-listed file size")
                output.write(block)
                digest.update(block)
            output.flush()
            os.fsync(output.fileno())

    if written != int(item["advertised_size_bytes"]):
        raise ValueError("Downloaded byte count differs from the Drive listing")
    source_hash = digest.hexdigest()
    if expected_hash and source_hash != expected_hash:
        raise ValueError("Downloaded metadata hash differs from the reviewed source hash")
    if destination.exists():
        raise FileExistsError("Destination appeared during download; partial file preserved")
    partial.rename(destination)

    result = {
        "status": "acquired",
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "drive_file_id": file_id,
        "name": name,
        "relative_path": destination.relative_to(ROOT).as_posix(),
        "bytes": written,
        "sha256": source_hash,
        "content_type": content_type,
        "source_url": item.get("source_url"),
        "content": "Raw CAN data is retained locally; payload bytes are not emitted to the report.",
    }
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER_LOCK:
        with LEDGER.open("a", encoding="utf-8", newline="\n") as ledger:
            ledger.write(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")
            ledger.flush()
            os.fsync(ledger.fileno())
    return result

def main():
    parser = argparse.ArgumentParser(description="Acquire listed CAN-MIRGU author-Drive files without replacing local data.")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--file-id", action="append", help="Listed Google Drive file ID; may be repeated.")
    choice.add_argument("--all-unacquired", action="store_true", help="Acquire every listed capture not already recorded in the local ledger.")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    acquired = []
    if LEDGER.exists():
        acquired = [json.loads(line) for line in LEDGER.read_text(encoding="utf-8").splitlines() if line.strip()]
    acquired_ids = {row["drive_file_id"] for row in acquired}
    if args.all_unacquired:
        selected = [row for row in manifest["captures"] if row["drive_file_id"] not in acquired_ids]
    else:
        captures = [row for row in manifest["captures"] if row["drive_file_id"] in args.file_id]
        assets = [row for row in manifest.get("metadata_assets", []) if row["id"] in args.file_id]
        selected = captures + assets
        if len(selected) != len(set(args.file_id)) or len({row.get("drive_file_id", row.get("id")) for row in selected}) != len(selected):
            raise SystemExit("Every requested ID must occur exactly once in the source manifest.")
    if not selected:
        print(json.dumps({"requested": 0, "acquired": 0, "failures": []}))
        return 0

    def work(row):
        is_metadata = "drive_file_id" not in row
        if is_metadata:
            relative = Path("Attack")
            expected = row.get("observed_sha256_from_prior_review")
        else:
            relative = FOLDERS.get(row["source_group"])
            expected = None
        if relative is None:
            raise ValueError("Unknown source group in manifest")
        return acquire(row, relative, expected)

    failures = []
    complete = 0
    with ThreadPoolExecutor(max_workers=3) as executor:
        pending = {executor.submit(work, row): row for row in selected}
        for future in as_completed(pending):
            row = pending[future]
            try:
                item = future.result()
                complete += 1
                print(json.dumps({
                    "status": item["status"], "name": item["name"],
                    "bytes": item["bytes"], "sha256": item["sha256"],
                }, sort_keys=True), flush=True)
            except Exception as exc:
                failure = {
                    "drive_file_id": row.get("drive_file_id", row.get("id")),
                    "name": row.get("name"),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                failures.append(failure)
                print(json.dumps({"status": "failed", **failure}, sort_keys=True), flush=True)
    print(json.dumps({"requested": len(selected), "acquired": complete, "failures": failures}, indent=2))
    return 2 if failures else 0

if __name__ == "__main__":
    main()