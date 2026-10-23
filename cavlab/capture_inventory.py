"""Offline metadata-only CAN capture inventory checks."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import re

PARTITIONS = {"fit", "calibration", "evaluation", "excluded", "unassigned"}
KINDS = {"benign", "real_injection", "derived_masquerade", "derived_suspension", "simulated_other", "unresolved"}
POPS = {"clean", "attack", "not_applicable", "unknown"}
SHA = re.compile(r"^[0-9a-f]{64}$")
MIRGU_SHA256 = "a9cbb4b4482f31331a6847374e67f3f6021093c0fe673de155023735df0c4d6a"
MIRGU_TRAILING_COMMAS = 37
MIRGU_RECORDS = 36


class InventoryError(ValueError):
    pass


class JSONObjectPairs(tuple):
    """Ordered JSON object pairs; duplicate property names are preserved."""

    def __new__(cls, pairs):
        return super().__new__(cls, pairs)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise InventoryError(f"duplicate JSON object key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise InventoryError(f"non-standard JSON constant: {value}")


def _loads_strict(text):
    return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)


def _obj(value):
    return isinstance(value, dict)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _remove_trailing_commas(text):
    out, offsets = [], []
    quoted = escaped = False
    for i, char in enumerate(text):
        if quoted:
            out.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
            out.append(char)
        elif char == ",":
            j = i + 1
            while j < len(text) and text[j].isspace():
                j += 1
            if j < len(text) and text[j] in "}]":
                offsets.append(i)
            else:
                out.append(char)
        else:
            out.append(char)
    if quoted:
        raise InventoryError("metadata ends inside a quoted string")
    return "".join(out), tuple(offsets)


def parse_reviewed_json(raw, *, allow_repair=False, expected_sha256=None,
                        expected_commas=None, expected_records=None):
    """Strict parse by default; repaired bytes require exact caller-supplied pins."""
    digest = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InventoryError("metadata is not UTF-8") from exc
    try:
        doc = _loads_strict(text)
        return {"document": doc, "source_sha256": digest,
                "normalized_sha256": digest, "repair_applied": False,
                "removed_comma_offsets": []}
    except json.JSONDecodeError as exc:
        if not allow_repair:
            raise InventoryError(f"strict JSON fails at {exc.lineno}:{exc.colno}") from exc
    if not expected_sha256 or digest != expected_sha256:
        raise InventoryError("repair refused: source hash differs from reviewed pin")
    normalized, offsets = _remove_trailing_commas(text)
    if expected_commas is None or len(offsets) != expected_commas:
        raise InventoryError("repair refused: trailing-comma count differs from pin")
    try:
        doc = _loads_strict(normalized)
    except json.JSONDecodeError as exc:
        raise InventoryError(f"JSON still fails after pinned repair at {exc.lineno}:{exc.colno}") from exc
    if expected_records is not None and (not _obj(doc) or len(doc) != expected_records):
        raise InventoryError("repair refused: record count differs from pin")
    return {"document": doc, "source_sha256": digest,
            "normalized_sha256": hashlib.sha256(normalized.encode()).hexdigest(),
            "repair_applied": True, "removed_comma_offsets": list(offsets)}


def _duplicate_key_summary(document):
    """List duplicate property names by numeric record/object position, never values."""
    found = []

    def visit(value, path):
        if isinstance(value, JSONObjectPairs):
            counts = Counter(key for key, _ in value)
            for key, count in sorted(counts.items()):
                if count > 1:
                    found.append({"object_path": path, "field": key, "occurrences": count})
            for index, (_, child) in enumerate(value):
                visit(child, f"{path}/member-{index}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, f"{path}/item-{index}")

    visit(document, "root")
    return found


def _parse_pinned_pair_json(raw, expected_sha256, expected_commas, expected_records):
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise InventoryError("repair refused: source hash differs from reviewed pin")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InventoryError("metadata is not UTF-8") from exc
    normalized, offsets = _remove_trailing_commas(text)
    if len(offsets) != expected_commas:
        raise InventoryError("repair refused: trailing-comma count differs from pin")
    try:
        doc = json.loads(normalized, object_pairs_hook=JSONObjectPairs, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise InventoryError(f"metadata remains invalid after pinned comma repair at {exc.lineno}:{exc.colno}") from exc
    if not isinstance(doc, JSONObjectPairs) or len(doc) != expected_records:
        raise InventoryError("repair refused: metadata record count differs from pin")
    normalized_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    duplicates = _duplicate_key_summary(doc)
    return {
        "document": doc, "source_sha256": digest, "normalized_sha256": normalized_hash,
        "repair_applied": True, "removed_comma_offsets": list(offsets),
        "duplicate_keys_preserved": duplicates,
        "duplicate_key_count": sum(item["occurrences"] - 1 for item in duplicates),
    }


def parse_can_mirgu_metadata(raw, *, allow_repair=False):
    """Parse exact reviewed bytes, retaining repeated JSON keys as ordered pairs."""
    if not allow_repair:
        return parse_reviewed_json(raw)
    return _parse_pinned_pair_json(
        raw, MIRGU_SHA256, MIRGU_TRAILING_COMMAS, MIRGU_RECORDS
    )


def audit_inventory(doc):
    errors, blockers = [], []
    if not _obj(doc):
        return {"status": "invalid", "errors": ["root must be an object"], "blockers": []}
    if doc.get("schema_version") != 1:
        errors.append("schema_version must be 1")
    dataset = doc.get("dataset")
    if not _obj(dataset):
        errors.append("dataset must be an object")
        dataset = {}
    for key in ("dataset_id", "source_url", "source_revision", "retrieved_at"):
        if not _text(dataset.get(key)):
            blockers.append(f"dataset.{key} unresolved")

    evidence = doc.get("evidence")
    if not isinstance(evidence, list):
        errors.append("evidence must be an array")
        evidence = []
    refs = {}
    for i, row in enumerate(evidence):
        if not _obj(row) or not _text(row.get("evidence_id")):
            errors.append(f"evidence[{i}] needs evidence_id")
            continue
        key = row["evidence_id"]
        if key in refs:
            errors.append(f"duplicate evidence_id {key}")
        refs[key] = row
        for field in ("source", "locator", "observed_at", "description"):
            if not _text(row.get(field)):
                errors.append(f"evidence {key}: {field} required")

    def proof(label, value, required=False):
        if not _obj(value):
            errors.append(f"{label} must be an evidence state object")
            return False
        state, ids = value.get("status"), value.get("evidence_ids", [])
        if not isinstance(state, str) or state not in {"verified", "unresolved"} or not isinstance(ids, list):
            errors.append(f"{label}: malformed evidence state")
            return False
        missing = [ref for ref in ids if not _text(ref) or ref not in refs]
        if missing:
            errors.append(f"{label}: references missing evidence")
        valid = state == "verified" and bool(ids) and not missing
        if state == "verified" and not valid:
            errors.append(f"{label}: verified state needs cited evidence")
        if required and not valid:
            blockers.append(f"{label}: evidence unresolved")
        return valid

    terms = dataset.get("use_terms")
    if proof("dataset.use_terms", terms, True) and not _text(terms.get("summary")):
        blockers.append("dataset.use_terms summary unresolved")

    rows = doc.get("captures")
    if not isinstance(rows, list):
        errors.append("captures must be an array")
        rows = []
    if not rows:
        blockers.append("no captures")
    by_id, sessions, lineages, hashes = {}, defaultdict(set), defaultdict(set), defaultdict(set)
    assigned, vehicles = [], set()
    clean_eval = real_eval = False
    active = {"fit", "calibration", "evaluation"}

    for i, row in enumerate(rows):
        if not _obj(row) or not _text(row.get("capture_id")):
            errors.append(f"captures[{i}] needs capture_id")
            continue
        cid = row["capture_id"]
        if cid in by_id:
            errors.append(f"duplicate capture_id {cid}")
            continue
        by_id[cid] = row
        part, kind, pop = row.get("partition"), row.get("capture_type"), row.get("evaluation_population")
        if not isinstance(part, str) or part not in PARTITIONS:
            errors.append(f"{cid}: invalid partition")
            continue
        if not isinstance(kind, str) or kind not in KINDS:
            errors.append(f"{cid}: invalid capture_type")
        if not isinstance(pop, str) or pop not in POPS:
            errors.append(f"{cid}: invalid evaluation_population")
        if part == "evaluation":
            if not isinstance(pop, str) or pop not in {"clean", "attack"}:
                errors.append(f"{cid}: evaluation population must be clean or attack")
            if pop == "clean" and kind != "benign":
                errors.append(f"{cid}: clean evaluation must be benign")
            if pop == "attack" and kind == "benign":
                errors.append(f"{cid}: attack evaluation cannot be benign")
            clean_eval |= pop == "clean" and kind == "benign"
            real_eval |= pop == "attack" and kind == "real_injection"
        elif not isinstance(pop, str) or pop not in {"not_applicable", "unknown"}:
            errors.append(f"{cid}: evaluation population applies only to evaluation")
        if part in {"fit", "calibration"} and kind != "benign":
            errors.append(f"{cid}: fit and calibration must contain benign captures only")
        parents = row.get("parent_capture_ids", [])
        if not isinstance(parents, list) or any(not _text(parent) for parent in parents):
            errors.append(f"{cid}: parent_capture_ids must be an ID list")
        elif len(set(parents)) != len(parents):
            errors.append(f"{cid}: duplicate parent reference")

        if part not in active:
            continue
        assigned.append(row)
        proof(f"{cid}.capture_type_evidence", row.get("capture_type_evidence"), True)
        day = row.get("acquisition_day")
        if proof(f"{cid}.acquisition_day", day, True) and not _text(day.get("value")):
            blockers.append(f"{cid}: acquisition day unresolved")
        anonymization = row.get("anonymization")
        if proof(f"{cid}.anonymization", anonymization, True) and not _text(anonymization.get("value")):
            blockers.append(f"{cid}: anonymization status unresolved")
        if not _text(row.get("partition_reason")):
            blockers.append(f"{cid}: partition reason unresolved")
        if row.get("acquisition_state") != "acquired":
            blockers.append(f"{cid}: capture not acquired")
        if not _text(row.get("source_ref")):
            blockers.append(f"{cid}: source_ref unresolved")
        digest = row.get("sha256")
        if not isinstance(digest, str) or not SHA.fullmatch(digest):
            blockers.append(f"{cid}: file SHA-256 unresolved")
        else:
            hashes[digest].add(part)
        for field in ("vehicle", "session", "lineage", "timestamp"):
            value = row.get(field)
            ok = proof(f"{cid}.{field}", value, True)
            if not ok:
                continue
            if field == "vehicle":
                if not _text(value.get("value")):
                    blockers.append(f"{cid}: vehicle identity unresolved")
                else:
                    vehicles.add(value["value"])
            elif field == "session":
                if not _text(value.get("value")):
                    blockers.append(f"{cid}: session identity unresolved")
                else:
                    vehicle = row.get("vehicle")
                    vehicle_id = vehicle.get("value") if _obj(vehicle) else ""
                    sessions[(str(vehicle_id), value["value"])].add(part)
            elif field == "lineage":
                if not _text(value.get("group_id")):
                    blockers.append(f"{cid}: lineage group unresolved")
                else:
                    lineages[value["group_id"]].add(part)
            elif field == "timestamp" and (
                not _text(value.get("unit")) or not _text(value.get("origin"))
                or not _text(value.get("accuracy"))
            ):
                blockers.append(f"{cid}: timestamp unit/origin/accuracy unresolved")
        labels = row.get("labels")
        labels_ok = proof(f"{cid}.labels", labels, part == "evaluation")
        if part == "evaluation" and (not labels_ok or not _text(labels.get("semantics"))):
            blockers.append(f"{cid}: label semantics unresolved")
        exposure = row.get("prior_exposure")
        proof(f"{cid}.prior_exposure", exposure, True)
        if _obj(exposure) and (
            not isinstance(exposure.get("level"), str) or exposure.get("level") not in {
                "none", "metadata_only", "traffic", "labels", "unknown"
            }
        ):
            errors.append(f"{cid}: invalid prior exposure")
        if kind == "unresolved":
            blockers.append(f"{cid}: capture type unresolved")
        if kind in {"derived_masquerade", "derived_suspension"} and not parents:
            blockers.append(f"{cid}: derived capture lacks a parent reference")

    graph = {}
    for cid, row in by_id.items():
        parents = row.get("parent_capture_ids", [])
        if not isinstance(parents, list) or any(not _text(x) for x in parents):
            continue
        graph[cid] = parents
        for parent in parents:
            if parent not in by_id:
                errors.append(f"{cid}: missing parent {parent}")
            elif row.get("partition") in active and by_id[parent].get("partition") in active:
                if row.get("partition") != by_id[parent].get("partition"):
                    errors.append(f"{cid}: parent {parent} crosses active partitions")
    visiting, visited = set(), set()

    def visit(cid):
        if cid in visiting:
            errors.append(f"parent cycle includes {cid}")
            return
        if cid in visited:
            return
        visiting.add(cid)
        for parent in graph.get(cid, []):
            if parent in graph:
                visit(parent)
        visiting.remove(cid)
        visited.add(cid)

    for cid in sorted(graph):
        visit(cid)
    for name, groups in (("session", sessions), ("lineage", lineages)):
        for group, parts in groups.items():
            if len(parts) > 1:
                errors.append(f"{name} group {group[-1]} crosses active partitions")
    for digest, parts in hashes.items():
        if len(parts) > 1:
            errors.append(f"identical hash crosses active partitions: {digest}")

    if len(vehicles) > 1:
        blockers.append("assigned captures do not resolve to one vehicle")
    for part, message in (
        ("fit", "no benign fit capture"),
        ("calibration", "no benign calibration capture"),
    ):
        if not any(row.get("partition") == part for row in assigned):
            blockers.append(message)
    if not clean_eval:
        blockers.append("no benign clean evaluation capture")
    if not real_eval:
        blockers.append("no real injection evaluation capture")
    errors, blockers = sorted(set(errors)), sorted(set(blockers))
    status = "invalid" if errors else "not_ready" if blockers else "ready_for_reserved_evaluation"
    return {
        "schema_version": 1, "status": status, "dataset_id": dataset.get("dataset_id"),
        "capture_count": len(rows),
        "partition_counts": {p: sum(_obj(r) and r.get("partition") == p for r in rows) for p in sorted(PARTITIONS)},
        "errors": errors, "blockers": blockers,
        "claim_scope": "reserved traffic outcomes; disclose metadata exposure and dataset limits" if status == "ready_for_reserved_evaluation" else "planning only; no independent evaluation claim",
    }


def load_inventory(path):
    raw = path.read_bytes()
    try:
        doc = _loads_strict(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InventoryError(f"inventory must be strict UTF-8 JSON: {exc}") from exc
    if not _obj(doc):
        raise InventoryError("inventory root must be an object")
    return doc, hashlib.sha256(raw).hexdigest()


def report_markdown(audit, digest, now):
    lines = [
        "# CAN capture inventory audit", "", f"- Created UTC: {now}",
        f"- Inventory SHA-256: {digest}",
        f"- Dataset: {audit.get('dataset_id') or 'unresolved'}",
        f"- Captures: {audit['capture_count']}", f"- Status: {audit['status']}",
        f"- Claim scope: {audit['claim_scope']}", "", "## Partitions", "",
        "| Partition | Capture records |", "|---|---:|",
    ]
    lines.extend(f"| {key} | {value} |" for key, value in audit["partition_counts"].items())
    for key in ("errors", "blockers"):
        lines.extend(["", "## " + key.title(), ""])
        lines.extend("- " + line for line in audit[key]) if audit[key] else lines.append("- None")
    lines.extend(["", "This audit reads inventory metadata only. It does not open CAN frames, fit a detector, or establish safety or deployment readiness.", ""])
    return "\n".join(lines)


def utc_now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
