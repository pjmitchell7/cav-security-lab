"""Check intake declarations; never certify source truth or qualification."""
from collections import defaultdict
import re

from .capture_inventory import KINDS, audit_inventory

SCOPES = {"clean_only", "extra_arrival_confirmation"}
ACTIVE = {"fit", "calibration", "evaluation"}
UNKNOWN = {"unknown", "unresolved", "unspecified", "tbd"}
MAX_CAPTURES = 256
MAX_EVIDENCE = 512


def _text(value):
    return isinstance(value, str) and bool(value.strip()) and value.strip().lower() not in UNKNOWN


def audit_recording_intake(document):
    """Metadata-only completeness, with every successful assertion unverified."""
    issues = []
    claims = []
    counts = {"fit": 0, "calibration": 0, "clean_evaluation": 0, "attack_evaluation": 0}
    components = []
    structural = None
    not_applicable = []

    def issue(kind, code, path, detail):
        item = dict(kind=kind, code=code, path=path, detail=detail)
        if item not in issues:
            issues.append(item)

    def finish(scope=None):
        status = ("inconsistent" if any(i["kind"] == "inconsistent" for i in issues)
                  else "missing" if issues else "declared_complete_unverified")
        return dict(schema_version=1, completeness_status=status, declared_scope=scope,
                    review_readiness="ready_for_human_source_review" if not issues else "not_ready",
                    qualification_status="insufficient_evidence", human_source_review_required=True,
                    automated_qualification=False, issues=sorted(issues, key=lambda i: (i["path"], i["code"], i["kind"])),
                    declared_unverified_claims=claims, declared_group_counts=counts,
                    declared_relationship_components=components, structural_inventory_audit=structural,
                    structural_blockers_not_applicable_to_scope=not_applicable,
                    limits=["Only the supplied JSON was checked; evidence locators and capture files were not opened.",
                            "Caller verified states, group IDs, hashes and matches remain declarations.",
                            "No independence, annotation truth, legal permission, freshness or scientific qualification is certified.",
                            "A separate human/source review and frozen protocol are required before any evaluation."])

    if type(document) is not dict:
        issue("inconsistent", "object_required", "root", "Root must be an object.")
        return finish()
    if type(document.get("schema_version")) is not int or document["schema_version"] != 1:
        issue("inconsistent", "schema_version", "schema_version", "Inventory schema version must be integer 1.")
    captures, evidence = document.get("captures"), document.get("evidence")
    if not isinstance(captures, list) or not isinstance(evidence, list):
        issue("inconsistent", "arrays_required", "root", "captures and evidence must be arrays.")
        return finish()
    if len(captures) > MAX_CAPTURES or len(evidence) > MAX_EVIDENCE:
        issue("inconsistent", "packet_bound", "root", "At most 256 captures and 512 evidence entries per packet.")
        return finish()
    structural = audit_inventory(document)
    scope_doc = document.get("intake_scope")
    scope_doc = scope_doc if type(scope_doc) is dict else {}
    scope = scope_doc.get("kind")
    if not isinstance(scope, str) or scope not in SCOPES:
        issue("missing", "scope_required", "intake_scope.kind", "Declare clean_only or extra_arrival_confirmation.")
        scope = None
    for detail in structural["errors"]:
        issue("inconsistent", "structural_inventory", "inventory", detail)
    for detail in structural["blockers"]:
        if scope == "clean_only" and detail == "no real injection evaluation capture":
            not_applicable.append(detail)
        else:
            issue("missing", "structural_inventory", "inventory", detail)
    refs = {r["evidence_id"]: r for r in evidence if type(r) is dict and _text(r.get("evidence_id"))}

    def proof(path, value, fields=()):
        if type(value) is not dict:
            issue("missing", "evidence_state_required", path, "Provide an evidence state object.")
            return False
        state, ids = value.get("status"), value.get("evidence_ids")
        if not isinstance(state, str) or state not in {"verified", "unresolved"}:
            issue("inconsistent", "evidence_state", path, "State must use the inventory verified/unresolved vocabulary.")
        if not isinstance(ids, list) or any(not _text(x) for x in ids):
            issue("inconsistent", "evidence_ids", path, "evidence_ids must be a list of nonempty IDs.")
            ids = []
        elif len(set(ids)) != len(ids):
            issue("inconsistent", "duplicate_evidence_reference", path, "Do not repeat an evidence ID.")
        unknown = [x for x in ids if x not in refs]
        if unknown:
            issue("inconsistent", "unknown_evidence_reference", path, "References absent evidence IDs.")
        ok = state == "verified" and bool(ids) and not unknown
        if not ok:
            issue("missing", "evidence_unresolved", path, "A required source assertion or its evidence is absent/unresolved.")
        for field in fields:
            if not _text(value.get(field)):
                issue("missing", "assertion_missing", path + "." + field, "Required declared value is absent or explicitly unknown.")
                ok = False
        if ok:
            claims.append(dict(path=path, state="declared_but_unverified", evidence_ids=list(ids)))
        return ok

    enrollment = scope_doc.get("enrollment")
    proof("intake_scope.enrollment", enrollment, ("vehicle_alias", "bus_alias"))
    enrollment = enrollment if type(enrollment) is dict else {}
    reserved = scope_doc.get("detector_outcomes_reserved")
    proof("intake_scope.detector_outcomes_reserved", reserved)
    if type(reserved) is not dict or reserved.get("value") is not True:
        issue("missing", "reserved_outcomes", "intake_scope.detector_outcomes_reserved", "Declare reserved detector outcomes with source/exposure evidence; this is not authenticated.")
    if scope == "extra_arrival_confirmation":
        if scope_doc.get("primary_operating_point") != "per_id_timing_q99.5":
            issue("inconsistent", "primary_operating_point", "intake_scope.primary_operating_point", "The approved primary point is per_id_timing_q99.5.")
        proof("intake_scope.matching_policy", scope_doc.get("matching_policy"), ("summary",))

    by_id = {r["capture_id"]: r for r in captures if type(r) is dict and _text(r.get("capture_id"))}
    parent = {cid: cid for cid in by_id}

    def find(cid):
        while parent[cid] != cid:
            parent[cid] = parent[parent[cid]]
            cid = parent[cid]
        return cid

    def union(a, b):
        parent[find(b)] = find(a)

    shared = defaultdict(list)
    active = {}
    targets = {}
    for cid, row in by_id.items():
        path = "captures." + cid
        partition = row.get("partition")
        assigned = isinstance(partition, str) and partition in ACTIVE
        for field, key in (("session", "value"), ("lineage", "group_id")):
            value = row.get(field)
            if type(value) is dict and _text(value.get(key)):
                shared[(field, value[key])].append(cid)
        digest = row.get("sha256")
        if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest):
            shared[("sha256", digest)].append(cid)
        for field in ("parent_capture_ids", "overlap_capture_ids"):
            links = row.get(field)
            if links is not None:
                if not isinstance(links, list) or any(not _text(x) for x in links):
                    issue("inconsistent", "capture_reference_list", path + "." + field, "Expected capture ID list.")
                else:
                    if len(set(links)) != len(links):
                        issue("inconsistent", "duplicate_capture_reference", path + "." + field, "Duplicate capture reference.")
                    for other in links:
                        if other == cid or other not in by_id:
                            issue("inconsistent", "capture_reference", path + "." + field, "Self or absent capture reference.")
                        else:
                            union(cid, other)
        if not assigned:
            continue
        active[cid] = row
        for field, fields in (("vehicle", ("value",)), ("bus", ("value",)),
                              ("session", ("value",)), ("lineage", ("group_id",)),
                              ("overlap_review", ("summary",)),
                              ("recording_context", ("context_id", "summary", "logger", "filters", "dropped_frames")),
                              ("format_notes", ("name", "frame_type", "can_id_radix", "ordering_policy"))):
            proof(path + "." + field, row.get(field), fields)
        for field, alias in (("vehicle", "vehicle_alias"), ("bus", "bus_alias")):
            value = row.get(field)
            if type(value) is dict and _text(value.get("value")) and _text(enrollment.get(alias)) and value["value"] != enrollment[alias]:
                issue("inconsistent", "enrollment_mismatch", path + "." + field, "Assigned capture differs from the declared enrollment scope.")
        exposure = row.get("prior_exposure")
        if type(exposure) is dict and exposure.get("level") == "unknown":
            issue("missing", "exposure_unknown", path + ".prior_exposure", "Prior exposure is explicitly unknown.")
        if scope == "clean_only" and row.get("evaluation_population") == "attack":
            issue("inconsistent", "clean_only_attack", path, "Active attack evaluation does not belong to the declared clean-only scope.")
        if scope != "extra_arrival_confirmation" or row.get("partition") != "evaluation":
            continue
        annotation = row.get("target_annotations")
        proof(path + ".target_annotations", annotation, ("semantics", "alignment_summary"))
        annotation = annotation if type(annotation) is dict else {}
        ids = annotation.get("target_ids")
        if ids is None:
            issue("missing", "targets_missing", path + ".target_annotations", "Declare target IDs and their evidence.")
            ids = []
        elif not isinstance(ids, list) or any(type(x) is not int or not 0 <= x <= 0x1FFFFFFF for x in ids):
            issue("inconsistent", "target_ids", path + ".target_annotations", "target_ids must be integer CAN IDs in [0, 0x1fffffff]; booleans are invalid.")
            ids = []
        elif len(set(ids)) != len(ids):
            issue("inconsistent", "duplicate_target_id", path + ".target_annotations", "Duplicate target ID.")
        if not ids:
            issue("missing", "targets_missing", path + ".target_annotations", "Declare target IDs and their annotation/presence evidence.")
        targets[cid] = set(ids)
        if row.get("evaluation_population") == "attack":
            if annotation.get("mechanism") != "extra_arrival":
                issue("missing", "mechanism_unsupported", path + ".target_annotations", "The primary scope requires annotated extra arrivals.")
            proof(path + ".control_matching", row.get("control_matching"), ("summary",))

    for members in shared.values():
        for cid in members[1:]:
            union(members[0], cid)
    grouped = defaultdict(list)
    for cid in by_id:
        grouped[find(cid)].append(cid)
    benign_source_components = set()
    attack_source_components = set()
    for members in sorted(grouped.values(), key=lambda x: sorted(x)):
        assigned = [active[cid] for cid in members if cid in active]
        attack_members, unresolved_members = [], []
        for cid in members:
            source = by_id[cid]
            kind = source.get("capture_type")
            known_kind = isinstance(kind, str) and kind in KINDS and kind != "unresolved"
            state = source.get("capture_type_evidence")
            ids = state.get("evidence_ids") if type(state) is dict else None
            kind_proof = (type(state) is dict and state.get("status") == "verified"
                          and isinstance(ids, list) and bool(ids)
                          and all(_text(ref) and ref in refs for ref in ids))
            if assigned:
                kind_proof = proof("captures." + cid + ".capture_type_evidence", state)
                if source.get("overlap_capture_ids") is None:
                    issue("missing", "overlap_declaration", "captures." + cid + ".overlap_capture_ids", "Explicitly list known overlap IDs, including an empty list when none are declared.")
            if known_kind and kind != "benign":
                attack_members.append(cid)
            if not known_kind or not kind_proof:
                unresolved_members.append(cid)
                if assigned and not known_kind:
                    issue("missing", "source_type_unresolved", "captures." + cid + ".capture_type", "Related source capture type must be explicitly declared with evidence.")
        benign_only = bool(assigned) and not attack_members and not unresolved_members
        if benign_only:
            benign_source_components.add(find(members[0]))
        if attack_members:
            attack_source_components.add(find(members[0]))
        if assigned:
            for cid in members:
                if cid not in active:
                    for field, fields in (("vehicle", ("value",)), ("bus", ("value",)),
                                          ("session", ("value",)), ("lineage", ("group_id",)),
                                          ("overlap_review", ("summary",))):
                        proof("captures." + cid + "." + field, by_id[cid].get(field), fields)
                    for field, alias in (("vehicle", "vehicle_alias"), ("bus", "bus_alias")):
                        value = by_id[cid].get(field)
                        if type(value) is dict and _text(value.get("value")) and _text(enrollment.get(alias)) and value["value"] != enrollment[alias]:
                            issue("inconsistent", "ancestor_enrollment_mismatch", "captures." + cid + "." + field, "Related source/parent differs from the declared enrollment scope.")
        partitions = {r["partition"] for r in assigned}
        components.append(dict(capture_ids=sorted(members), active_partitions=sorted(partitions),
                               declared_standalone_benign=benign_only,
                               attack_source_capture_ids=sorted(attack_members),
                               unresolved_source_type_capture_ids=sorted(unresolved_members)))
        if len(partitions) > 1:
            issue("inconsistent", "acquisition_overlap", "captures", "Declared related component crosses active partitions: " + ", ".join(sorted(members)))
        for role in ("fit", "calibration"):
            counts[role] += int(benign_only and any(r["partition"] == role and r.get("capture_type") == "benign" for r in assigned))
        counts["clean_evaluation"] += int(benign_only and any(r["partition"] == "evaluation" and r.get("evaluation_population") == "clean" and r.get("capture_type") == "benign" for r in assigned))
        if not benign_only:
            for row in assigned:
                if row.get("capture_type") == "benign" and (row["partition"] in {"fit", "calibration"} or row.get("evaluation_population") == "clean"):
                    issue("inconsistent" if attack_members else "missing", "benign_source_component", "captures." + row["capture_id"], "A benign partition or standalone clean evaluation requires an entirely declared benign source component, including excluded/unassigned relatives.")
        counts["attack_evaluation"] += int(any(r["partition"] == "evaluation" and r.get("evaluation_population") == "attack" and r.get("capture_type") == "real_injection" and type(r.get("target_annotations")) is dict and r["target_annotations"].get("mechanism") == "extra_arrival" for r in assigned))

    for cid, row in active.items():
        if scope != "extra_arrival_confirmation" or row.get("evaluation_population") != "attack":
            continue
        path = "captures." + cid + ".matched_control_capture_ids"
        controls = row.get("matched_control_capture_ids")
        if controls is None:
            issue("missing", "controls_missing", path, "Declare matched standalone clean controls.")
            continue
        if not isinstance(controls, list) or any(not _text(x) for x in controls):
            issue("inconsistent", "control_list", path, "Expected clean control capture ID list.")
            continue
        if not controls:
            issue("missing", "controls_missing", path, "Every attack capture needs declared matched standalone clean controls.")
        if len(set(controls)) != len(controls):
            issue("inconsistent", "duplicate_control", path, "Duplicate matched control.")
        covered = set()
        for control in controls:
            clean = active.get(control)
            if clean is None or clean.get("partition") != "evaluation" or clean.get("evaluation_population") != "clean" or clean.get("capture_type") != "benign":
                issue("inconsistent", "control_not_clean_evaluation", path, "Matched control must be an assigned standalone benign evaluation capture.")
                continue
            if find(cid) == find(control):
                issue("inconsistent", "control_shares_acquisition", path, "A related excerpt/derivative or mixed acquisition cannot substitute for a separate clean control.")
            if find(control) not in benign_source_components:
                if find(control) in attack_source_components:
                    issue("inconsistent", "control_attack_bearing_component", path, "Matched clean control belongs to a component containing declared attack traffic, including excluded/unassigned sources.")
                else:
                    issue("missing", "control_source_type_unresolved", path, "Matched clean control has a related source with unresolved capture type/evidence.")
                continue
            a, b = row.get("recording_context"), clean.get("recording_context")
            if type(a) is dict and type(b) is dict and _text(a.get("context_id")) and _text(b.get("context_id")) and a["context_id"] != b["context_id"]:
                issue("inconsistent", "control_context_mismatch", path, "Declared normal-condition context IDs differ.")
            covered.update(targets.get(control, set()))
        if targets.get(cid, set()) - covered:
            issue("inconsistent", "unmatched_targets", path, "Matched clean controls do not declare every annotated attack target ID.")

    minima = {"fit": 1, "calibration": 1, "clean_evaluation": 2}
    if scope == "extra_arrival_confirmation":
        minima["attack_evaluation"] = 2
    for role, minimum in minima.items():
        if counts[role] < minimum:
            issue("missing", "group_minimum", "declared_group_counts." + role, f"Need at least {minimum} distinct declared relationship components; found {counts[role]}. Counts do not prove independence.")
    return finish(scope)
