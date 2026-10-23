"""Invented declarations only: no capture or referenced evidence is opened."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from cavlab.capture_inventory import audit_inventory
from cavlab.recording_intake import audit_recording_intake
from tests.test_capture_inventory import fixture as structural_fixture, row


def proof(**fields):
    return dict(status="verified", evidence_ids=["e1"], **fields)


def packet(scope="extra_arrival_confirmation"):
    doc = structural_fixture()
    doc["captures"] = [
        row("fit", "benign", "fit", "not_applicable", "s1", "g1"),
        row("cal", "benign", "calibration", "not_applicable", "s2", "g2"),
        row("clean1", "benign", "evaluation", "clean", "s3", "g3"),
        row("clean2", "benign", "evaluation", "clean", "s4", "g4"),
    ]
    if scope == "extra_arrival_confirmation":
        doc["captures"] += [row("attack1", "real_injection", "evaluation", "attack", "s5", "g5"),
                            row("attack2", "real_injection", "evaluation", "attack", "s6", "g6")]
    doc["intake_scope"] = dict(kind=scope, enrollment=proof(vehicle_alias="v1", bus_alias="b1"),
                               detector_outcomes_reserved=proof(value=True))
    if scope == "extra_arrival_confirmation":
        doc["intake_scope"].update(primary_operating_point="per_id_timing_q99.5",
                                   matching_policy=proof(summary="Invented policy declared before outcomes."))
    for capture in doc["captures"]:
        capture.update(bus=proof(value="b1"), overlap_capture_ids=[],
                       overlap_review=proof(summary="Invented declaration of known relationships."),
                       recording_context=proof(context_id="stationary", summary="Invented stationary context.",
                                               logger="fixture", filters="none", dropped_frames="none declared"),
                       format_notes=proof(name="fixture", frame_type="classical_can", can_id_radix="hex",
                                          ordering_policy="preserve original order"),
                       matched_control_capture_ids=[])
        if scope == "extra_arrival_confirmation" and capture["partition"] == "evaluation":
            capture["target_annotations"] = proof(target_ids=[256], semantics="Invented target/presence declaration.",
                                                   alignment_summary="Invented alignment statement.")
            if capture["evaluation_population"] == "attack":
                capture["target_annotations"]["mechanism"] = "extra_arrival"
                capture["control_matching"] = proof(summary="Invented comparable context declaration.")
                capture["matched_control_capture_ids"] = ["clean1" if capture["capture_id"] == "attack1" else "clean2"]
    return doc


def related_source(doc, capture_id, kind="real_injection", *, relation="parent", partition="excluded", transitive=False):
    """Invent a related metadata record without creating or reading traffic."""
    child = next(r for r in doc["captures"] if r["capture_id"] == capture_id)

    def source(identifier, source_kind):
        value = copy.deepcopy(child)
        value.update(capture_id=identifier, source_ref="fixture/" + identifier,
                     sha256=hashlib.sha256(identifier.encode()).hexdigest(),
                     capture_type=source_kind, partition=partition, evaluation_population="not_applicable",
                     session=proof(value=identifier + "-session"), lineage=proof(group_id=identifier + "-lineage"),
                     parent_capture_ids=[], overlap_capture_ids=[], matched_control_capture_ids=[])
        doc["captures"].append(value)
        return value

    def link(descendant, ancestor):
        if relation == "parent":
            descendant["parent_capture_ids"].append(ancestor["capture_id"])
        elif relation == "overlap":
            descendant["overlap_capture_ids"].append(ancestor["capture_id"])
        elif relation == "session":
            ancestor["session"]["value"] = descendant["session"]["value"]
        elif relation == "lineage":
            ancestor["lineage"]["group_id"] = descendant["lineage"]["group_id"]
        elif relation == "hash":
            ancestor["sha256"] = descendant["sha256"]
        else:
            raise ValueError("unsupported fixture relation")

    ancestor = source(capture_id + "-ancestor", kind)
    if transitive:
        intermediate = source(capture_id + "-intermediate", "benign")
        link(child, intermediate)
        link(intermediate, ancestor)
    else:
        link(child, ancestor)
    return ancestor


class RecordingIntakeTests(unittest.TestCase):
    def assert_code(self, document, code):
        result = audit_recording_intake(document)
        self.assertTrue(any(i["code"] == code for i in result["issues"]), result)
        self.assertEqual(result["qualification_status"], "insufficient_evidence")
        return result

    def test_complete_packet_remains_unverified_and_input_is_unchanged(self):
        doc = packet()
        before = copy.deepcopy(doc)
        result = audit_recording_intake(doc)
        self.assertEqual(result["completeness_status"], "declared_complete_unverified")
        self.assertEqual(result["declared_group_counts"], dict(fit=1, calibration=1, clean_evaluation=2, attack_evaluation=2))
        self.assertTrue(result["human_source_review_required"])
        self.assertFalse(result["automated_qualification"])
        self.assertEqual(result["qualification_status"], "insufficient_evidence")
        self.assertTrue(all(x["state"] == "declared_but_unverified" for x in result["declared_unverified_claims"]))
        self.assertEqual(doc, before)

    def test_clean_only_has_separate_complete_scope(self):
        result = audit_recording_intake(packet("clean_only"))
        self.assertEqual(result["completeness_status"], "declared_complete_unverified")
        self.assertEqual(result["structural_inventory_audit"]["status"], "not_ready")
        self.assertEqual(result["structural_blockers_not_applicable_to_scope"], ["no real injection evaluation capture"])
        self.assertEqual(result["declared_group_counts"]["attack_evaluation"], 0)

    def test_old_structural_ready_does_not_supply_new_minima(self):
        doc = packet()
        doc["captures"] = [r for r in doc["captures"] if r["capture_id"] not in {"clean2", "attack2"}]
        self.assertEqual(audit_inventory(doc)["status"], "ready_for_reserved_evaluation")
        result = self.assert_code(doc, "group_minimum")
        self.assertEqual(result["completeness_status"], "missing")

    def test_missing_bus(self):
        doc = packet(); del doc["captures"][0]["bus"]
        self.assertEqual(self.assert_code(doc, "evidence_state_required")["completeness_status"], "missing")

    def test_vehicle_or_bus_scope_mismatch(self):
        for field in ("vehicle", "bus"):
            with self.subTest(field=field):
                doc = packet(); doc["captures"][2][field]["value"] = "different"
                self.assertEqual(self.assert_code(doc, "enrollment_mismatch")["completeness_status"], "inconsistent")

    def test_session_overlap_crosses_partitions(self):
        doc = packet(); doc["captures"][1]["session"]["value"] = "s1"
        self.assert_code(doc, "acquisition_overlap")

    def test_partial_overlap_declaration_crosses_partitions(self):
        doc = packet(); doc["captures"][1]["overlap_capture_ids"] = ["fit"]
        self.assert_code(doc, "acquisition_overlap")

    def test_derivative_does_not_create_second_attack_group(self):
        doc = packet(); child = doc["captures"][5]
        child.update(capture_type="derived_masquerade", parent_capture_ids=["attack1"])
        result = self.assert_code(doc, "group_minimum")
        self.assertEqual(result["declared_group_counts"]["attack_evaluation"], 1)

    def test_different_real_attack_files_sharing_lineage_count_once(self):
        doc = packet(); doc["captures"][5]["lineage"]["group_id"] = "g5"
        result = self.assert_code(doc, "group_minimum")
        self.assertEqual(result["declared_group_counts"]["attack_evaluation"], 1)

    def test_identical_hash_does_not_create_second_clean_group(self):
        doc = packet(); doc["captures"][3]["sha256"] = doc["captures"][2]["sha256"]
        result = self.assert_code(doc, "group_minimum")
        self.assertEqual(result["declared_group_counts"]["clean_evaluation"], 1)

    def test_excluded_parent_still_connects_cross_partition_derivatives(self):
        doc = packet(); base = copy.deepcopy(doc["captures"][0])
        base.update(capture_id="parent", partition="excluded", parent_capture_ids=[], sha256="f" * 64)
        doc["captures"].append(base)
        doc["captures"][0]["parent_capture_ids"] = ["parent"]
        doc["captures"][1]["parent_capture_ids"] = ["parent"]
        self.assert_code(doc, "acquisition_overlap")

    def test_unknown_lineage_or_overlap_review_blocks(self):
        for field in ("lineage", "overlap_review"):
            with self.subTest(field=field):
                doc = packet(); doc["captures"][0][field]["status"] = "unresolved"
                self.assertEqual(self.assert_code(doc, "evidence_unresolved")["completeness_status"], "missing")

    def test_excluded_parent_enrollment_conflict_is_not_hidden(self):
        doc = packet(); base = copy.deepcopy(doc["captures"][0])
        base.update(capture_id="parent", partition="excluded", parent_capture_ids=[], sha256="f" * 64)
        base["vehicle"]["value"] = "other-vehicle"
        doc["captures"].append(base); doc["captures"][0]["parent_capture_ids"] = ["parent"]
        self.assert_code(doc, "ancestor_enrollment_mismatch")

    def test_excluded_parent_unknown_bus_still_blocks(self):
        doc = packet(); base = copy.deepcopy(doc["captures"][0])
        base.update(capture_id="parent", partition="excluded", parent_capture_ids=[], sha256="f" * 64)
        del base["bus"]
        doc["captures"].append(base); doc["captures"][0]["parent_capture_ids"] = ["parent"]
        self.assert_code(doc, "evidence_state_required")

    def test_related_source_required_declarations_for_every_partition(self):
        # These are the existing requirements shared by the full source component.
        for partition in ("assigned", "excluded", "unassigned"):
            for field in ("capture_type", "capture_type_evidence", "vehicle", "bus",
                          "session", "lineage", "overlap_review", "overlap_capture_ids"):
                with self.subTest(partition=partition, field=field):
                    doc = packet()
                    source = related_source(doc, "clean1", kind="benign",
                                            partition="excluded" if partition == "assigned" else partition)
                    if partition == "assigned":
                        source = doc["captures"][2]
                    self.assertEqual(audit_recording_intake(doc)["completeness_status"], "declared_complete_unverified")
                    del source[field]
                    result = audit_recording_intake(doc)
                    self.assertNotEqual(result["completeness_status"], "declared_complete_unverified")
                    self.assertEqual(result["review_readiness"], "not_ready")
                    self.assertEqual(result["qualification_status"], "insufficient_evidence")

    def test_related_source_evidence_and_values_for_every_partition(self):
        fields = (("capture_type_evidence", None), ("vehicle", "value"), ("bus", "value"),
                  ("session", "value"), ("lineage", "group_id"), ("overlap_review", "summary"))
        for partition in ("assigned", "excluded", "unassigned"):
            for field, value_key in fields:
                mutations = [("status", None), ("status", "unresolved"),
                             ("evidence_ids", None), ("evidence_ids", []),
                             ("evidence_ids", ["absent"])]
                if value_key:
                    mutations += [(value_key, None), (value_key, "unknown")]
                for key, value in mutations:
                    with self.subTest(partition=partition, field=field, key=key, value=value):
                        doc = packet()
                        source = related_source(doc, "clean1", kind="benign",
                                                partition="excluded" if partition == "assigned" else partition)
                        if partition == "assigned":
                            source = doc["captures"][2]
                        if value is None:
                            del source[field][key]
                        else:
                            source[field][key] = value
                        result = audit_recording_intake(doc)
                        self.assertNotEqual(result["completeness_status"], "declared_complete_unverified")
                        self.assertEqual(result["review_readiness"], "not_ready")

    def test_overlap_declaration_required_across_entire_used_component(self):
        for scope in ("clean_only", "extra_arrival_confirmation"):
            capture_ids = ("fit", "cal", "clean1") + (("attack1",) if scope == "extra_arrival_confirmation" else ())
            for capture_id in capture_ids:
                for relation in ("parent", "overlap", "session", "lineage", "hash"):
                    for transitive in (False, True):
                        for partition in ("assigned", "excluded", "unassigned"):
                            for value in ("omitted", None, "unknown", ["unknown"], {}):
                                with self.subTest(scope=scope, capture_id=capture_id, relation=relation,
                                                  transitive=transitive, partition=partition, value=value):
                                    doc = packet(scope)
                                    source = related_source(doc, capture_id, kind="benign", relation=relation,
                                                            transitive=transitive,
                                                            partition="excluded" if partition == "assigned" else partition)
                                    if partition == "assigned":
                                        source = next(r for r in doc["captures"] if r["capture_id"] == capture_id)
                                    self.assertEqual(audit_recording_intake(doc)["completeness_status"], "declared_complete_unverified")
                                    if value == "omitted":
                                        del source["overlap_capture_ids"]
                                    else:
                                        source["overlap_capture_ids"] = value
                                    expected = "overlap_declaration" if value is None or value == "omitted" else "capture_reference_list"
                                    result = self.assert_code(doc, expected)
                                    self.assertTrue(any(i["code"] == expected and i["path"] == "captures." + source["capture_id"] + ".overlap_capture_ids" for i in result["issues"]))
                                    self.assertEqual(result["review_readiness"], "not_ready")

    def test_unrelated_inactive_sources_remain_optional(self):
        for partition in ("excluded", "unassigned"):
            with self.subTest(partition=partition):
                doc = packet()
                doc["captures"].append(dict(capture_id="unrelated", capture_type="unresolved",
                                            partition=partition, evaluation_population="not_applicable"))
                result = audit_recording_intake(doc)
                self.assertEqual(result["completeness_status"], "declared_complete_unverified")
                self.assertFalse(result["issues"])

    def test_active_source_and_role_requirements_keep_existing_scope(self):
        fields = (("acquisition_day", "clean1"), ("anonymization", "clean1"),
                  ("acquisition_state", "clean1"), ("source_ref", "clean1"), ("sha256", "clean1"),
                  ("timestamp", "clean1"), ("prior_exposure", "clean1"),
                  ("recording_context", "clean1"), ("format_notes", "clean1"),
                  ("partition_reason", "clean1"), ("labels", "clean1"),
                  ("target_annotations", "clean1"), ("control_matching", "attack1"),
                  ("matched_control_capture_ids", "attack1"))
        for partition in ("assigned", "excluded", "unassigned"):
            for field, capture_id in fields:
                with self.subTest(partition=partition, field=field, capture_id=capture_id):
                    doc = packet()
                    source = related_source(doc, capture_id, kind="benign",
                                            partition="excluded" if partition == "assigned" else partition)
                    if partition == "assigned":
                        source = next(r for r in doc["captures"] if r["capture_id"] == capture_id)
                    self.assertEqual(audit_recording_intake(doc)["completeness_status"], "declared_complete_unverified")
                    del source[field]
                    result = audit_recording_intake(doc)
                    if partition == "assigned":
                        self.assertNotEqual(result["completeness_status"], "declared_complete_unverified")
                    else:
                        self.assertEqual(result["completeness_status"], "declared_complete_unverified")

    def test_absent_evidence_reference_is_inconsistent(self):
        doc = packet(); doc["captures"][0]["bus"]["evidence_ids"] = ["absent"]
        self.assert_code(doc, "unknown_evidence_reference")

    def test_empty_evidence_reference_fails_closed(self):
        doc = packet(); doc["captures"][0]["bus"]["evidence_ids"] = []
        self.assert_code(doc, "evidence_unresolved")

    def test_unmatched_control(self):
        doc = packet(); doc["captures"][4]["matched_control_capture_ids"] = []
        self.assert_code(doc, "controls_missing")

    def test_fit_and_attack_rows_cannot_be_controls(self):
        for control in ("fit", "attack2", "absent"):
            with self.subTest(control=control):
                doc = packet(); doc["captures"][4]["matched_control_capture_ids"] = [control]
                self.assert_code(doc, "control_not_clean_evaluation")

    def test_related_clean_excerpt_cannot_be_a_standalone_control(self):
        doc = packet(); doc["captures"][2]["parent_capture_ids"] = ["attack1"]
        self.assert_code(doc, "control_shares_acquisition")

    def test_cross_controls_from_two_attack_bearing_components_are_rejected(self):
        doc = packet(); by_id = {r["capture_id"]: r for r in doc["captures"]}
        by_id["attack1"]["session"]["value"] = by_id["clean1"]["session"]["value"]
        by_id["attack2"]["session"]["value"] = by_id["clean2"]["session"]["value"]
        by_id["attack1"]["matched_control_capture_ids"] = ["clean2"]
        by_id["attack2"]["matched_control_capture_ids"] = ["clean1"]
        self.assertEqual(audit_inventory(doc)["status"], "ready_for_reserved_evaluation")
        result = self.assert_code(doc, "control_attack_bearing_component")
        self.assertEqual(result["completeness_status"], "inconsistent")
        self.assertEqual(result["declared_group_counts"]["clean_evaluation"], 0)
        self.assertEqual(result["declared_group_counts"]["attack_evaluation"], 2)
        self.assertEqual(sum(i["code"] == "control_attack_bearing_component" for i in result["issues"]), 2)
        self.assertTrue(any(i["code"] == "group_minimum" and i["path"] == "declared_group_counts.clean_evaluation" for i in result["issues"]))

    def test_clean_only_counts_no_clean_groups_from_two_mixed_components(self):
        doc = packet(); doc["intake_scope"]["kind"] = "clean_only"
        doc["captures"][4]["session"]["value"] = doc["captures"][2]["session"]["value"]
        doc["captures"][5]["session"]["value"] = doc["captures"][3]["session"]["value"]
        result = self.assert_code(doc, "group_minimum")
        self.assertEqual(result["declared_group_counts"]["clean_evaluation"], 0)
        self.assertNotEqual(result["review_readiness"], "ready_for_human_source_review")

    def test_clean_only_one_mixed_component_leaves_one_standalone_clean_group(self):
        doc = packet(); doc["intake_scope"]["kind"] = "clean_only"
        doc["captures"][4]["session"]["value"] = doc["captures"][2]["session"]["value"]
        doc["captures"][5].update(partition="excluded", evaluation_population="not_applicable")
        result = self.assert_code(doc, "group_minimum")
        self.assertEqual(result["declared_group_counts"]["clean_evaluation"], 1)

    def test_excluded_attack_parents_with_cross_controls_are_rejected(self):
        doc = packet()
        related_source(doc, "clean1")
        related_source(doc, "clean2")
        doc["captures"][4]["matched_control_capture_ids"] = ["clean2"]
        doc["captures"][5]["matched_control_capture_ids"] = ["clean1"]
        self.assertEqual(audit_inventory(doc)["status"], "ready_for_reserved_evaluation")
        result = self.assert_code(doc, "control_attack_bearing_component")
        self.assertEqual(result["completeness_status"], "inconsistent")
        self.assertEqual(result["declared_group_counts"]["clean_evaluation"], 0)
        self.assertEqual(result["declared_group_counts"]["attack_evaluation"], 2)
        self.assertEqual(sum(i["code"] == "control_attack_bearing_component" for i in result["issues"]), 2)

    def test_transitive_excluded_attack_ancestors_are_rejected(self):
        for relation in ("parent", "overlap"):
            with self.subTest(relation=relation):
                doc = packet()
                related_source(doc, "clean1", relation=relation, transitive=True)
                related_source(doc, "clean2", relation=relation, transitive=True)
                result = self.assert_code(doc, "control_attack_bearing_component")
                self.assertEqual(result["declared_group_counts"]["clean_evaluation"], 0)

    def test_unresolved_ancestor_type_is_not_clean_eligible(self):
        doc = packet()
        related_source(doc, "clean1", kind="unresolved")
        result = self.assert_code(doc, "source_type_unresolved")
        self.assertEqual(result["declared_group_counts"]["clean_evaluation"], 1)
        self.assertTrue(any(i["code"] == "control_source_type_unresolved" for i in result["issues"]))

    def test_unresolved_ancestor_type_evidence_is_not_clean_eligible(self):
        doc = packet(); ancestor = related_source(doc, "clean1", kind="benign")
        ancestor["capture_type_evidence"] = dict(status="unresolved", evidence_ids=[])
        result = self.assert_code(doc, "evidence_unresolved")
        self.assertEqual(result["declared_group_counts"]["clean_evaluation"], 1)
        self.assertTrue(any(i["code"] == "control_source_type_unresolved" for i in result["issues"]))

    def test_attack_ancestor_monotonically_removes_clean_eligibility_for_every_link(self):
        for relation in ("parent", "overlap", "session", "lineage", "hash"):
            for partition in ("excluded", "unassigned"):
                for kind in ("real_injection", "derived_masquerade", "derived_suspension", "simulated_other"):
                    with self.subTest(relation=relation, partition=partition, kind=kind):
                        doc = packet(); before = audit_recording_intake(doc)
                        self.assertEqual(before["completeness_status"], "declared_complete_unverified")
                        related_source(doc, "clean1", kind, relation=relation, partition=partition)
                        after = audit_recording_intake(doc)
                        self.assertEqual(after["declared_group_counts"]["clean_evaluation"], before["declared_group_counts"]["clean_evaluation"] - 1)
                        self.assertEqual(after["review_readiness"], "not_ready")
                        self.assertTrue(any(i["code"] == "control_attack_bearing_component" for i in after["issues"]))

    def test_benign_fit_and_calibration_need_benign_source_components(self):
        for role in ("fit", "calibration"):
            for kind in ("real_injection", "unresolved"):
                with self.subTest(role=role, kind=kind):
                    doc = packet(); cid = next(r["capture_id"] for r in doc["captures"] if r["partition"] == role)
                    related_source(doc, cid, kind)
                    result = self.assert_code(doc, "benign_source_component")
                    self.assertEqual(result["declared_group_counts"][role], 0)
                    self.assertTrue(any(i["code"] == "group_minimum" and i["path"] == "declared_group_counts." + role for i in result["issues"]))

    def test_sufficient_other_clean_groups_do_not_hide_contaminated_assignment(self):
        doc = packet(); third = copy.deepcopy(doc["captures"][3])
        third.update(capture_id="clean3", sha256="d" * 64, session=proof(value="s7"), lineage=proof(group_id="g7"))
        doc["captures"].append(third); related_source(doc, "clean1")
        doc["captures"][4]["matched_control_capture_ids"] = ["clean2"]
        doc["captures"][5]["matched_control_capture_ids"] = ["clean3"]
        result = self.assert_code(doc, "benign_source_component")
        self.assertEqual(result["declared_group_counts"]["clean_evaluation"], 2)
        self.assertEqual(result["review_readiness"], "not_ready")

    def test_clean_only_excluded_attack_ancestry_cannot_satisfy_minima(self):
        doc = packet("clean_only"); related_source(doc, "clean1")
        result = self.assert_code(doc, "benign_source_component")
        self.assertEqual(result["declared_group_counts"]["clean_evaluation"], 1)
        self.assertEqual(result["review_readiness"], "not_ready")

    def test_control_context_mismatch(self):
        doc = packet(); doc["captures"][2]["recording_context"]["context_id"] = "driving"
        self.assert_code(doc, "control_context_mismatch")

    def test_unmatched_target(self):
        doc = packet(); doc["captures"][4]["target_annotations"]["target_ids"] = [257]
        self.assert_code(doc, "unmatched_targets")

    def test_absent_targets_or_alignment(self):
        doc = packet(); del doc["captures"][4]["target_annotations"]
        self.assert_code(doc, "targets_missing")
        doc = packet(); doc["captures"][4]["target_annotations"]["alignment_summary"] = "unknown"
        self.assert_code(doc, "assertion_missing")

    def test_invalid_target_ids(self):
        for ids in ([True], [256, 256], [-1], [0x20000000], ["0x100"]):
            with self.subTest(ids=ids):
                doc = packet(); doc["captures"][4]["target_annotations"]["target_ids"] = ids
                self.assertEqual(audit_recording_intake(doc)["completeness_status"], "inconsistent")

    def test_no_posthoc_primary_or_unsupported_mechanism(self):
        doc = packet(); doc["intake_scope"]["primary_operating_point"] = "q99"
        self.assert_code(doc, "primary_operating_point")
        doc = packet(); doc["captures"][4]["target_annotations"]["mechanism"] = "suspension"
        self.assert_code(doc, "mechanism_unsupported")

    def test_caller_qualification_assertions_cannot_promote(self):
        doc = packet(); doc.update(qualified=True, human_review={"approved": True})
        result = audit_recording_intake(doc)
        self.assertEqual(result["qualification_status"], "insufficient_evidence")
        self.assertTrue(result["human_source_review_required"])

    def test_malformed_types_do_not_raise(self):
        for field in ("partition", "bus", "matched_control_capture_ids", "parent_capture_ids", "target_annotations"):
            with self.subTest(field=field):
                doc = packet(); doc["captures"][4][field] = {"bad": []}
                self.assertNotEqual(audit_recording_intake(doc)["completeness_status"], "declared_complete_unverified")
        doc = packet(); doc["schema_version"] = True
        self.assert_code(doc, "schema_version")

    def test_cli_complete_and_starter_and_no_overwrite(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary); inventory = folder / "packet.json"
            inventory.write_text(json.dumps(packet()), encoding="utf-8")
            command = [sys.executable, "-B", "-m", "scripts.check_can_recording_intake", "--inventory", str(inventory), "--out", str(folder / "complete")]
            child = subprocess.run(command, cwd=root, capture_output=True, timeout=10)
            self.assertEqual(child.returncode, 0, child.stderr)
            result = json.loads((folder / "complete" / "audit.json").read_text())
            self.assertEqual(result["qualification_status"], "insufficient_evidence")
            original = (folder / "complete" / "audit.json").read_bytes()
            self.assertEqual(subprocess.run(command, cwd=root, capture_output=True, timeout=10).returncode, 2)
            self.assertEqual((folder / "complete" / "audit.json").read_bytes(), original)
            command[-1] = str(folder / "starter")
            command[command.index("--inventory") + 1] = str(root / "examples" / "can_recording_intake_template.json")
            self.assertEqual(subprocess.run(command, cwd=root, capture_output=True, timeout=10).returncode, 2)
            self.assertEqual(json.loads((folder / "starter" / "audit.json").read_text())["completeness_status"], "missing")

    def test_cli_rejects_duplicate_json_keys_without_receipt(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary); inventory = folder / "bad.json"
            inventory.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
            child = subprocess.run([sys.executable, "-B", "-m", "scripts.check_can_recording_intake", "--inventory", str(inventory), "--out", str(folder / "result")], cwd=root, capture_output=True, timeout=10)
            self.assertEqual(child.returncode, 2)
            self.assertFalse((folder / "result").exists())


if __name__ == "__main__":
    unittest.main()
