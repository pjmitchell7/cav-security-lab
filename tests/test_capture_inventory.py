import hashlib
import unittest

from cavlab.capture_inventory import InventoryError, audit_inventory, parse_reviewed_json, _parse_pinned_pair_json


def row(cid, kind, partition, population, session, lineage, parent=None, digest=None):
    proof = {"status": "verified", "evidence_ids": ["e1"]}
    return {
        "capture_id": cid, "source_ref": "fixture/" + cid,
        "sha256": digest or hashlib.sha256(cid.encode()).hexdigest(),
        "acquisition_state": "acquired", "capture_type": kind, "capture_type_evidence": proof,
        "partition": partition, "partition_reason": "invented fixture split",
        "evaluation_population": population, "acquisition_day": {"value": "day-1", **proof},
        "anonymization": {"value": "known fixture state", **proof},
        "vehicle": {"value": "v1", **proof},
        "session": {"value": session, **proof}, "lineage": {"group_id": lineage, **proof},
        "timestamp": {"unit": "s", "origin": "fixture clock", "accuracy": "fixture", **proof},
        "labels": {"semantics": "fixture", **proof},
        "prior_exposure": {"level": "metadata_only", **proof},
        "parent_capture_ids": [parent] if parent else [],
    }


def fixture():
    return {
        "schema_version": 1,
        "dataset": {"dataset_id": "fixture", "source_url": "https://example.invalid",
                    "source_revision": "rev", "retrieved_at": "2026-09-29",
                    "use_terms": {"status": "verified", "evidence_ids": ["e1"], "summary": "test"}},
        "evidence": [{"evidence_id": "e1", "source": "test", "locator": "https://example.invalid",
                      "observed_at": "2026-09-29", "description": "invented fixture"}],
        "captures": [
            row("train", "benign", "fit", "not_applicable", "s1", "g1"),
            row("cal", "benign", "calibration", "not_applicable", "s2", "g2"),
            row("clean", "benign", "evaluation", "clean", "s3", "g3"),
            row("attack", "real_injection", "evaluation", "attack", "s3", "g4"),
        ],
    }


class InventoryTests(unittest.TestCase):
    def test_complete_inventory_passes(self):
        self.assertEqual(audit_inventory(fixture())["status"], "ready_for_reserved_evaluation")

    def test_attack_cannot_be_fit(self):
        doc = fixture()
        doc["captures"][3].update(partition="fit", evaluation_population="not_applicable")
        self.assertEqual(audit_inventory(doc)["status"], "invalid")

    def test_session_and_lineage_cannot_cross_partitions(self):
        doc = fixture()
        doc["captures"][1]["session"]["value"] = "s1"
        self.assertEqual(audit_inventory(doc)["status"], "invalid")
        doc = fixture()
        doc["captures"][1]["lineage"]["group_id"] = "g1"
        self.assertEqual(audit_inventory(doc)["status"], "invalid")

    def test_parent_and_derivative_can_share_evaluation(self):
        doc = fixture()
        child = doc["captures"][3]
        child.update(capture_id="child", capture_type="derived_suspension", parent_capture_ids=["clean"])
        child["lineage"]["group_id"] = doc["captures"][2]["lineage"]["group_id"]
        result = audit_inventory(doc)
        self.assertEqual(result["status"], "not_ready")  # No real injection remains.
        self.assertFalse(any("crosses active partitions" in e for e in result["errors"]))

    def test_parent_and_derivative_cannot_cross_partitions(self):
        doc = fixture()
        doc["captures"][3].update(partition="calibration", evaluation_population="not_applicable", capture_type="derived_suspension", parent_capture_ids=["clean"])
        result = audit_inventory(doc)
        self.assertEqual(result["status"], "invalid")
        self.assertTrue(any("parent clean crosses active partitions" in e for e in result["errors"]))

    def test_duplicate_hash_cannot_cross_partitions(self):
        doc = fixture()
        doc["captures"][1]["sha256"] = doc["captures"][0]["sha256"]
        self.assertEqual(audit_inventory(doc)["status"], "invalid")

    def test_unknown_lineage_is_blocked(self):
        doc = fixture()
        doc["captures"][0]["lineage"] = {"group_id": None, "status": "unresolved", "evidence_ids": []}
        result = audit_inventory(doc)
        self.assertEqual(result["status"], "not_ready")
        self.assertTrue(any("lineage" in b for b in result["blockers"]))

    def test_missing_parent_and_cycle(self):
        doc = fixture()
        doc["captures"][2].update(capture_type="derived_suspension", parent_capture_ids=["missing"])
        self.assertTrue(any("missing parent" in e for e in audit_inventory(doc)["errors"]))
        doc["captures"][3].update(capture_type="derived_masquerade", parent_capture_ids=["clean"])
        doc["captures"][2]["parent_capture_ids"] = ["attack"]
        self.assertTrue(any("cycle" in e for e in audit_inventory(doc)["errors"]))

    def test_unverified_day_and_timing_origin_block_readiness(self):
        doc = fixture()
        doc["captures"][0]["acquisition_day"] = {"value": None, "status": "unresolved", "evidence_ids": []}
        result = audit_inventory(doc)
        self.assertEqual(result["status"], "not_ready")
        self.assertTrue(any("acquisition_day" in block for block in result["blockers"]))
        doc = fixture()
        doc["captures"][0]["timestamp"].pop("origin")
        self.assertTrue(any("timestamp" in block for block in audit_inventory(doc)["blockers"]))

    def test_verified_state_needs_valid_evidence(self):
        doc = fixture()
        doc["captures"][0]["session"]["evidence_ids"] = ["absent"]
        self.assertEqual(audit_inventory(doc)["status"], "invalid")

    def test_malformed_json_objects_and_enum_types_fail_closed(self):
        from cavlab.capture_inventory import load_inventory
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "duplicate.json"
            path.write_text("{\"schema_version\":1,\"schema_version\":1}", encoding="utf-8")
            with self.assertRaises(InventoryError):
                load_inventory(path)
        doc = fixture()
        doc["captures"][0]["partition"] = []
        self.assertEqual(audit_inventory(doc)["status"], "invalid")
        doc = fixture()
        doc["captures"][0]["session"]["status"] = []
        self.assertEqual(audit_inventory(doc)["status"], "invalid")

    def test_pinned_metadata_reader_preserves_duplicate_values_as_pairs(self):
        raw = b'{"record":{"interval":1,"interval":2,},}'
        digest = hashlib.sha256(raw).hexdigest()
        result = _parse_pinned_pair_json(raw, digest, 2, 1)
        self.assertEqual(result["duplicate_key_count"], 1)
        preserved = result["document"][0][1]
        self.assertEqual(preserved, (("interval", 1), ("interval", 2)))

    def test_pinned_repair_handles_trailing_commas_without_touching_strings(self):
        raw = b'{"text":"comma, } inside string","rows":[1,2,],}'
        pin = hashlib.sha256(raw).hexdigest()
        with self.assertRaises(InventoryError):
            parse_reviewed_json(raw)
        with self.assertRaises(InventoryError):
            parse_reviewed_json(b'{"value": NaN}')
        with self.assertRaises(InventoryError):
            parse_reviewed_json(raw, allow_repair=True, expected_sha256="0" * 64, expected_commas=2)
        result = parse_reviewed_json(raw, allow_repair=True, expected_sha256=pin, expected_commas=2, expected_records=2)
        self.assertEqual(result["document"]["text"], "comma, } inside string")
        self.assertEqual(len(result["removed_comma_offsets"]), 2)
        self.assertNotEqual(result["source_sha256"], result["normalized_sha256"])


if __name__ == "__main__":
    unittest.main()
