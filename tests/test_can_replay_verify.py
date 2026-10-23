"""Reject internally inconsistent replay evidence even after hashes are rebuilt."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from cavlab.can_replay_verify import verify_artifacts
from cavlab.can_supervision import SupervisorConfig
from cavlab.can_supervised_replay import source_hashes


def json_bytes(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode() + b"\n"


class ReplayArtifactVerificationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name) / "run"
        self.directory.mkdir()
        self.run_id = "verifier-fixture"
        self.hashes = source_hashes()
        self.event = dict(
            type="window_outcome", evidence_sequence=1, run_id=self.run_id,
            window_id=1, capture_id="capture", source_sha256="a" * 64,
            epoch=0, first_row=0, after_last_row=64, ready_at=10.0,
            dispatch_at=10.01, terminal_at=10.02, received_at=10.02,
            generation=1, request_id=1, category="timely_finite",
            reason="score_received", score=0.75, model_alarm=True,
            worker_elapsed_s=0.001, queue_wait_s=0.01,
            result_age_s=0.02, worker_round_trip_s=0.01,
            post_score_attack_label=True,
        )
        self.report = dict(
            capture="capture", source_sha256="a" * 64, available_rows=64,
            selected_rows=64, consumed_rows=64, unread_rows=0,
            accepted_rows=64, rejected_rows=0, generated_windows=1,
            outcomes={"timely_finite": 1}, reasons={"score_received": 1},
            finite_model_confusion=dict(tp=1, fp=0, tn=0, fn=0),
            generated_positive_windows=1, positive_windows_without_finite_result=0,
            unconditional_attack_window_recall=1.0,
            delivery_deadline_attack_window_recall=1.0,
            unique_finite_frames=64, unique_timely_frames=64,
            unique_acknowledged_finite_frames=64,
            accepted_frames_outside_generated_windows=0, source_resets={},
        )
        self.summary = dict(
            schema_version=2, kind="supervised_passive_recorded_replay",
            run_id=self.run_id, status="completed", failure=None,
            threshold=0.5, decision="score > threshold", captures=[self.report],
            counts=dict(generated=1, terminal=1, pending=0, active=0,
                        timely_finite=1, delayed_finite=0, discarded=0, unavailable=0),
            evidence=dict(produced=1, acknowledged=1, undelivered=0,
                          terminal_records_not_emitted=0,
                          terminal_records_unacknowledged=0,
                          lifecycle_records_not_emitted=0),
            scorer_restarts=0, scorer_exits=[dict(generation=1, exit_code=0, forced=False)],
            source_code_sha256=self.hashes,
            wall_elapsed_s=0.1, parent_clock_ages={},
            replay_pauses=dict(episodes=0, total_s=0.0), limitations=[],
        )
        self.config = dict(
            schema_version=2, run_id=self.run_id,
            settings=asdict(SupervisorConfig(threshold=0.5)),
            source_code_sha256=self.hashes,
            sources=[dict(capture="capture", sha256="a" * 64, selected_rows=64)],
            scorer=dict(kind="constant", score=0.75, threshold=0.5),
            writer_kind="normal",
        )
        self.events = [self.event]
        self.refresh()

    def refresh(self, *, event_data=None, marker_changes=None):
        directory = self.directory
        data = b"".join(json_bytes(event) for event in self.events) if event_data is None else event_data
        (directory / "events.jsonl").write_bytes(data)
        (directory / "summary.json").write_bytes(json_bytes(self.summary))
        (directory / "config.json").write_bytes(json_bytes(self.config))
        (directory / "summary.md").write_bytes(b"# Test replay\n")
        files = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                 for name in ("events.jsonl", "summary.json", "summary.md", "config.json")}
        checksums = json_bytes(dict(schema_version=1, run_id=self.run_id, files=files))
        (directory / "checksums.json").write_bytes(checksums)
        marker = dict(schema_version=1, run_id=self.run_id, writer_generation=1,
                      status=self.summary["status"], last_seq=len(self.events),
                      event_count=len(self.events), checksums_sha256=hashlib.sha256(checksums).hexdigest())
        marker.update(marker_changes or {})
        (directory / "completion.json").write_bytes(json_bytes(marker))

    def receipt(self, **updates):
        final = dict(run_id=self.run_id, operational_success=True, exit_code=0,
                     artifact_commit_acknowledged=True, writer_exit_code=0,
                     writer_forced=False, scorer_exits=self.summary["scorer_exits"])
        final.update(updates)
        path = Path(self.temporary.name) / "launcher.json"
        path.write_bytes(json_bytes(dict(exit_code=0, supervisor_final=final)))
        return path

    def test_valid_artifacts_without_launcher_leave_shutdown_unverified(self):
        verified = verify_artifacts(self.directory)
        self.assertTrue(verified["artifact_consistent"])
        self.assertIsNone(verified["operational_success"])
        self.assertEqual(verified["shutdown_verification"], "unverified_without_launcher")

    def test_valid_matching_launcher_establishes_operational_success(self):
        verified = verify_artifacts(self.directory, self.receipt())
        self.assertTrue(verified["operational_success"])
        self.assertEqual(verified["shutdown_verification"], "verified")

    def test_missing_marker_and_changed_payload_hash_are_rejected(self):
        marker = self.directory / "completion.json"
        marker.unlink()
        with self.assertRaises(FileNotFoundError):
            verify_artifacts(self.directory)
        self.refresh()
        with (self.directory / "events.jsonl").open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "hash"):
            verify_artifacts(self.directory)

    def test_partial_final_line_is_rejected_despite_recomputed_hash(self):
        self.refresh(event_data=json_bytes(self.event)[:-1])
        with self.assertRaisesRegex(ValueError, "line"):
            verify_artifacts(self.directory)

    def test_duplicate_window_is_rejected_despite_contiguous_evidence_sequences(self):
        duplicate = dict(self.event, evidence_sequence=2)
        self.events.append(duplicate)
        self.summary["evidence"].update(produced=2, acknowledged=2)
        self.refresh()
        with self.assertRaisesRegex(ValueError, "window"):
            verify_artifacts(self.directory)

    def test_global_count_mismatch_is_rejected_after_hash_refresh(self):
        self.summary["counts"]["terminal"] = 0
        self.refresh()
        with self.assertRaisesRegex(ValueError, "conservation"):
            verify_artifacts(self.directory)

    def test_finite_score_requires_boolean_alarm_matching_threshold(self):
        self.event["model_alarm"] = None
        self.refresh()
        with self.assertRaisesRegex(ValueError, "decision"):
            verify_artifacts(self.directory)

    def test_unavailable_score_can_never_be_reported_as_a_healthy_negative(self):
        self.event.update(category="unavailable", reason="hard_timeout", score=None,
                          model_alarm=False, received_at=None)
        self.refresh()
        with self.assertRaisesRegex(ValueError, "unavailable"):
            verify_artifacts(self.directory)

    def test_failed_launcher_and_writer_commit_then_hang_do_not_verify_shutdown(self):
        for change in (dict(operational_success=False, exit_code=1),
                       dict(writer_exit_code=1, writer_forced=True)):
            with self.subTest(change=change):
                verified = verify_artifacts(self.directory, self.receipt(**change))
                self.assertTrue(verified["artifact_consistent"])
                self.assertFalse(verified["operational_success"])
                self.assertEqual(verified["shutdown_verification"], "failed")

    def test_config_source_identity_and_selected_prefix_are_reconciled(self):
        for field, invalid in (("sha256", "b" * 64), ("selected_rows", 63)):
            self.config["sources"][0][field] = invalid
            self.refresh()
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_artifacts(self.directory)
            self.config["sources"][0][field] = "a" * 64 if field == "sha256" else 64

    def test_config_and_summary_source_code_maps_cannot_disagree(self):
        self.config["source_code_sha256"] = dict(self.hashes, **{"can_worker.py": "b" * 64})
        self.refresh()
        with self.assertRaises(ValueError):
            verify_artifacts(self.directory)

    def test_negative_and_boolean_source_counts_cannot_hide_behind_equal_sums(self):
        for accepted, rejected in ((-1, 65), (True, 63)):
            self.report.update(accepted_rows=accepted, rejected_rows=rejected)
            self.refresh()
            with self.subTest(accepted=accepted), self.assertRaises(ValueError):
                verify_artifacts(self.directory)

    def test_finite_clock_order_and_hard_deadline_are_enforced(self):
        for dispatched, received in ((10.03, 10.02), (10.01, 10.6)):
            self.event.update(dispatch_at=dispatched, received_at=received,
                              terminal_at=received,
                              category="timely_finite" if received == 10.02 else "delayed_finite")
            self.refresh()
            with self.subTest(dispatched=dispatched, received=received), self.assertRaises(ValueError):
                verify_artifacts(self.directory)

    def test_overflowed_json_numeric_value_is_rejected(self):
        raw = json_bytes(dict(self.event, category="delayed_finite")).replace(
            b'"received_at":10.02', b'"received_at":1e309')
        self.refresh(event_data=raw)
        with self.assertRaises(ValueError):
            verify_artifacts(self.directory)

    def test_false_recall_and_reason_counts_cannot_survive_hash_refresh(self):
        for change in (dict(unconditional_attack_window_recall=0.0),
                       dict(reasons={"queue_full": 1})):
            old = dict(self.report)
            self.report.update(change)
            self.refresh()
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify_artifacts(self.directory)
            self.report.clear()
            self.report.update(old)

    def test_failed_artifact_status_cannot_become_success_from_a_launcher_claim(self):
        self.summary.update(status="failed", failure="fixture_failure")
        self.refresh()
        self.assertFalse(verify_artifacts(self.directory, self.receipt())["operational_success"])

    def test_boolean_child_exit_codes_are_not_integer_zero(self):
        for change in (dict(writer_exit_code=False), dict(exit_code=False)):
            with self.subTest(change=change):
                self.assertFalse(verify_artifacts(self.directory, self.receipt(**change))["operational_success"])


if __name__ == "__main__":
    unittest.main()
