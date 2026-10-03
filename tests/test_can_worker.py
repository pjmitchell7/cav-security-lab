"""Protocol rejection and actual spawned-child behavior, each with finite waits."""

import hashlib
import json
import multiprocessing
from pathlib import Path
import socket
import struct
import tempfile
import time
import unittest

from cavlab.can_worker import (FrameDecoder, MAX_BODY_BYTES, ProtocolError,
                               _summary_markdown, encode_message, scorer_main, writer_main)


def message(kind, generation=0, **fields):
    return dict(version=1, type=kind, run_id="worker-test", generation=generation, **fields)


def score_request(generation=0):
    return message("SCORE", generation=generation, window_id=0, request_id=1,
                   frames=[[i * .001, 0x123, 2, [1, 2], .001, .001] for i in range(64)])


class Session:
    def __init__(self, entry, args, generation=0):
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(1)
        self.listener.settimeout(8)
        port = self.listener.getsockname()[1]
        self.generation = generation
        self.child = multiprocessing.get_context("spawn").Process(
            target=entry, args=(port, "private-token-not-artifact", generation, "worker-test", *args))
        self.child.start()
        self.connection = None
        self.pending = []
        self.decoder = FrameDecoder()
        try:
            self.connection, _ = self.listener.accept()
            self.connection.settimeout(5)
            hello = self.receive()
            if hello != message("HELLO", generation=generation, token="private-token-not-artifact"):
                raise AssertionError("Unexpected child HELLO")
        except BaseException:
            self.close()
            raise
        finally:
            self.listener.close()

    def receive(self):
        while not self.pending:
            data = self.connection.recv(4096)
            if not data:
                self.decoder.finish()
                raise EOFError("child closed")
            self.pending.extend(self.decoder.feed(data))
        return self.pending.pop(0)

    def send(self, value):
        self.connection.sendall(encode_message(value))

    def stop(self):
        if self.child.is_alive():
            self.send(message("STOP", generation=self.generation))
        self.child.join(5)
        if self.child.is_alive() or self.child.exitcode != 0:
            raise AssertionError("Child did not exit cleanly")

    def close(self):
        if self.connection is not None:
            self.connection.close()
        if self.child.is_alive():
            self.child.terminate()
        self.child.join(3)
        if self.child.is_alive():
            self.child.kill()
            self.child.join(3)
        self.listener.close()
        if self.child.is_alive():
            raise AssertionError("Fixture cleanup did not reap child")
        self.child.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class FramingTests(unittest.TestCase):
    def test_fragmentation_coalescing_and_partial_prefix(self):
        first, second = message("STOP"), message("ACK", last_seq=5)
        wire = encode_message(first) + encode_message(second)
        decoder = FrameDecoder()
        self.assertEqual(decoder.feed(wire[:4]), [])
        self.assertGreater(decoder.pending_bytes, 0)
        result = []
        for byte in wire[4:]:
            result.extend(decoder.feed(bytes([byte])))
        self.assertEqual(result, [first, second])
        self.assertEqual(decoder.pending_bytes, 0)
        decoder.finish()

    def test_bad_prefix_fails_closed_without_retaining_body(self):
        for length in (0, MAX_BODY_BYTES + 1, 2**32 - 1):
            decoder = FrameDecoder()
            with self.assertRaises(ProtocolError):
                decoder.feed(struct.pack("!I", length) + b"x" * 10)
            self.assertEqual(decoder.pending_bytes, 0)
            with self.assertRaises(ProtocolError):
                decoder.feed(encode_message(message("STOP")))

    def test_duplicate_nonfinite_invalid_utf8_and_nested_keys(self):
        bodies = [b'{"version":1,"version":1}', b'{"score":NaN}', b'{"score":1e999}', b'\xff',
                  b'{"event":{"a":1,"a":2}}', b'[]']
        bodies.append(json.dumps(message("STOP")).encode("utf-16"))
        for body in bodies:
            with self.subTest(body=body):
                with self.assertRaises(ProtocolError):
                    FrameDecoder().feed(struct.pack("!I", len(body)) + body)

    def test_exact_fields_types_and_oversized_decoded_shape(self):
        bad = [message("STOP", unexpected=True), message("ACK", last_seq=True),
               message("ERROR", window_id=0, request_id=1, reason=[]),
               message("RESULT", window_id=0, request_id=1, score=float("inf"), compute_s=0),
               message("RESULT", window_id=0, request_id=1, score=True, compute_s=0),
               message("READY", threshold=.5, vocabulary=[2, 1], bundle_manifest_sha256=None),
               message("RECORD", seq=1, event={"token": "secret"}),
               message("RECORD", seq=1, event={"text": "x" * 4097}),
               message("RECORD", seq=1, event={"array": [0] * 4097}),
               message("STOP", generation=True)]
        deep = {}
        for _ in range(15):
            deep = {"nested": deep}
        bad.append(message("RECORD", seq=1, event=deep))
        for item in bad:
            with self.subTest(item_type=item["type"]):
                with self.assertRaises(ProtocolError):
                    encode_message(item)

    def test_window_schema_rejects_bad_rows(self):
        for field, value in ((0, float("nan")), (1, True), (2, 9), (3, [256, 0]),
                             (4, -.1), (5, True)):
            item = score_request()
            item["frames"][30][field] = value
            with self.subTest(field=field):
                with self.assertRaises(ProtocolError):
                    encode_message(item)
        item = score_request()
        item["frames"][30][0] = -.1
        with self.assertRaises(ProtocolError):
            encode_message(item)

    def test_incomplete_eof_rejected(self):
        for length in (1, 4, 12):
            decoder = FrameDecoder()
            decoder.feed(encode_message(message("STOP"))[:length])
            with self.assertRaises(ProtocolError):
                decoder.finish()

    def test_ready_requires_exact_bundle_manifest_identity(self):
        ready = message("READY", threshold=.5, vocabulary=None, bundle_manifest_sha256="a" * 64)
        self.assertEqual(FrameDecoder().feed(encode_message(ready)), [ready])
        for value in (True, "A" * 64, "z" * 64, "a" * 63):
            ready["bundle_manifest_sha256"] = value
            with self.subTest(value=value), self.assertRaises(ProtocolError):
                encode_message(ready)
        del ready["bundle_manifest_sha256"]
        with self.assertRaises(ProtocolError):
            encode_message(ready)

    def test_markdown_makes_lost_scoring_and_positive_denominator_visible(self):
        summary = dict(status="completed", counts=dict(generated=4, terminal=4, timely_finite=1,
                       delayed_finite=1, discarded=1, unavailable=1), captures=[dict(
                       capture="fixture", selected_rows=160, consumed_rows=160, unread_rows=0,
                       rejected_rows=0, generated_windows=4,
                       outcomes=dict(timely_finite=1, delayed_finite=1, discarded=1, unavailable=1),
                       generated_positive_windows=4, positive_windows_without_finite_result=2,
                       finite_model_confusion=dict(tp=1, fp=0, tn=0, fn=1),
                       positive_windows_with_finite_alarm=1, positive_windows_with_delivered_alarm=1,
                       unconditional_attack_window_recall=.25, delivery_deadline_attack_window_recall=.25,
                       unique_finite_frames=96, unique_timely_frames=64,
                       unique_acknowledged_finite_frames=96, accepted_frames_outside_generated_windows=0)],
                       replay_pauses=dict(episodes=2, total_s=.2),
                       parent_clock_ages=dict(result_age=dict(count=2, max_s=.1, mean_s=.06)))
        text = _summary_markdown(summary).decode()
        for phrase in ("does not establish full scoring coverage", "Discarded", "Unavailable",
                       "Generated positives", "Positive windows without finite result",
                       "Unique ACKed finite frames", "Replay pauses: 2", "Maximum seconds"):
            self.assertIn(phrase, text)
        self.assertIn("| 4 | 4 | 1 | 1 | 1 | 1 |", text)


class SpawnedWorkerTests(unittest.TestCase):
    def test_payload_scorer_then_clean_stop(self):
        with Session(scorer_main, ({"kind": "payload_sum", "threshold": 100},)) as child:
            ready = child.receive()
            self.assertEqual(ready, message("READY", threshold=100., vocabulary=None, bundle_manifest_sha256=None))
            child.send(score_request())
            result = child.receive()
            self.assertEqual(result["type"], "RESULT")
            self.assertEqual(result["score"], 192)
            self.assertEqual((result["window_id"], result["request_id"]), (0, 1))
            self.assertGreaterEqual(result["compute_s"], 0)
            child.stop()

    def test_callback_and_invalid_scores_are_safe_terminal_errors(self):
        for kind, reason in (("raise", "scorer_exception"), ("invalid", "invalid_score")):
            with self.subTest(kind=kind), Session(scorer_main, ({"kind": kind},)) as child:
                child.receive()
                child.send(score_request())
                self.assertEqual(child.receive(), message("ERROR", window_id=0, request_id=1, reason=reason))
                self.assertTrue(child.child.is_alive())
                child.stop()

    def test_real_callback_hang_requires_parent_termination(self):
        with Session(scorer_main, ({"kind": "hang"},), generation=1) as child:
            child.receive()
            child.send(score_request(generation=1))
            child.connection.settimeout(.1)
            with self.assertRaises(socket.timeout):
                child.receive()
            self.assertTrue(child.child.is_alive())

    def test_startup_error_reveals_no_exception_text(self):
        with Session(scorer_main, ({"kind": "missing-secret-path"},)) as child:
            self.assertEqual(child.receive(), message("STARTUP_ERROR", reason="configuration_error"))
            child.child.join(5)
            self.assertEqual(child.child.exitcode, 0)

    def test_idle_writer_acknowledges_complete_flushed_line_and_commits(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "run"
            with Session(writer_main, (str(output), {})) as child:
                self.assertEqual(child.receive(), message("READY", last_seq=0))
                time.sleep(.05)
                event = {"sequence": 1, "type": "window", "score": .7}
                child.send(message("RECORD", seq=1, event=event))
                self.assertEqual(child.receive(), message("ACK", last_seq=1))
                expected = json.dumps(event, separators=(",", ":")).encode() + b"\n"
                self.assertEqual((output / "events.jsonl").read_bytes(), expected)
                child.send(message("FINAL", last_seq=1, summary={"status": "completed", "scored": 1}, config={"fixture": True}))
                self.assertEqual(child.receive(), message("FINAL_ACK", last_seq=1))
                child.child.join(5)
                self.assertEqual(child.child.exitcode, 0)
            checksums_bytes = (output / "checksums.json").read_bytes()
            checksums = json.loads(checksums_bytes)
            completion = json.loads((output / "completion.json").read_bytes())
            self.assertEqual(completion["last_seq"], 1)
            self.assertEqual(completion["checksums_sha256"], hashlib.sha256(checksums_bytes).hexdigest())
            for name, digest in checksums["files"].items():
                self.assertEqual(hashlib.sha256((output / name).read_bytes()).hexdigest(), digest)
            for path in output.iterdir():
                self.assertNotIn(b"private-token", path.read_bytes())

    def test_duplicate_ack_and_artifact_commit_before_hang(self):
        with tempfile.TemporaryDirectory() as folder:
            with Session(writer_main, (str(Path(folder) / "duplicate"), {"kind": "ack_duplicate"})) as child:
                child.receive()
                child.send(message("RECORD", seq=1, event={"sequence": 1}))
                self.assertEqual(child.receive(), message("ACK", last_seq=1))
                self.assertEqual(child.receive(), message("ACK", last_seq=1))
                child.stop()
            output = Path(folder) / "committed"
            with Session(writer_main, (str(output), {"kind": "commit_then_hang"})) as child:
                child.receive()
                child.send(message("FINAL", last_seq=0, summary={"status": "completed"}, config={}))
                self.assertEqual(child.receive(), message("FINAL_ACK", last_seq=0))
                self.assertTrue((output / "completion.json").exists())
                child.child.join(.1)
                self.assertTrue(child.child.is_alive())

    def test_writer_ack_fault_variants_and_blocking_fixture(self):
        with tempfile.TemporaryDirectory() as folder:
            for kind, seq, generation in (("ack_excess", 2, 0), ("ack_wrong_generation", 1, 1)):
                with self.subTest(kind=kind), Session(writer_main, (str(Path(folder) / kind), {"kind": kind})) as child:
                    child.receive()
                    child.send(message("RECORD", seq=1, event={"sequence": 1}))
                    self.assertEqual(child.receive(), message("ACK", generation=generation, last_seq=seq))
                    child.stop()
            with Session(writer_main, (str(Path(folder) / "regress"), {"kind": "ack_regress"})) as child:
                child.receive()
                for seq, ack in ((1, 1), (2, 0)):
                    child.send(message("RECORD", seq=seq, event={"sequence": seq}))
                    self.assertEqual(child.receive(), message("ACK", last_seq=ack))
                child.stop()
            with Session(writer_main, (str(Path(folder) / "hang"), {"kind": "hang"})) as child:
                child.receive()
                child.send(message("RECORD", seq=1, event={"sequence": 1}))
                child.connection.settimeout(.1)
                with self.assertRaises(socket.timeout):
                    child.receive()
                self.assertTrue(child.child.is_alive())

    def test_partial_frame_disconnect_and_malformed_scorer(self):
        for kind in ("midframe_disconnect", "malformed"):
            with self.subTest(kind=kind), Session(scorer_main, ({"kind": kind},)) as child:
                child.receive()
                child.send(score_request())
                with self.assertRaises(ProtocolError):
                    child.receive()
                child.child.join(5)
                self.assertEqual(child.child.exitcode, 0)

    def test_writer_existing_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "preserved.txt"
            path.write_text("preserve", encoding="utf-8")
            with Session(writer_main, (folder, {})) as child:
                self.assertEqual(child.receive(), message("STARTUP_ERROR", reason="storage_error"))
                child.child.join(5)
                self.assertEqual(child.child.exitcode, 0)
            self.assertEqual(path.read_text(encoding="utf-8"), "preserve")

    def test_scorer_startup_hang_after_hello_is_reapable(self):
        with Session(scorer_main, ({"kind": "startup_hang"},)) as child:
            child.connection.settimeout(.1)
            with self.assertRaises(socket.timeout):
                child.receive()
            self.assertTrue(child.child.is_alive())

    def test_capture_summaries_reconstructed_after_bounded_records(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "summary"
            with Session(writer_main, (str(output), {})) as child:
                child.receive()
                for seq, name in enumerate(("normal", "attack"), 1):
                    event = dict(type="capture_summary", capture_id=name,
                                 report=dict(capture=name, consumed_rows=64, generated_windows=1))
                    child.send(message("RECORD", seq=seq, event=event))
                    self.assertEqual(child.receive(), message("ACK", last_seq=seq))
                child.send(message("FINAL", last_seq=2, summary=dict(status="completed",
                                   capture_summaries_in_events=True, capture_count=2), config={}))
                self.assertEqual(child.receive(), message("FINAL_ACK", last_seq=2))
                child.child.join(5)
                self.assertEqual(child.child.exitcode, 0)
            summary = json.loads((output / "summary.json").read_bytes())
            self.assertEqual([capture["capture"] for capture in summary["captures"]], ["normal", "attack"])


if __name__ == "__main__":
    unittest.main()
