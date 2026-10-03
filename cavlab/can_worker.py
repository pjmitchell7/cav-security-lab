"""Bounded JSON transport and spawned children for passive recorded replay.

Children may block on their private socket or callback. The parent owns deadlines
and termination. Importing this module does not load a model or a numerical runtime.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import socket
import struct
import time


PROTOCOL_VERSION = 1
MAX_BODY_BYTES = 65_536
MAX_FEED_BYTES = 65_536
MAX_EVENT_BYTES = 60_000
MAX_CAPTURE_SUMMARY_BYTES = 4096
MAX_JSON_NODES = 16_384
MAX_JSON_DEPTH = 12
MAX_STRING_CHARS = 4096
MAX_OUTPUT_BYTES = 256 * 1024 * 1024
COMMON_FIELDS = {"version", "type", "run_id", "generation"}
ERROR_REASONS = {"scorer_exception", "invalid_score"}
STARTUP_REASONS = {"artifact_error", "configuration_error", "import_error",
                   "startup_error", "storage_error"}


class ProtocolError(ValueError):
    """Malformed, unsupported, or unbounded private protocol data."""


def _integer(value, minimum=0, maximum=2**63 - 1):
    return type(value) is int and minimum <= value <= maximum


def _number(value, minimum=None):
    return (type(value) in (int, float) and math.isfinite(value)
            and (minimum is None or value >= minimum))


def _string(value, maximum=128):
    return type(value) is str and 0 < len(value) <= maximum


def _bounded_json(value):
    """Check decoded shape as well as byte limits; reject exotic Python values."""
    stack = [(value, 0)]
    count = 0
    while stack:
        item, depth = stack.pop()
        count += 1
        if count > MAX_JSON_NODES or depth > MAX_JSON_DEPTH:
            raise ProtocolError("json_shape_limit")
        if item is None or type(item) is bool:
            continue
        if type(item) is int:
            if not -(2**63) <= item <= 2**63 - 1:
                raise ProtocolError("integer_limit")
        elif type(item) is float:
            if not math.isfinite(item):
                raise ProtocolError("nonfinite_number")
        elif type(item) is str:
            if len(item) > MAX_STRING_CHARS:
                raise ProtocolError("string_limit")
        elif type(item) is list:
            if len(item) > 4096:
                raise ProtocolError("array_limit")
            stack.extend((child, depth + 1) for child in item)
        elif type(item) is dict:
            if len(item) > 256:
                raise ProtocolError("object_limit")
            if any(type(key) is not str or not 0 < len(key) <= 128 for key in item):
                raise ProtocolError("object_key_limit")
            stack.extend((child, depth + 1) for child in item.values())
        else:
            raise ProtocolError("unsupported_json_type")


def _no_token_keys(value):
    stack = [value]
    while stack:
        item = stack.pop()
        if type(item) is dict:
            if any(key.lower() in {"token", "authentication_token"} for key in item):
                raise ProtocolError("secret_field_in_artifact")
            stack.extend(item.values())
        elif type(item) is list:
            stack.extend(item)


def _fields(message, extra):
    if set(message) != COMMON_FIELDS | set(extra):
        raise ProtocolError("unexpected_message_fields")


def _frames(frames):
    if type(frames) is not list or len(frames) != 64:
        raise ProtocolError("invalid_window_shape")
    previous = None
    for row in frames:
        if type(row) is not list or len(row) != 6:
            raise ProtocolError("invalid_frame_shape")
        timestamp, can_id, dlc, payload, dt_bus, dt_id = row
        if (not _number(timestamp) or not _integer(can_id, 0, 0x1FFFFFFF)
                or not _integer(dlc, 0, 8) or type(payload) is not list
                or len(payload) != dlc or any(not _integer(byte, 0, 255) for byte in payload)
                or not _number(dt_bus, 0) or not _number(dt_id, 0)
                or (previous is not None and timestamp < previous)):
            raise ProtocolError("invalid_frame_values")
        previous = timestamp


def validate_message(message):
    """Validate each public message with exact field sets and primitive types."""
    _bounded_json(message)
    if type(message) is not dict:
        raise ProtocolError("expected_message_object")
    if (type(message.get("version")) is not int or message["version"] != PROTOCOL_VERSION
            or not _string(message.get("run_id"))
            or not _integer(message.get("generation"), 0, 1_000_000)
            or not _string(message.get("type"), 32)):
        raise ProtocolError("invalid_message_envelope")
    kind = message["type"]
    if kind == "HELLO":
        _fields(message, {"token"})
        if not _string(message["token"], 256):
            raise ProtocolError("invalid_authentication_shape")
    elif kind == "READY":
        if set(message) == COMMON_FIELDS | {"last_seq"}:
            if message["last_seq"] != 0 or type(message["last_seq"]) is not int:
                raise ProtocolError("invalid_writer_readiness")
        else:
            _fields(message, {"threshold", "vocabulary", "bundle_manifest_sha256"})
            vocabulary = message["vocabulary"]
            bundle_hash = message["bundle_manifest_sha256"]
            if (bundle_hash is not None and (type(bundle_hash) is not str or len(bundle_hash) != 64
                    or any(char not in "0123456789abcdef" for char in bundle_hash))):
                raise ProtocolError("invalid_bundle_identity")
            if not _number(message["threshold"], 0):
                raise ProtocolError("invalid_threshold")
            if vocabulary is not None:
                if (type(vocabulary) is not list or len(vocabulary) > 4096
                        or any(not _integer(value, 0, 0x1FFFFFFF) for value in vocabulary)
                        or any(a >= b for a, b in zip(vocabulary, vocabulary[1:]))):
                    raise ProtocolError("invalid_vocabulary")
    elif kind in {"SCORE", "RESULT", "ERROR"}:
        extras = {"window_id", "request_id"}
        extras |= {"frames"} if kind == "SCORE" else ({"score", "compute_s"} if kind == "RESULT" else {"reason"})
        _fields(message, extras)
        if not _integer(message["window_id"]) or not _integer(message["request_id"]):
            raise ProtocolError("invalid_request_identity")
        if kind == "SCORE":
            _frames(message["frames"])
        elif kind == "RESULT":
            if not _number(message["score"], 0) or not _number(message["compute_s"], 0):
                raise ProtocolError("invalid_score_result")
        elif type(message["reason"]) is not str or message["reason"] not in ERROR_REASONS:
            raise ProtocolError("invalid_error_reason")
    elif kind == "STARTUP_ERROR":
        _fields(message, {"reason"})
        if type(message["reason"]) is not str or message["reason"] not in STARTUP_REASONS:
            raise ProtocolError("invalid_startup_reason")
    elif kind == "STOP":
        _fields(message, set())
    elif kind == "RECORD":
        _fields(message, {"seq", "event"})
        if not _integer(message["seq"], 1) or type(message["event"]) is not dict:
            raise ProtocolError("invalid_record")
        _no_token_keys(message["event"])
        if len(_json_bytes(message["event"])) > MAX_EVENT_BYTES:
            raise ProtocolError("event_size_limit")
    elif kind in {"ACK", "FINAL_ACK"}:
        _fields(message, {"last_seq"})
        if not _integer(message["last_seq"]):
            raise ProtocolError("invalid_ack")
    elif kind == "FINAL":
        _fields(message, {"last_seq", "summary", "config"})
        if (not _integer(message["last_seq"]) or type(message["summary"]) is not dict
                or type(message["config"]) is not dict):
            raise ProtocolError("invalid_finalization")
        _no_token_keys(message["summary"])
        _no_token_keys(message["config"])
    else:
        raise ProtocolError("unsupported_message_type")
    return message


def _json_bytes(value):
    try:
        return json.dumps(value, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ProtocolError("invalid_json_value") from exc


def encode_message(message):
    validate_message(message)
    body = _json_bytes(message)
    if not 0 < len(body) <= MAX_BODY_BYTES:
        raise ProtocolError("message_size_limit")
    return struct.pack("!I", len(body)) + body


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ProtocolError("duplicate_json_key")
        result[key] = value
    return result


def _constant(value):
    raise ProtocolError("nonfinite_json_constant")


class FrameDecoder:
    """Incremental decoder; retained partial-frame bytes never exceed the limit."""

    def __init__(self):
        self._buffer = bytearray()
        self._expected = None
        self._failed = False

    @property
    def pending_bytes(self):
        return len(self._buffer) + (4 if self._expected is not None else 0)

    def feed(self, data):
        if self._failed:
            raise ProtocolError("decoder_failed")
        if type(data) is not bytes:
            raise ProtocolError("expected_bytes")
        if len(data) > MAX_FEED_BYTES:
            raise ProtocolError("receive_chunk_limit")
        result = []
        cursor = 0
        try:
            while cursor < len(data):
                target = 4 if self._expected is None else self._expected
                take = min(target - len(self._buffer), len(data) - cursor)
                self._buffer.extend(data[cursor:cursor + take])
                cursor += take
                if len(self._buffer) != target:
                    continue
                if self._expected is None:
                    self._expected = struct.unpack("!I", self._buffer)[0]
                    self._buffer.clear()
                    if not 0 < self._expected <= MAX_BODY_BYTES:
                        raise ProtocolError("message_size_limit")
                else:
                    try:
                        message = json.loads(bytes(self._buffer).decode("utf-8"), object_pairs_hook=_pairs,
                                             parse_constant=_constant)
                    except (ValueError, UnicodeError, RecursionError) as exc:
                        raise ProtocolError("invalid_json_body") from exc
                    result.append(validate_message(message))
                    self._buffer.clear()
                    self._expected = None
            return result
        except ProtocolError:
            self._failed = True
            self._buffer.clear()
            self._expected = None
            raise

    def finish(self):
        if self._failed or self._expected is not None or self._buffer:
            raise ProtocolError("incomplete_protocol_frame")


def _envelope(kind, generation, run_id, **fields):
    return dict(version=PROTOCOL_VERSION, type=kind, run_id=run_id,
                generation=generation, **fields)


def _receive(connection, decoder):
    while True:
        data = connection.recv(4096)
        if not data:
            decoder.finish()
            return
        for message in decoder.feed(data):
            yield message


def _send(connection, message):
    connection.sendall(encode_message(message))


def _connect(port, token, generation, run_id):
    if not _integer(port, 1, 65535):
        raise ProtocolError("invalid_loopback_port")
    connection = socket.create_connection(("127.0.0.1", port), timeout=10)
    connection.settimeout(None)
    _send(connection, _envelope("HELLO", generation, run_id, token=token))
    return connection


def _check_parent(message, generation, run_id, types):
    if (message["run_id"] != run_id or message["generation"] != generation
            or message["type"] not in types):
        raise ProtocolError("unexpected_parent_message")


def _hang():
    while True:
        time.sleep(3600)


def _await_stop(connection, generation, run_id):
    for message in _receive(connection, FrameDecoder()):
        _check_parent(message, generation, run_id, {"STOP"})
        return


def _scorer(spec):
    if type(spec) is not dict:
        raise ValueError("invalid scorer specification")
    kind = spec.get("kind", "constant")
    if kind == "bundle":
        from .can_bundle import BundleScorer
        from .can_monitor import ObservedFrame
        scorer = BundleScorer(spec["bundle"], threads=spec.get("threads", 2))
        vocabulary = [int(value) for value in scorer.vocabulary]
        if len(vocabulary) > 4096:
            raise ValueError("vocabulary exceeds supervision bound")
        def score(frames):
            window = tuple(ObservedFrame(row[0], row[1], row[2], tuple(row[3]), row[4], row[5]) for row in frames)
            return scorer(window)
        return score, scorer.threshold, vocabulary, scorer.manifest_sha256
    if kind not in {"constant", "payload_sum", "hang", "sleep", "raise", "invalid",
                    "startup_hang", "malformed", "midframe_disconnect"}:
        raise ValueError("unsupported scorer specification")
    threshold = spec.get("threshold", 0.5)
    if not _number(threshold, 0):
        raise ValueError("invalid fixture threshold")
    if kind == "payload_sum":
        return lambda frames: float(sum(sum(row[3]) for row in frames)), float(threshold), None, None
    return lambda frames: spec.get("score", 0.0), float(threshold), None, None


def scorer_main(port, token, generation, run_id, spec):
    """Spawn entrypoint. A callback fault emits one terminal error then exits."""
    with _connect(port, token, generation, run_id) as connection:
        kind = spec.get("kind", "constant") if type(spec) is dict else None
        if kind == "startup_hang":
            _hang()
        try:
            score, threshold, vocabulary, bundle_manifest_sha256 = _scorer(spec)
        except ImportError:
            _send(connection, _envelope("STARTUP_ERROR", generation, run_id, reason="import_error"))
            return
        except (ValueError, KeyError, TypeError, OSError):
            reason = "artifact_error" if kind == "bundle" else "configuration_error"
            _send(connection, _envelope("STARTUP_ERROR", generation, run_id, reason=reason))
            return
        except Exception:
            _send(connection, _envelope("STARTUP_ERROR", generation, run_id, reason="startup_error"))
            return
        _send(connection, _envelope("READY", generation, run_id, threshold=threshold, vocabulary=vocabulary,
                                    bundle_manifest_sha256=bundle_manifest_sha256))
        for message in _receive(connection, FrameDecoder()):
            _check_parent(message, generation, run_id, {"SCORE", "STOP"})
            if message["type"] == "STOP":
                return
            identity = {name: message[name] for name in ("window_id", "request_id")}
            if kind == "hang" and (generation == 1 or spec.get("all_generations", False)):
                _hang()
            if kind == "midframe_disconnect":
                wire = encode_message(_envelope("RESULT", generation, run_id, **identity, score=0.0, compute_s=0.0))
                connection.sendall(wire[:len(wire) // 2])
                return
            if kind == "malformed":
                body = b'{"not_a_message":true}'
                connection.sendall(struct.pack("!I", len(body)) + body)
                return
            started = time.perf_counter()
            try:
                if kind == "sleep":
                    delay = spec.get("sleep_s", 0.05)
                    if not _number(delay, 0) or delay > 3600:
                        raise ValueError("invalid sleep")
                    time.sleep(delay)
                if kind == "raise":
                    raise RuntimeError("fixture callback")
                value = float("nan") if kind == "invalid" else score(message["frames"])
            except Exception:
                _send(connection, _envelope("ERROR", generation, run_id, **identity, reason="scorer_exception"))
                _await_stop(connection, generation, run_id)
                return
            compute_s = time.perf_counter() - started
            if not _number(value, 0):
                _send(connection, _envelope("ERROR", generation, run_id, **identity, reason="invalid_score"))
                _await_stop(connection, generation, run_id)
                return
            _send(connection, _envelope("RESULT", generation, run_id, **identity,
                                        score=float(value), compute_s=compute_s))


def _digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65_536), b""):
            digest.update(block)
    return digest.hexdigest()


def _summary_markdown(summary):
    def text(value):
        if value is None:
            return "n/a"
        if type(value) is float:
            return f"{value:.6g}"
        return str(value).replace("\n", " ").replace("\r", " ").replace("|", "\\|").replace("<", "&lt;").replace(">", "&gt;")
    def table(headers, rows):
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join("---" for _ in headers) + " |")
        for row in rows:
            lines.append("| " + " | ".join(text(value) for value in row) + " |")
        lines.append("")
    lines = ["# Supervised recorded CAN replay", "",
             "This report covers offline processing and evidence delivery.", "",
             "Processing completion does not establish full scoring coverage. Artifact consistency and child shutdown are verified separately; shutdown requires the launcher receipt.", ""]
    for key in ("run_id", "status", "failure", "wall_elapsed_s", "threshold", "decision", "scorer_restarts"):
        if key in summary:
            lines.append(f"- {key}: {text(summary[key])}")
    lines.append("")
    counts = summary.get("counts")
    if type(counts) is dict:
        lines.extend(["## Window outcomes", ""])
        table(["Generated", "Terminal", "Timely finite", "Delayed finite", "Discarded", "Unavailable"],
              [[counts.get(key, 0) for key in ("generated", "terminal", "timely_finite", "delayed_finite", "discarded", "unavailable")]])
        lines.extend(["Discarded work was never dispatched. Unavailable work was dispatched without a usable score. Neither category supplies a negative model decision.", ""])
    captures = summary.get("captures", [])
    if type(captures) is list and captures:
        lines.extend(["## Source rows and scoring coverage", ""])
        table(["Capture", "Selected rows", "Consumed", "Unread", "Rejected", "Generated windows"],
              [[capture.get(key) for key in ("capture", "selected_rows", "consumed_rows", "unread_rows", "rejected_rows", "generated_windows")]
               for capture in captures])
        table(["Capture", "Timely finite", "Delayed finite", "Discarded", "Unavailable"],
              [[capture.get("capture"), *[capture.get("outcomes", {}).get(key, 0) for key in
                ("timely_finite", "delayed_finite", "discarded", "unavailable")]] for capture in captures])
        table(["Capture", "Unique finite frames", "Unique timely frames", "Unique ACKed finite frames", "Accepted outside windows"],
              [[capture.get(key) for key in ("capture", "unique_finite_frames", "unique_timely_frames", "unique_acknowledged_finite_frames", "accepted_frames_outside_generated_windows")]
               for capture in captures])
        lines.extend(["Coverage counts are unions of original source rows; overlapping windows do not double-count frames. ACKed unavailable or discarded records establish delivered evidence, not finite scoring coverage.", "",
                      "## Positive exposure and model decisions", "",
                      "The denominator is every generated positive window, including lost scoring opportunities. Model confusion counts apply only to finite results. These selected prefixes are not a detection benchmark.", ""])
        table(["Capture", "Generated positives", "TP", "FP", "TN", "FN", "Positive windows without finite result"],
              [[capture.get("capture"), capture.get("generated_positive_windows"),
                *[capture.get("finite_model_confusion", {}).get(key, 0) for key in ("tp", "fp", "tn", "fn")],
                capture.get("positive_windows_without_finite_result")] for capture in captures])
        table(["Capture", "Positive finite alarms", "Positive delivered alarms", "Unconditional recall", "Delivery deadline recall"],
              [[capture.get(key) for key in ("capture", "positive_windows_with_finite_alarm", "positive_windows_with_delivered_alarm", "unconditional_attack_window_recall", "delivery_deadline_attack_window_recall")]
               for capture in captures])
    evidence = summary.get("evidence")
    if type(evidence) is dict:
        lines.extend(["## Evidence delivery", ""])
        for key, value in sorted(evidence.items()):
            lines.append(f"- {text(key)}: {text(value)}")
        lines.append("")
    pauses = summary.get("replay_pauses")
    if type(pauses) is dict:
        lines.extend(["## Pauses and parent clocks", "",
                      f"Replay pauses: {text(pauses.get('episodes'))} episodes, {text(pauses.get('total_s'))} seconds total.", ""])
    ages = summary.get("parent_clock_ages")
    if type(ages) is dict:
        table(["Age", "Samples", "Maximum seconds", "Mean seconds"],
              [[key, value.get("count"), value.get("max_s"), value.get("mean_s")] for key, value in sorted(ages.items())])
        lines.extend(["These clocks measure parent queue wait, worker round trip, readiness-to-result age, or readiness-to-flush-ACK age as named. They do not measure end-to-end vehicle latency. ACK distributions use approximate fixed bins; maxima and counts are recorded directly.", ""])
    limitations = summary.get("limitations", [])
    if type(limitations) is list and limitations:
        lines.extend(["## Limits", ""])
        lines.extend("- " + text(value) for value in limitations)
        lines.append("")
    return ("\n".join(lines) + "\n").encode("utf-8")


def writer_main(port, token, generation, run_id, output, spec):
    """Write sequential evidence. A writer fault leaves a fresh partial directory."""
    with _connect(port, token, generation, run_id) as connection:
        kind = spec.get("kind", "normal") if type(spec) is dict else None
        if kind == "startup_hang":
            _hang()
        allowed = {"normal", "hang", "startup_hang", "midframe_disconnect", "commit_then_hang",
                   "ack_duplicate", "ack_regress", "ack_excess", "ack_wrong_generation"}
        try:
            if kind not in allowed:
                raise ValueError("invalid writer specification")
            budget = spec.get("output_budget_bytes", spec.get("max_output_bytes", MAX_OUTPUT_BYTES))
            if not _integer(budget, 1024, MAX_OUTPUT_BYTES):
                raise ValueError("invalid output budget")
            directory = Path(output)
            directory.mkdir(parents=True, exist_ok=False)
            events = (directory / "events.jsonl").open("xb")
        except (ValueError, TypeError):
            _send(connection, _envelope("STARTUP_ERROR", generation, run_id, reason="configuration_error"))
            return
        except OSError:
            _send(connection, _envelope("STARTUP_ERROR", generation, run_id, reason="storage_error"))
            return
        total_bytes = 0
        last_seq = 0
        capture_reports = {}
        _send(connection, _envelope("READY", generation, run_id, last_seq=0))
        with events:
            for message in _receive(connection, FrameDecoder()):
                _check_parent(message, generation, run_id, {"RECORD", "FINAL", "STOP"})
                if message["type"] == "STOP":
                    return
                if message["type"] == "RECORD":
                    if message["seq"] != last_seq + 1:
                        raise ProtocolError("noncontiguous_evidence_sequence")
                    if kind == "hang":
                        _hang()
                    if kind == "midframe_disconnect":
                        connection.sendall(encode_message(_envelope("ACK", generation, run_id, last_seq=message["seq"]))[:6])
                        return
                    event = message["event"]
                    if event.get("type") == "capture_summary":
                        capture_id, report = event.get("capture_id"), event.get("report")
                        if (not _string(capture_id) or type(report) is not dict
                                or report.get("capture") != capture_id
                                or capture_id in capture_reports or len(capture_reports) >= 64
                                or len(_json_bytes(report)) > MAX_CAPTURE_SUMMARY_BYTES):
                            raise ProtocolError("invalid_capture_summary")
                        capture_reports[capture_id] = report
                    line = _json_bytes(message["event"]) + b"\n"
                    if total_bytes + len(line) > budget:
                        raise ProtocolError("output_budget_exhausted")
                    events.write(line)
                    events.flush()
                    total_bytes += len(line)
                    last_seq += 1
                    ack_seq = last_seq
                    ack_generation = generation
                    if kind == "ack_regress" and last_seq >= 2:
                        ack_seq = last_seq - 2
                    elif kind == "ack_excess":
                        ack_seq = last_seq + 1
                    elif kind == "ack_wrong_generation":
                        ack_generation = generation + 1
                    _send(connection, _envelope("ACK", ack_generation, run_id, last_seq=ack_seq))
                    if kind == "ack_duplicate":
                        _send(connection, _envelope("ACK", generation, run_id, last_seq=last_seq))
                    continue
                if message["last_seq"] != last_seq:
                    raise ProtocolError("final_sequence_mismatch")
                events.flush()
                os.fsync(events.fileno())
                events.close()
                summary = message["summary"]
                if summary.get("capture_summaries_in_events") is True:
                    if ("captures" in summary or not _integer(summary.get("capture_count"), 1, 64)
                            or summary["capture_count"] != len(capture_reports)):
                        raise ProtocolError("capture_summary_reconciliation_failure")
                    summary = dict(summary, captures=list(capture_reports.values()))
                elif capture_reports:
                    raise ProtocolError("capture_summary_final_contract_missing")
                payloads = {
                    "summary.json": _json_bytes(summary) + b"\n",
                    "config.json": _json_bytes(message["config"]) + b"\n",
                    "summary.md": _summary_markdown(summary),
                }
                hashes = {"events.jsonl": _digest_file(directory / "events.jsonl")}
                hashes.update({name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()})
                checksums = _json_bytes(dict(schema_version=1, run_id=run_id, files=hashes)) + b"\n"
                status = summary.get("status", "completed")
                completion = _json_bytes(dict(schema_version=1, run_id=run_id, writer_generation=generation,
                                               status=status, last_seq=last_seq, event_count=last_seq,
                                               checksums_sha256=hashlib.sha256(checksums).hexdigest())) + b"\n"
                needed = sum(map(len, payloads.values())) + len(checksums) + len(completion)
                if total_bytes + needed > budget:
                    raise ProtocolError("output_budget_exhausted")
                for name, data in [*payloads.items(), ("checksums.json", checksums), ("completion.json", completion)]:
                    with (directory / name).open("xb") as stream:
                        stream.write(data)
                        stream.flush()
                        os.fsync(stream.fileno())
                _send(connection, _envelope("FINAL_ACK", generation, run_id, last_seq=last_seq))
                if kind == "commit_then_hang":
                    _hang()
                return
