"""Bounded private transport for a stateless supervised timing scorer.

The existing scorer and writer protocol stays unchanged. This timing endpoint
adds annotated windows and nullable healthy results. Numerical imports happen
inside the spawned child only after the authenticated HELLO has been sent.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import selectors
import socket
import struct
import time

from .can_peer import ChildPeer
from .can_worker import (COMMON_FIELDS, FrameDecoder, MAX_BODY_BYTES,
                         MAX_FEED_BYTES, ProtocolError, _bounded_json,
                         _check_parent, _connect, _constant, _fields,
                         _integer, _json_bytes, _number, _pairs,
                         validate_message as validate_original_message)


MAX_ARTIFACT_BYTES = 1024 * 1024
COVERAGE_FIELDS = frozenset({
    'max_ids', 'eligible_arrival_count', 'covered_frame_count',
    'first_observation_count', 'unsupported_id_count',
    'semantically_excluded_id_count', 'identifiable_frame_count',
    'gap_reset_first_count', 'timestamp_tie_count', 'source_gap_count',
    'crosses_source_gap', 'fully_covered', 'coverage_ratio',
})
COUNT_FIELDS = COVERAGE_FIELDS - {
    'max_ids', 'crosses_source_gap', 'fully_covered', 'coverage_ratio',
}


def _sha256(value):
    return (type(value) is str and len(value) == 64
            and all(char in '0123456789abcdef' for char in value))


def _timing_frames(frames):
    """Validate transport primitives without importing a numerical runtime."""
    if type(frames) is not list or len(frames) != 64:
        raise ProtocolError('invalid_timing_window_shape')
    previous = None
    for index, row in enumerate(frames):
        if type(row) is not list or len(row) != 8:
            raise ProtocolError('invalid_timing_frame_shape')
        stamp, can_id, dlc, payload, dt_bus, dt_id, flags, gap = row
        if (not _number(stamp) or not _integer(can_id, 0, 0x1FFFFFFF)
                or not _integer(dlc, 0, 8) or type(payload) is not list
                or len(payload) != dlc or any(not _integer(byte, 0, 255) for byte in payload)
                or not _number(dt_bus, 0) or not _number(dt_id, 0)
                or not _integer(flags, 0, 127) or type(gap) is not bool):
            raise ProtocolError('invalid_timing_frame_values')
        first, eligible, tie = bool(flags & 2), bool(flags & 1), bool(flags & 4)
        unsupported, excluded = bool(flags & 8), bool(flags & 64)
        if (first and (dt_id != 0 or eligible or tie)
                or not first and tie != (dt_id == 0)
                or unsupported and excluded or eligible and (unsupported or excluded)
                or bool(flags & 32) != gap or gap and not first
                or flags & 16 and (index != 0 or not first or dt_bus != 0 or gap)):
            raise ProtocolError('contradictory_timing_flags')
        if previous is not None:
            difference = stamp - previous
            if not _number(difference, 0) or dt_bus != difference:
                raise ProtocolError('invalid_timing_chronology')
        previous = stamp


def _coverage(value, score):
    if type(value) is not dict or set(value) != COVERAGE_FIELDS:
        raise ProtocolError('unexpected_timing_coverage_fields')
    if any(not _integer(value[name], 0, 64) for name in COUNT_FIELDS):
        raise ProtocolError('invalid_timing_coverage_count')
    eligible = value['eligible_arrival_count']
    maximum_ids = value['max_ids']
    if (type(maximum_ids) is not list or len(maximum_ids) > min(64, eligible)
            or any(not _integer(can_id, 0, 0x1FFFFFFF) for can_id in maximum_ids)
            or any(a >= b for a, b in zip(maximum_ids, maximum_ids[1:]))
            or bool(maximum_ids) != bool(eligible)
            or value['covered_frame_count'] != eligible
            or value['identifiable_frame_count'] != 64 - value['semantically_excluded_id_count']
            or value['first_observation_count'] + eligible > 64
            or value['timestamp_tie_count'] + value['first_observation_count'] > 64
            or value['unsupported_id_count'] + value['semantically_excluded_id_count'] + eligible > 64
            or value['source_gap_count'] > 63
            or value['gap_reset_first_count'] > value['first_observation_count']
            or not value['source_gap_count'] <= value['gap_reset_first_count'] <= value['source_gap_count'] + 1):
        raise ProtocolError('contradictory_timing_coverage')
    if (type(value['crosses_source_gap']) is not bool
            or value['crosses_source_gap'] != bool(value['source_gap_count'])
            or type(value['fully_covered']) is not bool
            or value['fully_covered'] != (eligible == 64 and not value['source_gap_count'])
            or not _number(value['coverage_ratio'], 0)
            or value['coverage_ratio'] != eligible / 64
            or (score is None) != (eligible == 0)):
        raise ProtocolError('invalid_timing_coverage_state')


def validate_timing_message(message):
    """Exact timing endpoint schemas, preserving the original common messages."""
    _bounded_json(message)
    if type(message) is not dict:
        raise ProtocolError('expected_message_object')
    kind = message.get('type')
    if type(kind) is not str:
        raise ProtocolError('invalid_message_envelope')
    if kind in {'HELLO', 'STOP', 'STARTUP_ERROR', 'ERROR'}:
        return validate_original_message(message)
    if kind == 'READY':
        _fields(message, {'threshold', 'vocabulary', 'bundle_manifest_sha256', 'timing_artifacts'})
        original = {key: value for key, value in message.items() if key != 'timing_artifacts'}
        validate_original_message(original)
        artifacts = message['timing_artifacts']
        if (not _number(message['threshold'], 0) or message['threshold'] > 1
                or type(message['vocabulary']) is not list
                or message['bundle_manifest_sha256'] is not None
                or type(artifacts) is not dict
                or set(artifacts) != {'profile_sha256', 'calibration_sha256'}
                or any(not _sha256(value) for value in artifacts.values())):
            raise ProtocolError('invalid_timing_readiness')
        return message
    if kind not in {'TIMING_SCORE', 'TIMING_RESULT'}:
        raise ProtocolError('unsupported_timing_message_type')
    # The common STOP schema is a convenient way to preserve envelope checks.
    validate_original_message({key: message.get(key) for key in COMMON_FIELDS if key != 'type'} | {'type': 'STOP'})
    fields = {'window_id', 'request_id'}
    fields |= {'frames'} if kind == 'TIMING_SCORE' else {'score', 'compute_s', 'coverage'}
    _fields(message, fields)
    if not _integer(message['window_id']) or not _integer(message['request_id']):
        raise ProtocolError('invalid_request_identity')
    if kind == 'TIMING_SCORE':
        _timing_frames(message['frames'])
    else:
        score = message['score']
        if ((score is not None and (not _number(score, 0) or score > 1))
                or not _number(message['compute_s'], 0)):
            raise ProtocolError('invalid_timing_score_result')
        _coverage(message['coverage'], score)
    return message


def encode_timing_message(message):
    validate_timing_message(message)
    body = _json_bytes(message)
    if not 0 < len(body) <= MAX_BODY_BYTES:
        raise ProtocolError('message_size_limit')
    return struct.pack('!I', len(body)) + body


class TimingFrameDecoder(FrameDecoder):
    """Same bounded framing as the original endpoint, with timing validation."""

    def feed(self, data):
        if self._failed:
            raise ProtocolError('decoder_failed')
        if type(data) is not bytes:
            raise ProtocolError('expected_bytes')
        if len(data) > MAX_FEED_BYTES:
            raise ProtocolError('receive_chunk_limit')
        result, cursor = [], 0
        try:
            while cursor < len(data):
                target = 4 if self._expected is None else self._expected
                take = min(target - len(self._buffer), len(data) - cursor)
                self._buffer.extend(data[cursor:cursor + take])
                cursor += take
                if len(self._buffer) != target:
                    continue
                if self._expected is None:
                    self._expected = struct.unpack('!I', self._buffer)[0]
                    self._buffer.clear()
                    if not 0 < self._expected <= MAX_BODY_BYTES:
                        raise ProtocolError('message_size_limit')
                else:
                    try:
                        message = json.loads(bytes(self._buffer).decode('utf-8'),
                                             object_pairs_hook=_pairs, parse_constant=_constant)
                    except (ValueError, UnicodeError, RecursionError) as exc:
                        raise ProtocolError('invalid_json_body') from exc
                    result.append(validate_timing_message(message))
                    self._buffer.clear()
                    self._expected = None
            return result
        except (ProtocolError, KeyError):
            self._failed = True
            self._buffer.clear()
            self._expected = None
            raise ProtocolError('invalid_timing_protocol_frame')


class TimingChildPeer(ChildPeer):
    """Reuse nonblocking lifecycle and authentication with a timing codec."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.decoder = TimingFrameDecoder()

    def send(self, message, tag=None):
        if self.closed or self.eof or len(self.outbox) >= 320:
            raise ProtocolError('closed_or_full_transport')
        self.outbox.append([encode_timing_message(message), 0, tag])
        if self.socket is not None:
            self.selector.modify(self.socket, selectors.EVENT_READ | selectors.EVENT_WRITE)


def _receive(connection):
    decoder = TimingFrameDecoder()
    while True:
        data = connection.recv(4096)
        if not data:
            decoder.finish()
            return
        yield from decoder.feed(data)


def _send(connection, message):
    connection.sendall(encode_timing_message(message))


def _envelope(kind, generation, run_id, **fields):
    return dict(version=1, type=kind, run_id=run_id, generation=generation, **fields)


def _artifact(path, expected):
    if not _sha256(expected):
        raise ValueError('invalid_artifact_hash')
    with Path(path).open('rb') as stream:
        data = stream.read(MAX_ARTIFACT_BYTES + 1)
    if len(data) > MAX_ARTIFACT_BYTES or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('artifact_size_or_hash_mismatch')
    value = json.loads(data.decode('utf-8'), object_pairs_hook=_pairs, parse_constant=_constant)
    # Files have their own explicit bound: a 4,096-ID profile can exceed the
    # transport's 256-key object and 16,384-node limits without travelling over
    # IPC. Preserve primitive/depth/string limits and bound this larger shape.
    stack, nodes = [(value, 0)], 0
    while stack:
        item, depth = stack.pop()
        nodes += 1
        if nodes > 65_536 or depth > 12:
            raise ValueError('artifact_shape_limit')
        if item is None or type(item) is bool:
            continue
        if type(item) is int:
            if not -(2**63) <= item <= 2**63 - 1:
                raise ValueError('artifact_integer_limit')
        elif type(item) is float:
            if not math.isfinite(item):
                raise ValueError('artifact_nonfinite_number')
        elif type(item) is str:
            if len(item) > 4096:
                raise ValueError('artifact_string_limit')
        elif type(item) is list:
            if len(item) > 4096:
                raise ValueError('artifact_array_limit')
            stack.extend((child, depth + 1) for child in item)
        elif type(item) is dict:
            if len(item) > 4096 or any(type(key) is not str or not 0 < len(key) <= 128 for key in item):
                raise ValueError('artifact_object_limit')
            stack.extend((child, depth + 1) for child in item.values())
        else:
            raise ValueError('artifact_primitive_type')
    if type(value) is not dict:
        raise ValueError('artifact_must_be_object')
    return value


def _load_scorer(spec):
    # Keep these imports after HELLO. No training or calibration occurs here.
    from .can_timing_adapter import validate_timing_window, score_timing_window
    from .can_timing_baseline import _validated_profile

    if type(spec) is not dict:
        raise ValueError('invalid_timing_scorer_specification')
    wrapper = _artifact(spec['profile'], spec['profile_sha256'])
    profile = wrapper.get('profile', wrapper)
    if type(profile) is not dict or type(profile.get('schema_version')) is not int:
        raise ValueError('invalid_timing_profile_schema')
    _minimum, _gap, ids, _excluded, scale = _validated_profile(profile)
    if (scale is not None or profile.get('timestamp_representation', 'float_seconds') != 'float_seconds'
            or len(ids) > 4096):
        raise ValueError('unsupported_timing_profile')
    calibration = _artifact(spec['calibration'], spec['calibration_sha256'])
    reference = calibration.get('historical_reference')
    threshold = calibration.get('threshold')
    if (type(calibration.get('schema_version')) is not int or calibration['schema_version'] != 1
            or calibration.get('kind') != 'timing_replay_calibration'
            or calibration.get('profile_sha256') != spec['profile_sha256']
            or not _number(threshold, 0) or threshold > 1
            or type(reference) not in (str, dict) or not reference
            or type(reference) is str and not reference.strip()
            or not _number(spec.get('threshold'), 0) or spec['threshold'] != threshold):
        raise ValueError('invalid_timing_calibration')
    fixture = spec.get('fixture')
    if fixture not in (None, 'hang_first', 'sleep', 'malformed'):
        raise ValueError('invalid_timing_fixture')
    delay = spec.get('sleep_s', 0.05)
    if fixture == 'sleep' and (not _number(delay, 0) or delay > 3600):
        raise ValueError('invalid_timing_fixture_delay')
    return profile, float(threshold), sorted(ids), validate_timing_window, score_timing_window


def timing_scorer_main(port, token, generation, run_id, spec):
    """Spawn entrypoint: frozen artifact load and stateless nullable scoring."""
    with _connect(port, token, generation, run_id) as connection:
        try:
            profile, threshold, vocabulary, validate_window, score_window = _load_scorer(spec)
        except ImportError:
            _send(connection, _envelope('STARTUP_ERROR', generation, run_id, reason='import_error'))
            return
        except (ValueError, KeyError, TypeError, OSError, OverflowError):
            _send(connection, _envelope('STARTUP_ERROR', generation, run_id, reason='artifact_error'))
            return
        except Exception:
            _send(connection, _envelope('STARTUP_ERROR', generation, run_id, reason='startup_error'))
            return
        _send(connection, _envelope('READY', generation, run_id, threshold=threshold,
                                    vocabulary=vocabulary, bundle_manifest_sha256=None,
                                    timing_artifacts={name: spec[name] for name in
                                                      ('profile_sha256', 'calibration_sha256')}))
        for message in _receive(connection):
            _check_parent(message, generation, run_id, {'TIMING_SCORE', 'STOP'})
            if message['type'] == 'STOP':
                return
            identity = {name: message[name] for name in ('window_id', 'request_id')}
            fixture = spec.get('fixture')
            if fixture == 'hang_first' and generation == 1:
                while True:
                    time.sleep(3600)
            if fixture == 'malformed':
                body = b'{"not_a_timing_message":true}'
                connection.sendall(struct.pack('!I', len(body)) + body)
                return
            started = time.perf_counter()
            try:
                if fixture == 'sleep':
                    time.sleep(spec.get('sleep_s', 0.05))
                window = validate_window(message['frames'], profile)
                result = score_window(window, profile)
            except Exception:
                _send(connection, _envelope('ERROR', generation, run_id, **identity,
                                            reason='scorer_exception'))
                for stop in _receive(connection):
                    _check_parent(stop, generation, run_id, {'STOP'})
                    return
                return
            try:
                response = _envelope('TIMING_RESULT', generation, run_id, **identity,
                                     score=result['score'], compute_s=time.perf_counter() - started,
                                     coverage={key: value for key, value in result.items() if key != 'score'})
                validate_timing_message(response)
            except (ProtocolError, KeyError, TypeError):
                _send(connection, _envelope('ERROR', generation, run_id, **identity,
                                            reason='invalid_score'))
                for stop in _receive(connection):
                    _check_parent(stop, generation, run_id, {'STOP'})
                    return
                return
            _send(connection, response)
