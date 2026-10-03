"""Strict timing transport and finite spawned-worker acceptance fixtures."""

import copy
import hashlib
import json
import multiprocessing
from pathlib import Path
import socket
import struct
import tempfile
import time
import unittest

from cavlab.can_timing_adapter import NativeTimingAssembler, score_timing_window, serialize_window
from cavlab.can_timing_worker import (TimingChildPeer, TimingFrameDecoder,
                                      encode_timing_message, timing_scorer_main)
from cavlab.can_windowing import Frame
from cavlab.can_worker import MAX_BODY_BYTES, ProtocolError


def message(kind, generation=1, **fields):
    return dict(version=1, type=kind, run_id='timing-worker-test', generation=generation, **fields)


def profile():
    return dict(schema_version=1, minimum_intervals=1, max_source_gap_s=1.,
                ids={'256': dict(interval_count=2, median_interval_s=1., supported=True)},
                excluded_ids={}, timestamp_representation='float_seconds', ticks_per_second=None)


def window(kind='normal', selected_profile=None):
    assembler = NativeTimingAssembler(selected_profile or profile())
    result = None
    for row in range(64):
        stamp = row * .125 if kind != 'ties' else 0.
        can_id = 256 if kind != 'ineligible' else 1000 + row
        result = assembler.ingest(Frame(stamp, can_id, 1, (row,)), row)
    return result.window


def request(kind='normal', generation=1):
    return message('TIMING_SCORE', generation=generation, window_id=1, request_id=1,
                   frames=serialize_window(window(kind)))


def response(kind='normal'):
    result = score_timing_window(window(kind), profile())
    return message('TIMING_RESULT', window_id=1, request_id=1, score=result['score'], compute_s=0.,
                   coverage={key: value for key, value in result.items() if key != 'score'})


def artifacts(directory):
    path = Path(directory)
    profile_path, calibration_path = path/'profile.json', path/'calibration.json'
    profile_path.write_text(json.dumps(profile()), encoding='utf-8')
    profile_hash = hashlib.sha256(profile_path.read_bytes()).hexdigest()
    calibration = dict(schema_version=1, kind='timing_replay_calibration',
                       profile_sha256=profile_hash, threshold=.5,
                       historical_reference={'fixture': 'invented_no_fit'})
    calibration_path.write_text(json.dumps(calibration), encoding='utf-8')
    return dict(profile=str(profile_path), profile_sha256=profile_hash,
                calibration=str(calibration_path),
                calibration_sha256=hashlib.sha256(calibration_path.read_bytes()).hexdigest(), threshold=.5)


class Session:
    def __init__(self, spec, generation=1):
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.bind(('127.0.0.1', 0))
        self.listener.listen(1)
        self.listener.settimeout(8)
        self.generation = generation
        self.child = multiprocessing.get_context('spawn').Process(
            target=timing_scorer_main,
            args=(self.listener.getsockname()[1], 'private-timing-token', generation,
                  'timing-worker-test', spec))
        self.connection = None
        self.pending, self.decoder = [], TimingFrameDecoder()
        self.child.start()
        try:
            self.connection, _ = self.listener.accept()
            self.connection.settimeout(5)
            if self.receive() != message('HELLO', generation=generation, token='private-timing-token'):
                raise AssertionError('unexpected_timing_child_hello')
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
                raise EOFError('timing_child_closed')
            self.pending.extend(self.decoder.feed(data))
        return self.pending.pop(0)

    def send(self, value):
        self.connection.sendall(encode_timing_message(value))

    def stop(self):
        if self.child.is_alive():
            self.send(message('STOP', generation=self.generation))
        self.child.join(5)
        if self.child.is_alive() or self.child.exitcode != 0:
            raise AssertionError('timing_child_did_not_exit_cleanly')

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
            raise AssertionError('fixture_cleanup_did_not_reap_child')
        self.child.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class TimingFramingTests(unittest.TestCase):
    def test_fragmentation_coalescing_and_nullable_result(self):
        expected = [message('HELLO', token='fixture-token'), response('ineligible'), message('STOP')]
        wire = b''.join(encode_timing_message(item) for item in expected)
        decoder, actual = TimingFrameDecoder(), []
        for offset in range(0, len(wire), 7):
            actual.extend(decoder.feed(wire[offset:offset + 7]))
        self.assertEqual(actual, expected)
        self.assertEqual(decoder.pending_bytes, 0)
        decoder.finish()

    def test_malformed_json_and_bad_lengths_fail_closed(self):
        bodies = [b'{"version":1,"version":1}', b'{"score":NaN}', b'{"score":1e999}',
                  b'\xff', b'[]', b'{"type":[]}']
        wires = [struct.pack('!I', len(body)) + body for body in bodies]
        wires += [struct.pack('!I', length) for length in (0, MAX_BODY_BYTES + 1)]
        for wire in wires:
            with self.subTest(wire=wire[:24]):
                decoder = TimingFrameDecoder()
                with self.assertRaises(ProtocolError):
                    decoder.feed(wire)
                self.assertEqual(decoder.pending_bytes, 0)
                with self.assertRaises(ProtocolError):
                    decoder.feed(encode_timing_message(message('STOP')))

    def test_incomplete_frame_at_eof_is_rejected(self):
        decoder = TimingFrameDecoder()
        decoder.feed(encode_timing_message(request())[:20])
        with self.assertRaises(ProtocolError):
            decoder.finish()

    def test_exact_envelope_and_timing_readiness_fields(self):
        ready = message('READY', threshold=.5, vocabulary=[256], bundle_manifest_sha256=None,
                        timing_artifacts=dict(profile_sha256='a'*64, calibration_sha256='b'*64))
        self.assertEqual(TimingFrameDecoder().feed(encode_timing_message(ready)), [ready])
        malformed = []
        for field, value in (('threshold', 1.01), ('threshold', True), ('vocabulary', None),
                             ('vocabulary', [256, 256]), ('bundle_manifest_sha256', 'a'*64),
                             ('timing_artifacts', {'profile_sha256': 'a'*64}),
                             ('timing_artifacts', {'profile_sha256': 'A'*64, 'calibration_sha256': 'b'*64})):
            item = copy.deepcopy(ready)
            item[field] = value
            malformed.append(item)
        missing = request()
        del missing['run_id']
        malformed.extend([missing, dict(request(), extra=0), dict(request(), version=True),
                          dict(request(), generation=True), dict(request(), window_id=True),
                          message('SCORE', window_id=1, request_id=1, frames=[])])
        for item in malformed:
            with self.subTest(item=item['type']), self.assertRaises(ProtocolError):
                encode_timing_message(item)

    def test_frame_primitives_and_contradictory_flags(self):
        for field, value in ((0, float('inf')), (1, True), (2, 9), (3, [256]),
                             (4, -.1), (5, True), (6, 128), (6, True), (7, 1)):
            item = request()
            item['frames'][30][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ProtocolError):
                encode_timing_message(item)
        for flags in (3, 5, 1 | 8, 8 | 64, 1 | 32):
            item = request()
            item['frames'][30][6] = flags
            with self.subTest(flags=flags), self.assertRaises(ProtocolError):
                encode_timing_message(item)
        item = request()
        item['frames'][30][4] = .25
        with self.assertRaises(ProtocolError):
            encode_timing_message(item)
        self.assertIsNotNone(encode_timing_message(request('ties')))

    def test_coverage_nullability_counts_ratios_and_ties_are_strict(self):
        bad = []
        for field, value in (('eligible_arrival_count', True), ('covered_frame_count', 62),
                             ('coverage_ratio', 1), ('crosses_source_gap', 1),
                             ('fully_covered', True), ('max_ids', [256, 256]),
                             ('max_ids', []), ('source_gap_count', 64),
                             ('gap_reset_first_count', 2), ('identifiable_frame_count', 63)):
            item = response()
            item['coverage'][field] = value
            bad.append(item)
        for score in (None, True, -1., 1.01, float('nan')):
            bad.append(dict(response(), score=score))
        bad.append(dict(response('ineligible'), score=0.))
        item = response()
        item['coverage']['extra'] = 0
        bad.append(item)
        for item in bad:
            with self.subTest(score=item['score']), self.assertRaises(ProtocolError):
                encode_timing_message(item)


class SpawnedTimingTests(unittest.TestCase):
    def test_finite_ties_and_ineligible_requests_use_the_same_healthy_child(self):
        with tempfile.TemporaryDirectory() as directory:
            spec = artifacts(directory)
            with Session(spec) as session:
                ready = session.receive()
                self.assertEqual(ready['timing_artifacts'], {name: spec[name] for name in
                                                            ('profile_sha256', 'calibration_sha256')})
                self.assertEqual(ready['threshold'], .5)
                self.assertEqual(ready['vocabulary'], [256])
                for index, kind in enumerate(('ineligible', 'normal', 'ties'), 1):
                    request_message = request(kind)
                    request_message['request_id'] = index
                    session.send(request_message)
                    actual = session.receive()
                    expected = response(kind)
                    self.assertEqual(actual['type'], 'TIMING_RESULT')
                    self.assertEqual(actual['request_id'], index)
                    self.assertEqual(actual['score'], expected['score'])
                    self.assertEqual(actual['coverage'], expected['coverage'])
                    self.assertGreaterEqual(actual['compute_s'], 0)
                    self.assertTrue(session.child.is_alive())
                session.stop()

    def test_profile_and_calibration_byte_changes_fail_startup_without_details(self):
        for name in ('profile', 'calibration'):
            with self.subTest(artifact=name), tempfile.TemporaryDirectory() as directory:
                spec = artifacts(directory)
                with Path(spec[name]).open('ab') as stream:
                    stream.write(b' ')
                with Session(spec) as session:
                    self.assertEqual(session.receive(), message('STARTUP_ERROR', reason='artifact_error'))
                    session.child.join(5)
                    self.assertEqual(session.child.exitcode, 0)

    def test_calibration_ownership_and_threshold_mismatches_fail_startup(self):
        for changed in ('profile_sha256', 'threshold', 'historical_reference'):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as directory:
                spec = artifacts(directory)
                path = Path(spec['calibration'])
                value = json.loads(path.read_text())
                value[changed] = {'profile_sha256': 'c'*64, 'threshold': .75,
                                  'historical_reference': {}}[changed]
                path.write_text(json.dumps(value), encoding='utf-8')
                spec['calibration_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
                with Session(spec) as session:
                    self.assertEqual(session.receive()['type'], 'STARTUP_ERROR')
                    session.child.join(5)
                    self.assertEqual(session.child.exitcode, 0)

    def test_exact_tick_profile_is_rejected_instead_of_reinterpreted(self):
        with tempfile.TemporaryDirectory() as directory:
            spec = artifacts(directory)
            path = Path(spec['profile'])
            value = json.loads(path.read_text())
            value.update(timestamp_representation='relative_integer_ticks', ticks_per_second=1_000_000)
            path.write_text(json.dumps(value), encoding='utf-8')
            spec['profile_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            with Session(spec) as session:
                self.assertEqual(session.receive()['type'], 'STARTUP_ERROR')
                session.child.join(5)
                self.assertEqual(session.child.exitcode, 0)

    def test_maximum_profile_id_inventory_has_bounded_readiness(self):
        with tempfile.TemporaryDirectory() as directory:
            spec = artifacts(directory)
            path = Path(spec['profile'])
            value = profile()
            value['ids'] = {str(can_id): dict(interval_count=2, median_interval_s=1., supported=True)
                            for can_id in range(4096)}
            path.write_text(json.dumps(value), encoding='utf-8')
            spec['profile_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            path = Path(spec['calibration'])
            value = json.loads(path.read_text())
            value['profile_sha256'] = spec['profile_sha256']
            path.write_text(json.dumps(value), encoding='utf-8')
            spec['calibration_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            with Session(spec) as session:
                ready = session.receive()
                self.assertEqual(ready['type'], 'READY')
                self.assertEqual(ready['vocabulary'], list(range(4096)))
                session.stop()

    def test_profile_inconsistent_observation_returns_error_then_waits_for_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            spec = artifacts(directory)
            with Session(spec) as session:
                session.receive()
                item = request()
                item['frames'][30][6] = 8  # Same interval, falsely unsupported for the loaded profile.
                session.send(item)
                self.assertEqual(session.receive(), message('ERROR', window_id=1, request_id=1,
                                                             reason='scorer_exception'))
                self.assertTrue(session.child.is_alive())
                session.stop()

    def test_second_generation_hang_fixture_scores_normally(self):
        with tempfile.TemporaryDirectory() as directory:
            spec = dict(artifacts(directory), fixture='hang_first')
            with Session(spec, generation=2) as session:
                session.receive()
                session.send(request(generation=2))
                self.assertEqual(session.receive()['type'], 'TIMING_RESULT')
                session.stop()

    def test_nonblocking_peer_can_reap_a_hung_first_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            spec = dict(artifacts(directory), fixture='hang_first')
            peer = TimingChildPeer(timing_scorer_main, (spec,), 'timing-worker-test', 1, 8.)
            try:
                deadline = time.perf_counter() + 8.
                while peer.ready is None and time.perf_counter() < deadline:
                    peer.service()
                    time.sleep(.002)
                self.assertIsNotNone(peer.ready)
                peer.send(request())
                deadline = time.perf_counter() + .1
                while time.perf_counter() < deadline:
                    peer.service()
                    time.sleep(.002)
                peer.begin_stop(time.perf_counter(), graceful=False)
                deadline = time.perf_counter() + 3.
                while time.perf_counter() < deadline:
                    if peer.poll_exit(time.perf_counter(), .02, .2):
                        break
                    time.sleep(.002)
                self.assertIsNotNone(peer.exit_code)
                self.assertIsNotNone(peer.terminate_at)
                self.assertIsNone(peer.shutdown_error)
            finally:
                if peer.exit_code is None:
                    peer.process.terminate()
                    peer.process.join(3)
                    if peer.process.is_alive():
                        peer.process.kill()
                        peer.process.join(3)
                    peer.poll_exit(time.perf_counter(), .02, .2)
                peer.close_transport()


if __name__ == '__main__':
    unittest.main()
