"""Bounded nonblocking parent IPC and spawned child lifecycle."""

from collections import deque
import multiprocessing
import secrets
import selectors
import socket
import time

from .can_worker import FrameDecoder, ProtocolError, encode_message


class ChildPeer:
    def __init__(self, target, args, run_id, generation, startup_timeout_s,
                 max_messages=32, clock=time.perf_counter):
        self.run_id, self.generation, self.clock = run_id, generation, clock
        self.max_messages = max_messages
        self.token = secrets.token_hex(32)
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.bind(('127.0.0.1', 0))
        self.listener.listen(1)
        self.listener.setblocking(False)
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.listener, selectors.EVENT_READ)
        self.socket = None
        self.decoder = FrameDecoder()
        self.inbox, self.outbox = deque(), deque()
        self.hello = False
        self.ready = None
        self.eof = False
        self.exit_code = None
        self.closed = False
        self.stop_at = self.terminate_at = None
        self.kill_at = None
        self.shutdown_error = None
        self.started_at = clock()
        self.startup_deadline = self.started_at + startup_timeout_s
        self.process = multiprocessing.get_context('spawn').Process(
            target=target, args=(self.listener.getsockname()[1], self.token,
                                 generation, run_id, *args), daemon=True)
        try:
            self.process.start()
            self.pid = self.process.pid
        except BaseException:
            self.close_transport()
            raise

    def message(self, kind, **fields):
        return dict(version=1, type=kind, run_id=self.run_id,
                    generation=self.generation, **fields)

    def send(self, message, tag=None):
        if self.closed or self.eof or len(self.outbox) >= 320:
            raise ProtocolError('closed_or_full_transport')
        self.outbox.append([encode_message(message), 0, tag])
        if self.socket is not None:
            self.selector.modify(self.socket, selectors.EVENT_READ | selectors.EVENT_WRITE)

    def service(self):
        """At most one socket read/write and max_messages decoded deliveries per turn."""
        sent = []
        # Windows select() rejects an empty descriptor set after clean EOF.
        events = self.selector.select(0) if self.selector.get_map() else ()
        for key, mask in events:
            if key.fileobj is self.listener:
                conn, _ = self.listener.accept()
                conn.setblocking(False)
                self.selector.unregister(self.listener)
                self.listener.close()
                self.listener = None
                self.socket = conn
                self.selector.register(conn, selectors.EVENT_READ |
                                       (selectors.EVENT_WRITE if self.outbox else 0))
                continue
            if mask & selectors.EVENT_WRITE and self.outbox:
                data, offset, tag = self.outbox[0]
                try:
                    count = self.socket.send(memoryview(data)[offset:offset + 65536])
                except BlockingIOError:
                    count = 0
                if count:
                    self.outbox[0][1] += count
                    if self.outbox[0][1] == len(data):
                        self.outbox.popleft()
                        sent.append(tag)
                if not self.outbox:
                    self.selector.modify(self.socket, selectors.EVENT_READ)
            if mask & selectors.EVENT_READ:
                try:
                    data = self.socket.recv(65536)
                except BlockingIOError:
                    continue
                if not data:
                    self.eof = True
                    if self.decoder.pending_bytes:
                        raise ProtocolError('incomplete_peer_frame')
                    self.selector.unregister(self.socket)
                    continue
                messages = self.decoder.feed(data)
                if len(self.inbox) + len(messages) > 320:
                    raise ProtocolError('peer_inbox_capacity')
                self.inbox.extend((message, self.clock()) for message in messages)
        delivered = []
        for _ in range(min(self.max_messages, len(self.inbox))):
            message, received_at = self.inbox.popleft()
            if message['run_id'] != self.run_id or message['generation'] != self.generation:
                raise ProtocolError('wrong_peer_identity')
            if not self.hello:
                if message['type'] != 'HELLO' or not secrets.compare_digest(message['token'], self.token):
                    raise ProtocolError('peer_authentication')
                self.hello = True
                self.token = ''
                continue
            if message['type'] == 'HELLO':
                raise ProtocolError('duplicate_hello')
            if self.ready is None and message['type'] == 'READY':
                self.ready = message
            elif message['type'] == 'READY':
                raise ProtocolError('duplicate_ready')
            delivered.append((message, received_at))
        return delivered, sent

    @property
    def observed_exit_code(self):
        return self.exit_code if self.exit_code is not None else self.process.exitcode

    def begin_stop(self, now, graceful=True):
        if self.stop_at is not None:
            return
        self.stop_at = now
        if graceful and self.ready is not None and not self.eof:
            try:
                self.send(self.message('STOP'))
            except (ProtocolError, OSError):
                pass

    def poll_exit(self, now, graceful_s, reap_s):
        if self.exit_code is not None:
            return True
        code = self.process.exitcode
        if code is not None:
            self.exit_code = code
            self.process.join(timeout=0)
            self.process.close()
            self.close_transport()
            return True
        if self.stop_at is not None and now - self.stop_at > graceful_s and self.terminate_at is None:
            self.process.terminate()
            self.terminate_at = now
        if self.terminate_at is not None and now - self.terminate_at > reap_s and self.kill_at is None:
            self.process.kill()
            self.kill_at = now
        if self.kill_at is not None and now - self.kill_at > reap_s:
            self.shutdown_error = 'child_exit_unresolved'
        return False

    def close_transport(self):
        if self.closed:
            return
        self.closed = True
        self.selector.close()
        if self.listener is not None:
            self.listener.close()
        if self.socket is not None:
            self.socket.close()

