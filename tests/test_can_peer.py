"""Finite stop budgets with a simulated process that never confirms exit.

This intentionally covers an unresolved OS response through a fake process. It
does not claim that an unkillable child was produced on the actual platform.
"""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cavlab.can_peer import ChildPeer
from cavlab.can_supervision import SupervisorConfig
from cavlab.can_supervised_replay import ReplaySupervisor, SyntheticCapture
from cavlab.can_windowing import Frame


class StallingProcess:
    def __init__(self):
        self.exitcode = None
        self.terminate_calls = self.kill_calls = 0
        self.join_timeouts = []
        self.closed = False

    def terminate(self):
        self.terminate_calls += 1

    def kill(self):
        self.kill_calls += 1

    def join(self, timeout):
        self.join_timeouts.append(timeout)

    def close(self):
        self.closed = True


class ManualClock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        self.value += 0.001
        return self.value


class FixturePeer(ChildPeer):
    """A responsive synthetic writer and a scorer whose exit stays unresolved."""
    def __init__(self, target, args, run_id, generation, startup_timeout_s,
                 max_messages=32, clock=None):
        self.role = "writer" if target.__name__ == "writer_main" else "scorer"
        self.run_id, self.generation, self.clock = run_id, generation, clock
        self.process = StallingProcess()
        self.pid = 100 + generation
        self.exit_code = None
        self.stop_at = self.terminate_at = self.kill_at = None
        self.shutdown_error = None
        self.closed = self.eof = False
        self.ready = None
        self.startup_deadline = clock() + startup_timeout_s
        self.sent_messages = []

    def send(self, message, tag=None):
        self.sent_messages.append((message, tag))

    def service(self):
        if self.ready is None:
            self.ready = self.message("READY", **(
                {"last_seq": 0} if self.role == "writer" else {"threshold": 0.5, "vocabulary": None}))
            return [(self.ready, self.clock())], []
        messages, sent = [], []
        for message, tag in self.sent_messages:
            if self.role == "writer" and message["type"] == "RECORD":
                sent.append(tag)
                messages.append((self.message("ACK", last_seq=message["seq"]), self.clock()))
        self.sent_messages.clear()
        return messages, sent

    def poll_exit(self, now, graceful_s, reap_s):
        if self.role == "writer" and self.stop_at is not None:
            self.process.exitcode = 0
        return super().poll_exit(now, graceful_s, reap_s)

    def close_transport(self):
        self.closed = True


class ChildLifecycleTests(unittest.TestCase):
    def peer(self):
        peer = ChildPeer.__new__(ChildPeer)
        peer.process = StallingProcess()
        peer.exit_code = None
        peer.stop_at = 0.0
        peer.terminate_at = peer.kill_at = None
        peer.shutdown_error = None
        peer.close_transport = lambda: None
        return peer

    def test_terminate_and_kill_are_attempts_until_exit_is_actually_observed(self):
        peer = self.peer()
        self.assertFalse(peer.poll_exit(0.1, 0.1, 0.2))
        self.assertEqual(peer.process.terminate_calls, 0)
        self.assertFalse(peer.poll_exit(0.11, 0.1, 0.2))
        self.assertEqual(peer.process.terminate_calls, 1)
        self.assertFalse(peer.poll_exit(0.32, 0.1, 0.2))
        self.assertEqual(peer.process.kill_calls, 1)
        self.assertFalse(peer.poll_exit(0.53, 0.1, 0.2))
        self.assertEqual(peer.shutdown_error, "child_exit_unresolved")
        self.assertIsNone(peer.exit_code)
        self.assertEqual(peer.process.join_timeouts, [])
        self.assertFalse(peer.process.closed)

    def test_confirmed_exit_uses_only_nonblocking_join(self):
        peer = self.peer()
        peer.process.exitcode = 0
        self.assertTrue(peer.poll_exit(0.11, 0.1, 0.2))
        self.assertEqual(peer.exit_code, 0)
        self.assertEqual(peer.process.join_timeouts, [0])
        self.assertTrue(peer.process.closed)
        self.assertEqual(peer.process.terminate_calls, 0)

    def test_supervisor_never_starts_replacement_before_predecessor_exit_confirmation(self):
        clock = ManualClock()
        peers = []
        def factory(*args, **kwargs):
            peer = FixturePeer(*args, **kwargs)
            peers.append(peer)
            return peer
        config = SupervisorConfig(threshold=0.5, hard_timeout_s=0.02,
                                  graceful_stop_s=0.01, terminate_reap_s=0.01,
                                  writer_timeout_s=0.5, startup_timeout_s=1.0,
                                  queued_max_age_s=1.0)
        frames = tuple(Frame(row * 0.001, 0x100, 1, (1,)) for row in range(64))
        source = SyntheticCapture("fixture", frames, [True] * 64)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "unresolved-run"
            with patch("cavlab.can_supervised_replay.ChildPeer", side_effect=factory):
                result = ReplaySupervisor([source], output,
                    dict(kind="constant", threshold=0.5), config, clock=clock).run()
        self.assertFalse(result["operational_success"])
        self.assertIn("unresolved", result["failure"])
        scorers = [peer for peer in peers if peer.role == "scorer"]
        self.assertEqual(len(scorers), 1)
        self.assertEqual(result["summary"]["scorer_restarts"], 0)
        self.assertIsNone(scorers[0].exit_code)
        self.assertGreaterEqual(scorers[0].process.terminate_calls, 1)
        self.assertGreaterEqual(scorers[0].process.kill_calls, 1)
        self.assertEqual(result["summary"]["counts"]["unavailable"], 1)


if __name__ == "__main__":
    unittest.main()
