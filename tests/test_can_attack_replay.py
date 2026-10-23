"""Hand-checkable metadata and original-window boundary obligations."""
import importlib.util
from pathlib import Path
import unittest

checker_path = Path(__file__).with_name("check_can_attack_replay.py")
if not checker_path.exists():
    checker_path = Path(__file__).resolve().parents[1] / "scripts/check_can_attack_replay.py"
spec = importlib.util.spec_from_file_location("checker", checker_path)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


class BoundaryChecks(unittest.TestCase):
    def test_inclusive_interval_endpoints_and_wrong_target(self):
        annotation = dict(interval_timebase="capture_elapsed", attack_intervals=[[1.0, 2.0]],
                          attack_patterns=[dict(id="123", data="ABXX")])
        def frame(time, identity=0x123, payload=(0xAB, 0xCD)):
            return dict(timestamp=time, can_id=identity, dlc=2, payload=payload)
        self.assertEqual([checker.label_matches(frame(t), 10.0, annotation)
                          for t in (10.999, 11.0, 11.5, 12.0, 12.001)],
                         [False, True, True, True, False])
        self.assertFalse(checker.label_matches(frame(11.0, 0x124), 10.0, annotation))
        self.assertFalse(checker.label_matches(frame(11.0, payload=(0, 0xCD)), 10.0, annotation))

    def test_wildcard_id_is_not_zero(self):
        annotation = dict(interval_timebase="capture_elapsed", attack_intervals=[[0.0, 1.0]],
                          attack_patterns=[dict(id="XXX", data="XX")])
        for identity in (0, 0x123):
            self.assertTrue(checker.label_matches(dict(timestamp=0.5, can_id=identity, dlc=1, payload=(0,)), 0, annotation))

    def test_first_hop_and_last_row_labels(self):
        expected = {0: [True, False], 31: [True, False], 32: [True, True],
                    63: [True, True], 64: [False, True], 95: [False, True]}
        for positive_row, labels_expected in expected.items():
            labels = [0] * 96
            labels[positive_row] = 1
            self.assertEqual([checker.window_positive(labels, start) for start in checker.window_starts(96)], labels_expected)

    def test_no_partial_window_or_warmup_exclusion(self):
        self.assertEqual(list(checker.window_starts(63)), [])
        self.assertEqual(list(checker.window_starts(64)), [0])
        self.assertEqual(list(checker.window_starts(95)), [0])
        self.assertEqual(list(checker.window_starts(96)), [0, 32])
        labels = [0] * 95
        labels[-1] = 1
        self.assertFalse(checker.window_positive(labels, 0))

    def test_unknown_and_partial_labels_are_errors(self):
        for labels in ([0]*63, [0]*63+[2], [0]*63+[None]):
            with self.assertRaises(ValueError):
                checker.window_positive(labels, 0)

    def test_duplicate_missing_and_reordered_windows_are_errors(self):
        captures = [dict(capture="a", rows=96), dict(capture="b", rows=64)]
        events = [dict(capture_id="a", first_row=0), dict(capture_id="a", first_row=32),
                  dict(capture_id="b", first_row=0)]
        checker.assert_window_order(events, captures)
        for malformed in (events[:-1], events+[events[0]], events[::-1]):
            with self.assertRaises(ValueError):
                checker.assert_window_order(malformed, captures)

    def test_alarm_transitions_keep_unavailable_distinct(self):
        self.assertEqual(checker.alarm_transitions([False, True, True, False, None, True]),
                         [[32, True], [96, False], [128, None], [160, True]])
        self.assertNotEqual([False, None], [False, False])

    def test_target_id_agreement_alone_is_not_frame_attribution(self):
        evidence = [0, 0.0, 0x123, 1, False, 0.1, 1.0]
        self.assertTrue(checker.target_frame_is_max(evidence, 0.9))
        self.assertFalse(checker.target_frame_is_max(evidence, 0.99))
        evidence[3] = 0
        self.assertFalse(checker.target_frame_is_max(evidence, 0.9))
        self.assertFalse(checker.target_frame_is_max(evidence, None))


if __name__ == "__main__":
    unittest.main(verbosity=2)
