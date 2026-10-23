"""Tiny exact-parity checks; no model fitting or capture scoring."""
import unittest
from unittest.mock import patch
import numpy as np
from decoder import Signal
from features import Capture, Layout
from inference_features import StreamingCapture


DTYPE = [('timestamp', 'f8'), ('can_id', 'i8'), ('dlc', 'i2'), ('payload', 'u1', (8,)), ('label', 'i1')]


def fixture(mode):
    f = np.zeros(18, DTYPE)
    f['timestamp'] = [0, 0, .1, .2, .2, .3, .4, .5, 2, 2, 2.1, 2.2, 2.3, 2.4, 2.5, 2.5, 2.6, 2.7]
    f['can_id'] = [1, 2, 737, 1, 99, 2, 737, 3, 1, 2, 737, 99, 1, 737, 2, 3, 1, 737]
    f['dlc'] = [8, 0, 8, 2, 8, 8, 8, 1, 8, 3, 8, 8, 0, 8, 8, 8, 8, 8]
    f['payload'] = np.arange(144, dtype=np.uint8).reshape(-1, 8)
    for ordinal, row in enumerate(np.flatnonzero(f['can_id'] == 737)):
        f['payload'][row] = np.frombuffer((2**41 + ordinal).to_bytes(8, 'little'), dtype=np.uint8)
    messages = {1: [Signal('partial', 1, 5, True, False)], 737: [Signal('wide', 0, 42, True, False)]}
    # ID3 has no DBC; ID4 is known but absent from the entire capture.
    layout = Layout(messages, [1, 2, 3, 4, 737], mode)
    normalization = {int(i): {'mean': np.zeros(layout.slots), 'scale': np.ones(layout.slots)} for i in layout.vocab}
    if mode == 'decoded': normalization[737]['mean'][0] = 2**41
    return f, layout, normalization


class InferenceFeatureTests(unittest.TestCase):
    def test_bitwise_parity_across_representations_and_queries(self):
        for mode in ('raw', 'decoded'):
            f, layout, normalization = fixture(mode)
            reference, streaming = Capture(f, layout), StreamingCapture(f, layout)
            queries = [np.arange(len(f)), np.array([17, 2, 2, 0, 9, 8, 4, 7, 16]), np.array([], np.int64)]
            for context in (False, True):
                for rows in queries:
                    with self.subTest(mode=mode, context=context, rows=rows.tolist()):
                        expected = reference.build(rows, normalization, context)
                        actual = streaming.build(rows, normalization, context)
                        for a, b in zip(expected, actual):
                            self.assertEqual(a.dtype, b.dtype)
                            np.testing.assert_array_equal(a, b)
                        self.assertIsNone(streaming._batch_cache)

    def test_base_standard_called_exactly_once_and_precision_retained(self):
        f, layout, normalization = fixture('decoded')
        streaming = StreamingCapture(f, layout)
        calls = []
        original = Capture._standard
        def observed(instance, rows, norm):
            calls.append(rows.copy())
            return original(instance, rows, norm)
        rows = np.array([2, 6, 10, 13, 17])
        with patch.object(Capture, '_standard', observed):
            _, y, _, _ = streaming.build(rows, normalization, True)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(calls[0]), len(np.unique(calls[0])))
        np.testing.assert_array_equal(y[:, 0], np.arange(5, dtype=np.float32))

    def test_cache_cleared_after_reference_failure(self):
        f, layout, normalization = fixture('raw')
        streaming = StreamingCapture(f, layout)
        with patch.object(Capture, 'build', side_effect=ValueError('injected build failure')):
            with self.assertRaisesRegex(ValueError, 'injected'):
                streaming.build(np.array([3]), normalization, True)
        self.assertIsNone(streaming._batch_cache)
        expected = Capture(f, layout).build(np.array([3]), normalization, False)
        actual = streaming.build(np.array([3]), normalization, False)
        for a, b in zip(expected, actual): np.testing.assert_array_equal(a, b)

    def test_no_cross_batch_or_normalization_carry(self):
        f, layout, normalization = fixture('decoded')
        streaming = StreamingCapture(f, layout)
        streaming.build(np.array([17]), normalization, True)
        normalization[737]['mean'][0] += 1
        rows = np.array([10, 2, 13])
        expected = Capture(f, layout).build(rows, normalization, True)
        actual = streaming.build(rows, normalization, True)
        for a, b in zip(expected, actual): np.testing.assert_array_equal(a, b)

    def test_bounded_batch_and_bad_rows(self):
        f, layout, normalization = fixture('raw'); streaming = StreamingCapture(f, layout)
        for rows in (np.array([-1]), np.array([len(f)]), np.array([1.5]), np.array([[1]]), np.zeros(513, np.int64)):
            with self.assertRaises(ValueError): streaming.build(rows, normalization, True)
        rows = np.zeros(512, np.int64)
        actual = streaming.build(rows, normalization, False)
        expected = Capture(f, layout).build(rows, normalization, False)
        for a, b in zip(expected, actual): np.testing.assert_array_equal(a, b)


if __name__ == '__main__': unittest.main()
