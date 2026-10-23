"""Synthetic packed-codec parity; never opens captured traffic or models."""
from pathlib import Path
import unittest
import numpy as np
from decoder import Signal, parse
from features import Layout, Capture
from packed_layout import PackedLayout
from inference_features import StreamingCapture
from test_inference_features import fixture, DTYPE


def synthetic(ids):
    f = np.zeros(len(ids)*27, DTYPE)
    f['can_id'] = np.repeat(ids, 27)
    f['timestamp'] = np.arange(len(f))/100
    f['dlc'] = np.tile(np.repeat(np.arange(9), 3), len(ids))
    f['payload'] = np.random.default_rng(891).integers(0, 256, size=(len(f), 8), dtype=np.uint8)
    f['payload'][::3] = 0; f['payload'][1::3] = 255
    return f


class PackedLayoutTests(unittest.TestCase):
    def assert_decode(self, messages, ids, frames, mode):
        reference = Layout(messages, ids, mode); packed = PackedLayout(messages, ids, mode)
        self.assertEqual(reference.specs, packed.specs)
        self.assertEqual(reference.width, packed.width); self.assertEqual(reference.slots, packed.slots)
        for ident in ids: np.testing.assert_array_equal(reference.groups[ident], packed.groups[ident])
        for a, b in zip(reference.decode(frames), packed.decode(frames)):
            self.assertEqual(a.dtype, b.dtype)
            np.testing.assert_array_equal(a, b)

    def test_every_legal_extent_in_both_endiannesses(self):
        fields = []
        for little in (False, True):
            for start in range(64):
                for width in range(1, 65):
                    signal = Signal('anonymous', start, width, little, bool((start+width)%2), .25, -7.)
                    try: signal.positions()
                    except ValueError: continue
                    fields.append(signal)
        self.assertGreater(len(fields), 4000)
        self.assert_decode({1: fields}, [1], synthetic([1]), 'decoded')

    def test_full_width_both_signedness_and_endiannesses(self):
        fields = [Signal('full', 0 if little else 7, 64, little, signed, 1., 0.)
                  for little in (False, True) for signed in (False, True)]
        self.assert_decode({1: fields}, [1], synthetic([1]), 'decoded')

    def test_actual_published_layouts_synthetic_payloads(self):
        dbc = Path(__file__).resolve().parents[2]/'outputs/detector-engineering/autonomous/external_reference/anonymized.dbc'
        messages = parse(dbc.read_text()); ids = sorted(messages)
        self.assertEqual(len(ids), 105)
        self.assertEqual(sum(map(len, messages.values())), 664)
        frames = synthetic(ids + [0x1ffffffe])
        for mode in ('raw', 'decoded'): self.assert_decode(messages, ids, frames, mode)

    def test_streaming_feature_parity_with_wide_field_and_ordering(self):
        for mode in ('raw', 'decoded'):
            f, reference, normalization = fixture(mode)
            messages = {1: [Signal('partial', 1, 5, True, False)], 737: [Signal('wide', 0, 42, True, False)]}
            packed = PackedLayout(messages, reference.vocab, mode)
            rows = np.array([17, 2, 2, 0, 9, 8, 4, 7, 16])
            for context in (False, True):
                expected = Capture(f, reference).build(rows, normalization, context)
                actual = StreamingCapture(f, packed).build(rows, normalization, context)
                for a, b in zip(expected, actual): np.testing.assert_array_equal(a, b)

    def test_invalid_payload_and_dlc_rejected(self):
        packed = PackedLayout({}, [1], 'raw'); f = synthetic([1])
        f['dlc'][0] = 9
        with self.assertRaises(ValueError): packed.decode(f)
        bad = np.zeros(1, [('payload', 'i4', (8,)), ('can_id', 'i8'), ('dlc', 'i4')])
        with self.assertRaises(ValueError): packed.decode(bad)


if __name__ == '__main__': unittest.main()
