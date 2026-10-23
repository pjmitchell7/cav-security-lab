"""Behavioral checks for causal representation; no model fitting."""
import unittest
import numpy as np
from decoder import Signal
from features import Layout, Capture

DTYPE = [('timestamp', 'f8'), ('can_id', 'i8'), ('dlc', 'i2'), ('payload', 'u1', (8,)), ('label', 'i1')]


def frames():
    f = np.zeros(7, DTYPE)
    f['timestamp'] = [0, 0, .2, .3, .4, 2, 2.1]
    f['can_id'] = [1, 2, 1, 2, 1, 1, 99]
    f['dlc'] = 8
    f['payload'] = np.arange(56, dtype=np.uint8).reshape(7, 8)
    return f


def norm(layout):
    return {int(i): {'mean': np.zeros(layout.slots), 'scale': np.ones(layout.slots)} for i in layout.vocab}


class CausalFeaturesTests(unittest.TestCase):
    def test_current_and_future_are_not_inputs(self):
        f = frames(); layout = Layout({}, [1, 2], 'raw')
        before = Capture(f, layout).build(np.array([2]), norm(layout), True)
        f['payload'][2:] ^= 255
        after = Capture(f, layout).build(np.array([2]), norm(layout), True)
        np.testing.assert_array_equal(before[0], after[0])
        self.assertFalse(np.array_equal(before[1], after[1]))

    def test_equal_timestamp_uses_ordinal(self):
        f = frames(); layout = Layout({}, [1, 2], 'raw')
        x, _, _, _ = Capture(f, layout).build(np.array([0, 1]), norm(layout), True)
        base = 2 * (2 * layout.slots + 2)
        self.assertTrue(np.all(x[0] == 0))
        np.testing.assert_array_equal(x[1, base:base+8], f['payload'][0])
        self.assertTrue(np.all(x[1, base+8:base+16] == 0))

    def test_gap_resets_all_sources_and_samples_keep_first(self):
        f = frames(); layout = Layout({}, [1, 2], 'raw'); cap = Capture(f, layout)
        x, _, _, _ = cap.build(np.array([5]), norm(layout), True)
        self.assertTrue(np.all(x == 0))
        np.testing.assert_array_equal(cap.sample(1, 3), [0, 2, 5])
        self.assertEqual(cap.sample(1, 1)[0], 0)

    def test_decoded_and_residual_cover_every_payload_bit(self):
        # Mixed endianness, partial bytes, and an undecoded filler ID.
        signals = [Signal('anonymous_a', 0, 3, True, False), Signal('anonymous_b', 15, 5, False, False)]
        layout = Layout({1: signals}, [1, 2], 'decoded')
        covered = set()
        for s in layout.specs:
            if s['can_id'] != 1:
                continue
            if s['kind'] == 'signal': covered.update(s['positions'])
            else: covered.update(8*s['byte']+b for b in range(8) if s['mask'] & (1 << b))
        self.assertEqual(covered, set(range(64)))
        f = frames(); value, active = layout.decode(f)
        for spec in layout.specs:
            if spec['can_id'] == 1 and spec['kind'] == 'byte':
                self.assertEqual(value[0, spec['slot']], int(f['payload'][0, spec['byte']]) & spec['mask'])
        self.assertEqual(len(layout.groups[2]), 8)
        np.testing.assert_array_equal(value[1, :8], f['payload'][1])
        self.assertTrue(active[1, :8].all())

    def test_unknown_id_explicit_and_short_dlc_masked(self):
        f = frames(); f['dlc'][2] = 1
        layout = Layout({}, [1, 2], 'raw')
        _, y, active, code = Capture(f, layout).build(np.array([2, 6]), norm(layout), True)
        np.testing.assert_array_equal(code, [1, 0])
        self.assertTrue(active[0, 0]); self.assertFalse(active[0, 1:].any())
        self.assertFalse(active[1].any()); self.assertTrue(np.all(y[1] == 0))

    def test_target_history_shared_and_normalization_applied(self):
        f = frames(); layout = Layout({}, [1, 2], 'raw'); normalization = norm(layout)
        normalization[1] = {'mean': np.full(8, 2), 'scale': np.full(8, 2)}
        cap = Capture(f, layout); rows = np.array([0, 2, 4])
        own = cap.build(rows, normalization, False); context = cap.build(rows, normalization, True)
        np.testing.assert_array_equal(own[0], context[0][:, :own[0].shape[1]])
        for a, b in zip(own[1:], context[1:]): np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(own[0][2, :8], (f['payload'][2].astype(float)-2)/2)
        start = 2*layout.slots+2
        np.testing.assert_array_equal(own[0][2, start:start+8], (f['payload'][0].astype(float)-2)/2)

    def test_attack_labels_are_not_feature_policy(self):
        f = frames(); layout = Layout({}, [1, 2], 'raw')
        original = Capture(f, layout).build(np.array([2, 4]), norm(layout), True)
        f['label'] = 1
        changed = Capture(f, layout).build(np.array([2, 4]), norm(layout), True)
        for a, b in zip(original, changed): np.testing.assert_array_equal(a, b)

    def test_malformed_frames_and_normalization_rejected(self):
        layout = Layout({}, [1, 2], 'raw')
        for field, value in [('timestamp', np.nan), ('can_id', -1), ('dlc', 9)]:
            f = frames(); f[field][0] = value
            with self.assertRaises(ValueError): Capture(f, layout)
        f = frames(); f['timestamp'][2] = -1
        with self.assertRaises(ValueError): Capture(f, layout)
        cap = Capture(frames(), layout); normalization = norm(layout); normalization[1]['scale'][0] = 0
        with self.assertRaises(ValueError): cap.build(np.array([2]), normalization, False)

    def test_wide_field_centered_before_float32_conversion(self):
        layout = Layout({1: [Signal('wide', 0, 42, True, False)]}, [1], 'decoded')
        f = np.zeros(3, DTYPE)
        f['timestamp'] = [0, .1, .2]; f['can_id'] = 1; f['dlc'] = 8
        baseline = 2**41
        for row, value in enumerate([baseline, baseline+1, baseline+2]):
            f['payload'][row] = np.frombuffer(value.to_bytes(8, 'little'), dtype=np.uint8)
        decoded, _ = layout.decode(f)
        self.assertEqual(decoded.dtype, np.float64)
        np.testing.assert_array_equal(decoded[:, 0], [baseline, baseline+1, baseline+2])
        normalization = norm(layout); normalization[1]['mean'][0] = baseline
        cap = Capture(f, layout)
        own, y, _, _ = cap.build(np.array([1, 2]), normalization, False)
        self.assertEqual(y.dtype, np.float32)
        self.assertEqual(own.dtype, np.float32)
        np.testing.assert_array_equal(y[:, 0], [1, 2])
        np.testing.assert_array_equal(own[:, 0], [0, 1])
        context = cap.build(np.array([1, 2]), normalization, True)[0]
        global_start = 4 * layout.slots + 4
        np.testing.assert_array_equal(context[:, global_start], [0, 1])


if __name__ == '__main__':
    unittest.main()
