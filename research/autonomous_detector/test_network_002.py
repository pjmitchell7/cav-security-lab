"""002 invented CPU fixtures only. No real inputs, checkpoint or training runs."""
import copy
import itertools
import math
import unittest
import torch
from network_002 import (ChangeNetwork, ConditionNetwork, change_targets, dlc_bit_mask,
    payload_bits, jeffreys_bit_logits, masked_row_bce, native_field_log_mass,
    bit_negative_log_mass, shared_uniform_ratio)


def bases(vocab=3):
    count = torch.full((vocab+1, 64), 100, dtype=torch.int64); count[0] = 0
    return torch.zeros_like(count, dtype=torch.float32), count


def b_inputs(rows=1):
    ids = torch.ones(rows, dtype=torch.int64)
    target = torch.zeros(rows, 64, dtype=torch.bool); target[:, 12] = True
    payload = torch.tensor([[0x81, 0x11, 0xA5, 0, 0, 0, 0, 0]], dtype=torch.uint8).repeat(rows, 1)
    return dict(query_id=ids, field_codes=torch.ones(rows, dtype=torch.int64),
        target_mask=target, alias_mask=torch.zeros_like(target), current_bits=payload_bits(payload),
        current_mask=torch.ones(rows, 64, dtype=torch.bool), current_dlc=torch.full((rows,), 8, dtype=torch.int64),
        history_bits=torch.zeros(rows, 3, 64, dtype=torch.bool),
        history_masks=torch.ones(rows, 3, 64, dtype=torch.bool),
        history_id_codes=torch.arange(1, 4, dtype=torch.int64)[None].repeat(rows, 1),
        history_age_seconds=torch.full((rows, 3), .1, dtype=torch.float64),
        history_present=torch.ones(rows, 3, dtype=torch.bool), history_dlc=torch.full((rows, 3), 8, dtype=torch.int64),
        task_qualified=torch.ones(rows, dtype=torch.bool), metadata_only=torch.zeros(rows, dtype=torch.bool))


class Network002Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_physical_bit_order_is_distinctive(self):
        bits = payload_bits(torch.tensor([[0x81, 0x12, 0, 0, 0, 0, 0, 0]], dtype=torch.uint8))
        self.assertEqual(torch.where(bits[0])[0].tolist(), [0, 7, 9, 12])

    def test_A_fresh_complement_and_ordinal_shift_invariance(self):
        model = ChangeNetwork(*bases())
        def fresh(shift, complement):
            records = [(shift+i, torch.tensor([[(i*17+j*29)%256 for j in range(8)]], dtype=torch.uint8)) for i in range(3)]
            query = shift+2
            current = payload_bits(next(p for ordinal, p in records if ordinal == query))
            previous = [payload_bits(p) for ordinal, p in records if ordinal < query][-2:][::-1]
            lag = torch.stack(previous, dim=1)
            if complement:
                fixed = payload_bits(torch.tensor([[0x81, 0x12, 0x55, 0, 0, 0, 0, 0]], dtype=torch.uint8))
                current = current ^ fixed; lag = lag ^ fixed[:, None]
            mask = torch.ones(1, 64, dtype=torch.bool); lagmask = mask[:, None].repeat(1, 2, 1)
            presence = torch.ones(1, 2, dtype=torch.bool)
            change = change_targets(current, lag, mask, lagmask, presence)
            args = dict(id_codes=torch.tensor([1]), previous_xor=change['previous_xor'], current_mask=mask,
                lag_masks=lagmask, ages=torch.tensor([[.1, .2]], dtype=torch.float64), presence=presence,
                dlc=torch.tensor([[8, 8, 8]]))
            return args, change
        a, ta = fresh(0, False); b, tb = fresh(10000, True)
        self.assertTrue(torch.equal(ta['target'], tb['target']))
        for key in a:
            self.assertTrue(torch.equal(a[key], b[key]), key)
        self.assertTrue(torch.equal(model(**a)['logits'], model(**b)['logits']))

    def test_A_missing_history_and_fitting_support_explicit(self):
        base, count = bases(); count[1, 0] = 0
        model = ChangeNetwork(base, count)
        args = dict(id_codes=torch.tensor([1]), previous_xor=torch.zeros(1, 64),
            current_mask=torch.ones(1, 64, dtype=torch.bool), lag_masks=torch.ones(1, 2, 64, dtype=torch.bool),
            ages=torch.zeros(1, 2), presence=torch.ones(1, 2, dtype=torch.bool), dlc=torch.tensor([[8, 8, 8]]))
        value = model(**args)
        self.assertFalse(value['available'][0, 0]); self.assertTrue(value['history_warning'][0])
        args['presence'][:, 0] = False
        value = model(**args)
        self.assertFalse(value['row_available'][0]); self.assertTrue(value['history_warning'][0])
        nll = bit_negative_log_mass(value['logits'], torch.zeros(1, 64), value['available'])
        self.assertTrue(torch.isnan(nll).all())

    def test_row_loss_weights_rows_not_number_of_bits(self):
        logits = torch.zeros(2, 64); logits[0, 0] = -2
        targets = torch.ones_like(logits)
        mask = torch.ones_like(logits, dtype=torch.bool); mask[0, 1:] = False
        result = masked_row_bce(logits, targets, mask)
        expected = (torch.nn.functional.softplus(torch.tensor(2.))+math.log(2))/2
        self.assertTrue(torch.allclose(result['loss'], expected))
        empty = masked_row_bce(logits, targets, torch.zeros_like(mask))
        self.assertIsNone(empty['loss']); self.assertEqual(empty['available_rows'], 0)

    def test_A_absent_lag_two_metadata_is_masked_before_encoder(self):
        model = ChangeNetwork(*bases())
        args = dict(id_codes=torch.tensor([1]), previous_xor=torch.ones(1, 64),
            current_mask=torch.ones(1, 64, dtype=torch.bool), lag_masks=torch.ones(1, 2, 64, dtype=torch.bool),
            ages=torch.tensor([[.1, 99.]]), presence=torch.tensor([[True, False]]), dlc=torch.tensor([[8, 8, 8]]))
        changed = copy.deepcopy(args)
        changed['previous_xor'][:] = 0; changed['ages'][0, 1] = 0
        changed['lag_masks'][:, 1] = False; changed['dlc'][0, 2] = 0
        self.assertTrue(torch.equal(model(**args)['logits'], model(**changed)['logits']))

    def test_B_current_target_alias_and_own_history_invariance(self):
        model = ConditionNetwork(*bases(), field_count=2).eval()
        args = b_inputs(); args['alias_mask'][:, 8] = True
        changed = copy.deepcopy(args)
        changed['current_bits'][:, [12, 8]] = ~changed['current_bits'][:, [12, 8]]
        changed['history_bits'][:, 0] = True
        changed['history_masks'][:, 0] = False
        changed['history_age_seconds'][:, 0] = 99
        changed['history_present'][:, 0] = False
        changed['history_dlc'][:, 0] = 0
        before = []; after = []
        hook = model.current_encoder[0].register_forward_pre_hook(lambda m, inputs: before.append(inputs[0].detach().clone()))
        original = model(**args); hook.remove()
        hook = model.current_encoder[0].register_forward_pre_hook(lambda m, inputs: after.append(inputs[0].detach().clone()))
        actual = model(**changed); hook.remove()
        self.assertTrue(torch.equal(original['logits'], actual['logits']))
        self.assertTrue(torch.equal(before[0], after[0]))
        self.assertEqual(before[0][0, 12].item(), 0); self.assertEqual(before[0][0, 8].item(), 0)
        # Distinctive unmasked companionbit7 stays visible in the encoded input.
        self.assertEqual(before[0][0, 7].item(), 1)
        self.assertEqual(original['attention_weights'][0, 0].item(), 0)

    def test_B_metadata_has_no_payload_path(self):
        model = ConditionNetwork(*bases(), field_count=2).eval()
        args = b_inputs(); args['metadata_only'][:] = True
        changed = copy.deepcopy(args)
        changed['current_bits'] = ~changed['current_bits']; changed['history_bits'] = ~changed['history_bits']
        self.assertTrue(torch.equal(model(**args)['logits'], model(**changed)['logits']))
        self.assertTrue(torch.equal(model(**args)['available'], model(**changed)['available']))

    def test_B_deterministic_companion_positive_control(self):
        model = ConditionNetwork(*bases(), field_count=2).eval()
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()
            model.history_encoder[0].weight[0, 7] = 1
            model.head[0].weight[0, 64] = 1
            model.head[2].weight[12, 0] = 1
        args = b_inputs(); args['history_present'][:, 2] = False
        changed = copy.deepcopy(args); changed['history_bits'][:, 1, 7] = True
        low = model(**args); high = model(**changed)
        self.assertTrue(high['available'][0])
        self.assertGreater(high['logits'][0, 12].item(), low['logits'][0, 12].item()+1)
        changed['metadata_only'][:] = True
        self.assertTrue(torch.equal(low['logits'], model(**changed)['logits']))

    def test_B_shared_history_exact_forward_parity_and_stale_state_rejection(self):
        model = ConditionNetwork(*bases(), field_count=2).eval()
        args = b_inputs(rows=2); args['metadata_only'][1] = True
        keys = ('query_id', 'history_bits', 'history_masks', 'history_id_codes', 'history_age_seconds',
                'history_present', 'history_dlc', 'metadata_only')
        state = model.encode_history(**{key: args[key] for key in keys})
        query = {key: args[key] for key in ('field_codes', 'target_mask', 'alias_mask', 'current_bits',
                                           'current_mask', 'current_dlc', 'task_qualified')}
        direct = model(**args)
        shared = model.forward_queries(state, torch.arange(2), **query)
        self.assertTrue(torch.equal(direct['logits'], shared['logits']))
        self.assertTrue(torch.equal(direct['available'], shared['available']))
        with torch.no_grad():
            model.head[2].weight.add_(.01)
        with self.assertRaises(ValueError):
            model.forward_queries(state, torch.arange(2), **query)

    def test_B_missing_required_observation_is_not_healthy_zero(self):
        model = ConditionNetwork(*bases(), field_count=2)
        args = b_inputs(); args['current_mask'][:] = False; args['current_mask'][:, 12] = True
        args['history_present'][:] = False
        value = model(**args)
        self.assertFalse(value['available'][0]); self.assertFalse(value['companion_available'][0])
        mass = native_field_log_mass(value['logits'], args['current_bits'], args['target_mask'], args['current_mask'], value['available'])
        self.assertTrue(torch.isnan(mass['log_mass'][0]))
        ratio = shared_uniform_ratio(mass['log_mass'], mass['log_mass'], mass['width'], mass['available'])
        self.assertTrue(torch.isnan(ratio['score'][0]))

    def test_B_history_parameter_replacement_rejects_equal_version(self):
        model = ConditionNetwork(*bases(), field_count=2)
        args = b_inputs()
        keys = ('query_id', 'history_bits', 'history_masks', 'history_id_codes',
                'history_age_seconds', 'history_present', 'history_dlc', 'metadata_only')
        state = model.encode_history(**{key: args[key] for key in keys})
        old = model.history_encoder[0].weight
        replacement = torch.nn.Linear(147, 32).weight
        self.assertEqual(old._version, replacement._version)
        model.history_encoder[0].weight = replacement
        query = {key: args[key] for key in ('field_codes', 'target_mask', 'alias_mask',
                 'current_bits', 'current_mask', 'current_dlc', 'task_qualified')}
        with self.assertRaisesRegex(ValueError, 'unchanged weights'):
            model.forward_queries(state, torch.tensor([0]), **query)

    def test_B_buffer_replacement_and_dtype_conversion_reject_stale_history(self):
        for change in ('buffer', 'dtype'):
            model = ConditionNetwork(*bases(), field_count=2)
            args = b_inputs()
            keys = ('query_id', 'history_bits', 'history_masks', 'history_id_codes',
                    'history_age_seconds', 'history_present', 'history_dlc', 'metadata_only')
            state = model.encode_history(**{key: args[key] for key in keys})
            if change == 'buffer':
                replacement = model.base_logits.clone()
                self.assertEqual(replacement._version, model.base_logits._version)
                model.base_logits = replacement
            else:
                model.double()
            query = {key: args[key] for key in ('field_codes', 'target_mask', 'alias_mask',
                     'current_bits', 'current_mask', 'current_dlc', 'task_qualified')}
            with self.assertRaisesRegex(ValueError, 'unchanged weights'):
                model.forward_queries(state, torch.tensor([0]), **query)

    def test_B_repeated_fields_row_modality_shared_forward_and_gradient_parity(self):
        shared_model = ConditionNetwork(*bases(), field_count=2)
        direct_model = copy.deepcopy(shared_model)
        # Four row/modality states: two source rows, each full and metadata.
        args = b_inputs(rows=4)
        args['metadata_only'][:] = torch.tensor([False, True, False, True])
        args['history_bits'][2:, 1, 7] = True
        args['current_bits'][2:, 3] = True
        rows = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
        fields = torch.tensor([1, 2, 1]*4)
        target = torch.zeros(12, 64, dtype=torch.bool)
        for i in range(12):
            target[i, (12, 7, 3)[i % 3]] = True
        history_keys = ('query_id', 'history_bits', 'history_masks', 'history_id_codes',
                        'history_age_seconds', 'history_present', 'history_dlc', 'metadata_only')
        state = shared_model.encode_history(**{key: args[key] for key in history_keys})
        shared = shared_model.forward_queries(state, rows, fields, target,
            torch.zeros_like(target), args['current_bits'], args['current_mask'],
            args['current_dlc'], torch.ones(12, dtype=torch.bool))
        expanded = {key: value[rows] for key, value in args.items()}
        expanded['field_codes'] = fields; expanded['target_mask'] = target
        direct = direct_model(**expanded)
        self.assertTrue(torch.equal(shared['available'], direct['available']))
        torch.testing.assert_close(shared['logits'], direct['logits'], rtol=0, atol=1e-7)
        # Unequal per-query weights ensure the shared backward sums every use.
        weights = torch.arange(1, 13, dtype=torch.float32)[:, None]/12
        (shared['logits']*weights).sum().backward()
        (direct['logits']*weights).sum().backward()
        for (name, actual), (_, expected) in zip(shared_model.named_parameters(), direct_model.named_parameters()):
            self.assertIsNotNone(actual.grad, name)
            torch.testing.assert_close(actual.grad, expected.grad, rtol=2e-5, atol=2e-6, msg=name)

    def test_native_noncontiguous_field_mass_normalizes_exact_measure(self):
        logits = torch.zeros(1, 64, dtype=torch.float64); logits[0, 0] = math.log(3); logits[0, 12] = -math.log(3)
        mask = torch.zeros(1, 64, dtype=torch.bool); mask[:, [0, 12]] = True
        probabilities = []
        for values in itertools.product((0., 1.), repeat=2):
            bits = torch.zeros(1, 64, dtype=torch.float64); bits[0, [0, 12]] = torch.tensor(values, dtype=torch.float64)
            result = native_field_log_mass(logits, bits, mask, mask, torch.tensor([True]))
            probabilities.append(result['log_mass'].exp()[0])
            self.assertEqual(result['width'][0].item(), 2)
        self.assertAlmostEqual(torch.stack(probabilities).sum().item(), 1., places=14)

    def test_uniform_ratio_null_prior_and_no_width_dilution(self):
        pc = torch.tensor([math.log(.2), -torch.inf, -100.], dtype=torch.float64)
        pm = torch.tensor([math.log(.2), -torch.inf, math.log(.5)], dtype=torch.float64)
        widths = torch.tensor([1, 64, 8]); available = torch.ones(3, dtype=torch.bool)
        result = shared_uniform_ratio(pc, pm, widths, available)
        self.assertEqual(result['score'][0].item(), 0)
        self.assertEqual(result['score'][1].item(), 0)
        self.assertEqual(result['conditional_prior_responsibility'][1].item(), 1)
        expected = math.log(.95*.5+.05/256)-math.log(.95*math.exp(-100)+.05/256)
        self.assertAlmostEqual(result['score'][2].item(), expected, places=13)
        self.assertGreater(result['score'][2].item(), expected/8)
        self.assertTrue(torch.allclose(result['conditional_learned_responsibility']+result['conditional_prior_responsibility'], torch.ones(3, dtype=torch.float64)))

    def test_schema_rejects_mask_beyond_DLC_and_invalid_bits(self):
        model = ConditionNetwork(*bases(), field_count=2)
        args = b_inputs(); args['current_dlc'][:] = 0
        with self.assertRaises(ValueError):
            model(**args)
        args = b_inputs(); args['history_id_codes'][0, 2] = 2
        with self.assertRaises(ValueError):
            model(**args)

    def test_jeffreys_and_constant_empty_counts_are_finite(self):
        logits = jeffreys_bit_logits(torch.tensor([0, 0, 10]), torch.tensor([0, 10, 10]))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertEqual(logits[0].item(), 0)
        self.assertAlmostEqual(logits[1].item(), -math.log(21), places=6)
        self.assertAlmostEqual(logits[2].item(), math.log(21), places=6)


if __name__ == '__main__':
    unittest.main()
