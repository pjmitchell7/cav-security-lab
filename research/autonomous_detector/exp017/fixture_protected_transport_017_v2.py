"""Invented-only fitting/choice/causal-mask qualification, never auto-executed."""
from dataclasses import dataclass, replace
import math
import protected_transport_fit_017 as transport
from protected_probability_017 import ARMS, prior_from_selected
from protected_transport_fit_017 import (choose_shortlist, choose_inner, fit_final,
                                         score_batch, NativeFit, _subset, _native)


@dataclass(frozen=True)
class Field:
    query: int
    bits: tuple
    signed: bool = False
    kind: str = 'numeric'

    @property
    def mask(self):
        return sum(1 << b for b in self.bits)


def make_view(roles, *, constant=False, singular=False):
    target = Field(7, tuple(range(8)))
    candidates = tuple(Field(q, tuple(range(8))) for q in (20, 21, 22, 23))
    ids, yy, xx = [], [], []
    for role in roles:
        for i in range(96):
            a, b = i % 8, (i//8) % 8
            c, d = (i*5+i//7) % 17, (i*3+i//5) % 13
            ids.append((role, i)); yy.append(42 if constant else 10+a+b)
            xx.append((a, a if singular else b, c, d))
    return dict(target=target, candidates=candidates, identities=tuple(ids),
                target_codes=tuple(yy), parent_codes=tuple(xx))


def run(np, *, log_ndtr):
    roles = ('fit_a', 'fit_b', 'fit_c')
    view = make_view(roles)
    shortlist = choose_shortlist(np, view, roles)['shortlist']
    assert len(shortlist) == 4
    # Common-mask tests deliberately use this supplied canonical list, so final
    # models' local indices are different from a ranking-dependent column map.
    shortlist = (3, 0, 2, 1)
    denominators = {r: 96*64 for r in roles}
    choice = choose_inner(np, view, roles, shortlist, denominators, log_ndtr=log_ndtr)
    assert choice['reason'] == 'SELECTED_INNER_ONLY'
    again = choose_inner(np, view, roles, shortlist, denominators, log_ndtr=log_ndtr)
    assert choice == again
    for size, name in ((1, 'single'), (2, 'pair')):
        possible = tuple(r for r in choice['records'] if r['valid'] and len(r['indices']) == size)
        assert choice[name] == min(possible, key=lambda r: (r['objective'], r['physical']))['indices']
        for record in possible:
            assert tuple(p['capture'] for p in record['captures']) == roles
            assert all(p['rows'] == 96 and p['available'] <= 96 for p in record['captures'])
    # Supplied-parameter mechanics exercise a single OUTSIDE the pair. This is
    # not a claim that inner selection learned this specific policy.
    supplied = dict(single=(2,), pair=(0, 1))
    model = fit_final(np, view, roles, shortlist, supplied)
    assert model.fit_available
    assert model.single == (2,) and model.pair == (1, 3)
    assert model.prior_probabilities == prior_from_selected(view['target_codes'], 8)
    y = np.asarray((12, 17, 15, 19), dtype=np.int64)
    codes = np.asarray(((3, 1, 5, 1), (4, 3, 6, 4), (5, 2, 7, 3), (6, 4, 8, 5)), dtype=np.int64)
    yes = np.ones(4, dtype=np.bool_)
    packet = score_batch(np, model, y, codes, yes, log_ndtr=log_ndtr)
    assert bool(np.all(packet['prediction_available']))
    bridge_checks = []

    def no_cdf(*args, **kwargs):
        raise AssertionError('Input-only shared fallback must precede ANY observed Gaussian PMF')

    def assert_prior_only(result, reason):
        assert not bool(np.any(result['prediction_available']))
        assert result['unavailable_reason'].tolist() == [reason]*len(y)
        assert all(bool(np.array_equal(result['losses'][arm], result['losses']['reference'])) for arm in ARMS)

    # One unsafe native arm suppresses ALL Q evaluations, including safe arms.
    unsafe_native = replace(model.null, parameters=(float(2**33), model.null.parameters[1],
                                                   model.null.parameters[2]))
    guarded = score_batch(np, replace(model, null=unsafe_native), y, codes, yes, log_ndtr=no_cdf)
    assert_prior_only(guarded, 3)
    bridge_checks.append('native_guard_before_any_pmf')
    # An unsafe bit arm likewise prevents the otherwise valid native CDF calls.
    intercepts, weights = model.bit_parameters
    unsafe_bits = (tuple(float(2**33) for _ in intercepts), weights)
    guarded = score_batch(np, replace(model, bit_parameters=unsafe_bits), y, codes, yes, log_ndtr=no_cdf)
    assert_prior_only(guarded, 3)
    bridge_checks.append('bit_guard_before_any_pmf')

    class InjectedCDFError(RuntimeError):
        pass

    def broken_cdf(*args, **kwargs):
        raise InjectedCDFError('Invented available Gaussian failure')

    failed_available = False
    try:
        score_batch(np, model, y, codes, yes, log_ndtr=broken_cdf)
    except InjectedCDFError:
        failed_available = True
    assert failed_available  # Must not return a reference-only packet.
    bridge_checks.append('available_cdf_exception_is_fatal')

    original_affine, original_bits = transport.fitting.fit_affine, transport.fitting.fit_bits
    fit_calls = dict(native=0, bit=0)

    def rejected_native(*args, **kwargs):
        fit_calls['native'] += 1
        return dict(status='fit_rejected', reason='INVENTED_NATIVE_REJECTION')

    def forbidden_bits(*args, **kwargs):
        fit_calls['bit'] += 1
        raise AssertionError('Native-invalid final bundle must skip bit optimization')

    try:
        transport.fitting.fit_affine = rejected_native
        transport.fitting.fit_bits = forbidden_bits
        rejected_model = fit_final(np, view, roles, shortlist, supplied)
    finally:
        transport.fitting.fit_affine, transport.fitting.fit_bits = original_affine, original_bits
    assert fit_calls['native'] > 0 and fit_calls['bit'] == 0
    assert not rejected_model.fit_available
    assert_prior_only(score_batch(np, rejected_model, y, codes, yes, log_ndtr=no_cdf), 1)
    bridge_checks.append('final_native_rejection_shared_prior_skips_bits')

    def rejected_bits(*args, **kwargs):
        fit_calls['bit'] += 1
        return dict(status='fit_rejected', reason='INVENTED_BIT_REJECTION')

    try:
        transport.fitting.fit_bits = rejected_bits
        rejected_model = fit_final(np, view, roles, shortlist, supplied)
    finally:
        transport.fitting.fit_bits = original_bits
    assert fit_calls['bit'] == 1 and not rejected_model.fit_available
    assert_prior_only(score_batch(np, rejected_model, y, codes, yes, log_ndtr=no_cdf), 1)
    bridge_checks.append('final_bit_rejection_shared_prior')
    assert transport.fitting.fit_affine is original_affine and transport.fitting.fit_bits is original_bits
    # Deliberately remove a NON-pair/NON-single training input. Distinct target
    # outcomes on these rows must still update P0, but no model design may use
    # them. Record actual delegated fitting extents, not just advertised counts.
    missing_training = dict(view)
    missing_training['parent_codes'] = tuple(
        tuple(None if j == 3 and identity[1] < 2 else v for j, v in enumerate(row))
        for identity, row in zip(view['identities'], view['parent_codes']))
    missing_training['target_codes'] = tuple(
        200+roles.index(identity[0]) if identity[1] < 2 else v
        for identity, v in zip(view['identities'], view['target_codes']))
    observed_fit_rows = dict(native=[], bit=[])

    def recording_native(*args, **kwargs):
        observed_fit_rows['native'].append(len(args[2]))
        return original_affine(*args, **kwargs)

    def recording_bits(*args, **kwargs):
        observed_fit_rows['bit'].append(len(args[2]))
        return original_bits(*args, **kwargs)

    try:
        transport.fitting.fit_affine = recording_native
        transport.fitting.fit_bits = recording_bits
        missing_fit = fit_final(np, missing_training, roles, shortlist, supplied)
    finally:
        transport.fitting.fit_affine, transport.fitting.fit_bits = original_affine, original_bits
    assert missing_fit.fit_available and missing_fit.selected_rows == 288
    assert missing_fit.matched_capture_counts == tuple((r, 94) for r in roles)
    assert observed_fit_rows == dict(native=[282, 282, 282], bit=[282])
    all_y = missing_training['target_codes']
    common_y = tuple(v for identity, v in zip(view['identities'], all_y) if identity[1] >= 2)
    assert missing_fit.prior_probabilities == prior_from_selected(all_y, 8)
    assert missing_fit.prior_probabilities != prior_from_selected(common_y, 8)
    bridge_checks.append('prior_includes_training_rows_excluded_from_all_designs')
    poisoned = codes.copy(); poisoned[0, 0] = -1  # input NOT in pair or single
    complete = yes.copy(); complete[0] = False
    missing = score_batch(np, model, y, poisoned, complete, log_ndtr=log_ndtr)
    assert missing['unavailable_reason'][0] == 2
    assert all(missing['losses'][arm][0] == missing['losses']['reference'][0] for arm in ARMS)
    assert all(bool(np.array_equal(missing['losses'][arm][1:], packet['losses'][arm][1:])) for arm in ARMS)
    # Fitting-only prior/parameters cannot change when heldout values change.
    train = roles[:2]
    training = _subset(view, train)
    fitted = _native(np, training, train, shortlist, (0, 1), lambda: None)
    altered = dict(view)
    altered['target_codes'] = tuple(255 if identity[0] == roles[2] else v
                                    for identity, v in zip(view['identities'], view['target_codes']))
    other = _subset(altered, train)
    assert prior_from_selected(training['target_codes'], 8) == prior_from_selected(other['target_codes'], 8)
    assert fitted == _native(np, other, train, shortlist, (0, 1), lambda: None)
    # Same mechanics for word targets, including both censored native endpoints.
    word_view = dict(view, target=Field(7, tuple(range(16))))
    word_model = fit_final(np, word_view, roles, shortlist, supplied)
    assert word_model.fit_available
    word_y = np.asarray((0, 65535, 15, 19), dtype=np.int64)
    word_packet = score_batch(np, word_model, word_y, codes, yes, log_ndtr=log_ndtr)
    assert bool(np.all(word_packet['prediction_available']))
    assert all(bool(np.all(np.isfinite(word_packet['losses'][arm]))) for arm in ARMS)
    rejects = 0
    try:
        score_batch(np, model, y, poisoned, yes, log_ndtr=log_ndtr)
    except ValueError:
        rejects += 1
    poisoned[0, 0] = 256
    try:
        score_batch(np, model, y, poisoned, complete, log_ndtr=log_ndtr)
    except ValueError:
        rejects += 1
    constant = make_view(roles, constant=True)
    ranked = choose_shortlist(np, constant, roles)
    assert ranked['shortlist'] == (0, 1, 2, 3)
    assert all(r['association_numerator'] == 0 for r in ranked['reports'])
    no = choose_inner(np, constant, roles, shortlist, denominators, log_ndtr=log_ndtr)
    assert no['reason'] == 'NO_TWO_INPUT_TEST'
    no_model = fit_final(np, constant, roles, shortlist, no)
    fallback = score_batch(np, no_model, y, codes, yes, log_ndtr=log_ndtr)
    assert not bool(np.any(fallback['prediction_available']))
    assert all(bool(np.array_equal(fallback['losses'][arm], fallback['losses']['reference'])) for arm in ARMS)
    one = choose_inner(np, view, roles, (0,), denominators, log_ndtr=log_ndtr)
    assert one['reason'] == 'NO_TWO_INPUT_TEST'
    singular = make_view(roles, singular=True)
    bad = choose_inner(np, singular, roles, (0, 1), denominators, log_ndtr=log_ndtr)
    assert bad['reason'] == 'NO_INNER_VALID_PAIR_OR_SINGLE'
    assert any(not r['valid'] and len(r['indices']) == 2 for r in bad['records'])
    try:
        choose_inner(np, view, ('fit_a', 'fit_b', 'OUTER_FORBIDDEN'), shortlist,
                     dict(fit_a=1, fit_b=1, OUTER_FORBIDDEN=1), log_ndtr=log_ndtr)
    except ValueError:
        rejects += 1
    assert rejects == 3
    return dict(passed=True, selected_rows=288, deterministic_inner_policies=len(choice['records']),
                injected_bridge_checks=tuple(bridge_checks),
                rejects=rejects, scope='Invented supplied fitting mechanics only; no ROAD or operational evidence')
