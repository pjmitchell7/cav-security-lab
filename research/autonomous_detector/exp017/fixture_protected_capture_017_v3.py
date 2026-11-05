"""Invented result-state arithmetic only; no execution/import side effects."""
from copy import deepcopy
import math
from fractions import Fraction
from protected_capture_017_v2 import (ARMS, GROUPS, CAPTURES, capture_report,
                                    class_report, necessary_winter_rejection,
                                    _sum_interval, _mean_interval)

FIELD = (7, tuple(range(8)))


def head_report(n=128, *, perbit=None, cold=128, shift=128):
    perbit = dict(reference=2., null_native=1.8, single_native=1.6, pair_native=1., pair_bits=1.4) if perbit is None else perbit
    groups = {}
    for group in GROUPS:
        count = 0 if group == 'prediction_unavailable' else cold if group == 'cold_output_code' else shift if group == 'input_range_shift' else n
        total = {a: float(perbit[a]*count*8) for a in ARMS}
        groups[group] = dict(opportunities=count, active_bits=count*8, prediction_available=count,
                             unavailable_by_reason={'1': 0, '2': 0, '3': 0}, total_nll=total,
                             nll_per_active_bit={a: v/(count*8) if count else None for a, v in total.items()})
    return dict(rows=n, groups=groups)


def capture(c, *, perbit=None, cold=128, shift=128, complete=True, unknown=0):
    return capture_report(c, 'BYTE', tuple(r for r in CAPTURES if r != c),
                          ((FIELD, head_report(perbit=perbit, cold=cold, shift=shift)),), (FIELD,),
                          raw_rows=128+unknown, expected_raw_rows=128+unknown,
                          raw_active_bits=128*8+unknown*8, known_query_rows={7: 128},
                          known_query_active_bits={7: 128*8}, unknown_rows=unknown,
                          unknown_active_bits=unknown*8, complete=complete)


def run():
    rounding_cases = 0
    tiny = math.nextafter(0., 1.)
    for atoms, denominator in (((2.-2.**-52, 2.**-51), 24),
                               ((2.-2.**-52, 1./8.), 24),
                               ((0., 0.), 24), ((tiny, tiny), 24),
                               ((1.-2.**-53, 2.**-52), 3),
                               ((4.-2.**-51, 2.**-50), 7),
                               ((2.**-1022, tiny, tiny), 8)):
        total = math.fsum(atoms)
        point = total/denominator
        source_interval = _sum_interval(atoms)
        envelope = _mean_interval(source_interval, denominator, point, rounded_sum=total)
        exact = sum((Fraction.from_float(v) for v in atoms), Fraction(0))/denominator
        assert envelope[0] <= exact <= envelope[1]
        assert envelope[0] <= Fraction.from_float(point) <= envelope[1]
        assert envelope[0] <= source_interval[0]/denominator
        assert source_interval[1]/denominator <= envelope[1]
        rounding_cases += 1
    # Public capture path: two heads/three opportunities contribute x/y to24bits.
    # denominator. Every saved arm is identical; no artificial gain is allowed.
    x, y = 2.-2.**-52, 1./8.
    second = (8, tuple(range(8)))
    first_head, second_head = head_report(2, cold=2, shift=2), head_report(1, cold=1, shift=1)
    for head, width, atom in ((first_head, 8, x), (second_head, 8, y)):
        for name, piece in head['groups'].items():
            count = piece['opportunities']
            piece['active_bits'] = count*width
            piece['total_nll'] = {a: atom if count else 0. for a in ARMS}
            piece['nll_per_active_bit'] = {a: atom/(count*width) if count else None for a in ARMS}
    cancellation_reports = tuple(capture_report(c, 'BYTE', tuple(r for r in CAPTURES if r != c),
                       ((FIELD, first_head), (second, second_head)), (FIELD, second),
                       raw_rows=3, expected_raw_rows=3, raw_active_bits=24,
                       known_query_rows={7: 2, 8: 1}, known_query_active_bits={7: 16, 8: 8},
                       unknown_rows=0, unknown_active_bits=0) for c in CAPTURES)
    exact_mean = (Fraction.from_float(x)+Fraction.from_float(y))/24
    for report in cancellation_reports:
        point = report['groups']['full']['nll_per_bit']['reference']
        lo, hi = report['groups']['full']['nll_per_bit_intervals']['reference']
        assert lo <= exact_mean <= hi and lo <= Fraction.from_float(point) <= hi
    cancellation_class = class_report('BYTE', cancellation_reports)
    assert not cancellation_class['supports_next_hypothesis_only']
    lo, hi = cancellation_class['intervals']['full']['reference']
    assert lo <= exact_mean <= hi
    assert lo <= Fraction.from_float(cancellation_class['means']['full']['reference']) <= hi
    aggregate_reports = tuple(capture(c, perbit={a: value for a in ARMS})
                              for c, value in zip(CAPTURES, (x, y, 0., 0.)))
    aggregate = class_report('BYTE', aggregate_reports)
    exact_aggregate = sum((Fraction.from_float(r['groups']['full']['nll_per_bit']['reference'])
                           for r in aggregate_reports), Fraction(0))/4
    lo, hi = aggregate['intervals']['full']['reference']
    assert lo <= exact_aggregate <= hi
    assert lo <= Fraction.from_float(aggregate['means']['full']['reference']) <= hi
    good = tuple(capture(c) for c in CAPTURES)
    result = class_report('BYTE', good)
    assert result['state'] == 'PREDICTIVE_PREREQUISITE_ONLY'
    assert result['supports_next_hypothesis_only'] and all(result['strict_point_improvement'].values())
    assert not result['detector_target_verified'] and not result['operational_evidence_certified']
    assert all(result['means']['full']['pair_native'] < result['means']['full'][a]
               for a in ARMS if a != 'pair_native')
    # A reference bound or concentration pass is not predictive success.
    protected_bad = dict(reference=1., null_native=1.05, single_native=1.05,
                         pair_native=1.08, pair_bits=1.05)
    bad = tuple(capture(c, perbit=protected_bad) for c in CAPTURES)
    decision = class_report('BYTE', bad)
    assert all(not c['failed'] for name, c in decision['concentration'])
    assert decision['state'] == 'REJECTED_PREDICTIVE_GATES'
    assert not decision['supports_next_hypothesis_only']
    # Exact ties never count as strict improvement.
    tied = tuple(capture(c, perbit={a: 1. for a in ARMS}) for c in CAPTURES)
    assert class_report('BYTE', tied)['state'] == 'REJECTED_PREDICTIVE_GATES'
    for cold, shift in ((0, 128), (63, 128), (128, 63), (128, 0)):
        d = class_report('BYTE', tuple(capture(c, cold=cold, shift=shift) for c in CAPTURES))
        assert d['state'] == 'UNTESTED_MISSING_OPERATIVE_STRATUM'
        assert not d['supports_next_hypothesis_only']
        if cold == 0:
            assert d['means']['cold_output_code']['reference'] is None
    boundary = tuple(capture(c, cold=64, shift=64) for c in CAPTURES)
    assert class_report('BYTE', boundary)['supports_next_hypothesis_only']
    near = {a: math.nextafter(1., math.inf) for a in ARMS}
    near['pair_native'] = 1.
    ambiguous = class_report('BYTE', tuple(capture(c, perbit=near) for c in CAPTURES))
    assert all(ambiguous['strict_point_improvement'].values())
    assert ambiguous['state'] == 'UNVERIFIED_NUMERICAL_COMPARISON'
    assert class_report('BYTE', good[:2])['state'] == 'PARTIAL_NO_ADVANCE'
    assert class_report('BYTE', tuple(capture(c, complete=False) for c in CAPTURES))['state'] == 'PARTIAL_NO_ADVANCE'
    # Three very large gains cannot hide one capture's concentration damage.
    damaged = dict(reference=5., null_native=5., single_native=5., pair_native=4., pair_bits=2.)
    tremendous = dict(reference=5., null_native=5., single_native=5., pair_native=0.1, pair_bits=5.)
    reports = (capture(CAPTURES[0], perbit=damaged),)+tuple(capture(c, perbit=tremendous) for c in CAPTURES[1:])
    d = class_report('BYTE', reports)
    assert all(d['strict_point_improvement'].values()) and d['state'] == 'REJECTED_PREDICTIVE_GATES'
    assert necessary_winter_rejection(reports[0])['reject']
    partial_winter = capture(CAPTURES[0], perbit=damaged, complete=False)
    assert not necessary_winter_rejection(partial_winter)['reject']
    # Nominally exactly ln4 apart is NOT a separated concentration failure.
    # The actual public capture path supplies the overlapping rounding envelope.
    at_log4 = {a: 1. for a in ARMS}
    at_log4['pair_native'] = 1.+math.log(4.)
    ambiguous_winter = capture(CAPTURES[0], perbit=at_log4)
    necessary = necessary_winter_rejection(ambiguous_winter)
    assert necessary['concentration']['ambiguous']
    assert not necessary['concentration']['failed'] and not necessary['reject']
    assert not necessary['concentration']['passed']
    other_gain = dict(reference=2., null_native=1.8, single_native=1.6,
                      pair_native=.5, pair_bits=1.4)
    threshold_reports = (ambiguous_winter,)+tuple(capture(c, perbit=other_gain) for c in CAPTURES[1:])
    threshold_decision = class_report('BYTE', threshold_reports)
    assert not threshold_decision['supports_next_hypothesis_only']
    assert threshold_decision['state'] == 'UNVERIFIED_NUMERICAL_COMPARISON'
    # Unknown bits remain full+unavailable only, in all five arms identically;
    # they add zero known-head opportunities and zero available witnesses.
    unknown = capture(CAPTURES[0], unknown=3)
    assert unknown['raw_rows'] == 131 and unknown['raw_active_bits'] == 1048
    assert unknown['groups']['full']['unknown_active_bits'] == 24
    assert unknown['groups']['prediction_unavailable']['active_bits'] == 24
    assert unknown['groups']['prediction_unavailable']['known_head_opportunities'] == 0
    assert all(unknown['groups'][g]['unknown_active_bits'] == 0 for g in
               ('cold_output_code', 'input_range_shift', 'joint_input_code_novel'))
    assert unknown['groups']['cold_output_code']['prediction_available_known_head_opportunities'] == 128
    assert all(unknown['groups']['prediction_unavailable']['total_nll'][a] == 24*math.log(2.) for a in ARMS)
    # Unknown DLC0 is a frame, not an invented head opportunity or active bit.
    zero = capture_report(CAPTURES[0], 'BYTE', CAPTURES[1:], ((FIELD, head_report()),), (FIELD,),
                          raw_rows=129, expected_raw_rows=129, raw_active_bits=1024,
                          known_query_rows={7: 128}, known_query_active_bits={7: 1024},
                          unknown_rows=1, unknown_active_bits=0)
    assert zero['unknown_rows'] == 1 and zero['groups']['full']['active_bits'] == 1024
    empty_field = (8, tuple(range(8)))
    empty_retained = capture_report(CAPTURES[0], 'BYTE', CAPTURES[1:],
                          ((FIELD, head_report()), (empty_field, head_report(0, cold=0, shift=0))),
                          (FIELD, empty_field), raw_rows=128, expected_raw_rows=128,
                          raw_active_bits=1024, known_query_rows={7: 128, 8: 0},
                          known_query_active_bits={7: 1024, 8: 0}, unknown_rows=0, unknown_active_bits=0)
    assert empty_retained['groups']['full']['known_head_opportunities'] == 128
    rejected = 0
    for kind in ('dropped_head', 'fake_witness', 'negative_count', 'wrong_bits', 'duplicate_head'):
        head = head_report()
        fields = ((FIELD, head),)
        expected = (FIELD,)
        if kind == 'dropped_head':
            fields = (); expected = ()
        elif kind == 'fake_witness':
            head['groups']['full']['prediction_available'] = 0
        elif kind == 'negative_count':
            head['groups']['cold_output_code']['opportunities'] = -1
        elif kind == 'wrong_bits':
            head['groups']['full']['active_bits'] = 1023
        else:
            fields *= 2; expected *= 2
        try:
            capture_report(CAPTURES[0], 'BYTE', CAPTURES[1:], fields, expected,
                           raw_rows=128, expected_raw_rows=128, raw_active_bits=1024,
                           known_query_rows={7: 128}, known_query_active_bits={7: 1024},
                           unknown_rows=0, unknown_active_bits=0)
        except ValueError:
            rejected += 1
    assert rejected == 5
    return dict(passed=True, rejects=rejected, positive_class_cases=1,
                rounding_regression_cases=rounding_cases, public_cancellation_capture_and_class=True,
                scope='Invented arithmetic only; no actual population, prediction or detector claim')
