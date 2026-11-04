"""Pure invented arithmetic oracle: empty strata, unknowns, full denominators."""
from copy import deepcopy
from wire_coordinate_context_010 import active_fields
from predictive_transport_capture_011 import capture_report, class_report


def run():
    target = active_fields(256, 'BYTE', 1)[0]
    order = ('a', 'b', 'c', 'd')
    rates = dict(null_native=1., context_native=.5, context_bits=1.2)

    def report(capture, range_rows):
        def group(rows):
            return dict(opportunities=rows, active_bits=8*rows,
                        prediction_available=rows,
                        total_nll={arm: rate*rows*8 for arm, rate in rates.items()})
        head = dict(rows=100, groups=dict(full=group(100), count_floor_failure=group(0),
                    range_only_failure=group(range_rows), old_optimistic_pass=group(100-range_rows),
                    raw_bit_novel=group(10), codeword_novel=group(10)))
        unknown = 2 if capture == 'd' else 0
        return capture_report(capture, 'BYTE', tuple(c for c in order if c != capture),
                              ((target, head),), (target,), raw_rows=100+unknown,
                              raw_active_bits=8*(100+unknown), known_query_rows={256: 100},
                              unknown_rows=unknown, unknown_active_bits=unknown*8)
    reports = tuple(report(capture, 0 if capture == 'a' else 80) for capture in order)
    assert reports[0]['groups']['range_only_failure']['nll_per_bit']['context_native'] is None
    assert reports[3]['groups']['full']['active_bits'] == 816
    assert reports[3]['groups']['count_floor_failure']['unknown_active_bits'] == 16
    assert reports[3]['groups']['raw_bit_novel']['unknown_active_bits'] == 16
    assert reports[3]['groups']['codeword_novel']['unknown_active_bits'] == 16
    result = class_report('BYTE', reports, order)
    assert result['range_nonempty_captures'] == ('b', 'c', 'd')
    assert result['witness_captures'] == ('b', 'c', 'd')
    assert result['range_equal_nonempty_capture_nll']['context_native'] == .5
    assert result['supports_next_hypothesis_only'] is True
    assert result['detector_target_verified'] is False
    empty = class_report('BYTE', tuple(report(c, 0) for c in order), order)
    assert empty['range_equal_nonempty_capture_nll']['context_native'] is None
    assert empty['supports_next_hypothesis_only'] is False
    rejected = 0
    malformed = deepcopy(reports)
    malformed[0]['fitroles'] = ('a', 'b', 'c')
    for items in (malformed, reports[:3]):
        try:
            class_report('BYTE', items, order)
        except ValueError:
            rejected += 1
    assert rejected == 2
    return dict(passed=True, invented_only=True, pure_metadata_arithmetic=True,
                empty_strata_not_zero=True, all_four_captures_in_full_mean=True,
                unknown_uniform_loss_included=True, unknown_novelty_visible=True,
                no_vacuous_promotion=True, role_population_rejections=2,
                actual_source_membership_or_detector_target_verified=False)
