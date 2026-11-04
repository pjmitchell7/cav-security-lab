"""Draft capture/class arithmetic, including unknowns and empty strata.

Pure Python, no source I/O or authority. Independent raw provenance, head
membership and frame geometry remain owned-runner and review obligations.
"""
import math
from coordinate_parent_rank_011 import need
from predictive_transport_reduce_011 import ARMS

GROUPS = ('full', 'count_floor_failure', 'range_only_failure',
          'old_optimistic_pass', 'raw_bit_novel', 'codeword_novel')


def capture_report(capture, partition, fitroles, field_reports, expected_fields, *,
                   raw_rows, raw_active_bits, known_query_rows,
                   unknown_rows, unknown_active_bits):
    need(capture not in fitroles and len(fitroles) == 3, 'Disjoint whole heldout role')
    numbers = (raw_rows, raw_active_bits, unknown_rows, unknown_active_bits)
    need(all(type(n) is int and n >= 0 for n in numbers) and
         raw_active_bits <= raw_rows*64 and unknown_rows <= raw_rows and
         unknown_active_bits <= unknown_rows*64 and unknown_active_bits <= raw_active_bits,
         'Independent complete classic-CAN frame/bit counters')
    need(all(type(n) is int and n >= 0 for n in known_query_rows.values()) and
         sum(known_query_rows.values()) + unknown_rows == raw_rows,
         'Independent known-query and unknown rows conserve every frame, including DLC0')
    records = tuple(field_reports)
    need(tuple(field for field, report in records) == tuple(expected_fields) and
         len(set(field.key for field in expected_fields)) == len(expected_fields),
         'Complete canonical head inventory, including heads with zero opportunities')
    need({field.query for field in expected_fields} == set(known_query_rows),
         'Every declared head belongs to a retained known query')
    for field, report in records:
        need(type(report['rows']) is int and 0 <= report['rows'] <= known_query_rows[field.query]
             and report['groups']['full']['opportunities'] == report['rows'],
             'Each complete head population fits the independently counted query rows')
        for name in GROUPS:
            piece = report['groups'][name]
            need(type(piece['opportunities']) is int and 0 <= piece['opportunities'] <= report['rows']
                 and piece['active_bits'] == piece['opportunities'] * len(field.bits),
                 'Head stratum opportunities conserve exact physical-bit units')
    groups = {}
    for name in GROUPS:
        pieces = tuple(report['groups'][name] for field, report in records)
        unknown_in_group = name in ('full', 'count_floor_failure',
                                     'raw_bit_novel', 'codeword_novel')
        extra = unknown_active_bits if unknown_in_group else 0
        bits = sum(piece['active_bits'] for piece in pieces) + extra
        losses = {arm: math.fsum([*(piece['total_nll'][arm] for piece in pieces),
                                 extra * math.log(2.)]) for arm in ARMS}
        need(all(math.isfinite(value) and value >= 0 for value in losses.values()),
             'Finite complete all-arm losses')
        groups[name] = dict(active_bits=bits, total_nll=losses,
                            nll_per_bit={arm: loss/bits if bits else None
                                         for arm, loss in losses.items()},
                            known_head_opportunities=sum(piece['opportunities'] for piece in pieces),
                            prediction_available_known_head_opportunities=sum(
                                piece['prediction_available'] for piece in pieces),
                            unknown_active_bits=extra)
    need(groups['full']['active_bits'] == raw_active_bits,
         'Known head bits plus unknown bits equal independent raw DLC sum')
    need(sum(groups[name]['active_bits'] for name in
             ('count_floor_failure', 'range_only_failure', 'old_optimistic_pass'))
         == raw_active_bits, 'Old-policy strata partition all physical bits')
    for arm in ARMS:
        reconstructed = math.fsum(groups[name]['total_nll'][arm] for name in
                    ('count_floor_failure', 'range_only_failure', 'old_optimistic_pass'))
        # Different legal F64 reduction groupings need not be bit-identical.
        need(math.isclose(reconstructed, groups['full']['total_nll'][arm],
                          rel_tol=1e-12, abs_tol=1e-12), 'Stratum loss conservation')
    return dict(capture=capture, partition=partition, fitroles=fitroles,
                raw_rows=raw_rows, raw_active_bits=raw_active_bits,
                unknown_rows=unknown_rows, unknown_active_bits=unknown_active_bits,
                groups=groups, operational_evidence_certified=False)


def class_report(partition, reports, capture_order):
    need(type(capture_order) is tuple and len(capture_order) == 4 and
         tuple(report['capture'] for report in reports) == capture_order,
         'All four canonical heldout captures, no selected population')
    for report in reports:
        need(report['partition'] == partition and tuple(report['fitroles']) ==
             tuple(c for c in capture_order if c != report['capture']),
             'Same class, complete disjoint three-role models')
        need(report['groups']['full']['active_bits'] > 0, 'No vacuous full-capture mean')
    nonempty = tuple(report for report in reports
                     if report['groups']['range_only_failure']['active_bits'] > 0)
    full = {arm: math.fsum(report['groups']['full']['nll_per_bit'][arm]
                           for report in reports)/4 for arm in ARMS}
    ranges = {arm: math.fsum(report['groups']['range_only_failure']['nll_per_bit'][arm]
                             for report in nonempty)/len(nonempty) if nonempty else None
              for arm in ARMS}
    controls = ('null_native', 'context_bits')
    improves_full = all(full['context_native'] < full[control] for control in controls)
    improves_range = len(nonempty) >= 2 and all(
        ranges['context_native'] < ranges[control] for control in controls)
    concentration = all(
        report['groups'][group]['nll_per_bit']['context_native'] <=
        report['groups'][group]['nll_per_bit'][control] + math.log(4.)
        for report in reports for group in ('full', 'range_only_failure')
        if report['groups'][group]['active_bits'] > 0 for control in controls)
    witnesses = tuple(report['capture'] for report in reports if
                     report['groups']['range_only_failure'][
                         'prediction_available_known_head_opportunities'] >= 64)
    return dict(partition=partition, full_equal_capture_nll=full,
                range_equal_nonempty_capture_nll=ranges,
                range_nonempty_captures=tuple(report['capture'] for report in nonempty),
                witness_captures=witnesses, improves_full=improves_full,
                improves_entire_range_stratum=improves_range,
                concentration_guard_passed=concentration,
                supports_next_hypothesis_only=bool(improves_full and improves_range and
                                                  concentration and len(witnesses) >= 2),
                operational_evidence_certified=False, detector_target_verified=False)
