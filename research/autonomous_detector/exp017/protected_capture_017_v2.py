"""Pure017 complete-population capture arithmetic and conservative class gates.

No source I/O, numerical imports, fitting, scoring or operational authority.
Known head membership and raw/capture counters must be caller-authenticated.
Unknown policy: UNKNOWN_GROUP_POLICY_017_V1.json SHA951723b4ccabd1e8d326230e8b46a6ae29979244583614421484b4b9dc18dba9.
"""
from fractions import Fraction
import math

ARMS = ('reference', 'null_native', 'single_native', 'pair_native', 'pair_bits')
GROUPS = ('full', 'cold_output_code', 'input_range_shift',
          'joint_input_code_novel', 'prediction_unavailable')
CAPTURES = ('ambient_dyno_drive_winter', 'ambient_dyno_exercise_all_bits',
            'ambient_dyno_idle_radio_infotainment', 'ambient_dyno_reverse')
PARTITIONS = ('BYTE', 'WORD_LE', 'WORD_BE')
CONTROLS = tuple(a for a in ARMS if a != 'pair_native')


def need(ok, message):
    if not ok:
        raise ValueError(message)


def _integer(value):
    return type(value) is int and value >= 0


def _spacing(value):
    """Larger adjacent finite F64 spacing, as exact rational."""
    v = Fraction.from_float(value)
    below, above = math.nextafter(value, -math.inf), math.nextafter(value, math.inf)
    need(math.isfinite(below) and math.isfinite(above), 'Finite rounding envelope')
    return max(v-Fraction.from_float(below), Fraction.from_float(above)-v)


def _radius(value):
    return _spacing(value)/2


def _sum_interval(atoms):
    center = sum((Fraction.from_float(v) for v in atoms), Fraction(0))
    radius = sum((_radius(v) for v in atoms), Fraction(0))
    return max(Fraction(0), center-radius), center+radius


def _mean_interval(interval, denominator, point, *, rounded_sum):
    """Propagate input interval through F64 fsum THEN F64 division.

    One full local ULP covers portable fsum's possible extra double-rounding
    bit. Division receives a separate half-local-ULP error. Endpoint spacings
    protect binade changes in the propagated interval, not just nominal point.
    This is floating reduction error, not PMF/logarithm error or a confidence CI.
    """
    lo, hi = interval
    need(type(denominator) is int and denominator > 0 and 0 <= lo <= hi and
         type(rounded_sum) is float and math.isfinite(rounded_sum) and rounded_sum >= 0 and
         type(point) is float and math.isfinite(point) and point >= 0,
         'Finite nonnegative sum/division stages')
    sum_error = max(_spacing(rounded_sum), _spacing(float(lo)), _spacing(float(hi)))
    div_lo, div_hi = max(Fraction(0), lo-sum_error)/denominator, (hi+sum_error)/denominator
    division_error = max(_radius(point), _radius(float(div_lo)), _radius(float(div_hi)))
    result = max(Fraction(0), div_lo-division_error), div_hi+division_error
    need(result[0] <= Fraction.from_float(point) <= result[1],
         'Reduction envelope must contain its own computed nominal point')
    return result


def capture_report(capture, partition, fitroles, field_reports, expected_fields, *,
                   raw_rows, expected_raw_rows, raw_active_bits, known_query_rows,
                   known_query_active_bits, unknown_rows, unknown_active_bits,
                   complete=True):
    """Fields are canonical (query, physical-bit-tuple) identities, not frames.

    field_reports contains (identity, root grouping.reduce report) pairs. The
    source caller authenticates the exact expected inventory/DLC activation and
    independently supplies per-query raw row and active-bit counters.
    """
    need(capture in CAPTURES and partition in PARTITIONS and tuple(fitroles) ==
         tuple(c for c in CAPTURES if c != capture), 'Canonical disjoint outer roles')
    need(type(complete) is bool and all(_integer(v) for v in
         (raw_rows, expected_raw_rows, raw_active_bits, unknown_rows, unknown_active_bits)),
         'Exact raw counters')
    need(raw_rows == expected_raw_rows and raw_active_bits <= raw_rows*64 and
         unknown_rows <= raw_rows and unknown_active_bits <= unknown_rows*64,
         'Entire caller-bound raw extent and unknown DLC counts')
    need(set(known_query_rows) == set(known_query_active_bits) and
         all(type(q) is int and q >= 0 and _integer(n) for q, n in known_query_rows.items()) and
         all(_integer(b) and b <= known_query_rows[q]*64 for q, b in known_query_active_bits.items()),
         'Independent exact known-query counters')
    need(sum(known_query_rows.values())+unknown_rows == raw_rows and
         sum(known_query_active_bits.values())+unknown_active_bits == raw_active_bits,
         'Every raw frame/bit accounted including DLC0')
    expected_fields, records = tuple(expected_fields), tuple(field_reports)
    need(tuple(field for field, report in records) == expected_fields and
         len(set(expected_fields)) == len(expected_fields), 'Exact complete canonical head inventory')
    need({field[0] for field in expected_fields} == set(known_query_rows), 'All known queries declared')
    query_bits = dict.fromkeys(known_query_rows, 0)
    for field, report in records:
        query, bits = field
        need(type(bits) is tuple and len(bits) in (8, 16) and len(set(bits)) == len(bits) and
             all(type(b) is int and 0 <= b < 64 for b in bits), 'Physical unsigned head identity')
        width = len(bits)
        need(_integer(report['rows']) and report['rows'] <= known_query_rows[query] and
             set(report['groups']) == set(GROUPS), 'Complete exact grouping head population')
        full = report['groups']['full']
        need(full['opportunities'] == report['rows'], 'Head source opportunities conserved')
        for name in GROUPS:
            p = report['groups'][name]
            n, used = p['opportunities'], p['prediction_available']
            reasons = p['unavailable_by_reason']
            need(_integer(n) and n <= report['rows'] and _integer(used) and used <= n and
                 _integer(p['active_bits']) and p['active_bits'] == n*width and set(reasons) == {'1', '2', '3'} and
                 all(_integer(v) for v in reasons.values()) and used+sum(reasons.values()) == n,
                 'Separate exact head-opportunity, bit and availability units')
            need(set(p['total_nll']) == set(ARMS) and all(type(v) is float and
                 math.isfinite(v) and v >= 0 for v in p['total_nll'].values()), 'All five finite proper losses')
            if n == 0:
                need(all(v == 0. for v in p['total_nll'].values()), 'Empty group zero losses')
            if 'nll_per_active_bit' in p:
                need(set(p['nll_per_active_bit']) == set(ARMS) and all(
                    p['nll_per_active_bit'][a] == (p['total_nll'][a]/(n*width) if n else None)
                    for a in ARMS), 'Exact None-empty/perbit means')
            need(used <= full['prediction_available'] and all(reasons[r] <= full['unavailable_by_reason'][r]
                 for r in ('1', '2', '3')) and all(p['total_nll'][a] <= full['total_nll'][a] for a in ARMS),
                 'Every overlapping stratum is a subset of the complete head')
        unavailable = report['groups']['prediction_unavailable']
        need(unavailable['opportunities'] == full['opportunities']-full['prediction_available'] and
             unavailable['prediction_available'] == 0 and
             unavailable['unavailable_by_reason'] == full['unavailable_by_reason'] and
             all(unavailable['total_nll'][a] == unavailable['total_nll']['reference'] for a in ARMS),
             'All unavailable outcomes exactly same reference')
        query_bits[query] += full['active_bits']
    need(query_bits == known_query_active_bits, 'No known head omission reclassified as unknown')
    groups = {}
    for name in GROUPS:
        pieces = tuple(report['groups'][name] for field, report in records)
        extra = unknown_active_bits if name in ('full', 'prediction_unavailable') else 0
        count_bits = sum(p['active_bits'] for p in pieces)+extra
        atom_extra = extra*math.log(2.)
        totals, means, intervals = {}, {}, {}
        for arm in ARMS:
            atoms = tuple(p['total_nll'][arm] for p in pieces)+(atom_extra,)
            total = math.fsum(atoms)
            need(math.isfinite(total), 'Finite capture total')
            totals[arm], means[arm] = total, total/count_bits if count_bits else None
            intervals[arm] = (_mean_interval(_sum_interval(atoms), count_bits, means[arm], rounded_sum=total)
                              if count_bits else None)
        groups[name] = dict(active_bits=count_bits, known_head_opportunities=sum(p['opportunities'] for p in pieces),
                            prediction_available_known_head_opportunities=sum(p['prediction_available'] for p in pieces),
                            unknown_active_bits=extra, total_nll=totals, nll_per_bit=means,
                            nll_per_bit_intervals=intervals)
    need(groups['full']['active_bits'] == raw_active_bits, 'Whole capture denominator')
    return dict(capture=capture, partition=partition, fitroles=tuple(fitroles), complete=complete,
                raw_rows=raw_rows, raw_active_bits=raw_active_bits, unknown_rows=unknown_rows,
                unknown_active_bits=unknown_active_bits, groups=groups,
                operational_evidence_certified=False)


def _concentration(report):
    lower_log4 = Fraction.from_float(math.nextafter(math.log(4.), -math.inf))
    upper_log4 = Fraction.from_float(math.nextafter(math.log(4.), math.inf))
    failed, ambiguous = [], []
    for group in ('full', 'input_range_shift', 'cold_output_code'):
        p = report['groups'][group]
        if p['active_bits'] == 0:
            continue
        pair_lo, pair_hi = p['nll_per_bit_intervals']['pair_native']
        for arm in CONTROLS:
            lo, hi = p['nll_per_bit_intervals'][arm]
            if pair_lo > hi+upper_log4:
                failed.append((group, arm))
            elif not pair_hi <= lo+lower_log4:
                ambiguous.append((group, arm))
    return dict(passed=not failed and not ambiguous, failed=tuple(failed), ambiguous=tuple(ambiguous))


def necessary_winter_rejection(report):
    need(report['capture'] == CAPTURES[0] and report['partition'] in PARTITIONS,
         'Only predeclared first winter capture')
    check = _concentration(report)
    return dict(reject=bool(report['complete'] and check['failed']),
                reason='COMPLETE_FIRST_CAPTURE_CONCENTRATION_FAILURE' if report['complete'] and check['failed'] else
                       'NO_NECESSARY_REJECTION', concentration=check,
                remaining_folds='NOT_EXECUTED', supports_next_hypothesis_only=False)


def class_report(partition, reports):
    reports = tuple(reports)
    need(partition in PARTITIONS and len(reports) <= 4 and
         tuple(r['capture'] for r in reports) == CAPTURES[:len(reports)] and
         all(r['partition'] == partition and tuple(r['fitroles']) ==
             tuple(c for c in CAPTURES if c != r['capture']) for r in reports),
         'Canonical four-capture prefix and roles')
    if len(reports) != 4 or not all(r['complete'] for r in reports):
        return dict(partition=partition, state='PARTIAL_NO_ADVANCE', supports_next_hypothesis_only=False,
                    complete=False, detector_target_verified=False, operational_evidence_certified=False)
    need(all(r['groups']['full']['active_bits'] > 0 for r in reports), 'Nonempty whole captures')
    means, intervals, improves, conservative = {}, {}, {}, {}
    for group in ('full', 'input_range_shift', 'cold_output_code'):
        nonempty = tuple(r for r in reports if r['groups'][group]['active_bits'] > 0)
        points, bounds = {}, {}
        for arm in ARMS:
            rounded_sum = math.fsum(r['groups'][group]['nll_per_bit'][arm] for r in nonempty) if nonempty else None
            point = rounded_sum/len(nonempty) if nonempty else None
            points[arm] = point
            if nonempty:
                lo = sum((r['groups'][group]['nll_per_bit_intervals'][arm][0] for r in nonempty), Fraction(0))
                hi = sum((r['groups'][group]['nll_per_bit_intervals'][arm][1] for r in nonempty), Fraction(0))
                bounds[arm] = _mean_interval((lo, hi), len(nonempty), point, rounded_sum=rounded_sum)
            else:
                bounds[arm] = None
        means[group], intervals[group] = points, bounds
        improves[group] = bool(nonempty and all(points['pair_native'] < points[a] for a in CONTROLS))
        conservative[group] = bool(nonempty and all(bounds['pair_native'][1] < bounds[a][0] for a in CONTROLS))
    witnesses = {name: tuple(r['capture'] for r in reports if
                 r['groups'][name]['prediction_available_known_head_opportunities'] >= 64)
                 for name in ('input_range_shift', 'cold_output_code')}
    witness_pass = all(len(v) >= 2 for v in witnesses.values())
    concentration = tuple((r['capture'], _concentration(r)) for r in reports)
    failed_concentration = any(c['failed'] for capture, c in concentration)
    ambiguous_concentration = any(c['ambiguous'] for capture, c in concentration)
    nominal = all(improves.values())
    advance = witness_pass and nominal and all(conservative.values()) and not failed_concentration and not ambiguous_concentration
    state = ('PREDICTIVE_PREREQUISITE_ONLY' if advance else 'UNTESTED_MISSING_OPERATIVE_STRATUM' if not witness_pass else
             'REJECTED_PREDICTIVE_GATES' if not nominal or failed_concentration else 'UNVERIFIED_NUMERICAL_COMPARISON')
    return dict(partition=partition, state=state, complete=True, means=means, intervals=intervals,
                strict_point_improvement=improves, conservative_improvement=conservative,
                witness_captures=witnesses, concentration=concentration,
                supports_next_hypothesis_only=advance, detector_target_verified=False,
                operational_evidence_certified=False)
