"""Complete exact-count diagnostic reduction; never a temporal representation.

Old output-range masks only stratify the report. They cannot change predictions,
the shared prior or which observations contribute to the full population.
"""
import math
from coordinate_parent_rank_011 import need
from exact_observation_counts_010 import ExactCounts
from predictive_transport_score_011 import score_batch, MAX_ROWS

ARMS = ('null_native', 'context_native', 'context_bits')


def reduce_head(np, model, summary, output_domains, selected_query_counts, *,
                log_ndtr, check=lambda: None):
    need(isinstance(summary, ExactCounts), 'Complete authenticated exact counts')
    k = int(model.parent is not None)
    need(summary.width == len(model.target.bits) and
         summary.parent_widths == (() if not k else (len(model.parent.bits),)),
         'Identical target and chosen parent alphabet')
    need(tuple(domain.capture for domain in output_domains) == model.fitroles and
         tuple(capture for capture, count in selected_query_counts) == model.fitroles,
         'Only explicit canonical three model-fitting output domains/counts')
    need(all(domain.field_key == model.target.key and domain.physical_bits == model.target.bits
             for domain in output_domains),
         'Old range masks describe this exact target field')
    counts = dict(selected_query_counts)
    need(all(type(count) is int and 0 <= count <= 256 for count in counts.values()),
         'Immutable selected query counts')
    weights = summary.multiplicities
    need(bool(np.all(weights > 0)) and int(np.sum(weights, dtype=np.int64)) == summary.rows,
         'Every source opportunity conserved with positive integer multiplicity')
    n = len(summary.keys)
    losses = {arm: np.empty(n, dtype=np.float64) for arm in ARMS}
    available = np.zeros(n, dtype=np.bool_)
    reasons = np.zeros(n, dtype=np.uint8)
    for start in range(0, n, MAX_ROWS):
        check()
        end = min(n, start + MAX_ROWS)
        keys = summary.keys[start:end]
        result = score_batch(np, model, keys[:, 0],
                             keys[:, 1] if k else None,
                             (keys[:, -2] & 1) != 0 if k else None,
                             log_ndtr=log_ndtr)
        for arm in ARMS:
            losses[arm][start:end] = result[arm]
        available[start:end] = result['prediction_available']
        reasons[start:end] = result['unavailable_reason']
    # No observed-target masking occurs above. The following masks are strictly
    # post-prediction descriptive slices, with common fallback retained in each.
    count_ok = sum(count >= 32 for count in counts.values()) >= 2
    votes = np.zeros(n, dtype=np.uint8)
    for domain in output_domains:
        if domain.rows >= 32 and counts[domain.capture] >= 32:
            votes += ((summary.keys[:, 0] >= domain.low) &
                      (summary.keys[:, 0] <= domain.high))
    groups = dict(full=np.ones(n, dtype=np.bool_),
                  count_floor_failure=np.full(n, not count_ok, dtype=np.bool_),
                  range_only_failure=(votes < 2) & count_ok,
                  old_optimistic_pass=(votes >= 2) & count_ok,
                  raw_bit_novel=(summary.keys[:, -1] & 1) != 0,
                  codeword_novel=(summary.keys[:, -1] & 2) != 0)
    reports = {}
    for name, mask in groups.items():
        check()
        indices = np.flatnonzero(mask)
        opportunities = sum(int(weights[i]) for i in indices)
        loss = {}
        for arm in ARMS:
            values = losses[arm]
            need(bool(np.all(np.isfinite(values[indices]) & (values[indices] >= 0))),
                 'Finite nonnegative complete diagnostic losses')
            loss[arm] = math.fsum(float(values[i]) * int(weights[i]) for i in indices)
        reports[name] = dict(opportunities=opportunities,
                             active_bits=opportunities * summary.width,
                             prediction_available=sum(int(weights[i]) for i in indices if available[i]),
                             unavailable_by_reason={str(reason): sum(int(weights[i]) for i in indices
                                                       if int(reasons[i]) == reason)
                                                    for reason in (1, 2, 3)},
                             total_nll=loss)
        report = reports[name]
        need(report['prediction_available'] + sum(report['unavailable_by_reason'].values())
             == opportunities and all(math.isfinite(value) for value in loss.values()),
             'Prediction/prior reasons and finite weighted totals conserve every outcome')
    need(sum(reports[name]['opportunities'] for name in
             ('count_floor_failure', 'range_only_failure', 'old_optimistic_pass')) == summary.rows,
         'Three old-policy strata partition the FULL population exactly')
    return dict(population_sha256=summary.sha256, rows=summary.rows, groups=reports,
                operational_evidence_certified=False, temporal_geometry_preserved=False)
