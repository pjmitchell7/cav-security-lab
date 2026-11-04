"""Real fitted three-arm synthetic transport, with an expanded-loss oracle."""
import math
from wire_coordinate_context_010 import active_fields
from coordinate_domain_routes_010_v3 import OutputDomain
from exact_observation_counts_010 import compress
from predictive_transport_fit_011 import fit_bundle
from predictive_transport_score_011 import score_batch
from predictive_transport_reduce_011 import reduce_head


def run(np, log_ndtr):
    target, parent = active_fields(256, 'BYTE', 8)[:2]
    roles = ('a', 'b', 'c')
    identities = tuple((capture, row) for capture in roles for row in range(32))
    view = dict(target=target, identities=identities,
                target_codes=tuple(2*row+3 for capture, row in identities),
                candidates=(parent,), parent_codes=tuple(
                    (None if capture == 'c' and row == 31 else row,)
                    for capture, row in identities))
    model, selection = fit_bundle(np, view, roles)
    assert model.fit_available and selection['selected_index'] == 0
    assert model.selected_rows == 96 and model.matched_rows == 95
    assert model.matched_capture_counts == (('a', 32), ('b', 32), ('c', 31))
    assert model.prior_probabilities == tuple(
        (sum((value >> bit) & 1 for value in view['target_codes'])+.5)/97
        for bit in range(8))  # Includes selected row missing its parent.
    y = np.asarray([83, 5, 83, 83], dtype=np.int64)
    x = np.asarray([40, 1, 40, -1], dtype=np.int64)
    flags = np.asarray([1, 1, 1, 0], dtype=np.int64)
    strata = np.asarray([2, 0, 2, 2], dtype=np.int64)
    expanded = score_batch(np, model, y, x, flags != 0, log_ndtr=log_ndtr)
    # Extrapolation is evaluated diagnostically, without making it healthy.
    assert expanded['context_native'][0] < .5
    assert expanded['context_native'][0] < expanded['null_native'][0]
    assert expanded['prediction_available'].tolist() == [True, True, True, False]
    assert expanded['operational_evidence_certified'] is False
    summary = compress(np, y, x[:, None], flags, strata,
                       width=8, parent_widths=(8,))
    domains = tuple(OutputDomain(capture, 32, 3, 65, target.key, target.bits, 'a'*64)
                    for capture in roles)
    result = reduce_head(np, model, summary, domains,
                         tuple((capture, 32) for capture in roles), log_ndtr=log_ndtr)
    groups = result['groups']
    assert groups['full']['opportunities'] == 4
    assert groups['full']['prediction_available'] == 3
    assert groups['range_only_failure']['opportunities'] == 3
    assert groups['range_only_failure']['prediction_available'] == 2
    assert groups['old_optimistic_pass']['opportunities'] == 1
    assert groups['raw_bit_novel']['opportunities'] == 0
    for arm in ('null_native', 'context_native', 'context_bits'):
        expected = math.fsum(float(value) for value in expanded[arm])
        assert abs(groups['full']['total_nll'][arm]-expected) < 1e-12
    try:
        fit_bundle(np, dict(view, identities=(('heldout', 0),)+identities[1:]), roles)
    except ValueError:
        pass
    else:
        raise AssertionError('Heldout source rows cannot enter fitting')
    return dict(passed=True, invented_only=True, matched_fit_rows=95,
                prior_uses_all_selected_rows=96, expanded_opportunities=4,
                exact_count_oracle_arms=3, range_failures_remain_visible=True,
                finite_predictions_do_not_certify_health=True,
                actual_CAN_data_used=False)
