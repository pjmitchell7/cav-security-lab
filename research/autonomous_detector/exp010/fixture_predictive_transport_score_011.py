"""Invented paired PMF and availability falsifiers; root injects numerics."""
from dataclasses import replace
from predictive_transport_fit_011 import TransportFit
from predictive_transport_score_011 import score_batch, TransportNumericalError
from wire_coordinate_context_010 import active_fields


def run(np, log_ndtr):
    target, parent = active_fields(256, 'BYTE', 8)[:2]
    model = TransportFit(target=target, parent=parent, fitroles=('a', 'b', 'c'),
                         selected_rows=96, matched_rows=96,
                         matched_capture_counts=(('a', 32), ('b', 32), ('c', 32)),
                         selected_identity_sha256='a'*64, matched_identity_sha256='a'*64,
                         prior_probabilities=(.5,)*8, parent_mean=0., parent_scale=1.,
                         null_native=(100., (), 10.), context_native=(10., (2.,), 5.),
                         context_bits=((-0.5,)*8, ((0.1,),)*8), fit_available=True,
                         reason='INVENTED_PARAMS_ONLY')
    codes = np.arange(256, dtype=np.uint64)
    x = np.full(256, 4, dtype=np.int64)
    complete = np.ones(256, dtype=np.bool_)
    result = score_batch(np, model, codes, x, complete, log_ndtr=log_ndtr)
    for arm in ('null_native', 'context_native', 'context_bits'):
        assert abs(float(np.sum(np.exp(-result[arm]))) - 1.) < 1e-12
    assert bool(np.all(result['prediction_available']))
    assert result['operational_evidence_certified'] is False
    absent = score_batch(np, model, codes, np.full(256, -1, dtype=np.int64),
                         complete, log_ndtr=log_ndtr)
    unavailable = score_batch(np, replace(model, fit_available=False), codes,
                              log_ndtr=log_ndtr)
    guarded = score_batch(np, replace(model, context_native=(2.**33, (2.,), 5.)),
                          codes, x, complete, log_ndtr=log_ndtr)
    for out in (absent, unavailable, guarded):
        assert not bool(np.any(out['prediction_available']))
        assert np.array_equal(out['null_native'], out['prior_nll'])
        assert np.array_equal(out['context_native'], out['prior_nll'])
        assert np.array_equal(out['context_bits'], out['prior_nll'])
    assert bool(np.all(absent['unavailable_reason'] == 2))
    assert bool(np.all(unavailable['unavailable_reason'] == 1))
    assert bool(np.all(guarded['unavailable_reason'] == 3))
    try:
        score_batch(np, model, codes, x, complete,
                    log_ndtr=lambda values: np.full_like(values, np.nan))
    except TransportNumericalError:
        pass
    else:
        raise AssertionError('Observed PMF failure must stop, not alter distribution')
    return dict(passed=True, invented_only=True, normalized_complete_alphabet_arms=3,
                prediction_availability_outcome_invariant=True,
                shared_prior_cases=3, unexpected_numerical_failure_stops=True,
                unsigned_code_input=True, operational_evidence_certified=False)
