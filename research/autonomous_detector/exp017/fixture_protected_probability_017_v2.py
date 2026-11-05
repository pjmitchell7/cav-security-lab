"""Invented-only qualification callable; no execution on import."""
import math
from protected_probability_017 import (ARMS, ProbabilityFailure, half_logmean,
                                      prior_from_selected, reference_logp, protect_batch)


def run(np):
    checks = 0
    assert half_logmean(-1e-300, -1e-300) == -1e-300
    assert half_logmean(-math.inf, -2.) == -2.-math.log(2.)
    for width in (8, 16):
        y = np.arange(1 << width, dtype=np.int64)
        p = prior_from_selected((0, (1 << width)-1, 1), width)
        # Evaluate whole native alphabets in bounded batches.
        total = []
        for start in range(0, len(y), 8192):
            ref = reference_logp(np, y[start:start+8192], p)
            q = {arm: ref.copy() for arm in ARMS[1:]}
            yes = np.ones(len(ref), dtype=np.bool_)
            packet = protect_batch(np, ref, q, fit_available=True,
                                   common_complete=yes, input_safe=yes)
            for arm in ARMS:
                assert bool(np.array_equal(packet['losses'][arm], -ref))
            total.extend(np.exp(-packet['losses']['pair_native']).tolist())
            checks += len(ref)
        assert abs(math.fsum(total)-1.) < 2e-14
    ref = np.array([-2., -3., -4., -5.], dtype=np.float64)
    q = {arm: np.full(4, -math.inf, dtype=np.float64) for arm in ARMS[1:]}
    complete = np.array([True, False, True, True])
    safe = np.array([True, True, False, True])
    packet = protect_batch(np, ref, q, fit_available=True,
                           common_complete=complete, input_safe=safe)
    assert packet['unavailable_reason'].tolist() == [0, 2, 3, 0]
    assert packet['prediction_available'].tolist() == [True, False, False, True]
    for arm in ARMS[1:]:
        assert packet['losses'][arm][0] > packet['losses']['reference'][0]
        assert packet['losses'][arm][1] == -ref[1]
        assert packet['losses'][arm][2] == -ref[2]
        assert abs(packet['losses'][arm][0]+ref[0]-math.log(2.)) < 1e-15
    # Failed fit is target-independent P0 even for finite or malformed unused Q.
    q['pair_native'][:] = np.nan
    failed = protect_batch(np, ref, q, fit_available=False,
                           common_complete=complete, input_safe=safe)
    assert failed['unavailable_reason'].tolist() == [1]*4
    assert all(bool(np.array_equal(failed['losses'][a], -ref)) for a in ARMS)
    rejected = 0
    try:
        protect_batch(np, ref, q, fit_available=True,
                      common_complete=complete, input_safe=safe)
    except ProbabilityFailure:
        rejected += 1
    assert rejected == 1
    assert prior_from_selected((), 8) == (.5,)*8
    # Independent erfc integer-cell oracle, censored endpoint tails. These Qs
    # differ substantially from P0 and cover both tails of byte/word alphabets.
    endpoint_cases = 0
    for width, means, sigma in ((8, (1.25, 127.5, 254.25), 32.),
                               (16, (1.25, 32767.5, 65534.25), 8192.)):
        top = (1 << width)-1
        prior = prior_from_selected((0, 0, top, top//3), width)
        for mean in means:
            masses = []
            for value in range(top+1):
                lower = (value-.5-mean)/(sigma*math.sqrt(2.))
                upper = (value+.5-mean)/(sigma*math.sqrt(2.))
                if value == 0:
                    mass = .5*math.erfc(-upper)
                elif value == top:
                    mass = .5*math.erfc(lower)
                elif lower >= 0:
                    mass = .5*(math.erfc(lower)-math.erfc(upper))
                else:
                    mass = .5*(math.erfc(-upper)-math.erfc(-lower))
                assert mass > 0
                masses.append(mass)
            assert abs(math.fsum(masses)-1.) < 2e-14
            mixed_totals = {arm: [] for arm in ARMS[1:]}
            for start in range(0, top+1, 8192):
                y = np.arange(start, min(start+8192, top+1), dtype=np.int64)
                ref = reference_logp(np, y, prior)
                logs = np.asarray(tuple(math.log(v) for v in masses[start:start+len(y)]), dtype=np.float64)
                yes = np.ones(len(y), dtype=np.bool_)
                packet = protect_batch(np, ref, {arm: logs for arm in ARMS[1:]},
                                       fit_available=True, common_complete=yes, input_safe=yes)
                for arm in ARMS[1:]:
                    loss = packet['losses'][arm]
                    assert bool(np.all(loss <= -ref+math.log(2.)+2e-14))
                    mixed_totals[arm].extend(np.exp(-loss).tolist())
                    # Independent convex combination on every native outcome.
                    direct = .5*np.exp(logs)+.5*np.exp(ref)
                    assert bool(np.all(np.abs(np.exp(-loss)-direct) <= 2e-15))
            for arm in ARMS[1:]:
                assert abs(math.fsum(mixed_totals[arm])-1.) < 2e-14
            endpoint_cases += 1
    return dict(passed=True, native_cells=checks, malformed_available_rejections=rejected,
                nonidentical_censored_native_pmfs=endpoint_cases,
                scope='Invented PMF mechanics only; no fitted relation or ROAD evidence')
