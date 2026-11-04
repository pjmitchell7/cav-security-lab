"""Invented vector PMF fixtures; caller injects NumPy and qualified log_ndtr."""
import math
from vector_native_logmass_010 import gaussian_logmass, NativeMassError
from joint_field_residual_010_v3 import integer_log_mass, NumericalUncertain


def _reject(call):
    try:
        call()
    except NativeMassError:
        return
    raise AssertionError("Expected bounded evaluator rejection")


def run(np, log_ndtr):
    tests = []
    comparisons, scalar_underflows = 0, 0
    for bounds in ((0, 7), (-4, 3)):
        values = np.arange(bounds[0], bounds[1]+1, dtype=np.int64)
        for mean in (-100., -3., 0., 3., 9., 100.):
            for sigma in (.5, 1., 4., 20.):
                result = gaussian_logmass(np, values, np.float64(mean), np.float64(sigma), bounds, log_ndtr=log_ndtr)
                assert bool(np.all(result["valid"])) and not result["evidence_certified"]
                assert abs(float(np.sum(np.exp(result["log_mass"]))) - 1.) < 2e-13
                for i, value in enumerate(range(bounds[0], bounds[1]+1)):
                    try:
                        scalar = integer_log_mass(value, mean, sigma, bounds)
                    except NumericalUncertain:
                        scalar_underflows += 1
                        # Mathematical mass can remain finite in log-domain.
                        assert math.isfinite(float(result["log_mass"][i])) and result["log_mass"][i] < 0
                    else:
                        got = float(result["log_mass"][i])
                        assert abs(got-scalar) <= 2e-10*(1+abs(scalar))
                        comparisons += 1
    assert comparisons > 0 and scalar_underflows > 0
    tests.append("signed_unsigned_3bit_allcode_normalization_scalar_finite_parity_tail_extension")

    # Endpoint-censored tails, upper-tailflip and negative enormous log masses.
    values = np.array([0, 1, 254, 255], dtype=np.int64)
    result = gaussian_logmass(np, values, np.float64(0.), np.float64(.5), (0, 255), log_ndtr=log_ndtr)
    assert bool(np.all(result["valid"])) and result["log_mass"][2] < -100000.
    reverse = gaussian_logmass(np, np.array([255, 254, 1, 0], dtype=np.int64), np.float64(255.), np.float64(.5), (0, 255), log_ndtr=log_ndtr)
    assert bool(np.all(reverse["valid"])) and bool(np.allclose(result["log_mass"], reverse["log_mass"], rtol=1e-13, atol=1e-12))
    scalar = gaussian_logmass(np, np.int64(0), np.float64(-3.), np.float64(1.), (0, 7), log_ndtr=log_ndtr)
    assert scalar["log_mass"].shape == () and bool(scalar["valid"])
    assert abs(float(scalar["log_mass"])-integer_log_mass(0, -3., 1., (0, 7))) < 2e-14
    tests.append("native_endpointtails_upperflip_scalar_shape_no_probability_clipping")

    # Bounded candidate-by-row broadcasting, explicit no input mutation.
    codes = np.array([0, 1, 3, 7], dtype=np.int64)
    means = np.array([[1.], [3.]], dtype=np.float64)
    sigmas = np.array([[.5], [2.]], dtype=np.float64)
    originals = (codes.tobytes(), means.tobytes(), sigmas.tobytes())
    batch = gaussian_logmass(np, codes, means, sigmas, (0, 7), log_ndtr=log_ndtr)
    assert batch["log_mass"].shape == (2, 4) and bool(np.all(batch["valid"]))
    assert originals == (codes.tobytes(), means.tobytes(), sigmas.tobytes())
    for i in range(2):
        for j, value in enumerate(codes):
            expected = integer_log_mass(int(value), float(means[i,0]), float(sigmas[i,0]), (0,7))
            assert abs(float(batch["log_mass"][i,j])-expected) < 2e-12
    tests.append("bounded_candidate_row_broadcast_exact_input_preservation")

    invalid = gaussian_logmass(np, np.array([0, 1, 2, 8]), np.array([0., float("nan"), 0., 0.]), np.array([0., 1., float("inf"), 1.]), (0,7), log_ndtr=log_ndtr)
    assert not bool(np.any(invalid["valid"])) and bool(np.all(np.isnan(invalid["log_mass"])))
    cancelled = gaussian_logmass(np, np.array([3]), np.float64(0.), np.float64(1e308), (0,7), log_ndtr=log_ndtr)
    assert not bool(cancelled["valid"][0]) and cancelled["reason"][0] == 2
    broken = gaussian_logmass(np, np.array([3]), np.float64(0.), np.float64(1.), (0,7), log_ndtr=lambda x: np.full_like(x, np.nan))
    assert not bool(broken["valid"][0]) and math.isnan(float(broken["log_mass"][0]))
    _reject(lambda: gaussian_logmass(np, np.zeros(8193, dtype=np.int64), np.float64(0.), np.float64(1.), (0,7), log_ndtr=log_ndtr))
    _reject(lambda: gaussian_logmass(np, np.array([1.]), np.float64(0.), np.float64(1.), (0,7), log_ndtr=log_ndtr))
    _reject(lambda: gaussian_logmass(np, np.array([1]), np.float32(0.), np.float64(1.), (0,7), log_ndtr=log_ndtr))
    _reject(lambda: gaussian_logmass(np, np.array([1]), np.float64(0.), np.float64(1.), (0,2**52), log_ndtr=log_ndtr))
    tests.append("invalid_nonfinite_cancelled_numerical_results_uncertain_hard_batch_bound")
    return dict(schema="can010-vector-native-logmass-invented-fixture-v1", passed=True,
                tests=tuple(tests), finite_scalar_comparisons=comparisons,
                log_domain_scalar_underflow_extensions=scalar_underflows,
                scope="Invented PMF arithmetic only; no actual data/domain/route/search qualification")
