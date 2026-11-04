"""Bounded vector native Gaussian integer-cell log mass; injected NumPy/SciPy.

No imports of numerical packages, no I/O/fit/domain qualification. Log-domain
arithmetic may resolve scalar erfc underflow; failed/cancelled results stay invalid.
"""
import math

MAX_ELEMENTS = 8192


class NativeMassError(ValueError):
    pass


def gaussian_logmass(np, values, means, sigmas, bounds, *, log_ndtr):
    """Broadcast scalar/1D/2D inputs, <=8192elements, return log_mass/valid/reason.

    Values are exact integer native codes. means/sigmas must beF64; the caller
    injects runtime-qualified scipy.special.log_ndtr. Native endpoints own tails.
    Reason0=valid,1=invalidinput/geometry,2=logdifference/cancellation failure.
    Positive finite mass does NOT certify predictive/context/domain evidence.
    """
    if type(bounds) is not tuple or len(bounds) != 2 or any(type(v) is not int for v in bounds):
        raise NativeMassError("exact integer native bounds")
    lo, hi = bounds
    if not lo < hi or max(abs(lo), abs(hi)) > 2**51:
        raise NativeMassError("distinct representable integer-bin native bounds")
    value = np.asarray(values)
    mean = np.asarray(means)
    sigma = np.asarray(sigmas)
    if value.dtype.kind not in "iu" or mean.dtype != np.dtype("float64") or sigma.dtype != np.dtype("float64"):
        raise NativeMassError("exact integer codes and F64 mean/sigma required")
    if any(v.ndim > 2 for v in (value, mean, sigma)):
        raise NativeMassError("bounded scalar/1D/2D broadcast only")
    try:
        shape = np.broadcast_shapes(value.shape, mean.shape, sigma.shape)
    except ValueError as error:
        raise NativeMassError("incompatible batch shapes") from error
    if math.prod(shape) > MAX_ELEMENTS:
        raise NativeMassError("caller must chunk to <=8192 candidate-row elements")
    value, mean, sigma = (v.reshape(-1) for v in np.broadcast_arrays(value, mean, sigma))
    reason = np.ones(value.shape, dtype=np.uint8)
    answer = np.full(value.shape, np.nan, dtype=np.float64)
    good = ((value >= lo) & (value <= hi) & np.isfinite(mean) & (np.abs(mean) <= 2**51)
            & np.isfinite(sigma) & (sigma > 0))
    # Local errors become invalid flags, never epsilon/clamp/healthy defaults.
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        code = value.astype(np.float64)
        lower = (code-.5-mean)/sigma
        upper = (code+.5-mean)/sigma
        good = good & np.isfinite(lower) & np.isfinite(upper)
        low_endpoint = good & (value == lo)
        high_endpoint = good & (value == hi)
        interior = good & ~low_endpoint & ~high_endpoint
        reason[good] = 2
        # Low native endpoint is (-infinity, lo+.5]; high is [hi-.5,+infinity).
        answer[low_endpoint] = log_ndtr(upper[low_endpoint])
        answer[high_endpoint] = log_ndtr(-lower[high_endpoint])
        # Phi(b)-Phi(a), flipped to survival tails if a>=0. In either case
        # log_big >= log_small, avoiding subtracting probabilities near1.
        flip = lower[interior] >= 0
        big_argument = np.where(flip, -lower[interior], upper[interior])
        small_argument = np.where(flip, -upper[interior], lower[interior])
        log_big = np.asarray(log_ndtr(big_argument), dtype=np.float64)
        log_small = np.asarray(log_ndtr(small_argument), dtype=np.float64)
        difference = log_small-log_big
        mass = log_big+np.log(-np.expm1(difference))
        interior_good = (np.isfinite(log_big) & (difference < 0)
                         & np.isfinite(mass) & (mass <= 0))
        answer[interior] = np.where(interior_good, mass, np.nan)
        valid = good & np.isfinite(answer) & (answer <= 0)
        reason[valid] = 0
        answer[~valid] = np.nan
    return dict(log_mass=answer.reshape(shape), valid=valid.reshape(shape), reason=reason.reshape(shape),
                evidence_certified=False, max_elements=MAX_ELEMENTS,
                arithmetic="normalized endpoint-censored Gaussian integer PMF, log-domain; no epsilon/clipping")
