"""Fixed-half proper predictive PMF mechanics. No I/O or numerical imports.

Inputs must be whole normalized log-PMF evaluations from caller-authenticated
models. This module validates represented observations, not all alphabet cells.
Unavailable routes use exactly P0 in all arms; they are never healthy evidence.
"""
import math

ARMS = ('reference', 'null_native', 'single_native', 'pair_native', 'pair_bits')
MAX_BATCH = 8192


def need(condition, message):
    if not condition:
        raise ValueError(message)


class ProbabilityFailure(ValueError):
    pass


def half_logmean(a, b):
    """Scalar log((exp(a)+exp(b))/2), preserving equal tiny log probabilities."""
    need(isinstance(a, (int, float)) and isinstance(b, (int, float)), 'Log scalars')
    need(not math.isnan(a) and not math.isnan(b) and a <= 0 and b <= 0,
         'Nonpositive log probabilities')
    hi, lo = max(a, b), min(a, b)
    if hi == -math.inf:
        return -math.inf
    return hi + math.log1p(.5 * math.expm1(lo-hi))


def prior_from_selected(values, width):
    need(type(width) is int and width in (8, 16), 'Native width')
    values = tuple(values)
    need(all(type(v) is int and 0 <= v < 1 << width for v in values),
         'Exact complete selected target codes')
    return tuple((sum((v >> bit) & 1 for v in values)+.5)/(len(values)+1.)
                 for bit in range(width))


def reference_logp(np, values, probabilities):
    probabilities = tuple(probabilities)
    width = len(probabilities)
    need(width in (8, 16) and all(type(p) is float and math.isfinite(p)
         and 0 < p < 1 for p in probabilities), 'Proper fitting-only bit prior')
    y = np.asarray(values)
    need(y.ndim == 1 and len(y) <= MAX_BATCH and y.dtype.kind in 'iu'
         and bool(np.all((y >= 0) & (y < 1 << width))), 'Bounded native code vector')
    y = y.astype(np.int64, copy=False)
    result = np.zeros(len(y), dtype=np.float64)
    # Fixed LSB-first accumulation, no clipping or float32 conversion.
    for bit, p in enumerate(probabilities):
        result += np.where(((y >> bit) & 1) != 0, math.log(p), math.log1p(-p))
    return result


def protect_batch(np, log_reference, log_candidates, *, fit_available,
                  common_complete, input_safe):
    """Return grouping callback packet from full-PMF observed-code evaluations.

    Availability is an input-only authority, established before observed-code
    PMFs are evaluated. NaN/invalid available PMF is fatal, never a prior switch.
    fit_available is one all-arms scalar; common_complete includes ALL shortlist
    inputs, including any not used by the selected pair/single.
    """
    ref = np.asarray(log_reference)
    need(ref.ndim == 1 and ref.dtype == np.dtype('float64') and len(ref) <= MAX_BATCH
         and bool(np.all(np.isfinite(ref) & (ref <= 0))), 'Finite proper logP0')
    n = len(ref)
    need(type(fit_available) is bool, 'All-arms fit validity')
    complete, safe = np.asarray(common_complete), np.asarray(input_safe)
    need(complete.shape == safe.shape == (n,) and
         complete.dtype == safe.dtype == np.dtype('bool'), 'Input-only bool masks')
    need(set(log_candidates) == set(ARMS[1:]), 'Exact four candidate PMFs')
    available = complete & safe & fit_available
    reasons = np.zeros(n, dtype=np.uint8)
    if not fit_available:
        reasons[:] = 1
    else:
        reasons[~complete] = 2
        reasons[complete & ~safe] = 3
    losses = {arm: -ref.copy() for arm in ARMS}
    indices = np.flatnonzero(available)
    for arm in ARMS[1:]:
        q = np.asarray(log_candidates[arm])
        need(q.shape == (n,) and q.dtype == np.dtype('float64'), 'F64 observed PMF shape')
        qa = q[indices]
        if bool(np.any(np.isnan(qa) | (qa > 0))):
            raise ProbabilityFailure('Available candidate PMF invalid; no observed-target fallback')
        # -inf Q is a legitimate zero cell. P0 remains strictly positive.
        pa = ref[indices]
        hi, lo = np.maximum(qa, pa), np.minimum(qa, pa)
        mixed = hi + np.log1p(.5*np.expm1(lo-hi))
        if bool(np.any(~np.isfinite(mixed) | (mixed > 0))):
            raise ProbabilityFailure('Protected PMF arithmetic failure')
        losses[arm][indices] = -mixed
    return dict(losses=losses, prediction_available=available,
                unavailable_reason=reasons, operational_evidence_certified=False)
