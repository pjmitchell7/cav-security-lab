"""Draft full-code diagnostic losses; inputs and numerical libraries injected.

Availability is chosen from training status and parent context before using the
observed target outcome. A numerical PMF failure stops evaluation: it must never
replace just that target outcome with a different distribution.
"""
import math
from predictive_transport_fit_011 import TransportFit
from coordinate_parent_rank_011 import need
from vector_native_logmass_010 import gaussian_logmass

MAX_ROWS = 8192
MAX_ABSOLUTE_PREDICTION = 2 ** 32
MAX_SIGMA = 65536.


class TransportNumericalError(ValueError):
    pass


def score_batch(np, model, values, parent_codes=None, context_complete=None, *, log_ndtr):
    need(type(model) is TransportFit, 'Authenticated paired model type')
    width = len(model.target.bits)
    need(width in (8, 16) and not model.target.signed,
         'Declared complete unsigned code alphabet')
    y = np.asarray(values)
    need(y.ndim == 1 and y.dtype.kind in 'iu' and len(y) <= MAX_ROWS and
         bool(np.all((y >= 0) & (y < 1 << width))), 'Bounded exact observed codes')
    y = y.astype(np.int64, copy=False)
    n = len(y)
    probabilities = np.asarray(model.prior_probabilities, dtype=np.float64)
    need(probabilities.shape == (width,) and bool(np.all(np.isfinite(probabilities)))
         and bool(np.all((probabilities > 0) & (probabilities < 1))),
         'Proper full-code shared prior')
    observed = (y[:, None] >> np.arange(width, dtype=np.int64)) & 1
    prior = -np.sum(np.where(observed != 0, np.log(probabilities),
                            np.log1p(-probabilities)), axis=1, dtype=np.float64)
    losses = {arm: prior.copy() for arm in ('null_native', 'context_native', 'context_bits')}
    reason = np.zeros(n, dtype=np.uint8)
    available = np.full(n, model.fit_available, dtype=np.bool_)
    if not model.fit_available:
        reason[:] = 1
        return dict(**losses, prior_nll=prior, prediction_available=available,
                    unavailable_reason=reason, operational_evidence_certified=False)
    k = int(model.parent is not None)
    if k:
        x = np.asarray(parent_codes)
        complete = np.asarray(context_complete)
        need(x.ndim == 1 and x.shape == (n,) and x.dtype.kind in 'iu' and
             complete.shape == (n,) and complete.dtype == np.dtype('bool'),
             'Exact parent codes and explicit causal-completeness flags')
        need(bool(np.all((x >= -1) & (x < 1 << len(model.parent.bits)))),
             'Missing -1 distinct from all valid parent integers')
        usable = complete & (x >= 0)
        available &= usable
        reason[~usable] = 2
        need(math.isfinite(model.parent_mean) and math.isfinite(model.parent_scale)
             and model.parent_scale > 0, 'Frozen valid fitting-only normalization')
        normalized = (np.where(usable, x, model.parent_mean) - model.parent_mean) / model.parent_scale
    else:
        need(parent_codes is None and context_complete is None,
             'NULL has no parent-completeness gate')
        normalized = np.zeros(n, dtype=np.float64)
    null_a, null_w, null_sigma = model.null_native
    context_a, context_w, context_sigma = model.context_native
    intercepts, weights = model.context_bits
    need(len(null_w) == 0 and len(context_w) == k and len(intercepts) == width and
         len(weights) == width and all(len(row) == k for row in weights),
         'Complete fixed paired parameter dimensions')
    null_mean = np.full(n, null_a, dtype=np.float64)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        means = context_a + (context_w[0] * normalized if k else np.zeros(n))
        logits = np.broadcast_to(np.asarray(intercepts, dtype=np.float64), (n, width)).copy()
        if k:
            logits += normalized[:, None] * np.asarray(weights, dtype=np.float64)[:, 0]
    # These guards do NOT depend on observed y. Prior fallback therefore remains
    # a fixed proper distribution for every target code at this same context.
    safe = (np.isfinite(null_mean) & (np.abs(null_mean) <= MAX_ABSOLUTE_PREDICTION)
            & np.isfinite(means) & (np.abs(means) <= MAX_ABSOLUTE_PREDICTION)
            & np.all(np.isfinite(logits) & (np.abs(logits) <= MAX_ABSOLUTE_PREDICTION), axis=1))
    safe &= (math.isfinite(null_sigma) and .5 <= null_sigma <= MAX_SIGMA and
             math.isfinite(context_sigma) and .5 <= context_sigma <= MAX_SIGMA)
    reason[available & ~safe] = 3
    available &= safe
    if bool(np.any(available)):
        selected = np.flatnonzero(available)
        bounds = (0, (1 << width) - 1)
        for arm, mu, sigma in (('null_native', null_mean, null_sigma),
                               ('context_native', means, context_sigma)):
            mass = gaussian_logmass(np, y[selected], mu[selected],
                                    np.full(len(selected), sigma, dtype=np.float64),
                                    bounds, log_ndtr=log_ndtr)
            if not bool(np.all(mass['valid'])):
                raise TransportNumericalError('Unexpected Gaussian PMF failure; stop, never patch observed target')
            losses[arm][selected] = -mass['log_mass']
        z = logits[selected]
        bitloss = np.sum(np.logaddexp(0., np.where(observed[selected] != 0, -z, z)),
                         axis=1, dtype=np.float64)
        if not bool(np.all(np.isfinite(bitloss) & (bitloss >= 0))):
            raise TransportNumericalError('Unexpected bit PMF failure; stop, never patch observed target')
        losses['context_bits'][selected] = bitloss
    return dict(**losses, prior_nll=prior, prediction_available=available,
                unavailable_reason=reason, operational_evidence_certified=False)
