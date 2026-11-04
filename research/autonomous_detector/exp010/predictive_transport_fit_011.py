"""Draft matched three-arm fitting for the prospective011 diagnostic.

No I/O, numerical imports, heldout selection, scoring or operational approval.
The owner authenticates full input roles and bytes; selected identity hashes
describe row provenance and are not hashes of training values or raw sources.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from coordinate_parent_rank_011 import rank_parent, need
import fit_coordinate_density_010_v2 as fitting


@dataclass(frozen=True)
class TransportFit:
    target: object
    parent: object
    fitroles: tuple
    selected_rows: int
    matched_rows: int
    matched_capture_counts: tuple
    selected_identity_sha256: str
    matched_identity_sha256: str
    prior_probabilities: tuple
    parent_mean: float
    parent_scale: float
    null_native: tuple
    context_native: tuple
    context_bits: tuple
    fit_available: bool
    reason: str
    operational_evidence_certified: bool = False


def _identity(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def fit_bundle(np, view, fitroles, *, aliases=(), check=lambda: None):
    """Choose a parent using fitting data, then fit ALL arms on identical rows.

    Failure of any arm invalidates the bundle; no alternate-parent retry.
    Missing-context selected rows remain in the common diagnostic prior.
    """
    selection = rank_parent(np, view, fitroles, aliases=aliases, check=check)
    at = selection['selected_index']
    parent = None if at is None else view['candidates'][at]
    ids = tuple(view['identities'])
    targets = tuple(view['target_codes'])
    width = len(view['target'].bits)
    prior = tuple((sum((value >> bit) & 1 for value in targets) + .5) /
                  (len(targets) + 1.) for bit in range(width))
    keep = tuple(i for i, row in enumerate(view['parent_codes'])
                 if at is None or row[at] is not None)
    matched_ids = tuple(ids[i] for i in keep)
    capture_counts = tuple((capture, sum(c == capture for c, row in matched_ids))
                           for capture in fitroles)
    state = dict(target=view['target'], parent=parent, fitroles=fitroles,
                 selected_rows=len(ids), matched_rows=len(keep),
                 matched_capture_counts=capture_counts,
                 selected_identity_sha256=_identity(ids),
                 matched_identity_sha256=_identity(matched_ids),
                 prior_probabilities=prior, parent_mean=0., parent_scale=1.,
                 null_native=(), context_native=(), context_bits=(),
                 fit_available=False, reason='INSUFFICIENT_MATCHED_CAPTURE_ROWS')
    if sum(count >= 32 for capture, count in capture_counts) < 2:
        return TransportFit(**state), selection
    check()
    y = np.asarray(tuple(targets[i] for i in keep), dtype=np.int64)
    if parent is None:
        x = np.empty((len(keep), 0), dtype=np.float64)
    else:
        raw = np.asarray(tuple(view['parent_codes'][i][at] for i in keep),
                         dtype=np.float64)
        mean = float(np.mean(raw))
        scale = float(np.std(raw, ddof=0))
        if not math.isfinite(mean) or not math.isfinite(scale) or scale <= 0:
            state['reason'] = 'INVALID_FITTING_NORMALIZATION'
            return TransportFit(**state), selection
        state.update(parent_mean=mean, parent_scale=scale)
        x = ((raw - mean) / scale)[:, None]
    null = fitting.fit_affine(np, np.empty((len(y), 0), dtype=np.float64), y, width)
    check()
    native = null if parent is None else fitting.fit_affine(np, x, y, width)
    check()
    bits = (fitting.fit_marginal_bits(np, y, width) if parent is None else
            fitting.fit_bits(np, x, y, width))
    check()
    if any(result['status'] != 'fit_valid' for result in (null, native, bits)):
        state['reason'] = 'PAIRED_FIT_REJECTED_NO_ALTERNATE_PARENT'
        return TransportFit(**state), selection
    def gaussian(result):
        p = result['parameters']
        return p['intercept'], tuple(p['coefficients']), p['sigma']
    p = bits['parameters']
    state.update(null_native=gaussian(null), context_native=gaussian(native),
                 context_bits=(tuple(p['intercepts']),
                               tuple(tuple(row) for row in p['coefficients'])),
                 fit_available=True, reason='MATCHED_DIAGNOSTIC_FIT_ONLY')
    need(all(0 < probability < 1 for probability in prior), 'Proper shared prior')
    return TransportFit(**state), selection
