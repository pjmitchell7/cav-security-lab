"""Supplied-view fitting and selected-inner choice; no I/O/numerical imports.

Caller owns capture roles, fixed shortlist provenance and full outer population.
All numerical fitting delegates to immutable accepted010 mechanics.
"""
from dataclasses import dataclass
from fractions import Fraction
import math
import fit_coordinate_density_010_v2 as fitting
from vector_native_logmass_010 import gaussian_logmass
from protected_probability_017 import (ARMS, need, prior_from_selected,
                                       reference_logp, protect_batch)


@dataclass(frozen=True)
class NativeFit:
    indices: tuple
    means: tuple
    scales: tuple
    parameters: tuple
    valid: bool
    reason: str


@dataclass(frozen=True)
class ProtectedFit:
    target: object
    fitroles: tuple
    shortlist: tuple
    single: tuple
    pair: tuple
    prior_probabilities: tuple
    null: NativeFit
    one: NativeFit
    two: NativeFit
    bit_parameters: tuple
    selected_rows: int
    matched_capture_counts: tuple
    fit_available: bool
    reason: str
    operational_evidence_certified: bool = False


def validate_view(view, roles, shortlist):
    need(type(roles) is tuple and len(roles) in (2, 3) and len(set(roles)) == len(roles),
         'Two or three explicit fitting roles')
    target, candidates = view['target'], tuple(view['candidates'])
    width = len(target.bits)
    need(width in (8, 16) and not target.signed and target.kind != 'uncertain',
         'Unsigned fixed native target')
    need(type(shortlist) is tuple and len(shortlist) <= 4 and
         len(set(shortlist)) == len(shortlist) and
         all(type(i) is int and 0 <= i < len(candidates) for i in shortlist),
         'Explicit unique shortlist<=4')
    physical = tuple((candidates[i].query, candidates[i].bits) for i in shortlist)
    need(len(set(physical)) == len(physical), 'Distinct physical shortlisted inputs')
    for i in shortlist:
        parent = candidates[i]
        need(not parent.signed and parent.kind != 'uncertain' and
             len(parent.bits) in (8, 16) and
             not (parent.query == target.query and parent.mask & target.mask),
             'Masked unsigned parent; target cannot be copied')
    ids, y, rows = tuple(view['identities']), tuple(view['target_codes']), tuple(view['parent_codes'])
    need(len(ids) == len(y) == len(rows) <= 256*len(roles), 'Selected view extent')
    order, last = {r: i for i, r in enumerate(roles)}, None
    counts = dict.fromkeys(roles, 0)
    for identity, value, row in zip(ids, y, rows):
        need(type(identity) is tuple and len(identity) == 2, 'Source identity pair')
        capture, source = identity
        need(capture in order and type(source) is int and source >= 0, 'Fitting-only identities')
        current = order[capture], source
        need(last is None or current > last, 'Unique role/source order')
        last = current
        counts[capture] += 1
        need(counts[capture] <= 256 and type(value) is int and 0 <= value < 1 << width,
             'Selected counts/native values')
        need(len(row) == len(candidates), 'Complete candidate columns')
        for i in shortlist:
            v = row[i]
            need(v is None or type(v) is int and 0 <= v < 1 << len(candidates[i].bits),
                 'Exact parent integer or missing None')
    return ids, y, rows


def _subset(view, roles):
    keep = tuple(i for i, identity in enumerate(view['identities']) if identity[0] in roles)
    return dict(target=view['target'], candidates=view['candidates'],
                identities=tuple(view['identities'][i] for i in keep),
                target_codes=tuple(view['target_codes'][i] for i in keep),
                parent_codes=tuple(view['parent_codes'][i] for i in keep))


def _common(rows, shortlist):
    return tuple(i for i, row in enumerate(rows) if all(row[j] is not None for j in shortlist))


def choose_shortlist(np, view, roles, *, aliases=(), check=lambda: None):
    """Outer-fitting only exact Pearson top4; zero target covariance is legal."""
    ids, y, rows = validate_view(view, roles, ())
    need(len(roles) == 3, 'Shortlist selected only in outer-three fitting roles')
    candidates = tuple(view['candidates'])
    need(len(candidates) <= 848, 'Bounded fixed candidate inventory')
    need(all(len(f.bits) in (8, 16) for f in candidates), 'Fixed native candidate widths')
    blocked = {}
    for field in (view['target'],)+tuple(aliases):
        blocked[field.query] = blocked.get(field.query, 0) | field.mask
    physical = tuple((f.query, f.bits) for f in candidates)
    need(len(set(physical)) == len(physical), 'Unique physical candidate inventory')
    # One bounded selected matrix and sufficient statistics, not Python scalar
    # Pearson loops for every row/candidate/capture. No target/outer data I/O.
    for row in rows:
        for value, field in zip(row, candidates):
            need(value is None or type(value) is int and 0 <= value < 1 << len(field.bits),
                 'Exact candidate integer or missing')
    if not rows or not candidates:
        return dict(shortlist=(), reports=(), reason='NO_SELECTED_ROWS_OR_CANDIDATES')
    x = np.asarray(tuple(tuple(-1 if v is None else v for v in row) for row in rows), dtype=np.int64)
    yy = np.asarray(y, dtype=np.int64)[:, None]
    complete = x >= 0
    safe = np.where(complete, x, 0)
    n = np.sum(complete, axis=0, dtype=np.int64)
    sx = np.sum(safe, axis=0, dtype=np.int64)
    sy = np.sum(np.where(complete, yy, 0), axis=0, dtype=np.int64)
    sxx = np.sum(safe*safe, axis=0, dtype=np.int64)
    syy = np.sum(np.where(complete, yy*yy, 0), axis=0, dtype=np.int64)
    sxy = np.sum(safe*yy, axis=0, dtype=np.int64)
    capture_counts, capture_variation = [], []
    for role in roles:
        at = np.asarray(tuple(identity[0] == role for identity in ids), dtype=np.bool_)
        part = x[at]
        if len(part):
            count = np.sum(part >= 0, axis=0, dtype=np.int64)
            lo = np.min(np.where(part >= 0, part, 65536), axis=0)
            hi = np.max(part, axis=0)
            varying = (count > 0) & (hi > lo)
        else:
            count = np.zeros(len(candidates), dtype=np.int64)
            varying = np.zeros(len(candidates), dtype=np.bool_)
        capture_counts.append(count); capture_variation.append(varying)
    reports, eligible = [], []
    for j, field in enumerate(candidates):
        check()
        structural = not field.signed and field.kind != 'uncertain' and len(field.bits) in (8, 16)
        structural &= not bool(field.mask & blocked.get(field.query, 0))
        counts = tuple((role, int(count[j])) for role, count in zip(roles, capture_counts))
        varying = sum(bool(v[j]) for v in capture_variation)
        nn = int(n[j])
        vx = nn*int(sxx[j])-int(sx[j])**2
        vy = nn*int(syy[j])-int(sy[j])**2
        cov = nn*int(sxy[j])-int(sx[j])*int(sy[j])
        valid = structural and sum(count >= 32 for role, count in counts) >= 2 and varying >= 2 and vx > 0
        association = Fraction(cov*cov, vx*vy) if valid and vy > 0 else Fraction(0)
        reports.append(dict(index=j, physical=physical[j], eligible=valid,
                            capture_counts=counts, varying_captures=varying,
                            association_numerator=association.numerator,
                            association_denominator=association.denominator))
        if valid:
            eligible.append((association, physical[j], j))
    ordered = sorted(eligible, key=lambda item: (-item[0], item[1]))
    return dict(shortlist=tuple(item[2] for item in ordered[:4]), reports=tuple(reports),
                reason='OUTER_FITTING_TOP4_ONLY')


def _bad(indices, reason):
    return NativeFit(tuple(indices), (), (), (), False, reason)


def _native(np, view, roles, shortlist, indices, check):
    ids, y, rows = validate_view(view, roles, shortlist)
    need(all(i in shortlist for i in indices) and len(indices) <= 2, 'Model input subset')
    keep = _common(rows, shortlist)
    counts = tuple(sum(ids[i][0] == r for i in keep) for r in roles)
    if sum(n >= 32 for n in counts) < 2:
        return _bad(indices, 'INSUFFICIENT_COMMON_ROWS')
    means, scales, columns = [], [], []
    for j in indices:
        raw = np.asarray(tuple(rows[i][j] for i in keep), dtype=np.float64)
        mean, scale = float(np.mean(raw)), float(np.std(raw, ddof=0))
        if not math.isfinite(mean) or not math.isfinite(scale) or scale <= 0:
            return _bad(indices, 'INVALID_NORMALIZATION')
        means.append(mean); scales.append(scale); columns.append((raw-mean)/scale)
    x = np.column_stack(columns) if columns else np.empty((len(keep), 0), dtype=np.float64)
    check()
    result = fitting.fit_affine(np, x, np.asarray(tuple(y[i] for i in keep), dtype=np.int64),
                                len(view['target'].bits))
    check()
    if result['status'] != 'fit_valid':
        return _bad(indices, result['reason'])
    p = result['parameters']
    return NativeFit(tuple(indices), tuple(means), tuple(scales),
                     (p['intercept'], tuple(p['coefficients']), p['sigma']), True, 'FIT_ONLY')


def _native_loss(np, model, view, prior, shortlist, *, log_ndtr):
    y = np.asarray(view['target_codes'], dtype=np.int64)
    rows = tuple(view['parent_codes'])
    complete = np.asarray(tuple(all(row[j] is not None for j in shortlist) for row in rows), dtype=np.bool_)
    # Bounds passed explicitly through helper rather than mutable module state.
    q, safe = native_logq(np, model, y, rows, complete, len(view['target'].bits), log_ndtr=log_ndtr)
    ref = reference_logp(np, y, prior)
    packet = protect_batch(np, ref, {arm: q for arm in ARMS[1:]},
                           fit_available=model.valid, common_complete=complete, input_safe=safe)
    return math.fsum(float(v) for v in packet['losses']['pair_native']), int(np.count_nonzero(packet['prediction_available']))


def _native_mean(np, model, rows):
    n = len(rows)
    safe = np.ones(n, dtype=np.bool_)
    if not model.valid:
        return np.zeros(n, dtype=np.float64), .5, safe
    intercept, coefficients, sigma = model.parameters
    mu = np.full(n, intercept, dtype=np.float64)
    with np.errstate(over='ignore', invalid='ignore'):
        for j, mean, scale, weight in zip(model.indices, model.means, model.scales, coefficients):
            column = np.asarray(tuple(mean if row[j] is None else row[j] for row in rows), dtype=np.float64)
            mu += weight*((column-mean)/scale)
    safe &= np.isfinite(mu) & (np.abs(mu) <= 2**32)
    safe &= math.isfinite(sigma) and .5 <= sigma <= 65536.
    return mu, sigma, safe


def native_logq(np, model, y, rows, complete, width, *, log_ndtr):
    q = np.full(len(y), np.nan, dtype=np.float64)
    mu, sigma, safe = _native_mean(np, model, rows)
    if not model.valid:
        return q, safe
    at = np.flatnonzero(complete & safe)
    if len(at):
        mass = gaussian_logmass(np, y[at], mu[at], np.full(len(at), sigma),
                                (0, (1 << width)-1), log_ndtr=log_ndtr)
        if not bool(np.all(mass['valid'])):
            raise ValueError('Unexpected native PMF failure; fatal')
        q[at] = mass['log_mass']
    return q, safe


def choose_inner(np, view, roles, shortlist, selected_capture_bit_denominators, *,
                 log_ndtr, check=lambda: None):
    """Explicit shortlist supplied by caller; never examines an outer capture."""
    ids, y, rows = validate_view(view, roles, shortlist)
    need(len(roles) == 3 and set(selected_capture_bit_denominators) == set(roles) and
         all(type(n) is int and n > 0 for n in selected_capture_bit_denominators.values()),
         'Fixed ALL-selected-active-bit capture denominators')
    candidates = tuple(view['candidates'])
    canonical = tuple(sorted(shortlist, key=lambda j: (candidates[j].query, candidates[j].bits)))
    pairs = tuple((a, b) for at, a in enumerate(canonical) for b in canonical[at+1:]
                  if not (candidates[a].query == candidates[b].query and candidates[a].mask & candidates[b].mask))
    if len(set(y)) < 2 or not pairs:
        return dict(single=(), pair=(), reason='NO_TWO_INPUT_TEST', records=())
    policies = tuple((j,) for j in shortlist)+pairs
    records = []
    for indices in policies:
        losses, valid = [], True
        for heldout in roles:
            train = tuple(r for r in roles if r != heldout)
            fitting_view, heldout_view = _subset(view, train), _subset(view, (heldout,))
            prior = prior_from_selected(fitting_view['target_codes'], len(view['target'].bits))
            model = _native(np, fitting_view, train, shortlist, indices, check)
            loss, available = _native_loss(np, model, heldout_view, prior, shortlist, log_ndtr=log_ndtr)
            valid &= model.valid
            losses.append(dict(capture=heldout, loss=loss, rows=len(heldout_view['target_codes']),
                               available=available, fit_valid=model.valid, reason=model.reason))
        objective = math.fsum(piece['loss']/selected_capture_bit_denominators[piece['capture']]
                              for piece in losses)/len(roles)
        physical = tuple((candidates[i].query, candidates[i].bits) for i in indices)
        records.append(dict(indices=indices, physical=physical, valid=valid,
                            objective=objective, captures=tuple(losses)))
    singles = tuple(r for r in records if r['valid'] and len(r['indices']) == 1)
    pairs = tuple(r for r in records if r['valid'] and len(r['indices']) == 2)
    if not singles or not pairs:
        return dict(single=(), pair=(), reason='NO_INNER_VALID_PAIR_OR_SINGLE', records=tuple(records))
    single = min(singles, key=lambda r: (r['objective'], r['physical']))
    pair = min(pairs, key=lambda r: (r['objective'], r['physical']))
    return dict(single=single['indices'], pair=pair['indices'], reason='SELECTED_INNER_ONLY', records=tuple(records))


def fit_final(np, view, roles, shortlist, choice, *, check=lambda: None):
    ids, y, rows = validate_view(view, roles, shortlist)
    prior = prior_from_selected(y, len(view['target'].bits))
    single, pair = tuple(choice['single']), tuple(choice['pair'])
    need(len(roles) == 3 and all(j in shortlist for j in single+pair) and
         len(set(single)) == len(single) and len(set(pair)) == len(pair),
         'Selected policy coordinates belong to unchanged shortlist')
    if len(pair) == 2:
        a, b = (view['candidates'][j] for j in pair)
        need(not (a.query == b.query and a.mask & b.mask), 'Disjoint physical pair')
    keep = _common(rows, shortlist)
    counts = tuple((r, sum(ids[i][0] == r for i in keep)) for r in roles)
    no = len(set(y)) < 2 or len(single) != 1 or len(pair) != 2
    if no:
        null = one = two = _bad((), 'NO_TWO_INPUT_TEST')
    else:
        null = _native(np, view, roles, shortlist, (), check)
        one = _native(np, view, roles, shortlist, single, check)
        two = _native(np, view, roles, shortlist, pair, check)
    valid = all(m.valid for m in (null, one, two))
    bits = ()
    if valid:
        x = np.asarray(tuple(tuple((rows[i][j]-mean)/scale for j, mean, scale in
                             zip(pair, two.means, two.scales)) for i in keep), dtype=np.float64)
        check()
        result = fitting.fit_bits(np, x, np.asarray(tuple(y[i] for i in keep), dtype=np.int64), len(view['target'].bits))
        check()
        valid = result['status'] == 'fit_valid'
        if valid:
            p = result['parameters']
            bits = tuple(p['intercepts']), tuple(tuple(row) for row in p['coefficients'])
    def local(model):
        return NativeFit(tuple(shortlist.index(j) for j in model.indices), model.means,
                         model.scales, model.parameters, model.valid, model.reason)
    return ProtectedFit(view['target'], roles, tuple(view['candidates'][i] for i in shortlist),
                        tuple(shortlist.index(j) for j in single),
                        tuple(shortlist.index(j) for j in pair), prior,
                        local(null), local(one), local(two), bits, len(ids), counts, valid,
                        'FITTED_DIAGNOSTIC_ONLY' if valid else 'ALL_ARMS_REFERENCE_NO_TWO_INPUT_TEST')


def score_batch(np, model, values, shortlist_codes, common_complete, *, log_ndtr):
    """Exact root grouping callback bridge, with all-four input validation."""
    need(type(model) is ProtectedFit, 'Authenticated supplied fitted bundle')
    y, x, complete = np.asarray(values), np.asarray(shortlist_codes), np.asarray(common_complete)
    n, k = len(y), len(model.shortlist)
    need(y.ndim == 1 and y.dtype.kind in 'iu' and n <= 8192 and
         bool(np.all((y >= 0) & (y < 1 << len(model.target.bits)))), 'Native observed values')
    y = y.astype(np.int64, copy=False)
    need(x.shape == (n, k) and x.dtype.kind in 'iu' and complete.shape == (n,) and
         complete.dtype == np.dtype('bool'), 'Exact shortlist context matrix')
    for j, field in enumerate(model.shortlist):
        need(bool(np.all((x[:, j] >= -1) & (x[:, j] < 1 << len(field.bits)))),
             'Missing -1 or exact native parent code')
    # Caller usability may reject otherwise present stale inputs; it cannot bless
    # a missing non-pair or non-single input as common-complete.
    need(not bool(np.any(complete & np.any(x < 0, axis=1))), 'Complete includes ALL shortlist codes')
    rows = tuple(tuple(None if int(v) == -1 else int(v) for v in row) for row in x)
    ref = reference_logp(np, y, model.prior_probabilities)
    logs = {arm: np.full(n, np.nan, dtype=np.float64) for arm in ARMS[1:]}
    safe = np.ones(n, dtype=np.bool_)
    if model.fit_available:
        prepared = {}
        for arm, native in (('null_native', model.null), ('single_native', model.one),
                            ('pair_native', model.two)):
            mu, sigma, ok = _native_mean(np, native, rows)
            prepared[arm] = mu, sigma
            safe &= ok
        intercepts, weights = model.bit_parameters
        z = np.broadcast_to(np.asarray(intercepts, dtype=np.float64), (n, len(intercepts))).copy()
        with np.errstate(over='ignore', invalid='ignore'):
            for axis, (j, mean, scale) in enumerate(zip(model.pair, model.two.means, model.two.scales)):
                normalized = np.asarray(tuple(0. if row[j] is None else (row[j]-mean)/scale for row in rows), dtype=np.float64)
                z += normalized[:, None]*np.asarray(weights, dtype=np.float64)[:, axis]
        safe &= np.all(np.isfinite(z) & (np.abs(z) <= 2**32), axis=1)
        at = np.flatnonzero(complete & safe)
        if len(at):
            # Establish shared input-only numerical availability for ALL arms
            # before evaluating ANY observed target PMF.
            for arm, (mu, sigma) in prepared.items():
                mass = gaussian_logmass(np, y[at], mu[at], np.full(len(at), sigma),
                                        (0, (1 << len(model.target.bits))-1), log_ndtr=log_ndtr)
                if not bool(np.all(mass['valid'])):
                    raise ValueError('Unexpected native PMF failure; fatal')
                logs[arm][at] = mass['log_mass']
            bits = (y[at, None] >> np.arange(len(model.target.bits), dtype=np.int64)) & 1
            logs['pair_bits'][at] = -np.sum(np.logaddexp(0., np.where(bits != 0, -z[at], z[at])), axis=1, dtype=np.float64)
    return protect_batch(np, ref, logs, fit_available=model.fit_available,
                         common_complete=complete, input_safe=safe)
