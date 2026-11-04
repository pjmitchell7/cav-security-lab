"""Selected-fitting-only single-parent ranking for prospective diagnostic011.

No source access, third-party imports, fitting or qualification authority.
Exact integer Pearson sufficient statistics avoid a tolerance-based tie rule.
Missing parents remain missing; heldout likelihood never selects a parent.
This draft component requires independent review before numerical execution.
"""
from fractions import Fraction


def need(ok, message):
    if not ok:
        raise ValueError(message)


def rank_parent(np, view, fitroles, *, aliases=(), check=lambda: None):
    """Return at most one index in the explicitly masked candidate inventory.

    A parent needs32 complete selected rows in each of at least two fitting
    captures, within-capture variation in at least two captures, and nonzero
    pooled linear association. No observed-output range is used. Every candidate
    and reason is reported; no parent is an explicit NULL result.
    """
    need(type(fitroles) is tuple and len(fitroles) == 3 and
         len(set(fitroles)) == 3, 'Three explicit disjoint model-fitting captures')
    target = view['target']
    ids = tuple(view['identities'])
    values = tuple(view['target_codes'])
    candidates = tuple(view['candidates'])
    need(not target.signed and target.kind != 'uncertain' and
         all(not field.signed and field.kind != 'uncertain' for field in candidates),
         'Declared unsigned coordinates, not inferred physical semantics')
    rows = tuple(tuple(row) for row in view['parent_codes'])
    need(len(ids) == len(values) == len(rows) <= 768,
         'Immutable selected target population, at most256 per fitting capture')
    need(len(candidates) <= 848 and all(len(row) == len(candidates) for row in rows),
         'Complete bounded physical candidate matrix')
    blocked = {}
    for field in (target,) + tuple(aliases):
        blocked[field.query] = blocked.get(field.query, 0) | field.mask
    for field in candidates:
        need(not field.mask & blocked.get(field.query, 0),
             'Target and aliases physically absent before parent ranking')
    physical = tuple((field.query, field.bits) for field in candidates)
    need(len(set(physical)) == len(physical), 'Unique physical parent coordinates')
    order = {capture: index for index, capture in enumerate(fitroles)}
    counts = {capture: 0 for capture in fitroles}
    last = None
    for identity, value, row in zip(ids, values, rows):
        capture, source = identity
        need(capture in order and type(source) is int and source >= 0,
             'Only explicit model-fitting source identities')
        current = order[capture], source
        need(last is None or current > last, 'Unique canonical fitting source order')
        last = current
        counts[capture] += 1
        need(counts[capture] <= 256 and type(value) is int and
             0 <= value < 1 << len(target.bits), 'Exact bounded target codes')
        need(all(item is None or type(item) is int and
                 0 <= item < 1 << len(field.bits)
                 for item, field in zip(row, candidates)),
             'Exact native parent codes; None distinct from real zero')
    if not ids or not candidates:
        return dict(selected_index=None, reason='NO_TARGET_ROWS_OR_CANDIDATES',
                    reports=(), target_rows=len(ids))
    # n<=768 and unsigned16-bit inputs bound every int64 statistic below2^63.
    need(len(target.bits) in (8, 16) and
         all(len(field.bits) in (8, 16) for field in candidates),
         'Fixed unsigned byte/word coordinates')
    x = np.asarray(tuple(tuple(-1 if item is None else item for item in row)
                         for row in rows), dtype=np.int64)
    y = np.asarray(values, dtype=np.int64)[:, None]
    complete = x >= 0
    safe = np.where(complete, x, 0)
    n = np.sum(complete, axis=0, dtype=np.int64)
    sx = np.sum(safe, axis=0, dtype=np.int64)
    sy = np.sum(np.where(complete, y, 0), axis=0, dtype=np.int64)
    sxx = np.sum(safe * safe, axis=0, dtype=np.int64)
    syy = np.sum(np.where(complete, y * y, 0), axis=0, dtype=np.int64)
    sxy = np.sum(safe * y, axis=0, dtype=np.int64)
    reports, eligible = [], []
    for index, field in enumerate(candidates):
        check()
        capture_counts, varying = [], 0
        for capture in fitroles:
            indices = [i for i, identity in enumerate(ids)
                       if identity[0] == capture and rows[i][index] is not None]
            capture_counts.append((capture, len(indices)))
            varying += int(len({rows[i][index] for i in indices}) >= 2)
        count = int(n[index])
        vx = count * int(sxx[index]) - int(sx[index]) ** 2
        vy = count * int(syy[index]) - int(sy[index]) ** 2
        covariance = count * int(sxy[index]) - int(sx[index]) * int(sy[index])
        enough = sum(size >= 32 for capture, size in capture_counts) >= 2
        valid = enough and varying >= 2 and vx > 0 and vy > 0 and covariance != 0
        fraction = Fraction(covariance ** 2, vx * vy) if valid else Fraction(0)
        need(0 <= fraction <= 1, 'Exact Pearson squared correlation bounds')
        reports.append(dict(index=index, physical=physical[index], rows=count,
                            complete_capture_counts=tuple(capture_counts),
                            varying_captures=varying, eligible=valid,
                            association_numerator=fraction.numerator,
                            association_denominator=fraction.denominator))
        if valid:
            eligible.append((fraction, physical[index], index))
    selected = min(eligible, key=lambda item: (-item[0], item[1])) if eligible else None
    return dict(selected_index=selected[2] if selected else None,
                reason='EXACT_FIT_ONLY_CORRELATION' if selected else 'NO_ELIGIBLE_PARENT',
                reports=tuple(reports), target_rows=len(ids),
                operational_evidence_certified=False)
