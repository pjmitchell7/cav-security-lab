"""Bounded multi-RHS native OLS adapter; NumPy explicitly injected.

No role/domain/mask certification, source I/O, candidate selection or CDF rewrite.
Only identical already-normalized design/row masks may share a call. This NEW
prospectively frozen implementation is authoritative for supplied fits, with
fixed rank-band fallback. Floating outputs need not equal historical scalar
rounding. Owner still controls candidate search, loss reduction and exact ties.
"""
import math
import hashlib
import json
from fit_coordinate_density_010 import fit_affine, _inputs


def _scalar(np, parents, codes, widths, reason, group_sha256):
    return dict(status="batch_valid", backend="scalar_fallback", reason=reason,
                fits=tuple(fit_affine(np, parents, codes[:, j], width) for j, width in enumerate(widths)),
                fit_backend_authoritative=True, candidate_search_authority=False,
                group_sha256=group_sha256, role_domain_mask_certified=False)


def _identity(np, a, codes, widths, row_keys, parent_keys, target_keys, normalizers):
    def coordinate(key):
        if (type(key) is not tuple or len(key) != 2 or type(key[0]) is not int
            or not 0 <= key[0] <= 0x1fffffff or type(key[1]) is not tuple
            or not 1 <= len(key[1]) <= 16 or len(set(key[1])) != len(key[1])
            or any(type(bit) is not int or not 0 <= bit < 64 for bit in key[1])):
            raise ValueError("explicit query/significance-ordered physical coordinate")
    if type(row_keys) is not tuple or len(row_keys) != len(codes):
        raise ValueError("one canonical source-capture/source-row key per design row")
    for key in row_keys:
        if type(key) is not tuple or len(key) != 2 or type(key[0]) is not int or not 0 <= key[0] < 7 or type(key[1]) is not int or key[1] < 0:
            raise ValueError("source capture inventory ordinal0..6 and nonnegative raw row")
    if tuple(sorted(set(row_keys))) != row_keys:
        raise ValueError("strict source capture then source row order, no duplicate rows")
    if type(parent_keys) is not tuple or len(parent_keys) != a.shape[1]-1 or type(target_keys) is not tuple or len(target_keys) != len(widths):
        raise ValueError("one physical identity per design parent/RHS")
    for key in parent_keys+target_keys:
        coordinate(key)
    if tuple(sorted(set(parent_keys))) != parent_keys or tuple(sorted(set(target_keys))) != target_keys:
        raise ValueError("unique canonical parent and RHS physical order")
    if any(len(key[1]) != width for key, width in zip(target_keys, widths)) or len({key[0] for key in target_keys}) != 1:
        raise ValueError("same-query RHS widths agree with physical bits")
    for i, left in enumerate(target_keys):
        for right in target_keys[i+1:]:
            if set(left[1]) & set(right[1]):
                raise ValueError("RHS targets have disjoint present physical bits")
    for parent in parent_keys:
        for target in target_keys:
            if parent[0] == target[0] and set(parent[1]) & set(target[1]):
                raise ValueError("a shared parent may not contain ANY RHS target bit")
    if type(normalizers) is not tuple or len(normalizers) != len(parent_keys):
        raise ValueError("one frozen median/IQR per parent")
    for pair in normalizers:
        if type(pair) is not tuple or len(pair) != 2 or not all(type(v) in (int,float) and math.isfinite(v) for v in pair) or pair[1] <= 0:
            raise ValueError("finite median and positive IQR")
    canonical = dict(row_keys=row_keys, parent_keys=parent_keys, target_keys=target_keys,
                     widths=widths, normalizers=normalizers,
                     design_sha256=hashlib.sha256(np.ascontiguousarray(a, dtype="<f8").tobytes()).hexdigest())
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()


def fit_native_batch(np, parents, targets, widths, *, row_keys, parent_keys, target_keys, normalizers):
    """Authoritative prospective fixed multi-RHS SVD, not candidate search.

    Supplied group must share EXACT design/row mask/normalization. Source-capture
    row order, parent physical order and RHS physical order are enforced. The
    fixed16x rcond guard invokes the accepted scalar implementation for ALL RHS.
    Else multi-RHS computed F64 outputs are authoritative: no score-tie epsilon
    or retrospective scalar arbitration. Owner freezes runtime/threads2 and
    strict loss reduction/tie rules before data. No role/domain evidence here.
    """
    try:
        y0 = np.asarray(targets)
        if y0.ndim != 2 or y0.dtype.kind not in "iu" or not 1 <= y0.shape[1] <= 8:
            raise ValueError("1..8 exact integer target columns")
        if type(widths) is not tuple or len(widths) != y0.shape[1]:
            raise ValueError("one explicit width per target")
        a, _ = _inputs(np, parents, y0[:, 0], widths[0])
        for j, width in enumerate(widths):
            if type(width) is not int or not 1 <= width <= 16 or not bool(np.all((y0[:, j] >= 0) & (y0[:, j] < (1 << width)))):
                raise ValueError("unsigned native target alphabet")
        codes = np.array(y0, dtype=np.int64, copy=True)
        group_sha256 = _identity(np, a, codes, widths, row_keys, parent_keys, target_keys, normalizers)
        values = codes.astype(np.float64)
        beta, _, rank, singular = np.linalg.lstsq(a, values, rcond=1e-12)
        if int(rank) != a.shape[1]:
            return _scalar(np, parents, codes, widths, "RANK_DEFICIENT_SCALAR_CONFIRMATION", group_sha256)
        largest = float(singular[0])
        if not math.isfinite(largest) or largest <= 0 or not bool(np.all(np.isfinite(singular))):
            return _scalar(np, parents, codes, widths, "NONFINITE_SINGULAR_SCALAR_CONFIRMATION", group_sha256)
        if any(1e-12/16 <= float(s)/largest <= 1e-12*16 for s in singular):
            return _scalar(np, parents, codes, widths, "NEAR_RCOND_SCALAR_CONFIRMATION", group_sha256)
        residuals = values-a @ beta
        if not bool(np.all(np.isfinite(beta))) or not bool(np.all(np.isfinite(residuals))):
            return _scalar(np, parents, codes, widths, "NONFINITE_BATCH_SCALAR_CONFIRMATION", group_sha256)
        fits = []
        for j, width in enumerate(widths):
            residual = residuals[:, j]
            mse = float(np.mean(residual*residual))
            sigma = max(.5, math.sqrt(mse))
            objective = float(np.sum(residual*residual))
            if not all(math.isfinite(v) for v in (mse, sigma, objective)):
                fits.append(fit_affine(np, parents, codes[:, j], width))
                continue
            fits.append(dict(status="fit_valid", evidence_certified=False, kind="affine_gaussian",
                             parameters=dict(intercept=float(beta[0, j]), coefficients=tuple(float(v) for v in beta[1:, j]), sigma=sigma),
                             objective=dict(name="OLS_sum_squared_error", value=objective), iterations=1,
                             rank=int(rank), singular_values=tuple(float(v) for v in singular), rows=len(values),
                             parent_count=a.shape[1]-1, parameter_count=a.shape[1]+1, width=width,
                             bounds=(0, (1 << width)-1), sigma_floor=.5, rcond=1e-12))
        return dict(status="batch_valid", backend="multi_RHS_lstsq", fits=tuple(fits),
                    fit_backend_authoritative=True, candidate_search_authority=False,
                    group_sha256=group_sha256, role_domain_mask_certified=False,
                    numerical_scope="Frozen multi-RHS F64 implementation; exact computed ties use owner canonical rules, no tolerance/scalar arbitration.")
    except (ValueError, TypeError, OverflowError, np.linalg.LinAlgError) as error:
        return dict(status="batch_rejected", reason="INVALID_OR_NUMERICAL_BATCH", detail=str(error),
                    fits=None, fit_backend_authoritative=False, candidate_search_authority=False,
                    role_domain_mask_certified=False)
