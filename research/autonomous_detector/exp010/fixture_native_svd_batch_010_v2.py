"""Invented scalar/batch parity fixtures; NumPy injected, no automatic run."""
import math
from native_svd_batch_010_v2 import fit_native_batch
from fit_coordinate_density_010 import fit_affine
from joint_field_residual_010_v3 import integer_log_mass


def _parity(batch, scalar):
    assert batch["status"] == scalar["status"]
    if scalar["status"] != "fit_valid":
        assert batch["reason"] == scalar["reason"]
        return
    assert batch["rank"] == scalar["rank"] and batch["parameter_count"] == scalar["parameter_count"]
    bp, sp = batch["parameters"], scalar["parameters"]
    for b, s in zip((bp["intercept"], *bp["coefficients"], bp["sigma"]), (sp["intercept"], *sp["coefficients"], sp["sigma"])):
        assert abs(b-s) <= 1e-11*(1+abs(s))
    assert abs(batch["objective"]["value"]-scalar["objective"]["value"]) <= 1e-10*(1+scalar["objective"]["value"])
    # Match actual native PMFs near fitted means; do not test underflow as zero.
    lo, hi = scalar["bounds"]
    for value in range(max(lo, round(sp["intercept"])-3), min(hi, round(sp["intercept"])+3)+1):
        a = integer_log_mass(value, bp["intercept"], bp["sigma"], (lo, hi))
        b = integer_log_mass(value, sp["intercept"], sp["sigma"], (lo, hi))
        assert abs(a-b) <= 1e-10*(1+abs(b))


def _call(np, parents, targets, widths, **overrides):
    # Fixture-only canonical identity generation; not a raw-data adapter.
    n = len(targets)
    d = np.asarray(parents).shape[1]
    cursor = 0
    targets_keys = []
    for width in widths:
        targets_keys.append((1, tuple(range(cursor, cursor+width))))
        cursor += width
    args = dict(row_keys=tuple((0, i) for i in range(n)),
                parent_keys=tuple((2+j, tuple(range(8))) for j in range(d)),
                target_keys=tuple(targets_keys), normalizers=tuple((0., 1.) for _ in range(d)))
    args.update(overrides)
    return fit_native_batch(np, parents, targets, widths, **args)


def run(np):
    tests = []
    parents, targets = [], []
    for x in range(-2, 3):
        for z in (-1, 1):
            for noise in (-1, 1):
                parents.append((x, z))
                targets.append((64+2*x-3*z+noise, 100-x+2*z-noise, 5))
    x = np.array(parents, dtype=np.float64)
    y = np.array(targets, dtype=np.int64)
    before_x, before_y = x.tobytes(), y.tobytes()
    widths = (8, 8, 3)
    result = _call(np, x, y, widths)
    assert result["status"] == "batch_valid" and result["backend"] == "multi_RHS_lstsq"
    assert result["fit_backend_authoritative"] is True and result["candidate_search_authority"] is False and result["role_domain_mask_certified"] is False
    scalar = tuple(fit_affine(np, x, y[:, j], w) for j, w in enumerate(widths))
    for b, s in zip(result["fits"], scalar):
        _parity(b, s)
        assert b["evidence_certified"] is False
    assert abs(result["fits"][0]["parameters"]["intercept"]-64.) < 1e-11
    assert abs(result["fits"][0]["parameters"]["sigma"]-1.) < 1e-11
    assert result["fits"][2]["parameters"]["sigma"] == .5
    assert x.tobytes() == before_x and y.tobytes() == before_y
    tests.append("multiRHS_two_parent_known_affine_scalar_PMF_parity_no_mutation")

    # Canonical fixed group replay is deterministic; no score-based arbitration.
    again = _call(np, x, y, widths)
    assert again == result
    assert len(result["group_sha256"]) == 64
    assert _call(np, x, y, widths, row_keys=tuple((0, i) for i in reversed(range(len(y)))))["status"] == "batch_rejected"
    assert _call(np, x, y, widths, parent_keys=((3, tuple(range(8))), (2, tuple(range(8)))))["status"] == "batch_rejected"
    assert _call(np, x, y, widths, target_keys=((1, tuple(range(8,16))), (1, tuple(range(8))), (1, (16,17,18))))["status"] == "batch_rejected"
    assert _call(np, x, y, widths, parent_keys=((1, tuple(range(8))), (3, tuple(range(8)))))["status"] == "batch_rejected"
    assert _call(np, x, y, widths, row_keys=((0,0),)*len(y))["status"] == "batch_rejected"
    tests.append("fixed_canonical_group_replay_and_order_mask_rejections")

    # Designs close to the accepted rcond boundary always use scalar fits.
    near_x = np.array([[-2e-12], [-1e-12], [1e-12], [2e-12]], dtype=np.float64)
    near_y = np.array([[1], [2], [3], [4]], dtype=np.int64)
    near = _call(np, near_x, near_y, (3,))
    assert near["backend"] == "scalar_fallback"
    assert near["fits"][0] == fit_affine(np, near_x, near_y[:, 0], 3)
    duplicate = np.ones((4, 1), dtype=np.float64)
    rank = _call(np, duplicate, near_y, (3,))
    assert rank["backend"] == "scalar_fallback"
    assert rank["fits"][0]["status"] == "fit_rejected"
    assert rank["fits"][0]["reason"] == "RANK_DEFICIENT"
    tests.append("rcond_sensitive_and_rank_invalid_exact_scalar_fallback")

    # Native NULL intercept-only batch uses the same unconditioned rows.
    null_x = np.empty((8, 0), dtype=np.float64)
    null_y = np.array([(i, 7-i) for i in range(8)], dtype=np.int64)
    null = _call(np, null_x, null_y, (3, 3))
    for j in range(2):
        _parity(null["fits"][j], fit_affine(np, null_x, null_y[:, j], 3))
    tests.append("NULL_multiRHS_scalar_parity")

    assert _call(np, x, y.astype(np.float64), widths)["status"] == "batch_rejected"
    assert _call(np, x, y, (1, 8, 3))["status"] == "batch_rejected"
    assert _call(np, x, y, widths, normalizers=((0., 0.), (0., 1.)))["status"] == "batch_rejected"
    assert _call(np, np.array([[float("nan")]]), np.array([[1]]), (1,))["status"] == "batch_rejected"
    tests.append("invalid_types_alphabets_indices_nonfinite_rejected")
    return dict(schema="can010-native-batch-invented-fixture-v2", passed=True, tests=tuple(tests),
                scope="Invented numerical mechanism only; no data/population/source/domain or exhaustive score-selection parity certification")
