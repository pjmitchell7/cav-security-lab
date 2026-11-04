"""Invented fitting fixtures; caller explicitly injects NumPy. No data I/O/main.

This does not certify source roles, raw payload masking, context domains or ROAD.
"""
import math
from fit_coordinate_density_010 import (fit_affine, fit_bits, fit_marginal_bits,
    fit_uniform, fit_categorical, fit_constant)
from joint_field_residual_010_v3 import FieldSpec, integer_log_mass, bit_log_mass, categorical_log_mass


def run(np):
    checks = []
    # Orthogonal balanced +/-1 integer noise identifies slope and residual RMS.
    parent = []
    code = []
    for x in range(-3, 4):
        for noise in (-1, 1, -1, 1):
            parent.append((x,))
            code.append(30+2*x+noise)
    x = np.array(parent, dtype=np.float64)
    y = np.array(code, dtype=np.int64)
    before_x, before_y = x.copy(), y.copy()
    fitted = fit_affine(np, x, y, 8)
    assert fitted["status"] == "fit_valid" and fitted["evidence_certified"] is False
    params = fitted["parameters"]
    assert abs(params["intercept"]-30.) < 1e-12
    assert abs(params["coefficients"][0]-2.) < 1e-12
    assert abs(params["sigma"]-1.) < 1e-12
    assert abs(fitted["objective"]["value"]-28.) < 1e-10
    assert fitted["parameter_count"] == 3
    assert bool(np.array_equal(x, before_x)) and bool(np.array_equal(y, before_y))
    checks.append("known_affine_mean_and_noise_no_input_mutation")

    exact = fit_affine(np, x, np.array([30+2*v[0] for v in parent], dtype=np.int64), 8)
    assert exact["status"] == "fit_valid" and exact["parameters"]["sigma"] == .5
    checks.append("exact_affine_sigma_floor")

    # Normalize fitted integer cell mass using the separately reviewed MathV3.
    marginal = fit_affine(np, np.empty((8, 0), dtype=np.float64), np.arange(8, dtype=np.int64), 3)
    assert marginal["status"] == "fit_valid"
    pm = marginal["parameters"]
    total = math.fsum(math.exp(integer_log_mass(v, pm["intercept"], pm["sigma"], (0, 7))) for v in range(8))
    assert abs(total-1.) < 2e-14
    checks.append("fitted_native_cell_mass_normalized")

    # Closed-form intercept target tests Newton against an independent result.
    empty = np.empty((64, 0), dtype=np.float64)
    constant = fit_bits(np, empty, np.zeros(64, dtype=np.int64), 1)
    assert constant["status"] == "fit_valid"
    expected = math.log(.5)-math.log(64.5)
    assert abs(constant["parameters"]["intercepts"][0]-expected) < 1e-7
    assert 0 < constant["iterations"][0] <= 100
    assert constant["bits"][0]["gradient_inf"] <= 1e-8
    checks.append("constant_bit_finite_Jeffreys_Newton_solution")

    # Separability cannot send the coefficient to infinity with slope L2.
    sx = np.array([[-2.], [-1.], [1.], [2.]], dtype=np.float64)
    sy = np.array([0, 0, 1, 1], dtype=np.int64)
    separable = fit_bits(np, sx, sy, 1)
    assert separable["status"] == "fit_valid"
    sp = separable["parameters"]
    assert abs(sp["intercepts"][0]) < 1e-8 and 0 < sp["coefficients"][0][0] < 10
    objectives = separable["bits"][0]["accepted_objectives"]
    assert all(b <= a for a, b in zip(objectives, objectives[1:]))
    # Independent stationary condition: L2 slope - sum x*(y-sigmoid(b*x)).
    slope = sp["coefficients"][0][0]
    gradient = slope+math.fsum(v*(1./(1.+math.exp(-slope*v))-label) for v, label in [(-2., 0), (-1., 0), (1., 1), (2., 1)])
    assert abs(gradient) < 1e-8
    checks.append("separable_bit_finite_penalized_stationary_solution")

    field = FieldSpec(1, "wire3", (0, 1, 2))
    matched = fit_bits(np, x, y % 8, 3)
    assert matched["status"] == "fit_valid" and matched["parameter_count"] == 6
    mp = matched["parameters"]
    assert abs(math.fsum(math.exp(bit_log_mass(v, field, mp["intercepts"], mp["coefficients"], (1.,))) for v in range(8))-1.) < 2e-14
    direct = fit_marginal_bits(np, np.array([0, 1, 1, 3], dtype=np.int64), 3)
    assert direct["ones"] == (3, 1, 0) and direct["probabilities"] == (.7, .3, .1)
    checks.append("matched_complete_codeword_control_and_count_prior")

    uniform = fit_uniform(np, np.array([2, 5, 2], dtype=np.int64), 3)
    assert uniform["parameters"] == dict(low=2, high=5, log_mass=-math.log(4.))
    assert abs(4*math.exp(uniform["parameters"]["log_mass"])-1.) < 1e-15
    cf = FieldSpec(1, "category3", (0, 1, 2), kind="categorical")
    categorical = fit_categorical(np, np.array([1, 1, 4], dtype=np.int64), 3)
    counts = categorical["parameters"]["counts"]
    assert counts == {1: 2, 4: 1}
    assert abs(math.fsum(math.exp(categorical_log_mass(v, cf, counts)) for v in range(8))-1.) < 2e-14
    assert categorical["unknown_state_is_not_evidence"]
    point = fit_constant(np, np.array([7, 7], dtype=np.int64), 3)
    assert point["parameters"]["observed"] == 7 and point["opposite_state_is_not_evidence"]
    for result in (uniform, categorical, point, direct):
        assert result["status"] == "fit_valid" and result["evidence_certified"] is False
    checks.append("NULL_categorical_constant_parameters_not_domain_certificates")

    rank = fit_affine(np, np.ones((4, 1), dtype=np.float64), np.arange(4, dtype=np.int64), 3)
    assert rank["status"] == "fit_rejected" and rank["reason"] == "RANK_DEFICIENT"
    assert fit_affine(np, np.array([[float("nan")]]), np.array([1], dtype=np.int64), 3)["status"] == "fit_rejected"
    assert fit_bits(np, np.zeros((2, 3)), np.array([0, 1], dtype=np.int64), 1)["status"] == "fit_rejected"
    assert fit_bits(np, np.empty((2, 0)), np.array([0., 1.]), 1)["status"] == "fit_rejected"
    assert fit_uniform(np, np.array([2, 2], dtype=np.int64), 3)["status"] == "fit_rejected"
    assert fit_categorical(np, np.arange(17, dtype=np.int64), 8)["status"] == "fit_rejected"
    assert fit_constant(np, np.array([1, 2], dtype=np.int64), 3)["status"] == "fit_rejected"
    checks.append("rank_nonfinite_dimension_type_and_route_failures_explicit")
    return dict(schema="can010-invented-fit-kernel-fixture-v1", passed=True, checks=tuple(checks),
                qualification="Invented mechanics only; no data/source-role/domain/masking or detector performance certification")
