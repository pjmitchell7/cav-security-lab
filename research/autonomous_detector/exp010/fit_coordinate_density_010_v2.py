"""EXP010 parameter fitting V2: stable Armijo objective difference; NumPy injected.

No I/O, source roles, row selection, masking, domain certification or scoring authority.
Inputs are already normalized parent coordinates. Status fit_valid NEVER means evidence.
"""
import math


def _bad(reason, **detail):
    return dict(status="fit_rejected", reason=reason, parameters=None, **detail)


def _inputs(np, parents, targets, width):
    if type(width) is not int or not 1 <= width <= 16:
        raise ValueError("unsigned coordinate width must be 1..16")
    x0 = np.asarray(parents)
    y0 = np.asarray(targets)
    if x0.dtype.kind not in "iuf" or y0.dtype.kind not in "iu":
        raise ValueError("numeric parents and exact integer code targets required")
    if x0.ndim != 2 or x0.shape[1] > 2 or y0.ndim != 1 or len(y0) != len(x0) or len(y0) == 0:
        raise ValueError("nonempty n-by-0..2 parents and n exact target codes")
    if not bool(np.all(np.isfinite(x0))) or not bool(np.all((y0 >= 0) & (y0 < (1 << width)))):
        raise ValueError("finite parents and unsigned native code bounds")
    x = np.array(x0, dtype=np.float64, copy=True)
    y = np.array(y0, dtype=np.int64, copy=True)
    a = np.column_stack((np.ones(len(y), dtype=np.float64), x))
    return a, y


def fit_affine(np, parents, targets, width):
    """OLS intercept/<=2 slopes; residual RMS sigma floor half a native unit."""
    try:
        a, y = _inputs(np, parents, targets, width)
        beta, _, rank, singular = np.linalg.lstsq(a, y.astype(np.float64), rcond=1e-12)
        if int(rank) != a.shape[1]:
            return _bad("RANK_DEFICIENT", rank=int(rank), required_rank=a.shape[1])
        residual = y - a @ beta
        mse = float(np.mean(residual * residual))
        sigma = max(.5, math.sqrt(mse))
        if not bool(np.all(np.isfinite(beta))) or not math.isfinite(mse) or not math.isfinite(sigma):
            return _bad("NONFINITE_AFFINE_FIT")
        return dict(status="fit_valid", evidence_certified=False, kind="affine_gaussian",
                    parameters=dict(intercept=float(beta[0]), coefficients=tuple(float(z) for z in beta[1:]), sigma=sigma),
                    objective=dict(name="OLS_sum_squared_error", value=float(np.sum(residual * residual))),
                    iterations=1, rank=int(rank), singular_values=tuple(float(z) for z in singular),
                    rows=len(y), parent_count=a.shape[1]-1, parameter_count=a.shape[1]+1,
                    width=width, bounds=(0, (1 << width)-1), sigma_floor=.5, rcond=1e-12)
    except (ValueError, TypeError, OverflowError, np.linalg.LinAlgError) as error:
        return _bad("INVALID_OR_NUMERICAL_AFFINE", detail=str(error))


def _logistic_state(np, a, labels, beta):
    z = a @ beta
    # sigmoid via logaddexp avoids overflowing exp(-z).
    probability = np.exp(-np.logaddexp(0., -z))
    p0 = float(np.exp(-np.logaddexp(0., -beta[0])))
    # Jeffreys intercept pseudo-observations: half success, half failure.
    loss = float(np.sum(np.logaddexp(0., z) - labels*z)
                 + .5*np.dot(beta[1:], beta[1:])
                 + .5*np.logaddexp(0., beta[0]) + .5*np.logaddexp(0., -beta[0]))
    gradient = a.T @ (probability-labels)
    gradient[1:] += beta[1:]
    gradient[0] += p0-.5
    weight = probability * (1.-probability)
    hessian = a.T @ (a*weight[:, None])
    for j in range(1, len(beta)):
        hessian[j, j] += 1.
    hessian[0, 0] += p0*(1.-p0)
    if not (math.isfinite(loss) and bool(np.all(np.isfinite(gradient))) and bool(np.all(np.isfinite(hessian)))):
        raise ValueError("nonfinite logistic objective/derivatives")
    return loss, gradient, hessian


def _softplus_difference(z, delta):
    """Stable SP(z+delta)-SP(z), same analytic softplus, no tolerance."""
    if not (math.isfinite(z) and math.isfinite(delta) and math.isfinite(z+delta)):
        raise ValueError("nonfinite softplus difference input")
    if abs(delta) <= .5:
        if z >= 0:
            probability = 1./(1.+math.exp(-z))
        else:
            e = math.exp(z)
            probability = e/(1.+e)
        return math.log1p(probability*math.expm1(delta))
    after = z+delta
    if z >= 0 and after >= 0:
        return math.fsum((delta, math.log1p(math.exp(-after)), -math.log1p(math.exp(-z))))
    def softplus(value):
        return max(value, 0.)+math.log1p(math.exp(-abs(value)))
    return math.fsum((softplus(after), -softplus(z)))


def _objective_difference(np, a, labels, beta, delta):
    """Exact objective CHANGE evaluated stably, not two large objective sums.

    y is exactly0/1: SP(z)-y*z == SP((1-2y)*z). Using this equivalent
    signed-label form avoids cancellation of SPdifference-y*delta for positive
    classified logits. Slope L2 and intercept half-pseudo terms are unchanged.
    """
    z = a @ beta
    dz = a @ delta
    terms = []
    for value, change, label in zip(z, dz, labels):
        if label == 0.:
            terms.append(_softplus_difference(float(value), float(change)))
        elif label == 1.:
            terms.append(_softplus_difference(-float(value), -float(change)))
        else:
            raise ValueError("binary exact logistic labels required")
    for coefficient, change in zip(beta[1:], delta[1:]):
        terms.append(math.fsum((float(coefficient)*float(change), .5*float(change)*float(change))))
    terms.append(.5*_softplus_difference(float(beta[0]), float(delta[0])))
    terms.append(.5*_softplus_difference(-float(beta[0]), -float(delta[0])))
    result = math.fsum(terms)
    if not math.isfinite(result):
        raise ValueError("nonfinite stable objective difference")
    return result


def _one_bit(np, a, labels):
    beta = np.zeros(a.shape[1], dtype=np.float64)
    initial, _, _ = _logistic_state(np, a, labels, beta)
    accepted = []
    accepted_differences = []
    accepted_steps = []
    for iteration in range(101):
        loss, gradient, hessian = _logistic_state(np, a, labels, beta)
        gradient_inf = float(np.max(np.abs(gradient)))
        if gradient_inf <= 1e-8:
            return dict(status="fit_valid", beta=tuple(float(z) for z in beta), objective=loss,
                        initial_objective=initial, iterations=iteration, gradient_inf=gradient_inf,
                        accepted_objectives=tuple(accepted),
                        accepted_objective_differences=tuple(accepted_differences),
                        accepted_steps=tuple(accepted_steps),
                        armijo_comparison="stable_exact_objective_difference")
        if iteration == 100:
            return _bad("NEWTON_ITERATION_LIMIT", iterations=iteration, objective=loss, gradient_inf=gradient_inf)
        direction = np.linalg.solve(hessian, gradient)
        decrement = float(np.dot(gradient, direction))
        if not bool(np.all(np.isfinite(direction))) or not math.isfinite(decrement) or decrement <= 0:
            return _bad("INVALID_NEWTON_DIRECTION", iterations=iteration)
        step = 1.
        for _ in range(40):
            proposal = beta-step*direction
            # Actual representable parameter displacement, not idealized step.
            delta = proposal-beta
            change = _objective_difference(np, a, labels, beta, delta)
            if change <= -1e-4*step*decrement:
                next_loss, _, _ = _logistic_state(np, a, labels, proposal)
                beta = proposal
                accepted.append(next_loss)
                accepted_differences.append(change)
                accepted_steps.append(step)
                break
            step *= .5
        else:
            return _bad("ARMIJO_LIMIT", iterations=iteration, objective=loss, gradient_inf=gradient_inf)


def fit_bits(np, parents, targets, width):
    """Complete factorized codeword PMF, using identical already-chosen context."""
    try:
        a, y = _inputs(np, parents, targets, width)
        fitted = []
        for bit in range(width):
            result = _one_bit(np, a, ((y >> bit) & 1).astype(np.float64))
            if result["status"] != "fit_valid":
                return _bad("BIT_OPTIMIZATION_REJECTED", failed_bit=bit, optimizer=result)
            fitted.append(result)
        return dict(status="fit_valid", evidence_certified=False, kind="factorized_affine_logistic",
                    parameters=dict(intercepts=tuple(r["beta"][0] for r in fitted),
                                    coefficients=tuple(r["beta"][1:] for r in fitted)),
                    objective=dict(name="sum_logistic_NLL_L2_slopes_and_Jeffreys_intercept", value=math.fsum(r["objective"] for r in fitted)),
                    iterations=tuple(r["iterations"] for r in fitted), bits=tuple(fitted),
                    parameter_count=width*a.shape[1], parent_count=a.shape[1]-1, rows=len(y), width=width,
                    penalty=1., intercept_L2_penalty=0., intercept_pseudocounts=(.5, .5),
                    gradient_tolerance=1e-8, max_steps=100, max_backtracks=40, armijo=1e-4,
                    armijo_comparison="stable_exact_objective_difference")
    except (ValueError, TypeError, OverflowError, np.linalg.LinAlgError) as error:
        return _bad("INVALID_OR_NUMERICAL_LOGISTIC", detail=str(error))


def fit_marginal_bits(np, targets, width):
    """Direct Jeffreys count solution: same prior also usable diagnostically only."""
    try:
        a, y = _inputs(np, np.empty((len(targets), 0), dtype=np.float64), targets, width)
        ones = tuple(int(np.sum((y >> bit) & 1)) for bit in range(width))
        probabilities = tuple((n+.5)/(len(y)+1.) for n in ones)
        return dict(status="fit_valid", evidence_certified=False, kind="marginal_jeffreys_bits",
                    parameters=dict(intercepts=tuple(math.log(p)-math.log1p(-p) for p in probabilities),
                                    coefficients=tuple(() for _ in range(width))),
                    probabilities=probabilities, ones=ones, rows=len(y), width=width,
                    parameter_count=width, iterations=0,
                    objective=dict(name="Jeffreys_binomial_closed_form", value=None))
    except (ValueError, TypeError, OverflowError) as error:
        return _bad("INVALID_MARGINAL_BITS", detail=str(error))


def fit_uniform(np, targets, width):
    try:
        _, y = _inputs(np, np.empty((len(targets), 0), dtype=np.float64), targets, width)
        lo, hi = int(np.min(y)), int(np.max(y))
        if lo == hi:
            return _bad("USE_CONSTANT_ROUTE")
        return dict(status="fit_valid", evidence_certified=False, kind="uniform_NULL",
                    parameters=dict(low=lo, high=hi, log_mass=-math.log(hi-lo+1)), rows=len(y), width=width,
                    parameter_count=2, iterations=0,
                    objective=dict(name="uniform_NATIVE_NLL", value=len(y)*math.log(hi-lo+1)))
    except (ValueError, TypeError, OverflowError) as error:
        return _bad("INVALID_UNIFORM", detail=str(error))


def fit_categorical(np, targets, width):
    try:
        _, y = _inputs(np, np.empty((len(targets), 0), dtype=np.float64), targets, width)
        values, numbers = np.unique(y, return_counts=True)
        if len(values) > 16:
            return _bad("CATEGORICAL_CARDINALITY_OVER_16")
        counts = {int(v): int(n) for v, n in zip(values, numbers)}
        denominator = len(y)+.5*(1 << width)
        objective = -math.fsum(n*(math.log(n+.5)-math.log(denominator)) for n in counts.values())
        return dict(status="fit_valid", evidence_certified=False, kind="shared_dirichlet_half",
                    parameters=dict(counts=counts, alphabet_size=1 << width, alpha=.5),
                    rows=len(y), width=width, parameter_count=len(counts), iterations=0,
                    objective=dict(name="observed_NATIVE_NLL", value=objective),
                    domain_certificate_required=True, unknown_state_is_not_evidence=True)
    except (ValueError, TypeError, OverflowError) as error:
        return _bad("INVALID_CATEGORICAL", detail=str(error))


def fit_constant(np, targets, width):
    try:
        _, y = _inputs(np, np.empty((len(targets), 0), dtype=np.float64), targets, width)
        if not bool(np.all(y == y[0])):
            return _bad("NOT_CONSTANT")
        return dict(status="fit_valid", evidence_certified=False, kind="constant_exact_domain",
                    parameters=dict(observed=int(y[0])), rows=len(y), width=width,
                    parameter_count=1, iterations=0, objective=dict(name="exact_domain_NLL", value=0.),
                    domain_certificate_required=True, opposite_state_is_not_evidence=True)
    except (ValueError, TypeError, OverflowError) as error:
        return _bad("INVALID_CONSTANT", detail=str(error))
