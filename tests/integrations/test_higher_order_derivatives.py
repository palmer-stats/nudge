"""Native branch qualification against dense and 60-digit independent roots."""

import jax
import numpy as np
import pytest
import scipy.sparse as sp

import nudge
from tests.fixtures.higher_order_models import (
    BRANCHES, make_higher_order_model, make_correlated_higher_order_model,
    joint_path, composed_target, check_shrinking_refits, refit_control,
)
from tests.fixtures.directional_reference import derivative_reference, dense_jacobian_reference


@pytest.fixture(scope="module", params=BRANCHES, ids=lambda value: f"{value[0]}-{value[1]}")
def small_model(request):
    result = make_higher_order_model(*request.param)
    yield result
    jax.clear_caches()


def check_joint_series(model, path, target, dw, do, *, dy=None, quadratic=None):
    actual = model.derivatives(path, order=7, target=target)
    reference = derivative_reference(model, dw, do, dy=dy, quadratic=quadratic)
    for name in ("beta", "u", "theta", "b", "target"):
        np.testing.assert_allclose(getattr(actual, name), reference[name], rtol=3e-8, atol=2e-11,
                                   err_msg=name)
    return actual


@pytest.mark.slow
def test_native_joint_orders_one_through_seven(small_model, monkeypatch):
    model = small_model[0]
    dw, do, change = joint_path(model)
    target = composed_target(model)
    before = model.state()
    import nudge.lme4.calls as calls
    import nudge.lme4.factors as factors
    import nudge.sensitivity.baseline as linearization

    def forbidden(*args, **kwargs):
        pytest.fail("higher-order query refitted, refactored or rebuilt its baseline")

    monkeypatch.setattr(calls, "_fit_lme4_raw", forbidden)
    monkeypatch.setattr(factors, "_factor_fixed_matrix", forbidden)
    monkeypatch.setattr(linearization, "_prepare_outer_linearization", forbidden)
    actual = check_joint_series(model, change, target, dw, do)
    result = model.curvature(change, target=target).iloc[0]
    np.testing.assert_allclose(actual.target[:2], [result.first_derivative, result.mixed_second_derivative],
                               rtol=2e-9, atol=2e-11)
    direct_first = model.effect(change, target=target, order=1).iloc[0]['first_order_change']
    np.testing.assert_allclose(actual.target[0], direct_first, rtol=2e-9, atol=2e-11)
    for name, value in before.items():
        np.testing.assert_array_equal(model.state()[name], value)


@pytest.mark.slow
@pytest.mark.parametrize("family,approximation", BRANCHES)
def test_shrinking_joint_native_refits(family, approximation):
    model, frame, options = make_higher_order_model(family, approximation, fixed_slope=True)
    assert model.design.p == 2
    check_shrinking_joint_native_refits(model, frame, options)


def check_shrinking_joint_native_refits(model, frame, options):
    dw, do, change = joint_path(model)
    target = composed_target(model)
    predicted = model.derivatives(change, order=2, target=target)
    w0, o0 = np.asarray(model.design.weights), np.asarray(model.design.offset)
    control = refit_control(model, options["family"])

    def refit(t):
        changed = frame.copy()
        changed['off'] = o0 + t * do
        kwargs = dict(options, weights=w0 + t * dw, start_theta=model.theta, control=control)
        if model.n_agq == 1:
            kwargs['start_beta'] = model.state()['beta']
        bundle = nudge.fit_bundle(data=changed, **kwargs)
        fitted = bundle.fit
        assert fitted.converged, dict(step=t, message=fitted.message)
        np.testing.assert_array_equal(bundle.design.X, model.design.X)
        for name in ('data', 'indices', 'indptr'):
            np.testing.assert_array_equal(getattr(bundle.design.Zt, name), getattr(model.design.Zt, name))
        for name in ('y', 'trials', 'weight_scale', 'likelihood_constant'):
            np.testing.assert_array_equal(getattr(bundle.design.response, name), getattr(model.design.response, name))
        np.testing.assert_array_equal(bundle.design.weights, w0 + t * dw)
        np.testing.assert_array_equal(bundle.design.offset, o0 + t * do)
        Psi = np.concatenate((fitted.beta, fitted.u, fitted.theta))
        lt = bundle.design.Lambdat
        lambdat = sp.csc_matrix((fitted.theta[bundle.design.Lind], lt.indices, lt.indptr),
                                shape=(lt.n_rows, lt.n_cols))
        modes = lambdat.T @ fitted.u
        value = model.evaluate(target, fit=fitted, change=model.change(weight_deltas=t*dw, offset_deltas=t*do))
        return np.concatenate((Psi, modes, [value]))

    check_shrinking_refits(predicted, refit)


@pytest.mark.slow
def test_forced_hu_trace_joint_path_through_seven(monkeypatch):
    """Bounded factor solves exercise the trace path, including its padded block."""
    import nudge.sensitivity.random_effect_precision as precision
    inverse, _, _ = make_higher_order_model('poisson', 1)
    solve_hu = precision.solve_hu
    columns = []
    def bounded_solve(theta, weights, rhs, snapshot):
        if snapshot.settings.hu_inverse_max_entries == 0:
            columns.append(rhs.shape[1] if rhs.ndim == 2 else 1)
        return solve_hu(theta, weights, rhs, snapshot)
    monkeypatch.setattr(precision, "solve_hu", bounded_solve)
    traced = nudge.prepare_sensitivity_model(bundle=inverse.bundle,
        settings=nudge.CalculationSettings(hu_inverse_max_entries=0, hu_trace_block_size=3, factor_consistency_tolerance=1e-10))
    dw, do, change = joint_path(traced)
    actual = traced.derivatives(change, order=7, target=composed_target(traced))
    assert columns and max(columns) <= 3
    assert traced.design.n_obs % 3 != 0  # The final block needs padding.
    assert inverse.settings.hu_inverse_max_entries != 0
    inverse_change = inverse.change(weight_deltas={int(i): float(dw[i]) for i in np.flatnonzero(dw)},
                                     offset_deltas={int(i): float(do[i]) for i in np.flatnonzero(do)})
    ordinary = inverse.derivatives(inverse_change, order=7, target=composed_target(inverse))
    reference = derivative_reference(traced, dw, do)
    for name in ('beta', 'u', 'theta', 'b', 'target'):
        np.testing.assert_allclose(getattr(actual, name), reference[name], rtol=3e-8, atol=2e-11)
        np.testing.assert_allclose(getattr(actual, name), getattr(ordinary, name), rtol=2e-9, atol=2e-11)


@pytest.mark.slow
def test_correlated_joint_path_through_seven():
    """Multiple covariance coordinates and non-diagonal Hu have their own oracle."""
    model, frame, options = make_correlated_higher_order_model()
    baseline = model._baseline
    assert model.design.p == 2 and model.design.q == 8 and model.theta.size == 3
    assert model.theta[0] > 0 and model.theta[2] > 0 and abs(model.theta[1]) > .1
    U = model.random_effect_design(model.theta).toarray()
    hu = np.eye(model.design.q) + U.T @ (model.design.weights[:, None] * U)
    assert np.linalg.norm(hu - np.diag(np.diag(hu))) > 1
    A = dense_jacobian_reference(model)
    rhs = np.column_stack((np.sin(np.arange(A.shape[0])+.3), np.cos(np.arange(A.shape[0])+.5)))
    for values in (rhs[:, 0], rhs):
        np.testing.assert_allclose(baseline.solve(values), np.linalg.solve(A, values), rtol=2e-8, atol=2e-10)
        np.testing.assert_allclose(baseline.solve_transpose(values), np.linalg.solve(A.T, values),
                                   rtol=2e-8, atol=2e-10)
    dw, do, change = joint_path(model)
    before, factor = model.state(), baseline.snapshot.state.factor
    actual = model.derivatives(change, order=7, target=composed_target(model))
    reference = derivative_reference(model, dw, do)
    for name in ('beta', 'u', 'theta', 'b', 'target'):
        np.testing.assert_allclose(getattr(actual, name), reference[name], rtol=3e-8, atol=2e-11)
    check_shrinking_joint_native_refits(model, frame, options)
    assert baseline.snapshot.state.factor is factor
    for name, value in before.items():
        np.testing.assert_array_equal(model.state()[name], value)


def test_batched_changes_share_array_second_order_results_and_owner_checks(monkeypatch):
    from dataclasses import replace

    model, _, _ = make_higher_order_model('poisson', 1)
    dw, do, joint = joint_path(model)
    offset = model.change(offset_deltas=do)
    changes = [offset, joint, offset]
    weights = np.stack([np.zeros_like(dw), dw, np.zeros_like(dw)])
    offsets = np.stack([do, do, do])
    expected = nudge.compute_second_order_sensitivity(model,
        weight_directions=weights, offset_directions=offsets)
    factor = model._baseline.snapshot.state.factor
    import nudge.lme4.calls as calls
    monkeypatch.setattr(calls, '_fit_lme4_raw', lambda *a, **k: pytest.fail('Change query refitted'))
    actual = nudge.compute_second_order_sensitivity(model, changes=changes)
    for order in ('first', 'second'):
        for block in ('beta', 'u', 'theta', 'b'):
            np.testing.assert_allclose(getattr(getattr(actual, order), block),
                                       getattr(getattr(expected, order), block), rtol=1e-12, atol=1e-12)
    assert actual.other_first is actual.first
    assert model._baseline.snapshot.state.factor is factor
    with pytest.raises(ValueError, match='Change'):
        nudge.compute_second_order_sensitivity(model, changes=[replace(model).change(offset_deltas=do)])
    with pytest.raises(ValueError, match='not both'):
        nudge.compute_second_order_sensitivity(model, changes=changes, weight_directions=weights)
    with pytest.raises(ValueError, match='at least one Change'):
        nudge.compute_second_order_sensitivity(model, changes=[])
    with pytest.raises(ValueError, match='Change'):
        nudge.compute_second_order_sensitivity(model, changes=[object()])
    jax.clear_caches()


@pytest.mark.slow
def test_response_map_against_independent_polynomial_root(small_model):
    """Nonlinear joint paths through order seven on each supported fitting branch."""
    model = small_model[0]
    dw, do, _ = joint_path(model)
    dy = np.zeros_like(dw)
    dy[[0, 6]] = [.04, -.03]
    quad = np.roll(dy, 1) * .25
    path = model.custom_perturbation(lambda t, x: x.replace(
        weights=x.weights + t * dw, offsets=x.offsets + t * do,
        responses=x.responses + t * dy + t**2 * quad))
    target = composed_target(model)
    result = check_joint_series(model, path, target, dw, do, dy=dy, quadratic=quad)
    scalar = model.sensitivity(target=target, wrt=path, as_array=True)
    np.testing.assert_allclose(scalar, result.target[:1], rtol=1e-8, atol=2e-11)
    prediction = model.effect(path, target=target, order=2).iloc[0]
    np.testing.assert_allclose(prediction.predicted_change, result.target[0] + result.target[1]/2,
                               rtol=1e-8, atol=2e-11)


@pytest.mark.slow
def test_response_direction_against_polynomial_root(small_model):
    model = small_model[0]
    zero = np.zeros(model.design.n_obs)
    dy = zero.copy()
    dy[[0, 6]] = [.04, -.03]
    reference = derivative_reference(model, zero, zero, order=2, dy=dy)
    edit = model.change(response_deltas=dy)
    pair = model.derivatives([edit], order=2)
    for name in ("beta", "u", "theta", "b"):
        actual = np.vstack((getattr(pair.first, name), getattr(pair.second, name)))
        np.testing.assert_allclose(actual, reference[name], rtol=2e-8, atol=2e-11)
    g = model.sensitivity(target=composed_target(model), wrt="responses", as_array=True)
    np.testing.assert_allclose(g @ dy, reference["target"][0], rtol=2e-8, atol=2e-11)
