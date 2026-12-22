"""Design ownership, guarded likelihoods and derivatives of retained sparse solves."""

from dataclasses import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp

from nudge.fitted.design import FittedDesign
from nudge.constants import CalculationSettings
from nudge.fitted.family import GLMMFamily, normalize_response
from nudge.fitted.state import FittedState
from nudge.sparse.cholesky import SparseFactor
from nudge.sparse.csc import CSCMatrix
from nudge.sensitivity.baseline import _build_fitted_snapshot
from nudge.sensitivity.snapshot import FittedSnapshot
import nudge.sensitivity.random_effect_precision as sparse_ad
import nudge.sensitivity.likelihood as equations_ad_conditional
import nudge.sensitivity.working as context_ad_working

jax.config.update("jax_enable_x64", True)


def _build_tiny_gaussian_design(rng: np.random.Generator) -> FittedDesign:
    n_obs = 6
    p_dim = 1
    q_dim = 2
    X = np.ones((n_obs, p_dim), dtype=np.float64)
    groups = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)

    z_indptr = np.arange(n_obs + 1, dtype=np.int32)
    z_indices = groups.astype(np.int32)
    z_data = np.ones(n_obs, dtype=np.float64)
    Zt = CSCMatrix(
        n_rows=q_dim,
        n_cols=n_obs,
        indptr=z_indptr,
        indices=z_indices,
        data=z_data,
    )

    lambda_indptr = np.arange(q_dim + 1, dtype=np.int32)
    lambda_indices = np.arange(q_dim, dtype=np.int32)
    lambda_data = np.ones(q_dim, dtype=np.float64)
    Lambdat = CSCMatrix(
        n_rows=q_dim,
        n_cols=q_dim,
        indptr=lambda_indptr,
        indices=lambda_indices,
        data=lambda_data,
    )
    Lind = np.arange(q_dim, dtype=np.int32)

    y = rng.normal(size=n_obs).astype(np.float64)
    response = normalize_response(y, GLMMFamily("gaussian"), n_obs=n_obs, weights=np.ones(n_obs))

    design = FittedDesign(
        X=X,
        Zt=Zt,
        Lambdat=Lambdat,
        Lind=Lind,
        grouping_factors={"group": groups},
        response=response,
        weights=np.ones(n_obs, dtype=np.float64),
        offset=np.zeros(n_obs, dtype=np.float64),
    )

    return design


def _build_tiny_gaussian_snapshot(
    rng: np.random.Generator,
) -> tuple[jnp.ndarray, jnp.ndarray, FittedSnapshot]:
    design = _build_tiny_gaussian_design(rng)
    n_obs, p_dim, q_dim = design.n_obs, design.p, design.q
    X, y = np.asarray(design.X), np.asarray(design.response.y)
    groups = np.asarray(design.grouping_factors["group"])
    theta = jnp.asarray(rng.uniform(0.5, 1.5, size=q_dim), dtype=jnp.float64)
    # Independent dense penalized normal equations provide the fitted state.
    Z = np.eye(q_dim)[groups]
    U = Z * np.asarray(theta)[None, :]
    H = np.eye(q_dim) + U.T @ U
    K = np.block([[X.T @ X, X.T @ U], [U.T @ X, H]])
    solution = np.linalg.solve(K, np.concatenate([X.T @ y, U.T @ y]))
    beta, u = solution[:p_dim], solution[p_dim:]
    perm = np.array([1, 0], dtype=np.int64)
    factor = SparseFactor(sp.csc_matrix(np.linalg.cholesky(H[np.ix_(perm, perm)])), perm)
    state = FittedState(theta=theta, beta=beta, u=u).with_factor(factor, np.ones(n_obs))
    snapshot = _build_fitted_snapshot(state, design, GLMMFamily("gaussian"), n_agq=None,
                                       settings=CalculationSettings(factor_consistency_tolerance=1e-10), factorize=None)
    weights = jnp.asarray(snapshot.design.weights, dtype=jnp.float64)
    return theta, weights, snapshot


def test_canonical_design_owns_normalized_jax_data():
    original = _build_tiny_gaussian_design(np.random.default_rng(48))
    X = np.array(original.X)
    weights = np.arange(1., 7.)
    offset = np.arange(6.)
    lind = np.array(original.Lind)
    design = replace(original, X=X, weights=weights, offset=offset, Lind=lind)
    X[:] = -1.; weights[:] = -1.; offset[:] = -1.; lind[:] = 0
    for value in (design.X, design.weights, design.offset):
        assert isinstance(value, jax.Array) and value.dtype == jnp.float64
    np.testing.assert_array_equal(design.X, np.ones((6, 1)))
    np.testing.assert_array_equal(design.weights, np.arange(1., 7.))
    np.testing.assert_array_equal(design.offset, np.arange(6.))
    np.testing.assert_array_equal(design.Lind, [0, 1])
    assert design.random_effects.Lind is design.Lind
    assert design.response is original.response
    assert design.random_effects is design.random_effects
    assert design.random_effects.Zt_csc is design.Zt
    assert design.random_effects.Lambdat_csc is design.Lambdat
    with pytest.raises(ValueError, match="normalized weights and offsets"):
        replace(design, weights=None, offset=None)


@pytest.mark.parametrize("family", ["gaussian", "poisson", "binomial"])
def test_guarded_offset_working_curvature_keeps_context_and_frozen_mask(family):
    if family == "gaussian":
        settings = CalculationSettings(working_residual_limit=2., working_curvature_cap=None)
        assert settings.working_curvature_cap == float("inf")
        residual = np.array([-3., -2., -1., 0., 1., 2., 3.])
        boundary = context_ad_working.working_state(
            family_name=family, eta=np.zeros(7), obs_weights=np.ones(7),
            y=residual, settings=settings,
        )
        np.testing.assert_array_equal(boundary.mask, [False, False, True, True, True, False, False])
        np.testing.assert_array_equal(boundary.effective_curvature, boundary.mask.astype(float))
    theta, _, original = _build_tiny_gaussian_snapshot(np.random.default_rng(19))
    beta, u = original.state.beta, original.state.u
    X = jnp.asarray(original.design.X)
    B = original.ops.apply_z(original.ops.apply_lambda(theta, jnp.eye(u.size)))
    # These are score-partial fixtures, not shifted fitted-estimator references.
    eta = jnp.array([-.4, .2, .8, -.1, .5, -.7])
    weights = jnp.array([1., 2., .7, 1.2, .8, 1.5])
    eta = eta.at[3].set(-40.)
    weights = weights.at[1].set(1e-20).at[0].set(100.)
    offset = eta - X @ beta - B @ u
    y = (jnp.array([0., 1., 1., 0., 1., 0.]) if family == "binomial"
         else jnp.array([0., 1., 2., 0., 1., 0.]))
    if family == "gaussian":
        y = eta + jnp.array([.1, .2, -.3, .4, .1, -.2])
    y = y.at[4].set(1. if family == "binomial" else 100.)
    if family == "binomial":
        # Keep one capped and one floored row active; other rows test masking.
        y = y.at[:2].set(jax.nn.sigmoid(eta[:2]))
    design = replace(original.design, offset=offset, weights=weights,
                     response=replace(original.design.response, y=y, likelihood_constant=jnp.zeros(6)))
    snapshot = replace(original, design=design, family=GLMMFamily(family),
                       n_agq=None if family=="gaussian" else 0,
                       settings=replace(original.settings, working_curvature_cap=.1,
                                        working_residual_limit=.5))
    cap = .1
    working = context_ad_working.working_state(
        family_name=family, eta=eta, obs_weights=design.weights * design.response.weight_scale, y=design.response.y,
        settings=snapshot.settings)
    mask, effective = working.mask, working.effective_curvature
    assert bool(jnp.any(effective == cap))
    assert bool(jnp.any(effective == snapshot.settings.working_curvature_floor))
    assert bool(jnp.any(~mask))
    working = replace(original.working_state,
                    mask=np.asarray(mask),
                    effective_curvature=effective)
    snapshot = replace(snapshot, working_state=working)
    baseline_offset = np.array(design.offset, copy=True)
    def curvature(off):
        predictor = equations_ad_conditional.linear_predictor(
            theta, beta, u, off, snapshot,
        )
        return context_ad_working._effective_curvature_from_eta(predictor, weights, snapshot)
    np.testing.assert_array_equal(curvature(design.offset), curvature(offset))
    np.testing.assert_allclose(curvature(offset), effective, rtol=1e-12, atol=1e-12)
    v = jnp.array([.2, -.4, .7, .1, -.3, .8])
    actual = jax.jvp(curvature, (offset,), (v,))[1]
    eta_np, w_np = np.asarray(eta), np.asarray(weights)
    if family == 'gaussian':
        raw, raw_derivative = w_np, np.zeros(6)
    elif family == 'binomial':
        mu = 1 / (1 + np.exp(-eta_np))
        mean_interior = (mu > snapshot.settings.binomial_mean_margin) & (mu < 1 - snapshot.settings.binomial_mean_margin)
        mu = np.clip(mu, snapshot.settings.binomial_mean_margin, 1 - snapshot.settings.binomial_mean_margin)
        raw = w_np * mu * (1 - mu)
        raw_derivative = np.where(mean_interior, raw * (1 - 2 * mu), 0.)
    else:
        mu = np.maximum(np.exp(np.clip(eta_np, -snapshot.settings.poisson_eta_limit, snapshot.settings.poisson_eta_limit)),
                        snapshot.settings.poisson_mean_floor)
        raw = w_np * mu
        raw_derivative = np.where((np.abs(eta_np) < snapshot.settings.poisson_eta_limit)
                                  & (mu > snapshot.settings.poisson_mean_floor), raw, 0.)
    interior = np.asarray(mask) & (raw > snapshot.settings.working_curvature_floor) & (raw < cap)
    expected = np.where(interior, raw_derivative * np.asarray(v), 0.)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(design.offset, baseline_offset)
    np.testing.assert_array_equal(original.design.offset, np.zeros(6))


@pytest.mark.parametrize("layout", ["vector", "matrix", "nested-vector", "nested-matrix"])
def test_solve_hu_packs_mapped_columns(layout, monkeypatch):
    """Mapped coordinates stay distinct even when batch and column sizes equal q."""
    rng = np.random.default_rng(20261007)
    q = 4
    A = rng.normal(size=(q, q))
    H = A @ A.T + np.eye(q)
    perm = np.array([2, 0, 3, 1])
    factor = SparseFactor(sp.csc_matrix(np.linalg.cholesky(H[np.ix_(perm, perm)])), perm)
    snapshot = FittedSnapshot(SimpleNamespace(factor=factor), None, None, None)
    monkeypatch.setattr(sparse_ad, "apply_hu", lambda theta, curvature, snapshot, x: theta[0] * (H @ x))
    calls = []
    original = SparseFactor.solve
    def tracked_solve(self, rhs):
        calls.append(np.shape(rhs))
        return original(self, rhs)
    monkeypatch.setattr(SparseFactor, "solve", tracked_solve)

    vector = layout.endswith("vector")
    nested = layout.startswith("nested")
    shape = ((2, q) if nested else (q,)) + ((q,) if vector else (q, q))
    rhs = rng.normal(size=shape)
    expected = np.linalg.solve(H, rhs[..., None])[..., 0] if vector else np.linalg.solve(H, rhs)
    def solve(theta, values):
        return sparse_ad.solve_hu(theta, jnp.zeros(1), values, snapshot)
    mapped = jax.vmap(solve, in_axes=(None, 0))
    if nested:
        mapped = jax.vmap(mapped, in_axes=(None, 0))
    kernel = jax.jit(mapped)
    theta = jnp.ones(1)
    actual = kernel(theta, rhs)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    assert calls == [(q, rhs.size // q)]
    np.testing.assert_allclose(kernel(theta, .7 * rhs), .7 * expected, rtol=1e-12, atol=1e-12)
    assert calls == [(q, rhs.size // q)] * 2
    def derivative(th):
        return jax.jvp(lambda t: kernel(t, rhs), (th,), (jnp.ones_like(th),))[1]
    np.testing.assert_allclose(derivative(theta), -expected, rtol=1e-12, atol=1e-12)
    second = jax.jvp(derivative, (theta,), (jnp.ones_like(theta),))[1]
    np.testing.assert_allclose(second, 2 * expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("columns", [None, 2])
def test_solve_hu_mixed_derivatives_through_order_three(columns):
    rng = np.random.default_rng(20260922)
    theta, _, snapshot = _build_tiny_gaussian_snapshot(rng)
    weights = jnp.asarray(snapshot.state.factor_curvature, dtype=jnp.float64)
    q = snapshot.design.q
    rhs_shape = (q,) if columns is None else (q, columns)
    rhs = jnp.asarray(rng.normal(size=rhs_shape), dtype=jnp.float64)
    point = (theta, weights, rhs)
    factor = snapshot.state.factor

    def solve_actual(th, w, r):
        return sparse_ad.solve_hu(th, w, r, snapshot)

    def solve_reference(th, w, r):
        B = snapshot.ops.apply_z(
            snapshot.ops.apply_lambda(th, jnp.eye(q, dtype=jnp.float64))
        )
        H = jnp.eye(q, dtype=jnp.float64) + B.T @ (w[:, None] * B)
        return jnp.linalg.solve(H, r)

    def loss_actual(*args):
        value = solve_actual(*args)
        return 0.5 * jnp.sum(value * value)

    def loss_reference(*args):
        value = solve_reference(*args)
        return 0.5 * jnp.sum(value * value)

    transformations = (
        (solve_actual, solve_reference, 3),
        (jax.grad(loss_actual, argnums=(0, 1, 2)),
         jax.grad(loss_reference, argnums=(0, 1, 2)), 2),
    )
    for actual, reference, order in transformations:
        for level in range(order + 1):
            got_tree, expected_tree = actual(*point), reference(*point)
            assert jax.tree_util.tree_structure(got_tree) == jax.tree_util.tree_structure(expected_tree)
            for got, expected in zip(jax.tree_util.tree_leaves(got_tree),
                                     jax.tree_util.tree_leaves(expected_tree)):
                assert jnp.shape(got) == jnp.shape(expected)
                assert np.isfinite(np.asarray(got)).all()
                assert np.isfinite(np.asarray(expected)).all()
                np.testing.assert_allclose(got, expected, rtol=1e-7, atol=1e-9, equal_nan=False)
            if level == order:
                break
            direction = tuple(
                jnp.asarray(0.1 * rng.normal(size=x.shape), dtype=jnp.float64)
                for x in point
            )
            old_actual, old_reference = actual, reference
            def next_actual(*args, f=old_actual, d=direction):
                return jax.jvp(f, args, d)[1]
            def next_reference(*args, f=old_reference, d=direction):
                return jax.jvp(f, args, d)[1]
            actual = next_actual
            reference = next_reference
    assert snapshot.state.factor is factor


@pytest.mark.parametrize("family", ["gaussian", "binomial", "poisson"])
def test_guarded_conditional_criterion_matches_independent_formula(family):
    theta, weights, snapshot = _build_tiny_gaussian_snapshot(np.random.default_rng(46))
    beta, u = jnp.asarray(snapshot.state.beta), jnp.asarray(snapshot.state.u)
    X = snapshot.design.X
    B = snapshot.ops.apply_z(snapshot.ops.apply_lambda(theta, jnp.eye(u.size)))
    eta = jnp.array([-.3, .2, .7, -.8, .4, .1])
    y = jnp.array([0., 1., 1., 0., 1., 0.]) if family != "gaussian" else eta + .1
    settings = CalculationSettings(binomial_mean_margin=.2,
        poisson_eta_limit=.5, poisson_mean_floor=.7,
        pwrss_floor=100.)
    design = replace(snapshot.design,
                     response=replace(snapshot.design.response, y=y, likelihood_constant=jnp.arange(6)/10))
    snapshot = replace(snapshot, design=design, family=GLMMFamily(family), settings=settings)
    offsets = eta - X @ beta - B @ u
    def coordinates(t):
        return beta + t * .2, u + t * jnp.array([.1,-.1]), weights + t * .1, offsets + t * .3
    def production(t):
        b, v, w, o = coordinates(t)
        inputs = snapshot.inputs.replace(weights=w, offsets=o)
        return equations_ad_conditional.conditional_deviance(theta, b, v, inputs, snapshot)
    def reference(t):
        b, v, w, o = coordinates(t)
        predictor = X @ b + B @ v + o
        if family == "gaussian":
            pwrss = jnp.maximum(jnp.sum(w * (y-predictor)**2) + v @ v, settings.pwrss_floor)
            return 6 * (1 + jnp.log(2*jnp.pi) + jnp.log(pwrss/6))
        if family == "binomial":
            mu = jnp.clip(jax.nn.sigmoid(predictor), settings.binomial_mean_margin, 1-settings.binomial_mean_margin)
            # Retain the second mean guard and its boundary derivative.
            mu = jnp.clip(mu, settings.binomial_mean_margin, 1-settings.binomial_mean_margin)
            row = y*jnp.log(mu)+(1-y)*jnp.log1p(-mu)+jnp.arange(6)/10
        else:
            mu = jnp.maximum(jnp.exp(jnp.clip(predictor,-settings.poisson_eta_limit,settings.poisson_eta_limit)),
                             settings.poisson_mean_floor)
            mu = jnp.maximum(mu, settings.poisson_mean_floor)
            row = y*jnp.log(mu)-mu-jnp.arange(6)/10
        return -2*jnp.sum(w*row)+v@v
    for _ in range(3):
        np.testing.assert_allclose(production(jnp.array(0.)), reference(jnp.array(0.)), rtol=1e-11, atol=1e-11)
        production, reference = jax.grad(production), jax.grad(reference)
