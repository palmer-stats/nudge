"""Imported-state diagnostics and ownership at real lme4 boundaries."""

from nudge.constants import CalculationSettings

from dataclasses import replace

import numpy as np
import pytest
import rpy2.robjects as ro
import scipy.sparse as sp
from tests.fixtures.r_datasets import get_dataset_config, load_configured_dataset

import nudge
import nudge.lme4.calls as bridge
from nudge.fitted.state import FittedState
from nudge.lme4.results import Lme4FitResult
from nudge.sparse.cholesky import SparseFactor


@pytest.mark.slow
@pytest.mark.parametrize("name", ["sleepstudy", "cbpp", "grouseticks"])
def test_baseline_objective_and_inner_score_match_lme4(name):
    config = get_dataset_config(name)
    dataset = load_configured_dataset(config, strict=True)
    model = nudge.prepare_sensitivity_model(bundle=dataset.bundle)
    assert model.bundle is dataset.bundle
    assert model._state is dataset.bundle.fit.state is model._baseline.snapshot.state
    if model._baseline.snapshot.family.name != "gaussian" and model.n_agq == 1:
        assert model._baseline.snapshot.inner_system is None
    diag = model.diagnostics()
    # merMod's residual deviance differs from its Laplace objective for GLMMs.
    # Compare the same independent R devfun used by the retained parity test.
    reference = ro.r(config.build_r_script())
    if model._baseline.snapshot.family.name == "gaussian":
        r_value = float(reference.rx2("devfun")(ro.FloatVector(model.theta))[0])
    else:
        parameters = np.concatenate((model.theta, model.state()["beta"]))
        r_value = float(reference.rx2("joint_devfun")(ro.FloatVector(parameters))[0])
    np.testing.assert_allclose(diag["objective"], r_value, rtol=1e-4, atol=1e-3)
    assert all(np.isfinite(value).all() for value in diag.values())
    # Independent likelihood score in the documented inner coordinate order.
    fitted = model.state()
    X = np.asarray(model.design.X)
    U = model.random_effect_design(fitted["theta"]).toarray()
    eta = X @ fitted["beta"] + U @ fitted["u"] + np.asarray(model.design.offset)
    if model._baseline.snapshot.family.name == "gaussian":
        mean = eta
    elif model._baseline.snapshot.family.name == "binomial":
        mean = 1. / (1. + np.exp(-eta))
    else:
        mean = np.exp(eta)
    epsilon = np.asarray((model.design.weights * model.design.response.weight_scale)) * (np.asarray(model.design.response.y) - mean)
    inner_u = fitted["u"] - U.T @ epsilon
    expected_inner = (inner_u if model.n_agq == 1 else
                      np.concatenate([-X.T @ epsilon, inner_u]))
    np.testing.assert_allclose(diag["inner_score"], expected_inner, rtol=1e-7, atol=1e-8)


@pytest.fixture(scope="module")
def fitted_bundle():
    return load_configured_dataset(get_dataset_config("cbpp"), n_agq=1, strict=True).bundle


def test_at_state_prepares_owned_estimates_without_refitting(fitted_bundle, monkeypatch):
    model = nudge.prepare_sensitivity_model(bundle=fitted_bundle)
    monkeypatch.setattr(bridge, "_fit_lme4_raw", lambda *a, **kw: pytest.fail("unexpected refit"))
    state = model.fit_state()
    original = state["theta"].copy()
    state["theta"] *= 1.001  # The b copied from the original fit is now stale.
    updated = model.at_state(state)
    expected_b = model.model_scale_modes(state["theta"], state["u"])
    state["theta"][:] = 0
    np.testing.assert_allclose(updated.fit_state()["b"], expected_b)
    np.testing.assert_array_equal(model.theta, original)
    assert updated.design is model.design and updated.settings is model.settings
    assert updated.bundle.fit.state.factor is not model.bundle.fit.state.factor
    assert updated.bundle.fit.converged is None and np.isnan(updated.bundle.fit.deviance)

    coordinates = model.fit_state()
    del coordinates["b"]
    restored = updated.at_state(coordinates)

    def slope(owner):
        return owner.sensitivity(target=owner.target("sd", 0), rows=[0, 1]).derivative

    np.testing.assert_allclose(slope(restored), slope(model), rtol=1e-8, atol=1e-10)
    with pytest.raises(ValueError, match="theta"):
        model.at_state(dict(state, theta=[np.nan]))
    with pytest.raises(ValueError, match="beta"):
        model.at_state(dict(state, beta=[1.0]))


def test_factor_consistency_rebuilds_a_wrong_factor(fitted_bundle, monkeypatch):
    import nudge.sensitivity.baseline as preparation
    measure = preparation.factor_residual
    measured_factors = []
    def tracked(snapshot):
        measured_factors.append(snapshot.state.factor)
        return measure(snapshot)
    monkeypatch.setattr(preparation, "factor_residual", tracked)
    state = fitted_bundle.fit.state
    wrong = SparseFactor(sp.eye(fitted_bundle.design.q, format="csc"), state.factor.perm)
    broken = replace(fitted_bundle, fit=replace(fitted_bundle.fit, state=state.with_factor(wrong, state.factor_curvature)))
    repaired = nudge.prepare_sensitivity_model(bundle=broken, settings=CalculationSettings(factor_consistency_tolerance=1e-10))
    assert repaired._state.factor is not wrong
    assert broken.fit.state.factor is wrong
    for name in ("beta", "u", "theta"):
        np.testing.assert_array_equal(repaired.state()[name], getattr(state, name))
    assert measured_factors == [wrong, repaired._state.factor]
    residual = repaired.diagnostics()["factor_residual"]
    assert residual < 1e-10
    assert residual == measure(repaired._baseline.snapshot)
    repaired.diagnostics()
    assert measured_factors == [wrong, repaired._state.factor]
    original = nudge.prepare_sensitivity_model(bundle=fitted_bundle, settings=CalculationSettings(factor_consistency_tolerance=1e-10))
    assert measured_factors == [wrong, repaired._state.factor, original._state.factor]
    original.diagnostics()
    assert len(measured_factors) == 3
    np.testing.assert_allclose(repaired.outer_hessian(), original.outer_hessian(), rtol=1e-11, atol=1e-11)


def test_changed_effective_weights_rebuild_only_fixed_factor(fitted_bundle, monkeypatch):
    original = nudge.prepare_sensitivity_model(bundle=fitted_bundle)
    changed = replace(fitted_bundle, design=replace(
        fitted_bundle.design, weights=np.full(fitted_bundle.design.n_obs, .5)))
    def forbidden(*args, **kwargs):
        pytest.fail("changed bundle weights refitted the imported state")
    monkeypatch.setattr(bridge, "_fit_lme4_raw", forbidden)
    prepared = nudge.prepare_sensitivity_model(bundle=changed, settings=CalculationSettings(factor_consistency_tolerance=1e-10))
    assert changed.fit.state is original._state
    design = changed.design
    snap = prepared._baseline.snapshot
    assert prepared.diagnostics()["inner_stationarity_residual"] > original.diagnostics()["inner_stationarity_residual"]
    assert snap.state.factor is not original._baseline.snapshot.state.factor
    assert snap.state.factor_curvature is snap.working_state.effective_curvature
    U = design.random_effects.export_Z_to_scipy_csc() @ design.random_effects.export_Lambdat_to_scipy_csc(snap.state.theta).T
    H = np.eye(design.q) + (U.T @ sp.diags(np.asarray(snap.state.factor_curvature)) @ U).toarray()
    rhs = np.arange(1, design.q + 1, dtype=float)
    np.testing.assert_allclose(snap.state.factor.solve(rhs), np.linalg.solve(H, rhs), rtol=1e-12)
    for name in ("beta", "u", "theta"):
        assert getattr(snap.state, name) is getattr(original._state, name)
        np.testing.assert_array_equal(getattr(snap.state, name), getattr(changed.fit, name))


def test_mutating_parameter_inputs_and_public_copies_cannot_change_queries(fitted_bundle):
    inputs = {name: getattr(fitted_bundle.fit, name) for name in ("beta", "u", "theta")}
    manual = replace(fitted_bundle, fit=Lme4FitResult(state=FittedState(**inputs), deviance=fitted_bundle.fit.deviance, n_agq=fitted_bundle.fit.n_agq))
    model = nudge.prepare_sensitivity_model(bundle=manual)
    before = model.state()
    target = model.target("fixed", 0)
    gradient = model.sensitivity(target=target, rows=[0, 1])
    hessian = model.outer_hessian()
    for value in inputs.values():
        value[:] = 100.0
    for name in inputs:
        getattr(model.bundle.fit, name)[:] = 200.0
        model.state()[name][:] = 300.0
        model.fit_state()[name][:] = 350.0
    model.theta[:] = 400.0
    for name, value in before.items():
        np.testing.assert_array_equal(model.state()[name], value)
    np.testing.assert_array_equal(model.outer_hessian(), hessian)
    np.testing.assert_array_equal(model.sensitivity(target=target, rows=[0, 1]), gradient)
    assert model.bundle.fit.state is model._state
    copied = model.fit_state(model.bundle.fit)
    for name, value in before.items():
        np.testing.assert_array_equal(copied[name], value)
        copied[name][:] = 500.
        np.testing.assert_array_equal(model.state()[name], value)
