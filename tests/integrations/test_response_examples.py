"""Check weight calibration, response units and independent derivative references."""

import jax
import numpy as np
import pytest

from examples.custom_perturbation import calibration, fit_cbpp, tilt
from tests.fixtures.higher_order_models import BRANCHES, make_higher_order_model
from tests.fixtures.sensitivity_models import make_sensitivity_model
import nudge


def test_binary_response_refit_with_formula_offset():
    model, frame, options = make_sensitivity_model("binomial", 1, representation="binary")
    target = model.target("fixed", "x")
    raw = model.sensitivity(target=target, wrt="responses", as_array=True)
    np.testing.assert_array_equal(raw, model.sensitivity(
        target=target, wrt="responses", response_units="successes", as_array=True))
    i = int(frame.y.idxmin())
    change = model.response_change(rows=[i], add=1, response_units="successes")
    actual = nudge.WeightedRefitter.from_model(model, data=frame, control=options["control"]).fit(change)
    edited = frame.copy()
    edited.loc[i, "y"] = 1
    expected = nudge.fit_bundle(data=edited, **options, start_theta=model.theta, start_beta=model.state()["beta"]).fit
    assert actual.converged and expected.converged
    np.testing.assert_allclose(actual.beta, expected.beta, rtol=1e-7, atol=1e-8)


@pytest.fixture(scope="module")
def cbpp():
    yield fit_cbpp()
    jax.clear_caches()


def test_calibration_example(cbpp):
    model, frame = cbpp
    target = model.target("sd", "herd / (Intercept)")
    p = calibration(model)
    v = np.array([.1, -.15])
    a = p.along(v)
    expected = frame["size"].to_numpy() ** v[0] * np.exp(v[1] * frame.period.eq("2").to_numpy())
    expected *= len(frame) / expected.sum()
    np.testing.assert_allclose(a.endpoint_change().input_values().weights, expected)
    prediction = model.effect(a, target=target, order=4).iloc[0]
    assert np.isfinite(prediction.predicted_value)
    gradient = model.sensitivity(target=target, wrt=p)
    assert gradient.columns.tolist() == ["parameter", "target", "baseline", "wrt", "derivative"]
    np.testing.assert_allclose(gradient.derivative @ v, prediction.first_order_change, atol=1e-9)
    H = model.curvature_matrix(target=target, perturbation=p, directions=np.eye(2))
    np.testing.assert_allclose(v @ H @ v, 2 * prediction.second_order_correction, atol=1e-9)
    for i, j in [(0, 1), (1, 0)]:
        pair = model.curvature(p.along(np.eye(2)[i]), other=p.along(np.eye(2)[j]), target=target)
        assert pair.mixed_second_derivative.item() == pytest.approx(H[i, j])
    with pytest.raises(ValueError):
        tilt(model, np.ones((3, 2)))


def test_fixed_trials_and_response_units():
    # Trial-count weights are fixed even though the proportions may vary.
    trial, frame, options = make_sensitivity_model("binomial", 1, representation="proportion")
    assert trial.design.response.binomial_trials_from_weights
    target = trial.target("fixed", 0)
    counts = np.asarray(trial.design.response.trials)
    selected = [2, 0, 2]
    successes = trial.sensitivity(rows=selected, wrt="responses", response_units="successes", target=target)
    assert successes.response_units.tolist() == ["successes"] * len(selected)
    direction = .5 - trial.inputs().responses
    p = trial.custom_perturbation(lambda a, x: x.replace(responses=x.responses+a*direction))
    raw = trial.sensitivity(target=target, wrt="responses", as_array=True)
    np.testing.assert_allclose(successes.derivative, raw[selected] / counts[selected])
    np.testing.assert_allclose(trial.sensitivity(target=target, wrt=p, as_array=True), raw @ direction)
    change = trial.response_change(rows=[0], add=1., response_units="successes")
    actual = nudge.WeightedRefitter.from_model(trial, data=frame, control=options["control"]).fit(change)
    edited = frame.copy()
    edited.loc[0, "y"] += 1. / counts[0]
    expected = nudge.fit_bundle(data=edited, **options, start_theta=trial.theta, start_beta=trial.state()["beta"]).fit
    assert actual.converged and expected.converged
    np.testing.assert_allclose(actual.u, expected.u, rtol=1e-7, atol=1e-8)
    with pytest.raises(ValueError, match="trial-count"):
        trial.weight_change(rows=[0], keep=2)


@pytest.mark.parametrize("family,mode", BRANCHES)
def test_response_sweep_against_independent_roots(family, mode):
    """Centered differences in the interior and a forward sweep at a zero count."""
    from decimal import localcontext
    from tests.fixtures.directional_reference import Polynomial, reference_inputs, polynomial_root, equations
    model, _, _ = make_higher_order_model(family, mode)
    data = reference_inputs(model)
    boundary = family == "poisson" and data["y"][0] == 0
    state = model.state()
    with localcontext() as context:
        context.prec = 60
        start = [Polynomial(a,0) for a in np.r_[state["beta"],state["u"],state["theta"]]]
        w = [Polynomial(a,0) for a in data["w"]]
        o = [Polynomial(a,0) for a in data["o"]]
        levels = equations(start,w,o,data)

        def refit(step):
            values = data["y"].copy()
            values[0] += step
            if family != "gaussian":
                assert values.min() >= 0
            root = polynomial_root(start,w,o,dict(data,y=values),residual_level=levels)
            return float(root[0].c[0])
        target = model.target("fixed",0)
        actual = model.sensitivity(target=target,wrt="responses",rows=[0]).derivative.item()
        errors = []
        for h in (.04,.01,.002):
            finite = ((-3*refit(0.)+4*refit(h)-refit(2*h)) if boundary
                      else (refit(h)-refit(-h))) / (2*h)
            errors.append(abs(actual - finite))
        assert min(errors) < 2e-6, errors
        assert errors[-1] <= max(1e-8, errors[0]), errors
    jax.clear_caches()


def test_calibration_selects_period_by_name_after_reordering(cbpp):
    model, frame = cbpp
    reordered = frame.copy()
    reordered["period"] = frame.period.cat.reorder_categories(["1", "4", "3", "2"])
    other = nudge.prepare_sensitivity_model(
        data=reordered, family="binomial", n_agq=1, formula=model.bundle.formula,
    )
    selected = calibration(other).along([0., .1]).endpoint_change().input_values()
    np.testing.assert_array_equal(np.asarray(selected.weights) > 1, frame.period == "2")
