"""Response (y) derivatives against dense references and native lme4 refits."""

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
import rpy2.robjects as ro

import nudge
from tests.fixtures.higher_order_models import (
    BRANCHES, check_shrinking_refits, composed_target, make_higher_order_model, refit_control,
)
from tests.fixtures.offset_reference import dense_offset_equation
from tests.fixtures.sensitivity_models import make_sensitivity_model

jax.config.update("jax_enable_x64", True)


def test_gaussian_residual_sd_includes_direct_response_dependence():
    prepared, _, _ = make_sensitivity_model("gaussian", "ML")
    Psi, inputs = prepared._baseline.snapshot.point
    reference, modes = dense_offset_equation(prepared)
    p, q = prepared.design.p, prepared.design.q
    y = reference.responses
    weights, offsets = inputs.weights, inputs.offsets
    X = jnp.asarray(prepared.design.X)
    Z = jnp.asarray(prepared.random_effect_design().toarray())

    def residual_sd(state, responses):
        beta, u = state[:p], state[p:p + q]
        residual = responses - X @ beta - Z @ modes(state) - offsets
        return jnp.sqrt((weights @ residual**2 + u @ u) / len(responses))

    def equation(state, responses):
        return reference(state, offsets, weights=weights, responses=responses)

    A, G_y = jax.jacfwd(equation, argnums=(0, 1))(Psi, y)
    h_state, h_y = jax.grad(residual_sd, argnums=(0, 1))(Psi, y)
    expected = np.asarray(h_y) - np.asarray(h_state) @ np.linalg.solve(A, G_y)
    target = prepared.target("residual_sd")
    actual = prepared.sensitivity(target=target, wrt="responses")
    assert set(actual["wrt"]) == {"responses"}
    np.testing.assert_allclose(actual["derivative"], expected, rtol=3e-5, atol=3e-7)
    assert np.max(np.abs(h_y)) > 1e-3  # The direct term matters for this target.


@pytest.fixture(scope="module")
def cbpp():
    from rpy2.robjects import default_converter, pandas2ri
    from rpy2.robjects.conversion import localconverter

    with localconverter(default_converter + pandas2ri.converter):
        frame = ro.r("local({data(cbpp, package='lme4'); cbpp})")
    frame["period"] = frame.period.astype(str).astype("category")
    options = dict(formula="cbind(incidence, size - incidence) ~ period + (1 | herd)",
                   family="binomial", weights=.8 + .1 * (np.arange(len(frame)) % 5),
                   control=nudge.make_fit_control(family="binomial", strict=True))
    return nudge.prepare_sensitivity_model(data=frame, **options), frame, options


def test_grouped_response_refits_use_fixed_design_and_trials(cbpp, monkeypatch):
    import nudge.lme4.refitting as native

    model, frame, options = cbpp
    source = frame.copy()
    source[".nudge_response"] = 0.
    refitter = nudge.WeightedRefitter.from_model(model, data=source, control=options["control"])
    source.iloc[0, source.columns.get_loc("period")] = "2"
    source["incidence"] = 0
    weights = options["weights"].copy()
    weights[1] += .25
    offsets = np.zeros(len(frame))
    offsets[3] = .06

    def change(amount):
        return model.change(response_deltas={0: amount}, response_units="successes",
                            weight_deltas={1: .25}, offset_deltas=offsets)

    def independent(multiplier):
        # Doubling trials and halving case weights gives an integer-data
        # reference for half a success, up to a parameter-independent constant.
        data = frame.assign(size=frame["size"] * multiplier,
                            incidence=frame.incidence * multiplier, off=offsets)
        data.loc[data.index[0], "incidence"] += 1
        return nudge.fit_bundle(data=data, family="binomial", control=options["control"],
                                formula=options["formula"] + " + offset(off)", weights=weights / multiplier,
                                start_theta=model.theta, start_beta=model.state()["beta"])

    def check(actual, expected, tol):
        assert actual.converged and expected.converged, (actual.message, expected.message)
        for name in ("beta", "u", "theta"):
            np.testing.assert_allclose(getattr(actual, name), getattr(expected, name), rtol=tol, atol=tol)

    expected = independent(1)
    extract = native._extract_fit_result

    def audit(raw, **kwargs):
        design = nudge.fit_bundle(fit=raw).design
        np.testing.assert_array_equal(design.X, model.design.X)
        for field in ("data", "indices", "indptr"):
            np.testing.assert_array_equal(getattr(design.Zt, field), getattr(model.design.Zt, field))
        np.testing.assert_array_equal(design.offset, offsets)
        np.testing.assert_array_equal(design.weights, weights)
        np.testing.assert_array_equal(design.response.trials, frame["size"])
        np.testing.assert_array_equal(design.response.y, expected.design.response.y)
        return extract(raw, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(native, "_extract_fit_result", audit)
        first = refitter.fit(change(1))
    check(first, expected.fit, 1e-9)
    check(refitter.fit(change(.5)), independent(2).fit, 2e-5)
    check(refitter.fit(change(1)), first, 1e-10)


def test_success_units_scale_each_direction(cbpp):
    model = cbpp[0]
    target = model.target("sd", 0)
    trials = np.asarray(model.design.response.trials)
    rows = [0, 1, 0]
    selected = model.sensitivity(wrt="responses", rows=rows, response_units="successes")
    expected = model.sensitivity(wrt="responses", rows=rows, response_units="proportion")
    for name in ("beta", "u", "theta", "b"):
        np.testing.assert_allclose(getattr(selected, name), getattr(expected, name) / trials[rows, None])

    d = np.eye(len(trials))[:2]
    offsets = d[::-1] * .05
    left = model.response_change(rows=[0], add=1., response_units="successes")
    right = model.change(response_deltas={1: 1. / trials[1]}, offset_deltas=offsets[0])
    result = nudge.compute_second_order_sensitivity(
        model, response_directions=d, other_response_directions=d[::-1],
        other_offset_directions=offsets, response_units="successes")
    matrix = model.curvature_matrix(target=target, response_directions=d,
                                    offset_directions=np.stack([d[0]*0, offsets[0]]), response_units="successes")
    assert matrix[0, 1] == pytest.approx(model.curvature(
        left, other=right, target=target).mixed_second_derivative.item(), abs=1e-10)
    scaled = model.sensitivity(wrt="responses", directions=d, response_units="successes")
    for name in ("beta", "u", "theta", "b"):
        np.testing.assert_allclose(getattr(scaled, name), getattr(selected, name)[:2], atol=1e-10)
        np.testing.assert_allclose(getattr(result.first, name), getattr(scaled, name), atol=1e-10)
    per_success = model.derivatives(left, order=3, target=target)
    quarter = model.derivatives(model.response_change(rows=[0], add=.25), order=3, target=target)
    np.testing.assert_allclose(per_success.target, quarter.target * (4 / trials[0])**np.arange(1, 4),
                               rtol=1e-8, atol=1e-12)
    # This random intercept has just one positive theta, equal to its SD.
    np.testing.assert_allclose(result.second.theta[0, 0], matrix[0, 1], atol=1e-10)


def test_fractional_poisson_refit_matches_split_observation():
    model, frame, options = make_higher_order_model("poisson", 1, fixed_slope=True)
    refitter = nudge.WeightedRefitter.from_model(model, data=frame, control=options["control"])
    # Two identical predictors with adjacent counts and half the case weight
    # give the same Poisson score as their mean count.
    duplicate = frame.iloc[[0]].copy()
    duplicate["y"] += 1
    split = pd.concat([frame, duplicate], ignore_index=True)
    weights = np.append(options["weights"], options["weights"][0])
    weights[[0, -1]] /= 2.
    expected = nudge.fit_bundle(data=split, **dict(options, weights=weights),
                                start_theta=model.theta, start_beta=model.state()["beta"]).fit
    actual = refitter.fit(model.response_change(rows=[0], add=.5))
    assert actual.converged and expected.converged
    for name in ("beta", "u", "theta"):
        np.testing.assert_allclose(getattr(actual, name), getattr(expected, name), rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("formula,reason", [
    ("log(y) ~ 1 + (1 | g)", "transformed responses"),
    ("y ~ . - g + (1 | g)", "explicit predictors"),
    ("y ~ y + (1 | g)", "response as a predictor"),
])
def test_response_refit_requires_an_unambiguous_design(formula, reason):
    frame = pd.DataFrame(dict(y=np.exp(np.linspace(-1, 1, 12)),
                              g=pd.Categorical(np.repeat(["a", "b", "c", "d"], 3))))
    model = nudge.prepare_sensitivity_model(formula=formula, data=frame,
                                            family="gaussian", mode="ML")
    refitter = nudge.WeightedRefitter.from_model(model, data=frame)
    with pytest.raises(ValueError, match=reason):
        refitter.fit(model.response_change(rows=[0], add=.1))


@pytest.mark.slow
@pytest.mark.parametrize("family,approximation", BRANCHES)
def test_shrinking_response_native_refits(family, approximation):
    """Central differences of native refits approach first and second response derivatives."""
    model, frame, _ = make_higher_order_model(family, approximation, fixed_slope=True)
    deltas = {1: .6, 6: -.4, 11: .5}
    units = "successes" if family == "binomial" else None
    change = model.change(response_deltas=deltas, response_units=units)
    target = composed_target(model)
    predicted = model.derivatives(change, order=2, target=target)
    control = refit_control(model, family)
    refitter = nudge.WeightedRefitter.from_model(model, data=frame, control=control)

    def refit(t):
        scaled = model.change(response_deltas={row: t * value for row, value in deltas.items()},
                              response_units=units)
        fitted = refitter.fit(scaled)
        assert fitted.converged, dict(step=t, message=fitted.message)
        state = model.fit_state(fitted)
        value = model.evaluate(target, fit=fitted, change=scaled)
        return np.concatenate((state["beta"], state["u"], state["theta"], state["b"], [value]))

    check_shrinking_refits(predicted, refit)
