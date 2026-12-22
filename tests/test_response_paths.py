"""Input contracts, joint state derivatives and nonlinear path chain rules."""

from dataclasses import replace
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import nudge
from tests.test_query_contracts import _dispatch_model
from tests.fixtures.higher_order_models import make_higher_order_model


def test_change_endpoints_and_zero_trial_rows():
    model = _dispatch_model()
    model.design.weights[:] = [0, 3, 1, 2, 1]
    assert model.weight_change(rows=[0, 1], keep=2).input_values().weights.tolist() == [0, 6, 1, 2, 1]
    assert model.change(weight_deltas={0: 1, 1: 2}).input_values().weights[:2].tolist() == [1, 5]
    for scale in (-1, np.inf, np.nan, np.finfo(float).max):
        with pytest.raises(ValueError):
            model.weight_change(rows=[1], keep=scale)
    for bad in ([0, 1], [0, 0, np.nan, 1, 1], {0: -1}, {1: np.inf}):
        with pytest.raises(ValueError):
            model.change(response_deltas=bad)
    edit = model.change(response_deltas={0: 2}, offset_deltas={1: .2}, weight_deltas={1: .3})
    np.testing.assert_allclose(edit.input_values().responses, [2, 0, 0, 0, 0])
    deltas = edit.input_deltas()
    np.testing.assert_array_equal(deltas.weights, [0, .3, 0, 0, 0])
    np.testing.assert_array_equal(deltas.offsets, [0, .2, 0, 0, 0])
    np.testing.assert_array_equal(deltas.responses, [2, 0, 0, 0, 0])
    assert model.change(response_deltas=np.zeros(5)).input_values().weights[1] == 3
    with pytest.raises(ValueError, match="binomial"):
        model.response_change(rows=[0], add=1., response_units="successes")
    model._baseline.snapshot.family.name = "binomial"
    model.design.response.trials = jnp.array([10., 0., 5., 10., 10.])
    edit = model.response_change(rows=[2, 0], add=1, response_units="successes")
    np.testing.assert_allclose(edit.input_deltas().responses, [.1, 0., .2, 0., 0.])
    direct = model.custom_target(lambda v: v.inputs.responses[0], label="y")
    assert model.evaluate(direct, change=model.change(response_deltas={0: .1})) == pytest.approx(.1)
    with pytest.raises(ValueError, match="binomial"):
        model.change(response_deltas={0: 1.01})
    for call in (lambda: model.change(weight_deltas={3: .1}, response_units="successes"),
                 lambda: model.sensitivity(wrt="offsets", response_units="proportion"),
                 lambda: model.response_change(rows=[0], add=.1, response_units="counts"),
                 lambda: model.response_change(rows=[0], add=11, response_units="successes")):
        with pytest.raises(ValueError):
            call()
    D = np.ones((1, 5))
    path = model.custom_perturbation(lambda t, x: x.replace(responses=x.responses + t**2))
    # Only the last parameter, in a partial batch, moves the zero-trial row.
    invalid = model.custom_perturbation(lambda a, x: x.replace(responses=x.responses.at[1].add(a[-1])),
                                        at=np.zeros(model.settings.first_order_batch_size + 1))
    for call in (lambda: model.change(response_deltas={1: .1}),
                 lambda: model.response_change(rows=[1], add=1, response_units="successes"),
                 lambda: model.sensitivity(target=direct, wrt="responses"),
                 lambda: model.sensitivity(wrt="responses", rows=[1]),
                 lambda: model.sensitivity(wrt="responses", directions=D),
                 lambda: model.sensitivity(target=direct, wrt=invalid),
                 lambda: model.curvature_matrix(target=direct, response_directions=D),
                 lambda: model.curvature_matrix(target=direct, perturbation=path, directions=[[1.]]),
                 lambda: nudge.compute_second_order_sensitivity(model, offset_directions=D, other_response_directions=D),
                 lambda: model.derivatives(path, order=2), lambda: path.endpoint_change()):
        with pytest.raises(ValueError, match="zero-trial rows.*1"):
            call()
    assert model.sensitivity(target=direct, rows=[], wrt="responses", as_array=True).shape == (0,)
    assert model.sensitivity(wrt="responses", rows=[]).beta.shape == (0, 2)
    model.design.response.binomial_trials_from_weights = True
    with pytest.raises(ValueError, match="trial-count"):
        model.custom_perturbation(lambda a, x: x.replace(weights=x.weights + a**3))
    assert model.custom_perturbation(lambda a, x: x.replace(offsets=x.offsets + a)).endpoint_change()


def test_path_validation_ownership_and_exact_endpoint():
    model, other = _dispatch_model(), _dispatch_model()
    t = model.custom_target(lambda v: v.beta[0], label="t")
    for function in [lambda a, x: tuple(x), lambda a, x: x.replace(offsets=x.offsets[:1]),
                     lambda a, x: x.replace(offsets=x.offsets.astype(jnp.float32)),
                     lambda a, x: x.replace(weights=x.weights + .01),
                     lambda a, x: x.replace(responses=x.responses * jnp.nan)]:
        with pytest.raises((ValueError, TypeError)):
            model.custom_perturbation(function)
    for at in [True, [0., True], [], np.inf, [[1., 2.]], 1j]:
        with pytest.raises(ValueError):
            model.custom_perturbation(lambda a, x: x, at=at)
    vector = model.custom_perturbation(lambda a, x: x, at=[1., 2.])
    valid = vector.along([0., 1.])
    foreign = other.custom_perturbation(lambda a, x: x)
    for call in (lambda: model.derivatives(vector, order=2), lambda: vector.along(1.),
                 lambda: model.sensitivity(wrt=vector, target=t, rows=[0]),
                 lambda: model.sensitivity(wrt=vector), lambda: model.sensitivity(target=t, wrt=foreign),
                 lambda: model.curvature(valid, target=t, other=foreign),
                 lambda: model.curvature(valid, target=t, other=model.change(offset_deltas={1: .1})),
                 lambda: model.curvature(valid, target=t, other=model.custom_perturbation(lambda a, x: x)),
                 lambda: model.curvature_matrix(np.ones((1, 5)), target=t, perturbation=vector, directions=np.eye(2)),
                 lambda: model.curvature_matrix(target=t, perturbation=vector, directions=np.ones((1, 5)))):
        with pytest.raises(ValueError):
            call()
    tiny = model.custom_perturbation(lambda a, x: x.replace(weights=x.weights * jnp.exp(-80*a)))
    np.testing.assert_allclose(tiny.endpoint_change().input_values().weights, np.exp(-80), rtol=1e-12, atol=0.)
    invalid = model.custom_perturbation(lambda a, x: x.replace(weights=x.weights - 2*a))
    with pytest.raises(ValueError, match="endpoint"):
        model.effect(invalid, target=t)
    singular = model.custom_perturbation(lambda a, x: x.replace(offsets=x.offsets + jnp.sqrt(a)))
    with pytest.raises(ValueError, match="offsets.*order 1"):
        model.derivatives(singular, order=1)


@pytest.fixture(scope="module")
def gaussian():
    yield make_higher_order_model("gaussian", "ML")
    jax.clear_caches()


def test_one_parameter_map_projects_distinct_targets_and_mixed_batches(gaussian, monkeypatch):
    settings = replace(gaussian[0].settings, first_order_batch_size=3, second_order_batch_size=5)
    model = nudge.prepare_sensitivity_model(bundle=gaussian[0].bundle, settings=settings)
    path = model.custom_perturbation(lambda a, x: x.replace(
        weights=x.weights + a[0]**2,
        offsets=x.offsets + a[0] + a[0]*a[1],
        responses=x.responses + a[1] + .5*a[1]**2,
    ), at=[0., 0.])
    y = model.custom_target(lambda v: v.inputs.responses[0], label="y")
    total = model.custom_target(lambda v: v.inputs.weights[0] + 2*v.inputs.offsets[0] + 3*v.inputs.responses[0],
                                label="total")
    for target, expected in ((total, [2., 3.]), (y, [0., 1.]), (total, [2., 3.])):
        gradient = model.sensitivity(target=target, wrt=path, as_array=True)
        np.testing.assert_allclose(gradient, expected, atol=1e-12)
        gradient[:] = np.nan

    # Twenty-one pairs cross batch and row boundaries, with zeros and duplicates.
    directions = np.array([[1., 0.], [0., 1.], [1., -2.], [0., 0.], [0., 1.], [-3., .5]])
    velocity = nudge.Perturbation._velocity

    def bounded(self, vectors):
        assert vectors.ndim == 2 and len(vectors) <= settings.first_order_batch_size
        return velocity(self, vectors)

    monkeypatch.setattr(nudge.Perturbation, "_velocity", bounded)
    actual = model.curvature_matrix(target=total, perturbation=path, directions=directions)
    expected = directions @ np.array([[2., 2.], [2., 3.]]) @ directions.T
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_response_chain_rule_batches_and_refits(gaussian):
    model, frame, options = gaussian
    mean = model.target("mean", 0)
    y = model.custom_target(lambda v: v.inputs.responses[0], label="Y")
    residual = y - mean
    eye = np.eye(len(frame))
    selected = [3, 0, 3]
    g = model.sensitivity(target=residual, wrt="responses", as_array=True)
    np.testing.assert_allclose(g, eye[0] - model.sensitivity(target=mean, wrt="responses", as_array=True))
    result = model.sensitivity(wrt="responses", target=residual, rows=selected)
    np.testing.assert_allclose(result.derivative, g[selected])
    assert result.row.tolist() == selected
    g[:] = np.nan
    assert np.isfinite(model.sensitivity(wrt="responses", target=residual, as_array=True)).all()
    dy, do = eye[0] * .05, eye[4] * -.04
    c = model.change(response_deltas=dy)
    other = model.change(offset_deltas=do)
    shift = model.change(response_deltas={0:.05}, offset_deltas=do)
    assert model.evaluate(residual, change=c) == pytest.approx(model.evaluate(residual) + .05)
    refitter = nudge.WeightedRefitter.from_model(model, data=frame, control=options["control"])
    direct = model.sensitivity(wrt="responses", rows=selected)
    inverse = model.sensitivity(wrt="offsets", directions=-eye[selected])
    for name in ("beta", "u", "theta", "b"):
        np.testing.assert_allclose(getattr(direct, name), getattr(inverse, name), atol=1e-10)
    paired = nudge.compute_second_order_sensitivity(model, changes=[c], other_offset_directions=do[None, :])
    reverse = nudge.compute_second_order_sensitivity(model, offset_directions=do[None, :],
                                                       other_response_directions=dy[None, :])
    batch = model.derivatives([c, other, shift], order=2)
    for name in ("beta", "u", "theta", "b"):
        mixed = getattr(paired.second, name)[0]
        np.testing.assert_allclose(mixed, getattr(reverse.second, name)[0], atol=1e-10)
        a, b, ab = getattr(batch.second, name)
        np.testing.assert_allclose(ab, a+b+2*mixed, atol=1e-10)
    target = model.target("residual_sd")
    expected = model.derivatives(shift, target=target, order=2)
    first, second = nudge.TargetCurvature(model, target).evaluate(changes=[shift])
    np.testing.assert_allclose([first[0], second[0]], expected.target, atol=1e-10)
    matrix = model.curvature_matrix(response_directions=np.stack([dy,dy*0]), target=target,
                                    offset_directions=np.stack([do*0,do]))
    assert matrix.sum() == pytest.approx(second[0], abs=1e-9)
    # Independent centered response refits with the source response actually updated.
    estimates = []
    for sign in (-1, 1):
        changed = frame.assign(y=frame.y + sign * dy)
        fit = nudge.fit_bundle(data=changed, **options).fit
        assert fit.converged
        edit = model.change(response_deltas=sign * dy)
        actual = refitter.fit(edit)
        assert actual.converged
        for block in ("beta", "u", "theta"):
            np.testing.assert_allclose(getattr(actual, block), getattr(fit, block), rtol=1e-6, atol=1e-7)
        estimates.append(model.evaluate(target, fit=fit, change=edit))
    gradient = model.sensitivity(target=target, wrt="responses", as_array=True)
    assert (estimates[1]-estimates[0])/2 == pytest.approx(gradient @ dy, rel=.005, abs=2e-5)


def test_upweighting_and_signed_directions(gaussian):
    model, frame, _ = gaussian
    t = model.target("fixed", 0)
    scaled = model.weight_change(rows=[0, 1], keep=2)
    added = model.change(weight_deltas={i: float(model.inputs().weights[i]) for i in (0, 1)})
    a = model.derivatives(scaled, order=4, target=t)
    b = model.derivatives(added, order=4, target=t)
    np.testing.assert_array_equal(a.target, b.target)
    for order in (1, 2, 4):
        np.testing.assert_allclose(model.effect(scaled, target=t, order=order).predicted_change,
                                   model.effect(added, target=t, order=order).predicted_change)
    assert nudge.WeightedRefitter.from_model(model, data=frame).fit(scaled).converged
    ranked = model.rank(target=t, keep=2, top=None).set_index("row")
    assert ranked.loc[[0,1]].predicted_change.sum() == pytest.approx(a.target[0])
    grouped = model.rank(target=t, keep=2, top=None, by="group")
    for row in grouped.itertuples():
        assert row.predicted_change == pytest.approx(ranked.loc[model.group_rows("group", row.level)].predicted_change.sum())
    signed = -2*np.ones((1, len(frame)))
    assert np.isfinite(model.sensitivity(directions=signed).beta).all()
    with pytest.raises(ValueError):
        model.change(weight_deltas=signed[0])


def test_nonlinear_taylor_terms_and_zero_velocities(gaussian):
    model = gaussian[0]
    d = np.eye(model.design.n_obs)[2] * .2
    t = model.target("sd", 0)
    change = model.change(response_deltas=d)
    def make(fn):
        return model.custom_perturbation(lambda a, x: x.replace(responses=x.responses + fn(a)*d))
    native = model.derivatives(change, order=4, target=t)
    for fn, transform in (
        (lambda a: a, lambda x: x),
        (lambda a: a*a, lambda x: np.stack([x[0]*0, 2*x[0], x[0]*0, 12*x[1]])),
        (jnp.log1p, lambda x: np.stack([x[0], x[1]-x[0], x[2]-3*x[1]+2*x[0],
                                       x[3]-6*x[2]+11*x[1]-6*x[0]])),
    ):
        path = make(fn)
        series = model.derivatives(path, order=4, target=t)
        for name in ("target", "b", "u", "beta", "theta"):
            np.testing.assert_allclose(getattr(series,name), transform(getattr(native,name)), atol=1e-9)
        for k in (2,4):
            expected = sum(x / math.factorial(j) for j,x in enumerate(series.target[:k],1))
            assert model.effect(path, target=t, order=k).predicted_change.item() == pytest.approx(expected, abs=1e-10)
    loop = make(lambda t: t*(1-t))
    np.testing.assert_array_equal(loop.endpoint_change().input_values().responses, model.inputs().responses)
    assert model.effect(loop, target=t).first_order_change.item() == pytest.approx(native.target[0])
    p = model.custom_perturbation(lambda a,x: x.replace(responses=x.responses + a[0]*a[1]*d), at=[0.,0.])
    D = np.array([[1.,0.],[0.,1.],[0.,0.],[1.,0.]])
    H = model.curvature_matrix(target=t, perturbation=p, directions=D)
    np.testing.assert_allclose(H, D @ np.array([[0.,1.],[1.,0.]]) @ D.T * native.target[0], atol=1e-10)
    assert model.curvature(p.along(D[0]), other=p.along(D[1]), target=t).mixed_second_derivative.item() == pytest.approx(H[0,1])


def test_zero_edits_and_returning_paths_leave_inputs_unchanged():
    model = _dispatch_model()
    model.design.weights[0] = 0
    path = model.custom_perturbation(lambda a, x: x.replace(offsets=x.offsets + a * (1 - a)))
    rounded = model.custom_perturbation(
        lambda a, x: x.replace(responses=(x.responses + .3 - .2 - .1) + a))
    for change in (rounded.along(0.).endpoint_change(), model.change(response_deltas=np.zeros(5)),
                   model.change(offset_deltas={3: 0.}), model.weight_change(rows=[2], keep=1),
                   model.weight_change(rows=[0], keep=2), path.endpoint_change()):
        np.testing.assert_array_equal(change.input_values(), model.inputs())
        assert not np.any(change.input_deltas())
    for options in ({}, {"weight_deltas": {}}):
        with pytest.raises(ValueError, match="at least one"):
            model.change(**options)


@pytest.mark.parametrize("value", [True, np.bool_(False), "1", 1j])
def test_direction_types_agree_across_paths_edits_and_batches(value):
    model = _dispatch_model()
    path = model.custom_perturbation(lambda a, x: x.replace(offsets=x.offsets + a))
    target = model.target("fixed", 0)
    row = [value, 0., 0., 0., 0.]
    vector = model.custom_perturbation(lambda a, x: x, at=[0., 0.])
    for call in (
        lambda: path.along(value),
        lambda: vector.along([0., value]),
        lambda: model.curvature_matrix(target=target, perturbation=path, directions=[[value]]),
        lambda: model.change(response_deltas=row),
        lambda: model.change(response_deltas={0: value}),
        lambda: model.sensitivity(wrt="weights", directions=[row]),
        lambda: model.curvature_matrix(target=target, offset_directions=[row]),
        lambda: nudge.compute_second_order_sensitivity(model, response_directions=[row]),
    ):
        with pytest.raises((ValueError, TypeError), match="real"):
            call()
