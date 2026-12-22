"""Small native fits with interior random-intercept covariance parameters."""

from nudge.constants import CalculationSettings

import jax.numpy as jnp
import numpy as np
import pandas as pd

import nudge


BRANCHES = [("gaussian", "ML"), ("binomial", 0), ("binomial", 1),
            ("poisson", 0), ("poisson", 1)]


def make_higher_order_model(family, approximation, *, fixed_slope=False):
    groups = np.repeat(np.arange(4), 4)
    frame = pd.DataFrame({"group": pd.Categorical(groups.astype(str)),
                          "off": .05 * np.cos(np.arange(16))})
    if fixed_slope:
        frame["x"] = np.tile([-1., -.3, .4, 1.2], 4)
    weights = .8 + .1 * (np.arange(16) % 3)
    response = "y"
    if family == "gaussian":
        frame["y"] = [-1.2, -.8, -1.4, -1., -.1, .2, -.3, .1,
                      .9, 1.3, .8, 1.1, 2.2, 2., 2.6, 2.4]
    elif family == "binomial":
        frame["successes"] = [1, 2, 1, 2, 3, 4, 3, 5, 6, 7, 6, 7, 8, 9, 8, 9]
        frame["failures"] = 10 - frame["successes"]
        response = "cbind(successes, failures)"
    else:
        frame["y"] = [0, 1, 1, 0, 1, 2, 1, 2, 3, 4, 4, 3, 7, 9, 8, 10]
    fixed = "x" if fixed_slope else "1"
    options = dict(formula=f"{response} ~ {fixed} + (1 | group) + offset(off)",
                   family=family, mode="ML", weights=weights,
                   control=nudge.make_fit_control(family=family, strict=True))
    if family != "gaussian":
        options["n_agq"] = approximation
    model = nudge.prepare_sensitivity_model(data=frame, settings=CalculationSettings(factor_consistency_tolerance=1e-10), **options)
    return model, frame, options


def make_correlated_higher_order_model():
    """Four independent bivariate groups, with an interior ML covariance."""
    groups = np.repeat(np.arange(4), 4)
    x = np.tile([-1., -.3, .4, 1.2], 4)
    offsets = .05 * np.cos(np.arange(16))
    intercepts = np.array([-1.4, -.4, .7, 1.5])
    slopes = np.array([-.5, .8, -.9, .6])
    errors = np.array([.2, -.15, .08, -.13, -.12, .18, -.2, .1,
                       .1, -.2, .17, -.11, -.18, .09, -.08, .2])
    frame = pd.DataFrame(dict(group=pd.Categorical(groups.astype(str)), x=x, off=offsets,
                              y=.3 + .5*x + intercepts[groups] + slopes[groups]*x + offsets + errors))
    options = dict(formula='y ~ x + (1 + x | group) + offset(off)', family='gaussian', mode='ML',
                   weights=.8 + .1*(np.arange(16) % 3),
                   control=nudge.make_fit_control(family='gaussian', strict=True))
    return nudge.prepare_sensitivity_model(data=frame, settings=CalculationSettings(factor_consistency_tolerance=1e-10), **options), frame, options


def joint_path(model):
    w = np.asarray(model.design.weights)
    dw, do = np.zeros(len(w)), np.zeros(len(w))
    dw[0], dw[5] = -.3 * w[0], -.3 * w[5]
    do[1], do[9] = .15, -.06
    change = model.change(weight_deltas={int(i): float(dw[i]) for i in np.flatnonzero(dw)},
                          offset_deltas={int(i): float(do[i]) for i in np.flatnonzero(do)})
    return dw, do, change


def composed_target(model):
    beta, sd = model.target("fixed", 0), model.target("sd", 0)
    direct = model.custom_target(lambda v: v.inputs.weights[0] * v.inputs.offsets[1], label="direct inputs")
    return model.combine(lambda beta, sd, direct: jnp.exp(beta) + jnp.log(sd) + direct,
                         beta, sd, direct, label="exp(beta)+log(sd)+w[0]o[1]")


def refit_control(model, family):
    """Tight PIRLS solves keep native second differences above optimizer noise."""
    return nudge.make_fit_control(family=family, strict=True,
                                  optimizer="bobyqa" if model.n_agq == 1 else "nloptwrap",
                                  trust_region_tolerance=1e-8, pwrss_tolerance=1e-14)


def check_shrinking_refits(predicted, refit):
    """Compare both derivatives of the fitted state and target across four step sizes."""
    center = refit(0.)
    wanted = np.concatenate((predicted.beta, predicted.u, predicted.theta, predicted.b,
                             predicted.target[:, None]), axis=1)
    scale = np.maximum(np.max(np.abs(wanted), axis=0), 1e-4)
    first_errors, second_errors = [], []
    for step in (.8, .4, .2, .1):
        plus, minus = refit(step), refit(-step)
        first = (plus - minus) / (2 * step)
        second = (plus + minus - 2 * center) / step**2
        first_errors.append(np.max(np.abs(first - wanted[0]) / scale))
        second_errors.append(np.max(np.abs(second - wanted[1]) / scale))
    # The smallest step can amplify optimizer error, especially with correlated effects.
    assert min(first_errors[1:]) < min(.02, first_errors[0]), first_errors
    assert sum(error < .05 for error in second_errors[1:]) >= 2, second_errors
