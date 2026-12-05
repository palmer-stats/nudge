"""Shared fitted model builder for sensitivity integration checks."""

from nudge.constants import CalculationSettings

import jax
import numpy as np
import pandas as pd

import nudge


def make_sensitivity_model(family, approximation, representation="cbind", structure="intercept"):
    rng = np.random.default_rng(20260922)
    groups = np.repeat(np.arange(8), 12)
    x = np.tile(np.linspace(-1., 1., 12), 8)
    off = 0.15 * np.cos(np.arange(len(x)))
    effect = np.array([-1.2, -.8, -.5, -.1, .2, .5, .9, 1.3])
    eta = .3 + .4*x + effect[groups] + off
    frame = pd.DataFrame({"x": x, "off": off,
                          "group": pd.Categorical(groups.astype(str))})
    random = "(1 | group)"
    if structure == "slope":
        slopes = np.array([.7, -.5, .3, -.8, .9, -.2, .5, -.6])
        eta += slopes[groups] * x
        random = "(1 + x | group)"
    elif structure == "crossed":
        other = np.tile(np.arange(4), 24)
        eta += np.array([-.6, -.2, .2, .7])[other]
        frame["other"] = pd.Categorical(other.astype(str))
        random += " + (1 | other)"
    weights = 0.8 + .1 * (np.arange(len(x)) % 5)
    response = "y"
    if family == "gaussian":
        frame["y"] = eta + rng.normal(0., .4, len(x))
    elif family == "poisson":
        frame["y"] = rng.poisson(np.exp(eta))
    else:
        trials = np.ones(len(x), dtype=int) if representation == "binary" else 8 + np.arange(len(x)) % 4
        successes = rng.binomial(trials, jax.nn.sigmoid(eta))
        if representation == "cbind":
            frame["successes"], frame["failures"] = successes, trials-successes
            response = "cbind(successes, failures)"
        else:
            frame["y"] = successes / trials
            if representation == "proportion":
                weights = trials.astype(float)
    kwargs = dict(formula=f"{response} ~ x + {random} + offset(off)",
                  family=family, mode=approximation if family == "gaussian" else "ML",
                  weights=weights,
                  control=nudge.make_fit_control(family=family, strict=True))
    if family != "gaussian":
        kwargs["n_agq"] = approximation
    prepared = nudge.prepare_sensitivity_model(data=frame, settings=CalculationSettings(factor_consistency_tolerance=1e-10),  **kwargs)
    return prepared, frame, kwargs
