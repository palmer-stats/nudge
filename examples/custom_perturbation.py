"""Tilt cbpp case weights by herd size and period while preserving total weight."""

import jax
import jax.numpy as jnp
import numpy as np
from rpy2.robjects import default_converter, pandas2ri, r
from rpy2.robjects.conversion import localconverter

import nudge


def fit_cbpp():
    """Fit the grouped binomial model and keep the source frame for refitting."""
    with localconverter(default_converter + pandas2ri.converter):
        frame = r("lme4::cbpp")
    frame["period"] = frame.period.astype(str).astype("category")
    model = nudge.prepare_sensitivity_model(
        formula="cbind(incidence, size - incidence) ~ period + (1 | herd)",
        data=frame, family="binomial", n_agq=1,
    )
    return model, frame


def tilt(model, covariates):
    """Exponentially tilt positive baseline weights. Original zero weights stay zero."""
    Z = np.asarray(covariates, dtype=float)
    w = np.asarray(model.inputs().weights)
    if Z.shape != (len(w), 2) or not np.isfinite(Z).all():
        raise ValueError("Expected two finite covariates in fitted-row order.")
    if not 0 < w.sum() < np.inf:
        raise ValueError("Weights must have positive finite total mass.")
    features = jnp.asarray(Z)

    def calibrate(a, x):
        log_weights = jnp.where(x.weights > 0, jnp.log(x.weights), -jnp.inf)
        weights = jnp.sum(x.weights) * jax.nn.softmax(log_weights + features @ a)
        return x.replace(weights=weights)

    return model.custom_perturbation(calibrate, at=[0., 0.], label="Calibration")


def calibration(model):
    """Use log herd size and the indicator for period 2 in fitted-row order."""
    fixed = model.parameters("fixed")
    period2 = fixed.loc[fixed.name == "period2", "index"].item()
    size = np.asarray(model.design.response.trials)
    return tilt(model, np.column_stack((np.log(size), np.asarray(model.design.X)[:, period2])))


if __name__ == "__main__":
    model, _ = fit_cbpp()
    target = model.target("sd", "herd / (Intercept)")
    path = calibration(model)
    print(model.sensitivity(target=target, wrt=path))
    print(model.curvature(path.along([1, 0]), other=path.along([0, 1]), target=target))
    shift = path.along([.1, -.15])
    print(model.effect(shift, target=target, order=4))
