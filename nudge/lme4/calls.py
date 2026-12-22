"""Shared R fitting calls and argument conversion."""

from __future__ import annotations

from functools import cache

from numpy.typing import ArrayLike
from rpy2.robjects import Formula, default_converter, numpy2ri, pandas2ri
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.methods import RS4
from rpy2.robjects.packages import Package, importr
import numpy as np
import pandas as pd
import rpy2.robjects as ro

from nudge.validation import float_vector


@cache
def _get_lme4() -> Package:
    """Import lme4 lazily so Python imports do not force an R package load."""
    return importr("lme4")


@cache
def _get_matrix() -> Package:
    """Import Matrix once for its sparse construction and factor APIs."""
    return importr("Matrix")


@cache
def _get_stats() -> Package:
    """Keep model-frame access tied to stats rather than R's global names."""
    return importr("stats")


def _to_r_data(data: pd.DataFrame) -> ro.DataFrame:
    """Copy a pandas frame into R for fitting or repeated weighted refits."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    with localconverter(default_converter + pandas2ri.converter + numpy2ri.converter):
        return pandas2ri.py2rpy(data)


def _to_r_weights(weights: ArrayLike | None, *, n_obs: int) -> ro.FloatVector | None:
    """Validate one raw weight per input row and copy it into an R vector."""
    if weights is None:
        return None
    weights_arr = float_vector(weights, "weights", n_obs)
    if np.any(weights_arr < 0):
        raise ValueError("weights must be nonnegative.")
    return ro.FloatVector(weights_arr)


def _to_r_start(
    *,
    start_theta: ArrayLike | None,
    start_beta: ArrayLike | None,
) -> ro.ListVector | None:
    """Convert optional warm-start vectors into lme4 ``start`` list payload."""
    start_items = {}
    for name, value in (("theta", start_theta), ("fixef", start_beta)):
        if value is None:
            continue
        if np.iscomplexobj(value):
            raise ValueError(f"start {name} must be real-valued.")
        array = np.array(value, dtype=np.float64, copy=True).reshape(-1)
        if not np.isfinite(array).all():
            raise ValueError(f"start {name} must be finite.")
        start_items[name] = ro.FloatVector(array)
    return ro.ListVector(start_items) if start_items else None


def _fit_lme4_raw(
    formula: str,
    family: str,
    *,
    r_data: ro.DataFrame,
    r_weights: ro.FloatVector | None = None,
    r_offset: ro.FloatVector | None = None,
    control: ro.ListVector | None = None,
    start_theta: ArrayLike | None = None,
    start_beta: ArrayLike | None = None,
    n_agq: int | None = None,
    continuous_trials: ArrayLike | None = None,
) -> RS4:
    """Fit normalized options and converted R data; return the owned R fit."""
    if start_beta is not None and (family == "gaussian" or n_agq != 1):
        raise ValueError("start_beta is available only for non-Gaussian n_agq=1 fits.")
    lme4 = _get_lme4()
    start = _to_r_start(start_theta=start_theta, start_beta=start_beta)
    fit_kwargs = {"data": r_data}
    if control is not None:
        fit_kwargs["control"] = control
    if r_weights is not None:
        fit_kwargs["weights"] = r_weights
    if r_offset is not None:
        fit_kwargs["offset"] = r_offset
    if start is not None:
        fit_kwargs["start"] = start

    r_formula = Formula(formula)
    if family == "gaussian":
        return lme4.lmer(r_formula, REML=False, **fit_kwargs)
    stats = _get_stats()
    if continuous_trials is not None:
        r_family = _continuous_family()(family, ro.FloatVector(continuous_trials))
    elif family == "binomial":
        r_family = stats.binomial() if r_weights is None else _weighted_binomial()
    elif family == "poisson":
        r_family = stats.poisson()
    else:
        raise ValueError(f"Unsupported family: {family}")
    return lme4.glmer(r_formula, family=r_family, nAGQ=n_agq, **fit_kwargs)


@cache
def _binary_weight_risk():
    """Use the same likelihood condition at initialization and on imported fits."""
    return ro.r("""
    function(y, weights, n)
        any(weights > 0 & weights <= 0.5) &&
        all(n == 0 | n == 1) && all(y == 0 | y == 1)
    """)


@cache
def _weighted_binomial():
    """Build a binomial family that keeps small Bernoulli case weights in the likelihood.

    With only single trials, lme4 rounds the effective weight to a trial
    count. A weight in (0, 0.5] then drops out of the likelihood but still
    enters the mode solve. Two identical trials at half the weight give the
    exact same Bernoulli log likelihood and force explicit trial counts.
    Only the likelihood's internal n changes. The effective weights, original
    model frame and hence Nudge's trial counts stay unchanged.
    """
    return ro.r("""
    function(at_risk) function() {
        fam <- stats::binomial()
        fam$initialize <- substitute({
            initialize
            if (at_risk(y, weights, n)) n <- 2 * n
        }, list(initialize = fam$initialize, at_risk = at_risk))
        fam
    }
    """)(_binary_weight_risk())


@cache
def _continuous_family():
    """Extend the count likelihood for fractional response checks.

    A distinct name routes glmer through the family AIC instead of its compiled
    integer densities. Binomial vector weights already include the fixed trials.
    """
    return ro.r("""
    function(name, trials) {
        if (name == "poisson") {
            fam <- stats::poisson()
            fam$aic <- function(y, n, mu, wt, dev)
                -2 * sum(wt * (y * log(mu) - mu - lgamma(y + 1)))
        } else {
            fam <- stats::binomial()
            fam$aic <- function(y, n, mu, wt, dev) {
                s <- trials * y
                f <- trials - s
                ll <- lgamma(trials + 1) - lgamma(s + 1) - lgamma(f + 1) +
                      s * log(mu) + f * log1p(-mu)
                -2 * sum(wt * ll / ifelse(trials > 0, trials, 1))
            }
        }
        fam$family <- paste0(name, "_continuous")
        fam
    }
    """)
