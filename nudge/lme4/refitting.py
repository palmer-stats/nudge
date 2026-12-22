"""Repeated weighted fits with shared R data and parameter-only extraction."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, cast

from rpy2.robjects import Formula
from numpy.typing import ArrayLike
import numpy as np
import pandas as pd
import rpy2.robjects as ro

from nudge.api.changes import Change
from nudge.api.validation import require_model_owner
from nudge.fitted.family import GLMMFamily, NormalizedResponse, _normalize_fit_options, normalize_response
from nudge.lme4 import calls
from nudge.lme4.calls import _to_r_data, _to_r_weights
from nudge.lme4.extraction import _extract_fit_result, _extract_response_from_model_frame
from nudge.lme4.results import Lme4FitResult, Lme4ModelBundle

if TYPE_CHECKING:
    from nudge.api.model import SensitivityModel

_DEFAULT = object()


@cache
def _response_frame():
    """Replace only the LHS in a private R frame, keeping the fitted design fixed."""
    return ro.r("""
    function(formula, data, y, trials, continuous) {
        f <- stats::as.formula(formula)
        lhs <- f[[2L]]
        pair <- is.call(lhs) && identical(lhs[[1L]], quote(cbind)) && length(lhs) == 3L
        numeric_column <- function(x) {
            if (!is.name(x)) return(FALSE)
            column <- data[[as.character(x)]]
            is.numeric(column) && is.null(dim(column))
        }
        if (pair) {
            s <- lhs[[2L]]
            other <- lhs[[3L]]
            if (is.call(other) && identical(other[[1L]], quote(`-`)) &&
                length(other) == 3L && identical(other[[3L]], s))
                other <- other[[2L]]
            if (!numeric_column(s) || !numeric_column(other))
                return("Use numeric count columns or cbind(successes, trials - successes).")
        } else if (!numeric_column(lhs)) {
            return("Cannot refit factor or transformed responses. Use a numeric response column.")
        }
        if ("." %in% all.names(f[[3L]]))
            return("Expand '.' into explicit predictors before refitting changed responses.")
        # R drops a response term on the RHS. Renaming the LHS would restore it.
        if (deparse1(lhs, backtick=TRUE) %in% attr(stats::terms(reformulas::nobars(f)), "term.labels"))
            return("Remove the response as a predictor before refitting changed responses.")
        name <- utils::tail(make.unique(c(names(data), ".nudge_response")), 1L)
        if (pair && !continuous) {
            successes <- round(y * trials)
            y <- cbind(successes, trials - successes)
        }
        data[[name]] <- y
        f[[2L]] <- as.name(name)
        list(paste(deparse(f), collapse = " "), data)
    }
    """)


def _fractional_counts(y: np.ndarray, response: NormalizedResponse) -> bool:
    """Recognize integer endpoints and integer increments without rounding away small edits."""
    trials = np.asarray(response.trials)
    if np.any(trials != np.rint(trials)):
        return True
    m = np.where(trials > 0, trials, 1.)
    baseline = np.asarray(response.y)
    start, end = np.rint(baseline * m), np.rint(y * m)
    # s/m + ds/m and (s + ds)/m can round differently.
    integer_edit = (baseline == start / m) & (y == baseline + (end - start) / m)
    return bool(np.any((y != end / m) & ~integer_edit))


def _validate_refit_data(
    bundle: Lme4ModelBundle, data: ro.DataFrame, control: ro.ListVector | None,
) -> np.ndarray | None:
    """Check lme4's formula inputs in fitted order and return the formula offset."""
    lme4, stats = calls._get_lme4(), calls._get_stats()
    options = {"data": data, "na.action": stats.na_fail}
    if control is not None:
        options["control"] = control
    formula = Formula(bundle.formula)
    if bundle.family.name == "gaussian":
        parts = lme4.lFormula(formula, REML=False, **options)
    else:
        family = stats.binomial() if bundle.family.name == "binomial" else stats.poisson()
        parts = lme4.glFormula(formula, family=family, **options)

    design = bundle.design
    raw, _, offset = _extract_response_from_model_frame(parts.rx2("fr"))
    response = normalize_response(raw, bundle.family, n_obs=design.n_obs, weights=np.asarray(design.weights))
    if not np.array_equal(response.trials, design.response.trials):
        raise ValueError("Source trial counts differ from the fitted rows.")
    if not np.array_equal(response.y, design.response.y):
        raise ValueError("Source response differs from the fitted rows. Check the values and row order.")

    terms = parts.rx2("reTrms")
    groups = terms.rx2("flist")
    levels = dict(design.labels.group_levels) if design.labels is not None else {}
    if set(groups.names) != set(design.grouping_factors):
        raise ValueError("Source grouping factors differ from the fitted model.")
    for name, codes in design.grouping_factors.items():
        group = groups.rx2(name)
        if levels.get(name) is not None and tuple(ro.r["levels"](group)) != levels[name]:
            raise ValueError(f"Source group {name!r} has different levels or level order.")
        if not np.array_equal(np.asarray(group) - 1, codes):
            raise ValueError(f"Source group {name!r} differs from the fitted row order.")

    if not np.array_equal(parts.rx2("X"), design.X):
        raise ValueError("Source fixed-effect design differs from the fitted rows.")
    # Compare random slopes and interactions without materializing a dense Z.
    zt = terms.rx2("Zt")
    if not (np.array_equal(zt.slots["p"], design.Zt.indptr)
            and np.array_equal(zt.slots["i"], design.Zt.indices)
            and np.array_equal(zt.slots["x"], design.Zt.data)):
        raise ValueError("Source random-effect design differs from the fitted rows.")
    return offset


class WeightedRefitter:
    """Retain immutable input data while each fit gets its own weights/start."""

    def __init__(
        self,
        *,
        formula: str,
        family: GLMMFamily | str,
        mode: str | None,
        data: pd.DataFrame,
        n_agq: int | None = None,
        control: ro.ListVector | None = None,
    ) -> None:
        family, mode, n_agq = _normalize_fit_options(family, mode, n_agq)
        self.formula = formula
        self.family = family.name
        self.mode = mode
        self.n_agq = n_agq
        self.control = control
        self.r_data = _to_r_data(data)
        self.n_obs = len(data)
        self._model: SensitivityModel | Lme4ModelBundle | None = None
        self._starts: tuple[ArrayLike | None, ArrayLike | None] = (None, None)
        self._formula_offset = np.zeros(self.n_obs)

    @classmethod
    def from_model(
        cls, model: SensitivityModel | Lme4ModelBundle, *, data: pd.DataFrame,
        control: ro.ListVector | None = None,
    ) -> WeightedRefitter:
        """Reuse model options and original starts with source data in fitted-row order.

        A fit_bundle() result supports raw weights without sensitivity preparation.
        A prepared model additionally supports changes owned by that model.
        Setup verifies the response, predictors and group coordinates in fitted
        order and recovers formula offsets without fitting a new model.
        """
        from nudge.api.model import SensitivityModel
        bundle = model.bundle if isinstance(model, SensitivityModel) else model
        if not isinstance(bundle, Lme4ModelBundle):
            raise TypeError("model must come from prepare_sensitivity_model() or fit_bundle().")
        if len(data) != bundle.design.n_obs:
            raise ValueError("data must contain the fitted rows in their original order.")
        fit = bundle.fit
        result = cls(formula=bundle.formula, family=bundle.family,
                     mode=bundle.mode, data=data, n_agq=fit.n_agq, control=control)
        result._model = model
        result._starts = (fit.theta, fit.beta if fit.n_agq == 1 else None)
        formula_offset = _validate_refit_data(bundle, result.r_data, control)
        if formula_offset is not None:
            result._formula_offset = formula_offset
        return result

    def fit(
        self,
        weights: ArrayLike | Change,
        start_theta: ArrayLike | None | object = _DEFAULT,
        start_beta: ArrayLike | None | object = _DEFAULT,
        *,
        control: ro.ListVector | None | object = _DEFAULT,
    ) -> Lme4FitResult:
        """Refit raw weights, or a same-model Change after from_model().

        Omitted starts/control use captured defaults; explicit None omits them.
        Each fit starts independently. start_beta requires non-Gaussian nAGQ=1.
        """
        if weights is None:
            raise ValueError("weights are required for each refit.")
        formula, r_data = self.formula, self.r_data
        continuous_trials = None
        if not isinstance(weights, Change):
            raw_weights = weights
            offset = 0. if self._model is None else np.asarray(self._model.design.offset)
        else:
            if self._model is None or isinstance(self._model, Lme4ModelBundle):
                raise ValueError("Use WeightedRefitter.from_model() with a prepared model to fit a Change.")
            require_model_owner(self._model, weights, Change)
            values = weights.input_values()
            raw_weights, offset = np.asarray(values.weights), np.asarray(values.offsets)
            if weights.changes_response:
                response = self._model.design.response
                trials = np.asarray(response.trials)
                y = np.asarray(values.responses)
                if self.family != "gaussian" and _fractional_counts(y, response):
                    continuous_trials = trials
                    raw_weights = raw_weights * np.asarray(response.weight_scale)
                result = _response_frame()(formula, r_data, ro.FloatVector(y),
                                           ro.FloatVector(trials), continuous_trials is not None)
                if isinstance(result, ro.StrVector):
                    raise ValueError(str(result[0]))
                formula, r_data = str(result[0][0]), result[1]
        # lme4 adds the formula offset; pass only the remaining external offset.
        offset = offset - self._formula_offset
        r_weights = _to_r_weights(raw_weights, n_obs=self.n_obs)
        fit = calls._fit_lme4_raw(
            formula,
            self.family,
            r_data=r_data,
            continuous_trials=continuous_trials,
            r_weights=r_weights,
            r_offset=ro.FloatVector(offset) if np.any(offset) else None,
            control=self.control if control is _DEFAULT else control,
            start_theta=self._starts[0] if start_theta is _DEFAULT else cast(ArrayLike | None, start_theta),
            start_beta=self._starts[1] if start_beta is _DEFAULT else cast(ArrayLike | None, start_beta),
            n_agq=self.n_agq,
        )
        return _extract_fit_result(fit, family=self.family)
