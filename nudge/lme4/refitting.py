"""Repeated weighted fits with shared R data and parameter-only extraction."""

from __future__ import annotations

from typing import TYPE_CHECKING
from rpy2.robjects import Formula
from numpy.typing import ArrayLike
import numpy as np
import pandas as pd
import rpy2.robjects as ro

from nudge.api.changes import Change
from nudge.api.validation import require_model_owner
from nudge.fitted.family import GLMMFamily, _normalize_fit_options
from nudge.lme4 import calls
from nudge.lme4.calls import _to_r_data, _to_r_weights
from nudge.lme4.extraction import _extract_fit_result
from nudge.lme4.results import Lme4FitResult, Lme4ModelBundle

if TYPE_CHECKING:
    from nudge.api.model import SensitivityModel

_DEFAULT = object()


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
        The caller preserves formula inputs and random-effect level identities.
        Factory setup evaluates formula offsets, without fitting a new model.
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
        stats = calls._get_stats()
        frame = stats.model_frame(ro.r("lme4::subbars")(Formula(result.formula)),
                                  data=result.r_data, **{"na.action": stats.na_fail})
        formula_offset = stats.model_offset(frame)
        if formula_offset is not ro.NULL:
            result._formula_offset = np.asarray(formula_offset)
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
        offset = 0. if self._model is None else np.asarray(self._model.design.offset)
        if isinstance(weights, Change):
            if self._model is None or isinstance(self._model, Lme4ModelBundle):
                raise ValueError("Use WeightedRefitter.from_model() with a prepared model to fit a Change.")
            require_model_owner(self._model, weights, Change)
            weights, offset = weights.inputs()
        # lme4 adds the formula offset; pass only the remaining external offset.
        offset = offset - self._formula_offset
        r_weights = _to_r_weights(weights, n_obs=self.n_obs)
        fit = calls._fit_lme4_raw(
            self.formula,
            self.family,
            r_data=self.r_data,
            r_weights=r_weights,
            r_offset=ro.FloatVector(offset) if np.any(offset) else None,
            control=self.control if control is _DEFAULT else control,
            start_theta=self._starts[0] if start_theta is _DEFAULT else start_theta,
            start_beta=self._starts[1] if start_beta is _DEFAULT else start_beta,
            n_agq=self.n_agq,
        )
        return _extract_fit_result(fit, family=self.family)
