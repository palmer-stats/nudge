"""Fit or import lme4 models and assemble complete bundles."""

from __future__ import annotations

from dataclasses import replace
from typing import cast
import os
import warnings

from numpy.typing import ArrayLike
from rpy2.robjects.methods import RS4
import pandas as pd
import rpy2.robjects as ro

from nudge.constants import (
    LME4_DEFAULT_OPTIMIZER,
    LME4_MAX_EVALUATIONS,
    LME4_NLOPT_OBJECTIVE_TOLERANCE,
    LME4_NLOPT_PARAMETER_TOLERANCE,
    LME4_PWRSS_TOLERANCE,
    LME4_TRUST_REGION_TOLERANCE,
)
from nudge.fitted.family import GLMMFamily, _normalize_fit_options, _normalize_mode, _validate_n_agq
from nudge.lme4 import calls
from nudge.lme4.calls import _get_lme4, _get_stats, _to_r_data, _to_r_weights
from nudge.lme4.extraction import _build_design_from_fit, _dataframe_from_model_frame, _extract_fit_result
from nudge.lme4.factors import _export_fitted_factor
from nudge.lme4.results import Lme4ModelBundle
import nudge.runtime as nudge_runtime


def make_fit_control(
    *,
    family: str,
    strict: bool,
    optimizer: str = LME4_DEFAULT_OPTIMIZER,
    max_evaluations: int = LME4_MAX_EVALUATIONS,
    parameter_tolerance: float = LME4_NLOPT_PARAMETER_TOLERANCE,
    objective_tolerance: float = LME4_NLOPT_OBJECTIVE_TOLERANCE,
    trust_region_tolerance: float = LME4_TRUST_REGION_TOLERANCE,
    pwrss_tolerance: float = LME4_PWRSS_TOLERANCE,
) -> ro.ListVector | None:
    """Return an lme4 control object, or None when strict is disabled."""
    if not strict:
        return None
    family_name = GLMMFamily(family).name
    lme4 = _get_lme4()
    optimizer_name = str(optimizer)
    if optimizer_name == "nloptwrap":
        opt_ctrl = ro.ListVector(
            {"maxeval": max_evaluations,
             "xtol_abs": parameter_tolerance,
             "ftol_abs": objective_tolerance}
        )
    else:
        opt_ctrl = ro.ListVector({"maxfun": max_evaluations,
                                 "rhoend": trust_region_tolerance})
    if family_name == "gaussian":
        return lme4.lmerControl(optimizer=optimizer_name, optCtrl=opt_ctrl)
    return lme4.glmerControl(optimizer=optimizer_name, optCtrl=opt_ctrl,
                           tolPwrss=pwrss_tolerance)


def _bundle_from_owned_fit(fit: RS4, *, formula: str, family: GLMMFamily) -> Lme4ModelBundle:
    """Extract one design, parameter summary and factor from the same fit."""
    model_frame = _get_stats().model_frame(fit)
    design = _build_design_from_fit(fit, model_frame, family)
    result = _extract_fit_result(fit, family=family.name)
    return Lme4ModelBundle(
        formula=formula,
        family=family,
        mode="ML",
        model_frame=_dataframe_from_model_frame(model_frame),
        design=design,
        fit=replace(result, state=_export_fitted_factor(fit, result.state)),
    )


def _bundle_from_imported_fit(fit: RS4) -> Lme4ModelBundle:
    """Validate imported metadata and extract from an owned merMod."""
    stats = _get_stats()
    family_obj = stats.family(fit)
    family = GLMMFamily(str(family_obj.rx2("family")[0]))
    link = str(family_obj.rx2("link")[0])
    if link != family.link:
        raise ValueError(
            f"Unsupported {family.name} link {link!r}; expected {family.link!r}."
        )
    if family.name == "gaussian" and bool(_get_lme4().isREML(fit)[0]):
        raise ValueError("Gaussian REML fits are unsupported; fit the model with REML=FALSE.")
    if family.name == "binomial":
        # The fitted response retains lme4's internal counts, including the
        # explicit counts used by Nudge for small binary case weights.
        response = fit.slots["resp"]
        field = ro.r["$"]
        at_risk = calls._binary_weight_risk()
        if at_risk(field(response, "y"), field(response, "weights"), field(response, "n"))[0]:
            warnings.warn(
                "Imported binomial fit has a positive case weight at or below 0.5. "
                "lme4 may have omitted that row from the likelihood despite convergence. "
                "Estimates are unchanged. For reliable sensitivities, refit from the "
                "original formula, data and weights with Nudge.",
                stacklevel=3,
            )
    formula = " ".join(str(part) for part in ro.r["deparse"](stats.formula(fit)))
    return _bundle_from_owned_fit(fit, formula=formula, family=family)


def fit_bundle(
    formula: str | None = None,
    data: pd.DataFrame | None = None,
    family: str | None = None,
    *,
    fit: RS4 | None = None,
    rds_path: str | os.PathLike[str] | None = None,
    mode: str | None = None,
    control: ro.ListVector | None = None,
    weights: ArrayLike | None = None,
    start_theta: ArrayLike | None = None,
    start_beta: ArrayLike | None = None,
    n_agq: int | None = None,
) -> Lme4ModelBundle:
    """Fit formula/data/family or import one live fit/RDS without refitting.

    Supports Gaussian ML and binomial logit/Poisson log with nAGQ=0 or 1.
    Caller-owned fits are cloned once; explicit mode/n_agq must match. Weights,
    control and optimizer starts apply only to new fits.
    """
    nudge_runtime.configure()
    if fit is not None and rds_path is not None:
        raise ValueError("fit and rds_path are mutually exclusive.")
    if fit is not None or rds_path is not None:
        source_args = [name for name, value in (
            ("formula", formula), ("data", data), ("family", family),
        ) if value is not None]
        if source_args:
            supplied = ", ".join(source_args)
            raise ValueError(f"{supplied} cannot be supplied with fit or rds_path.")
        refit_args = [name for name, value in (
            ("control", control), ("weights", weights),
            ("start_theta", start_theta), ("start_beta", start_beta),
        ) if value is not None]
        if refit_args:
            supplied = ", ".join(refit_args)
            verb = "is" if len(refit_args) == 1 else "are"
            raise ValueError(f"{supplied} {verb} only valid when fitting from formula/data.")
        _normalize_mode(mode)
        n_agq = _validate_n_agq(n_agq)
        source = fit if fit is not None else ro.r["readRDS"](os.fspath(cast(str | os.PathLike[str], rds_path)))
        try:
            valid = bool(ro.r["inherits"](source, "merMod")[0])
        except (NotImplementedError, TypeError, ValueError):
            valid = False
        if not valid:
            raise TypeError("fit must be an lme4 merMod object.")
        if fit is not None:
            # Accessors can materialize lazy predictor bindings on a borrowed fit.
            source = ro.r["unserialize"](ro.r["serialize"](source, ro.NULL))
        bundle = _bundle_from_imported_fit(source)
        if n_agq is not None and n_agq != bundle.fit.n_agq:
            raise ValueError(
                f"n_agq={n_agq!r} does not match imported fit nAGQ={bundle.fit.n_agq!r}."
            )
        return bundle

    if formula is None or data is None or family is None:
        raise ValueError(
            "formula, data, and family are required unless fit or rds_path is supplied."
        )
    family_spec, _, n_agq_value = _normalize_fit_options(family, mode, n_agq)
    r_data = _to_r_data(data)
    r_weights = _to_r_weights(weights, n_obs=len(data))
    fitted = calls._fit_lme4_raw(
        formula,
        family_spec.name,
        r_data=r_data,
        r_weights=r_weights,
        control=control,
        start_theta=start_theta,
        start_beta=start_beta,
        n_agq=n_agq_value,
    )
    return _bundle_from_owned_fit(fitted, formula=formula, family=family_spec)
