"""Copy fitted designs, responses and model-frame metadata from an owned R fit."""

from __future__ import annotations

from typing import cast

from rpy2.rinterface_lib.sexp import NULLType
from rpy2.robjects import default_converter, pandas2ri
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.methods import RS4
from rpy2.robjects.vectors import Vector
import numpy as np
import pandas as pd
import rpy2.robjects as ro

from nudge.fitted.design import FittedDesign
from nudge.fitted.state import FittedState
from nudge.fitted.family import GLMMFamily, normalize_response
from nudge.fitted.metadata import RandomTerm, _DesignMetadata
from nudge.lme4.calls import _get_lme4, _get_stats
from nudge.lme4.results import Lme4FitResult
from nudge.sparse.csc import CSCMatrix


def _r_matrix_to_csc(r_matrix: RS4) -> CSCMatrix:
    """Convert an R sparse matrix (dgCMatrix-like) into project CSC buffers."""
    slots = r_matrix.slots
    dims = slots["Dim"]
    return CSCMatrix(
        n_rows=int(dims[0]),
        n_cols=int(dims[1]),
        indptr=slots["p"], indices=slots["i"], data=slots["x"],
    )


def _r_model_frame_column_to_series(column: Vector) -> pd.Series:
    """Convert one R model-frame column to a pandas Series."""
    dim = ro.r["dim"](column)
    if not isinstance(dim, NULLType):
        values = np.asarray(column)
        if values.ndim > 1:
            return pd.Series([tuple(row) for row in values], dtype=object)

    with localconverter(default_converter + pandas2ri.converter):
        values = ro.conversion.get_conversion().rpy2py(column)
    return pd.Series(values).reset_index(drop=True)


def _dataframe_from_model_frame(model_frame: ro.DataFrame) -> pd.DataFrame:
    """Return the model frame stored on the fitted lme4 model as pandas data."""
    columns = {
        str(name): _r_model_frame_column_to_series(model_frame.rx2(name))
        for name in list(model_frame.colnames)
    }
    return pd.DataFrame(columns)


def _copy_model_offset(model_frame: ro.DataFrame) -> np.ndarray | None:
    """Own the offset before R can recycle the temporary model.offset() vector."""
    offset = _get_stats().model_offset(model_frame)
    if isinstance(offset, NULLType):
        return None
    return np.array(offset, dtype=np.float64, copy=True)


def _extract_response_from_model_frame(
    model_frame: ro.DataFrame,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Extract response/weights/offset payloads from an lme4 model frame."""
    frame_colnames = list(model_frame.colnames)
    weights = np.asarray(model_frame.rx2("(weights)")) if "(weights)" in frame_colnames else None
    offset = _copy_model_offset(model_frame)
    response_r = _get_stats().model_response(model_frame)
    response_np = np.asarray(response_r)
    if isinstance(response_r, ro.FactorVector):
        # R's binomial initialization treats the first factor level as failure.
        response_np = response_np != 1
    return response_np, weights, offset



def _extract_display_labels(
    fit: RS4,
    X_r: ro.Matrix,
    flist: ro.ListVector,
    model_frame: ro.DataFrame,
) -> _DesignMetadata:
    """Copy display metadata only; preserve R order and explicit missing names."""
    def strings(value: ro.StrVector | NULLType) -> tuple[str | None, ...] | None:
        if isinstance(value, NULLType):
            return None
        missing = np.asarray(ro.r["is.na"](value), dtype=np.bool_)
        return tuple(None if absent else str(text)
                     for text, absent in zip(value, missing, strict=True))

    lme4 = _get_lme4()
    groups = tuple((str(name), strings(ro.r["levels"](flist.rx2(name))))
                   for name in flist.names)
    names = lme4.getME(fit, "cnms")
    assignments = ro.r["attr"](flist, "assign")
    pointers = lme4.getME(fit, "Gp")
    # Decode the imported layout once; the design validates coordinate coverage.
    terms = []
    for block, term in enumerate(names):
        group, levels = groups[int(assignments[block]) - 1]
        term_names = cast(tuple[str | None, ...], strings(term))
        if levels is None:
            count = (int(pointers[block + 1]) - int(pointers[block])) // len(term_names)
            levels = (None,) * count
        terms.append(RandomTerm(
            block=block, group=group, start=int(pointers[block]),
            names=term_names, levels=levels,
        ))
    return _DesignMetadata(
        row_names=strings(ro.r["rownames"](model_frame)),
        fixed_names=strings(ro.r["colnames"](X_r)),
        theta_names=strings(ro.r["names"](lme4.getME(fit, "theta"))),
        group_levels=groups,
        random_terms=tuple(terms),
    )


def _build_design_from_fit(fit: RS4, model_frame: ro.DataFrame, family: GLMMFamily) -> FittedDesign:
    """Extract arrays; the validated design owns copies of the R buffers."""
    lme4 = _get_lme4()
    X_r = lme4.getME(fit, "X")
    Zt = _r_matrix_to_csc(lme4.getME(fit, "Zt"))
    Lambdat = _r_matrix_to_csc(lme4.getME(fit, "Lambdat"))
    Lind = np.asarray(lme4.getME(fit, "Lind"), dtype=np.int64) - 1
    flist = lme4.getME(fit, "flist")
    # R factor codes are one-based.
    grouping = {str(name): np.asarray(flist.rx2(name), dtype=np.int64) - 1
                for name in flist.names}
    response, weights, offset = _extract_response_from_model_frame(model_frame)
    n = np.shape(X_r)[0]
    normalized = normalize_response(response, family, n_obs=n, weights=weights)
    return FittedDesign(
        X=X_r,
        Zt=Zt,
        Lambdat=Lambdat,
        Lind=Lind,
        grouping_factors=grouping,
        response=normalized,
        weights=np.ones(n) if weights is None else weights,
        offset=np.zeros(n) if offset is None else offset,
        labels=_extract_display_labels(fit, X_r, flist, model_frame),
    )


def _extract_optinfo(fit: RS4) -> tuple[bool, str | None, str | None, int | None, int | None]:
    """Retain optimizer status and messages, including unknown metadata."""
    optimizer = None
    optinfo = fit.slots["optinfo"] if "optinfo" in fit.slots.keys() else ro.NULL
    if isinstance(optinfo, NULLType):
        return False, None, "Convergence metadata unavailable.", None, None

    def _names(obj: Vector) -> list[str]:
        names = obj.names
        return [] if isinstance(names, NULLType) else [str(name) for name in names]

    optinfo_names = _names(optinfo)
    if "optimizer" in optinfo_names:
        optimizer_obj = optinfo.rx2("optimizer")
        if not isinstance(optimizer_obj, NULLType) and len(optimizer_obj) >= 1:
            optimizer = str(optimizer_obj[0])

    conv = optinfo.rx2("conv") if "conv" in optinfo_names else ro.NULL
    conv_names = [] if isinstance(conv, NULLType) else _names(conv)
    opt = conv.rx2("opt") if "opt" in conv_names else ro.NULL
    opt_names = [] if isinstance(opt, NULLType) else _names(opt)
    code = None
    if not isinstance(opt, NULLType) and len(opt):
        code = int(opt.rx2("code")[0]) if "code" in opt_names else int(opt[0])

    messages: list[str] = []
    if "message" in opt_names:
        messages.extend(str(value) for value in opt.rx2("message"))
    if "message" in optinfo_names:
        message_obj = optinfo.rx2("message")
        if not isinstance(message_obj, NULLType):
            messages.extend(str(value) for value in message_obj)

    lme4_messages: list[str] = []
    if "lme4" in conv_names:
        lme4_conv = conv.rx2("lme4")
        if not isinstance(lme4_conv, NULLType) and "messages" in _names(lme4_conv):
            message_obj = lme4_conv.rx2("messages")
            if not isinstance(message_obj, NULLType):
                lme4_messages = [str(value) for value in message_obj]
                messages.extend(lme4_messages)

    message = "; ".join(dict.fromkeys(messages)) or None
    convergence_messages = [
        value
        for value in lme4_messages
        if "boundary (singular) fit" not in value.lower()
    ]
    message_count = None if isinstance(conv, NULLType) else len(convergence_messages)
    return code == 0 and not convergence_messages, optimizer, message, code, message_count


def _n_agq_from_fit(fit: RS4, family: str) -> int | None:
    """Return lme4's recorded quadrature setting for a fitted GLMM."""
    if family == "gaussian":
        return None
    dims = fit.slots["devcomp"].rx2("dims")
    return int(dims.rx2("nAGQ")[0])


def _extract_fit_result(fit: RS4, *, family: str) -> Lme4FitResult:
    """Convert lme4 fit output into immutable Python summary arrays."""
    lme4 = _get_lme4()
    theta = lme4.getME(fit, "theta")
    beta = lme4.getME(fit, "beta")
    u = lme4.getME(fit, "u")
    if isinstance(u, NULLType):
        raise ValueError("Imported fit requires spherical modes (u).")
    deviance = float(_get_stats().deviance(fit)[0])
    converged, optimizer, message, code, message_count = _extract_optinfo(fit)
    return Lme4FitResult(
        state=FittedState(theta=theta, beta=beta, u=u),
        deviance=deviance,
        converged=converged,
        optimizer=optimizer,
        message=message,
        n_agq=_n_agq_from_fit(fit, family),
        optimizer_code=code,
        convergence_message_count=message_count,
    )
