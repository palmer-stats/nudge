"""Export and factor owned sparse LL matrices through R Matrix."""

from __future__ import annotations

from rpy2.robjects.methods import RS4
import numpy as np
import rpy2.robjects as ro
import scipy.sparse as sp

from nudge.fitted.state import FittedState
from nudge.lme4.calls import _get_lme4, _get_matrix
from nudge.sparse.cholesky import SparseFactor


def _export_matrix_factor(r_factor: RS4) -> SparseFactor:
    """Normalize any Matrix Cholesky storage to explicit permuted LL."""
    expanded = _get_matrix().expand2(r_factor, LDL=False)
    r_lower = ro.r["as"](ro.r["as"](expanded.rx2("L"), "generalMatrix"), "CsparseMatrix")
    slots = r_lower.slots
    shape = tuple(int(x) for x in slots["Dim"])
    lower = sp.csc_matrix((
        np.asarray(slots["x"]), np.asarray(slots["i"]), np.asarray(slots["p"]),
    ), shape=shape)
    coordinates = ro.r["seq_len"](shape[0])
    permuted = ro.r["%*%"](expanded.rx2("P1"), coordinates)
    perm = np.asarray(ro.r["as.integer"](permuted), dtype=np.int64) - 1
    return SparseFactor(lower, perm)


def _export_fitted_factor(fit: RS4, state: FittedState) -> FittedState:
    """Refresh the owned fit and attach its LL factor to copied parameters."""
    sqrt_weights = ro.r["$"](fit.slots["resp"], "sqrtXwt")
    ro.r["$"](fit.slots["pp"], "updateXwts")(sqrt_weights)
    return state.with_factor(
        _export_matrix_factor(_get_lme4().getME(fit, "L")),
        np.asarray(sqrt_weights).reshape(-1) ** 2,
    )


def _factor_fixed_matrix(matrix: sp.csc_matrix) -> SparseFactor:
    """Factor a complete manual bundle's fixed H in R Matrix, without fitting."""
    matrix = sp.csc_matrix(matrix, dtype=np.float64)
    matrix_package = _get_matrix()
    r_matrix = matrix_package.sparseMatrix(
        i=ro.IntVector(matrix.indices), p=ro.IntVector(matrix.indptr),
        x=ro.FloatVector(matrix.data), dims=ro.IntVector(matrix.shape), index1=False,
    )
    symmetric = matrix_package.forceSymmetric(r_matrix, uplo="L")
    return _export_matrix_factor(matrix_package.Cholesky(symmetric, LDL=False))
