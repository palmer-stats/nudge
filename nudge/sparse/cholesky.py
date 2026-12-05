"""Owned sparse LL factor exported from R Matrix, with SciPy triangular solves."""

from __future__ import annotations

from dataclasses import dataclass, field

from numpy.typing import ArrayLike, NDArray
from scipy.sparse.linalg import spsolve_triangular
import numpy as np
import scipy.sparse as sp


@dataclass(frozen=True, eq=False)
class SparseFactor:
    """Factor of ``H[perm, perm] = L @ L.T`` independent of an R fit's lifetime.

    Each buffer is an owning, read-only copy.
    """

    L: sp.csc_matrix = field(repr=False)
    perm: NDArray[np.int64] = field(repr=False)
    inverse_perm: NDArray[np.int64] = field(init=False, repr=False)
    logdet: float = field(init=False)
    _diagonal_scale: NDArray[np.float64] | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not sp.issparse(self.L) or self.L.ndim != 2:
            raise TypeError("L must be a sparse matrix.")
        if self.L.dtype.kind == "c":
            raise ValueError("L must be real-valued.")
        lower = sp.csc_matrix(self.L, dtype=np.float64, copy=True)
        lower.check_format(full_check=True)
        if lower.shape[0] != lower.shape[1] or lower.shape[0] == 0:
            raise ValueError("L must be a nonempty square matrix.")
        lower.sum_duplicates()
        lower.sort_indices()
        if not np.isfinite(lower.data).all():
            raise ValueError("L contains non-finite entries.")
        # Supernodal exports can explicitly store zeros above the diagonal.
        lower.eliminate_zeros()
        if sp.triu(lower, k=1).nnz:
            raise ValueError("L must be lower triangular.")
        diagonal = lower.diagonal()
        if np.any(diagonal <= 0.0):
            raise ValueError("L must have a positive diagonal.")
        perm = np.asarray(self.perm)
        q = lower.shape[0]
        if perm.shape != (q,) or not np.issubdtype(perm.dtype, np.integer):
            raise ValueError("perm must be a one-dimensional integer permutation.")
        if np.any(perm < 0) or np.any(perm >= q):
            raise ValueError("perm must contain every factor coordinate exactly once.")
        perm = np.array(perm, dtype=np.int64, copy=True)
        inverse = np.full(q, -1, dtype=np.int64)
        inverse[perm] = np.arange(q, dtype=np.int64)
        if np.any(inverse < 0):
            raise ValueError("perm must contain every factor coordinate exactly once.")
        # Keep native factor/permutation indexing at int64 even for small q.
        lower.indices = np.array(lower.indices, dtype=np.int64, copy=True)
        lower.indptr = np.array(lower.indptr, dtype=np.int64, copy=True)
        lower.data = np.array(lower.data, dtype=np.float64, copy=True)
        for array in (lower.data, lower.indices, lower.indptr):
            array.flags.writeable = False
        perm.flags.writeable = inverse.flags.writeable = False
        scale = 1.0 / diagonal[inverse] if lower.nnz == q else None
        if scale is not None:
            scale.flags.writeable = False
        object.__setattr__(self, "L", lower)
        object.__setattr__(self, "perm", perm)
        object.__setattr__(self, "inverse_perm", inverse)
        object.__setattr__(self, "logdet", float(2.0 * np.log(diagonal).sum()))
        object.__setattr__(self, "_diagonal_scale", scale)

    def diagonal(self) -> NDArray[np.float64]:
        """Return the diagonal of H in its original coordinate order."""
        permuted = np.asarray(self.L.multiply(self.L).sum(axis=1)).ravel()
        return permuted[self.inverse_perm]

    def solve(self, rhs: ArrayLike) -> NDArray[np.float64]:
        """Solve H x = rhs for a vector or columns, without mutating inputs."""
        if np.iscomplexobj(rhs):
            raise ValueError("rhs must be real-valued.")
        rhs_arr = np.asarray(rhs, dtype=np.float64)
        if rhs_arr.ndim not in (1, 2) or rhs_arr.shape[0] != self.L.shape[0]:
            raise ValueError("rhs must be a vector or matrix with the factor's leading dimension.")
        if not np.isfinite(rhs_arr).all():
            raise ValueError("rhs contains non-finite entries.")
        if rhs_arr.ndim == 2 and rhs_arr.shape[1] == 0:
            return np.array(rhs_arr, copy=True)
        if self._diagonal_scale is not None:
            scale = self._diagonal_scale if rhs_arr.ndim == 1 else self._diagonal_scale[:, None]
            return (rhs_arr * scale) * scale
        y = spsolve_triangular(self.L, rhs_arr[self.perm], lower=True)
        x = spsolve_triangular(self.L.T, y, lower=False)
        return x[self.inverse_perm]
