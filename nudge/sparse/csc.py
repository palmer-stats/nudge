"""Validated, fixed CSC storage and JAX vector/matrix multiplication."""

from __future__ import annotations

from dataclasses import dataclass, field

from jax import Array
from numpy.typing import ArrayLike
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

from nudge.runtime import configure
from nudge.validation import _int32_vector


@dataclass(frozen=True, eq=False)
class CSCMatrix:
    """A fixed sparse design; only numeric multiply inputs are differentiated."""

    n_rows: int
    n_cols: int
    indptr: Array
    indices: Array
    data: Array
    col_ids: Array = field(init=False, repr=False)
    max_column_nnz: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        configure()
        limit = np.iinfo(np.int32).max
        for dimension in (self.n_rows, self.n_cols):
            if (isinstance(dimension, (bool, np.bool_))
                or not isinstance(dimension, (int, np.integer))
                or not 0 <= dimension <= limit):
                raise ValueError("CSCMatrix dimensions must be nonnegative int32 integers.")
        indptr = _int32_vector(self.indptr, "indptr")
        indices = _int32_vector(self.indices, "indices")
        if np.iscomplexobj(self.data):
            raise ValueError("CSCMatrix data must be real-valued.")
        data = np.asarray(self.data, dtype=np.float64)
        if data.ndim != 1 or not np.isfinite(data).all():
            raise ValueError("CSCMatrix data must be a finite one-dimensional array.")
        if indptr.size != self.n_cols + 1 or indptr[0] != 0:
            raise ValueError("indptr must start at 0 and have length n_cols + 1.")
        if np.any(indptr[1:] < indptr[:-1]):
            raise ValueError("indptr must be non-decreasing.")
        if indices.size != data.size or indptr[-1] != data.size:
            raise ValueError("indices, data and indptr end must agree on nnz.")
        if np.any(indices >= self.n_rows):
            raise ValueError("row indices out of bounds.")
        counts = np.diff(indptr.astype(np.int64))
        columns = np.repeat(np.arange(self.n_cols, dtype=np.int32), counts)
        object.__setattr__(self, "indptr", jnp.array(indptr, dtype=jnp.int32))
        object.__setattr__(self, "indices", jnp.array(indices, dtype=jnp.int32))
        object.__setattr__(self, "data", jnp.array(data, dtype=jnp.float64))
        object.__setattr__(self, "col_ids", jnp.array(columns, dtype=jnp.int32))
        object.__setattr__(self, "max_column_nnz", int(counts.max(initial=0)))

    @property
    def nnz(self) -> int:
        return int(self.data.size)

    def column_entries(
        self,
        columns: ArrayLike,
        *,
        values: ArrayLike | None = None,
    ) -> tuple[Array, Array]:
        """Return padded row indices and values for selected CSC columns."""
        data = self._values(values)
        columns = jnp.asarray(columns, dtype=jnp.int32).reshape(-1)
        if self.max_column_nnz == 0:
            shape = (columns.size, 0)
            return jnp.zeros(shape, dtype=jnp.int32), jnp.zeros(shape, dtype=jnp.float64)
        positions = self.indptr[columns, None] + jnp.arange(self.max_column_nnz)[None, :]
        valid = positions < self.indptr[columns + 1, None]
        safe = jnp.where(valid, positions, 0)
        return self.indices[safe], jnp.where(valid, data[safe], 0.0)

    def gather_columns(self, columns: ArrayLike, *, values: ArrayLike | None = None) -> Array:
        """Gather dense columns, adding duplicate entries and retaining selection order."""
        rows, data = self.column_entries(columns, values=values)
        output_columns = jnp.arange(rows.shape[0], dtype=jnp.int32)[:, None]
        return jnp.zeros((self.n_rows, rows.shape[0]), dtype=jnp.float64).at[rows, output_columns].add(data)

    def _values(self, values: ArrayLike | None) -> Array:
        if values is None:
            return self.data
        data = jnp.asarray(values)
        if jnp.iscomplexobj(data):
            raise ValueError("CSC values must be real-valued.")
        if data.shape != self.data.shape:
            raise ValueError("values must contain one value per stored CSC entry.")
        return data

    def to_scipy(self, *, values: ArrayLike | None = None) -> sp.csc_matrix:
        """Export independent, writable buffers for host-side consumers."""
        data = np.asarray(self._values(values))
        if values is not None and not np.isfinite(data).all():
            raise ValueError("CSC values must be finite.")
        matrix = sp.csc_matrix(
            (data,
             np.asarray(self.indices), np.asarray(self.indptr)),
            shape=(self.n_rows, self.n_cols), copy=True,
        )
        matrix.sort_indices()
        return matrix


def multiply_csc(
    csc: CSCMatrix,
    vec: ArrayLike,
    *,
    values: ArrayLike | None = None,
    transpose: bool = False,
) -> Array:
    """Return A @ vec or A.T @ vec for a vector or a matrix of RHS columns."""
    vec = jnp.asarray(vec)
    data = csc._values(values)
    if jnp.iscomplexobj(vec):
        raise ValueError("Sparse multiplication inputs must be real-valued.")
    leading = csc.n_rows if transpose else csc.n_cols
    if vec.ndim not in (1, 2) or vec.shape[0] != leading:
        raise ValueError(f"vec must be a vector or matrix with leading dimension {leading}.")
    vec, data = vec.astype(jnp.float64), data.astype(jnp.float64)
    src = csc.indices if transpose else csc.col_ids
    dst = csc.col_ids if transpose else csc.indices
    size = csc.n_cols if transpose else csc.n_rows
    contributions = (data if vec.ndim == 1 else data[:, None]) * vec[src]
    return jnp.zeros((size, *vec.shape[1:]), dtype=jnp.float64).at[dst].add(contributions)
