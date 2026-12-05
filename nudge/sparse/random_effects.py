"""Fixed designs and mappings for sparse random-effect products."""

from __future__ import annotations

from dataclasses import dataclass, field

from jax import Array
from numpy.typing import ArrayLike
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

from nudge.sparse.csc import CSCMatrix, multiply_csc


@dataclass(frozen=True, eq=False)
class RandomEffectDesign:
    """Operational view of the sparse buffers validated by FittedDesign."""

    Lind: Array
    Zt_csc: CSCMatrix
    Lambdat_csc: CSCMatrix
    n_theta: int = field(init=False)

    def __post_init__(self) -> None:
        lind = self.Lind
        object.__setattr__(self, "n_theta", int(lind.max()) + 1 if lind.size else 0)

    def export_Z_to_scipy_csc(self) -> sp.csc_matrix:
        """Copy the fitted design to SciPy outside JIT for host-side consumers."""
        return self.Zt_csc.to_scipy().T.tocsc()

    def export_Lambdat_to_scipy_csc(self, theta: ArrayLike) -> sp.csc_matrix:
        """Return an independent SciPy matrix for ``Λ(θ)ᵀ``."""
        theta = np.asarray(theta)
        if not np.isfinite(theta).all():
            raise ValueError("theta must be finite.")
        return self.Lambdat_csc.to_scipy(values=self._lambdat_values(theta))

    def _lambdat_values(self, theta: ArrayLike) -> Array:
        """lme4 replaces stored values with theta[Lind], including explicit zeros."""
        if jnp.iscomplexobj(theta):
            raise ValueError("theta must be real-valued.")
        theta = jnp.asarray(theta, dtype=jnp.float64)
        if theta.shape != (self.n_theta,):
            raise ValueError(f"theta must have shape ({self.n_theta},).")
        return theta[self.Lind]

    def apply_lambda(self, theta: ArrayLike, vec: ArrayLike) -> Array:
        """Apply Lambda(theta) to a vector or matrix of RHS columns."""
        return multiply_csc(self.Lambdat_csc, vec,
                          values=self._lambdat_values(theta), transpose=True)

    def apply_lambda_t(self, theta: ArrayLike, vec: ArrayLike) -> Array:
        """Apply Lambda(theta).T to a vector or matrix of RHS columns."""
        return multiply_csc(self.Lambdat_csc, vec, values=self._lambdat_values(theta))

    def lambda_row(self, theta: ArrayLike, index: int) -> Array:
        """Return one row of Lambda(theta) in spherical coordinates."""
        return self.Lambdat_csc.gather_columns(
            [index], values=self._lambdat_values(theta),
        )[:, 0]

    def export_design(
        self,
        theta: ArrayLike | None = None,
        indices: ArrayLike | None = None,
    ) -> sp.csc_matrix:
        """Copy Z, or Z Lambda(theta), selecting observation rows first."""
        design = self.export_Z_to_scipy_csc()
        if indices is not None:
            design = design[indices, :]
        return design if theta is None else design @ self.export_Lambdat_to_scipy_csc(theta).T

    def apply_z(self, vec: ArrayLike) -> Array:
        return multiply_csc(self.Zt_csc, vec, transpose=True)

    def apply_z_transpose(self, vec: ArrayLike) -> Array:
        return multiply_csc(self.Zt_csc, vec)
