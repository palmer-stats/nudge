"""Single immutable owner of fitted parameters and their fixed sparse factor."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Self

from numpy.typing import ArrayLike
import jax
import jax.numpy as jnp

from nudge.runtime import configure
from nudge.sparse.cholesky import SparseFactor


def _owned_vector(value: ArrayLike) -> jax.Array:
    if jnp.iscomplexobj(value):
        raise ValueError("Fitted state vectors must be real-valued.")
    array = (jnp.asarray(value, dtype=jnp.float64) if isinstance(value, jax.Array)
             else jnp.array(value, dtype=jnp.float64, copy=True))
    return array if array.ndim == 1 else array.reshape(-1)


@dataclass(frozen=True, eq=False)
class FittedState:
    """Immutable beta/u/theta buffers, with an optional retained sparse factor."""

    beta: jax.Array = field(repr=False)
    u: jax.Array = field(repr=False)
    theta: jax.Array = field(repr=False)
    factor: SparseFactor | None = field(default=None, repr=False)
    factor_curvature: jax.Array | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        configure()
        if self.u is None:
            raise ValueError("Fitted state requires spherical modes (u).")
        if (self.factor is None) != (self.factor_curvature is None):
            raise ValueError("A fitted factor and its effective curvature must be supplied together.")
        object.__setattr__(self, "beta", _owned_vector(self.beta))
        object.__setattr__(self, "u", _owned_vector(self.u))
        object.__setattr__(self, "theta", _owned_vector(self.theta))
        object.__setattr__(self, "factor_curvature", (
            None if self.factor_curvature is None else _owned_vector(self.factor_curvature)
        ))

    def with_factor(self, factor: SparseFactor, curvature: ArrayLike) -> Self:
        """Attach a fixed factor while sharing the immutable parameter buffers."""
        # Stored fields are JAX arrays; the constructor also accepts host curvature.
        return replace(self, factor=factor, factor_curvature=curvature)  # type: ignore[arg-type]
