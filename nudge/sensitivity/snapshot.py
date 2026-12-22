"""Static fitted attachments captured by JAX numerical closures."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
import weakref

from numpy.typing import ArrayLike, NDArray
import jax
import jax.numpy as jnp
import numpy as np

from nudge.constants import CalculationSettings
from nudge.fitted.design import FittedDesign
from nudge.fitted.inputs import Inputs
from nudge.fitted.family import GLMMFamily
from nudge.fitted.state import FittedState
from nudge.sensitivity.implicit_derivatives import PathPoint
from nudge.sensitivity.linear_solve import InnerSystem
from nudge.sensitivity.working import WorkingState
from nudge.sparse.random_effects import RandomEffectDesign


@dataclass(frozen=True, eq=False)
class FittedSnapshot:
    """Retain fitted parameters, factors, canonical design and calculation policy."""

    state: FittedState
    design: FittedDesign
    working_state: WorkingState
    family: GLMMFamily
    n_agq: int | None = None
    settings: CalculationSettings = CalculationSettings()
    inner_system: InnerSystem | None = None
    factor_residual: float = float("nan")

    @property
    def ops(self) -> RandomEffectDesign:
        return self.design.random_effects

    @property
    def outer_includes_beta(self) -> bool:
        """The validated nAGQ=1 partition has beta/theta outer and u inner."""
        return self.n_agq == 1

    @cached_property
    def point(self) -> PathPoint:
        """Packed fitted coordinates and the immutable observation inputs."""
        state = self.state
        with jax.ensure_compile_time_eval():
            return jnp.concatenate((state.beta, state.u, state.theta)), self.inputs

    @cached_property
    def inputs(self) -> Inputs:
        """Immutable baseline leaves shared by input maps and numerical projections."""
        with jax.ensure_compile_time_eval():
            return Inputs(jnp.asarray(self.design.weights), jnp.asarray(self.design.offset),
                          jnp.asarray(self.design.response.y))

    @cached_property
    def solve_factor(self) -> Callable[[ArrayLike], NDArray[np.float64]]:
        # JAX's callback caches outlive a query. The snapshot owns the factor;
        # cached callback metadata must not become another lifetime owner.
        reference = weakref.ref(self.state.factor)
        def solve(rhs: ArrayLike) -> NDArray[np.float64]:
            factor = reference()
            if factor is None:
                raise RuntimeError("The fitted factor's query owner has been released.")
            # solve_hu supplies (..., q, columns), including under nested vmap.
            values = np.asarray(rhs)
            if values.ndim == 2:
                return factor.solve(values)
            columns = np.moveaxis(values, -2, 0)
            solved = factor.solve(columns.reshape(columns.shape[0], -1)).reshape(columns.shape)
            return np.moveaxis(solved, 0, -2)
        return solve
