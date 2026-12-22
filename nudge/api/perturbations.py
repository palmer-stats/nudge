"""Smooth, model-owned input maps. Only their Taylor coefficients enter fitted kernels."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike, NDArray

from nudge.api.changes import Change, _build_change, _entries
from nudge.fitted.inputs import Inputs
from nudge.api.validation import require_case_weights, require_input_motion
from nudge.sensitivity.implicit_derivatives import taylor_coefficient
from nudge.sensitivity.target_projection import PreparedTarget, target_direction_response
from nudge.validation import _contains_boolean, require_finite

if TYPE_CHECKING:
    from nudge.api.model import SensitivityModel


def _parameter(value: ArrayLike, name: str) -> jax.Array:
    raw = np.asarray(value)
    if raw.ndim > 1 or not raw.size or raw.dtype.kind not in "iuf" or _contains_boolean(value):
        raise ValueError(f"{name} must be a real scalar or a nonempty parameter vector.")
    result = jnp.array(raw, dtype=jnp.float64, copy=True)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite.")
    return result


@dataclass(frozen=True, eq=False)
class Perturbation:
    """A smooth input function anchored at a scalar or vector parameter."""

    _owner: SensitivityModel = field(repr=False)
    _function: Callable[[jax.Array, Inputs], Inputs] = field(repr=False)
    at: jax.Array
    label: str

    def _map(self, a: jax.Array) -> Inputs:
        x = self._owner.inputs()
        value = self._function(a, x)
        if not isinstance(value, Inputs):
            raise TypeError("A perturbation must return Inputs. Use x.replace(...).")
        if self._owner.design.response.binomial_trials_from_weights and value.weights is not x.weights:
            require_case_weights(self._owner.design)
        for name, original, leaf in zip(Inputs._fields, x, value, strict=True):
            if jnp.shape(leaf) != original.shape or jnp.asarray(leaf).dtype != jnp.float64:
                raise ValueError(f"{name} must retain fitted shape {original.shape} and float64 dtype.")
        return Inputs(*map(jnp.asarray, value))

    def _validate_motion(self, values: Inputs, order: int) -> None:
        for name, field_value in zip(Inputs._fields, values, strict=True):
            if not np.isfinite(field_value).all():
                raise ValueError(f"Non-finite {name} derivative at order {order}.")
            require_input_motion(self._owner.design, name, field_value)

    def along(self, direction: ArrayLike) -> PathDirection:
        """Follow at + t * direction, using the same scalar or vector shape as at."""
        v = _parameter(direction, "direction")
        if v.shape != self.at.shape:
            raise ValueError(f"direction must have parameter shape {self.at.shape}.")
        return PathDirection(self, v)

    def _unit(self) -> PathDirection:
        if self.at.ndim:
            raise ValueError("Use path.along(v) for a vector parameter.")
        return self.along(1.)

    def endpoint_change(self) -> Change:
        """Represent the scalar path's actual unit endpoint as a finite edit."""
        return self._unit().endpoint_change()

    @cached_property
    def _pullback(self) -> Callable[[Inputs], tuple[jax.Array]]:
        """Linearize a vector parameter map once at its fixed anchor for all targets."""
        if np.any(np.asarray(self._owner.design.response.trials) == 0):
            # Check every parameter once, without storing the full input Jacobian.
            width = self._owner.settings.first_order_batch_size
            for start in range(0, self.at.size, width):
                rows = jnp.arange(start, min(start + width, self.at.size))
                basis = jax.nn.one_hot(rows, self.at.size, dtype=jnp.float64)
                self._velocity(basis)
        _, pullback = jax.vjp(self._map, self.at)
        return jax.jit(pullback)

    def _gradient(self, target: PreparedTarget) -> NDArray[np.float64]:
        if self.at.ndim == 0:
            # A scalar parameter needs just one local input direction.
            result = target_direction_response(target, self._velocity(jnp.ones_like(self.at)))
        else:
            pullback = self._pullback
            fixed = self._owner.design.response.binomial_trials_from_weights
            cotangent = Inputs(*(jnp.zeros_like(self._owner.design.weights) if name == "weights" and fixed
                                 else target.input_gradient(wrt=name) for name in Inputs._fields))
            result = pullback(cotangent)[0]
        require_finite(result)
        return np.array(result, dtype=np.float64, copy=True).reshape(-1)

    @cached_property
    def _curve_kernels(self) -> list[Callable[[jax.Array, jax.Array], Inputs]]:
        # Keep compiled operations on this map. Directions are dynamic arguments.
        return [jax.jit(lambda t, v: self._map(self.at + t * v))]

    def _coefficients(self, direction: jax.Array, order: int) -> Inputs:
        """Use the same Taylor coefficients for state and target projection."""
        kernels = self._curve_kernels

        def differentiate(fn: Callable[[jax.Array, jax.Array], Inputs]) -> Callable[[jax.Array, jax.Array], Inputs]:
            def derivative(t: jax.Array, v: jax.Array) -> Inputs:
                return jax.jvp(lambda s: fn(s, v), (t,), (jnp.ones_like(t),))[1]
            return jax.jit(derivative)

        zero = jnp.asarray(0., dtype=jnp.float64)
        coefficients = []
        for k in range(1, order + 1):
            if len(kernels) == k:
                kernels.append(differentiate(kernels[-1]))
            values = kernels[k](zero, direction)
            self._validate_motion(values, k)
            coefficients.append(Inputs(*(taylor_coefficient(x, k) for x in values)))
        return Inputs(*(jnp.stack(leaf) for leaf in zip(*coefficients, strict=True)))

    @cached_property
    def _first(self) -> Callable[[jax.Array], Inputs]:
        return jax.jit(lambda u: jax.jvp(self._map, (self.at,), (u,))[1])

    @cached_property
    def _first_batch(self) -> Callable[[jax.Array], Inputs]:
        return jax.jit(jax.vmap(self._first))

    @cached_property
    def _second(self) -> Callable[[jax.Array, jax.Array], Inputs]:
        def mixed(u: jax.Array, v: jax.Array) -> Inputs:
            def first(a: jax.Array) -> Inputs:
                return jax.jvp(self._map, (a,), (u,))[1]
            return jax.jvp(first, (self.at,), (v,))[1]
        return jax.jit(mixed)

    @cached_property
    def _second_batch(self) -> Callable[[jax.Array, jax.Array], Inputs]:
        return jax.jit(jax.vmap(self._second))

    def _velocity(self, direction: jax.Array) -> Inputs:
        kernel = self._first if direction.ndim == self.at.ndim else self._first_batch
        result = kernel(direction)
        self._validate_motion(result, 1)
        return result

    def _mixed(self, u: jax.Array, v: jax.Array) -> Inputs:
        kernel = self._second if u.ndim == self.at.ndim else self._second_batch
        result = kernel(u, v)
        self._validate_motion(result, 2)
        return result


@dataclass(frozen=True, eq=False)
class PathDirection:
    """A scalar path through one parameter map."""

    path: Perturbation
    direction: jax.Array

    @property
    def _owner(self) -> SensitivityModel:
        return self.path._owner

    def endpoint_change(self) -> Change:
        """Keep exact endpoint inputs. The additive edit loses path curvature."""
        if not np.any(np.asarray(self.direction)):
            return _build_change(self._owner)
        a = self.path.at + self.direction
        require_finite(a)
        endpoint = self.path._map(a)
        edits = {}
        for name, old, new in zip(Inputs._fields, self._owner.inputs(), endpoint, strict=True):
            if not np.isfinite(new).all():
                raise ValueError(f"Non-finite {name} at path endpoint.")
            edits[name] = _entries(np.asarray(new - old))
        return _build_change(self._owner, endpoint_values=endpoint, **edits)


def custom_perturbation(
    model: SensitivityModel, function: Callable[[jax.Array, Inputs], Inputs],
    *, at: ArrayLike = 0., label: str = "perturbation",
) -> Perturbation:
    """Bind a pure JAX input map to this model. At the start it must reproduce the fit."""
    if not callable(function):
        raise TypeError("function must be callable.")
    if not isinstance(label, str) or not label.strip():
        raise ValueError("label must be a nonempty string.")
    path = Perturbation(model, function, _parameter(at, "at"), label)
    for name, actual, expected in zip(Inputs._fields, path._map(path.at), model.inputs(), strict=True):
        if not np.allclose(actual, expected, rtol=1e-12, atol=1e-12):
            raise ValueError(f"{name} at the starting parameter must reproduce the finite fitted baseline.")
    return path
