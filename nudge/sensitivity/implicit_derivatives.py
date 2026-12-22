"""Directional implicit recurrence and scalar-path differentiation with JAX."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from numpy.typing import NDArray
import jax
import jax.numpy as jnp
import numpy as np

from nudge.fitted.inputs import Inputs

PathPoint = tuple[jax.Array, Inputs]
ResidualDerivative = Callable[..., jax.Array]
Coefficient = TypeVar("Coefficient", float, jax.Array, NDArray[np.float64])


def second_directional(
    function: Callable[..., jax.Array],
    point: tuple[Any, ...],
    left: tuple[Any, ...],
    right: tuple[Any, ...],
) -> jax.Array:
    """Evaluate D²function[left, right] with both directional arguments live."""
    def left_action(*args: jax.Array) -> jax.Array:
        return jax.jvp(function, args, left)[1]
    return jax.jvp(left_action, point, right)[1]


def mixed_path_derivative(
    function: Callable[..., jax.Array],
    point: tuple[Any, ...],
    left: tuple[Any, ...],
    right: tuple[Any, ...],
    mixed: tuple[Any, ...],
) -> jax.Array:
    """Project mixed state/input motion through one composed function."""
    return (jax.jvp(function, point, mixed)[1]
            + second_directional(function, point, left, right))


def differentiate_path(
    function: Callable[[jax.Array], jax.Array],
) -> Callable[[jax.Array], jax.Array]:
    """Differentiate a scalar path once; coefficients stay independent of t."""
    # Keep each derivative transformation behind a JAX call boundary. Without
    # this staging, nested JVPs repeatedly expand the same primal subgraph.
    function = jax.jit(function)
    def derivative(t: jax.Array) -> jax.Array:
        return jax.jvp(function, (t,), (jnp.ones_like(t),))[1]
    return derivative


def derivative_at_zero(function: Callable[[jax.Array], jax.Array], order: int) -> jax.Array:
    for _ in range(order):
        function = differentiate_path(function)
    return function(jnp.asarray(0., dtype=jnp.float64))


def polynomial_path(t: jax.Array, point: jax.Array, coefficients: jax.Array) -> jax.Array:
    """Horner evaluation of Psi0 + sum Psi_j t^j/j!, using Taylor coefficients."""
    value = jnp.zeros_like(point)
    for coefficient in reversed(coefficients):
        value = coefficient + t * value
    return point + t * value


def taylor_coefficient(derivative: Coefficient, order: int) -> Coefficient:
    """Divide successively; never convert an unbounded factorial to float64."""
    coefficient = derivative
    for divisor in range(2, order + 1):
        coefficient = coefficient / divisor
    return coefficient


def input_path(t: jax.Array, point: Inputs, terms: Inputs) -> Inputs:
    """A vector is an additive velocity, a matrix holds Taylor coefficients."""
    return jax.tree.map(lambda x, dx: x + t * dx if dx.ndim == 1 else polynomial_path(t, x, dx),
                        point, terms)


def prepare_residual_derivative(
    equations: Callable[..., jax.Array],
    order: int,
) -> ResidualDerivative:
    """Build a staged kernel whose lifetime belongs to its fitted owner."""
    def evaluate(
        point: PathPoint,
        coefficients: jax.Array,
        terms: Inputs,
    ) -> jax.Array:
        Psi0 = point[0]

        def residual(t: jax.Array) -> jax.Array:
            Psi = polynomial_path(t, Psi0, coefficients)
            return equations(Psi, input_path(t, point[1], terms))

        return derivative_at_zero(residual, order)
    return jax.jit(evaluate)


def directional_derivatives(
    equations: Callable[..., jax.Array],
    solve: Callable[[jax.Array], jax.Array],
    point: PathPoint,
    terms: Inputs,
    *,
    order: int,
    kernels: dict[int, ResidualDerivative] | None = None,
) -> jax.Array:
    """Return (order,coordinate) actual derivatives in (beta,u,theta) order.

    G_Psi Psi_k = -d^k G(Psi_<k(t), x(t))/dt^k; only the polynomial uses Psi_k/k!.
    """
    Psi0 = point[0]
    if not any(bool(jnp.any(dx)) for dx in terms):
        return jnp.zeros((order, Psi0.size), dtype=jnp.float64)
    kernels = {} if kernels is None else kernels
    derivatives: list[jax.Array]
    coefficients: list[jax.Array]
    derivatives, coefficients = [], []
    for k in range(1, order + 1):
        known = (jnp.stack(coefficients) if coefficients else
                 jnp.zeros((0, Psi0.size), dtype=jnp.float64))
        if k not in kernels:
            kernels[k] = prepare_residual_derivative(equations, k)
        rhs = kernels[k](point, known, jax.tree.map(lambda x: x if x.ndim == 1 else x[:k], terms))
        if not bool(jnp.all(jnp.isfinite(rhs))):
            raise ValueError(f"Non-finite fitted-equation directional derivative at order {k}.")
        derivative = solve(-rhs)
        if not bool(jnp.all(jnp.isfinite(derivative))):
            raise ValueError(f"Non-finite fitted-state directional derivative at order {k}.")
        derivatives.append(derivative)
        coefficients.append(taylor_coefficient(derivative, k))
    return jnp.stack(derivatives)


def project_path(
    function: Callable[..., jax.Array],
    point: PathPoint,
    coefficients: jax.Array,
    terms: Inputs,
) -> jax.Array:
    """Differentiate through the supplied state path's order, including inputs."""
    Psi0 = point[0]

    def composed(t: jax.Array) -> jax.Array:
        Psi = polynomial_path(t, Psi0, coefficients)
        return function(Psi, input_path(t, point[1], terms))

    derivative: Callable[[jax.Array], jax.Array] = composed
    values = []
    zero = jnp.asarray(0., dtype=jnp.float64)
    for _ in range(coefficients.shape[0]):
        derivative = differentiate_path(derivative)
        values.append(derivative(zero))
    return jnp.stack(values)
