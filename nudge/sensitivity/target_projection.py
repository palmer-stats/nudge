"""Scalar targets, chain-rule projections and bounded query execution."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

from jax.typing import ArrayLike
from numpy.typing import NDArray
import jax
import jax.numpy as jnp
import numpy as np

from nudge.sensitivity import derivatives
from nudge.sensitivity.implicit_derivatives import (
    mixed_path_derivative,
    project_path,
    second_directional,
    taylor_coefficient,
)
from nudge.sensitivity.snapshot import FittedSnapshot
from nudge.validation import real_scalar

if TYPE_CHECKING:
    from nudge.sensitivity.baseline import FittedBaseline


ScalarTargetFunction = Callable[
    [jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array], ArrayLike
]


def project_mode_first(snapshot: FittedSnapshot, coordinates: jax.Array) -> jax.Array:
    """Project fitted-coordinate columns into first derivatives of Lambda(theta)u."""
    p, q = snapshot.design.p, snapshot.design.q
    state = snapshot.state
    return jax.vmap(lambda du, dt: jax.jvp(
        snapshot.ops.apply_lambda, (state.theta, state.u), (dt, du),
    )[1])(coordinates[p:p + q].T, coordinates[p + q:].T).T


def prepare_first_response(baseline: FittedBaseline) -> Callable[..., tuple[jax.Array, jax.Array | None]]:
    """Compile complete first responses once per fitted owner and input shape."""
    def evaluate(*, include_b: bool = True, **inputs: jax.Array) -> tuple[jax.Array, jax.Array | None]:
        coordinates = derivatives.first_state_derivatives(baseline, **inputs)
        b = project_mode_first(baseline.snapshot, coordinates) if include_b else None
        return coordinates, b
    return jax.jit(evaluate, static_argnames=("include_b",))


def project_mode_mixed(
    snapshot: FittedSnapshot,
    left: jax.Array,
    right: jax.Array,
    mixed: jax.Array,
) -> jax.Array:
    """Project mixed coordinates with both covariance/mode cross terms."""
    p, q = snapshot.design.p, snapshot.design.q
    state = snapshot.state
    return jax.vmap(lambda s, t, st: mixed_path_derivative(
        snapshot.ops.apply_lambda, (state.theta, state.u),
        (s[p + q:], s[p:p + q]), (t[p + q:], t[p:p + q]),
        (st[p + q:], st[p:p + q]),
    ))(left.T, right.T, mixed.T).T


def prepare_second_response(baseline: FittedBaseline) -> Callable[..., tuple[
    tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array],
]]:
    """Compile paired state solves and mode projections within one fitted owner."""
    snapshot = baseline.snapshot
    first_response = baseline._first_order_response

    def evaluate(
        inputs: dict[str, jax.Array],
        other_inputs: dict[str, jax.Array] | None,
    ) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
        supplied = inputs or other_inputs
        assert supplied
        count = next(iter(supplied.values())).shape[0]
        zeros = jnp.zeros((count, snapshot.design.n_obs), dtype=jnp.float64)
        zero_response = (jnp.zeros((snapshot.design.p + snapshot.design.q + snapshot.state.theta.size, count)),
                         jnp.zeros((snapshot.design.q, count)))

        def first(directions: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
            if not directions:
                return zero_response
            coordinates, b = first_response(**directions)
            assert b is not None
            return coordinates, b

        left = first(inputs)
        right = left if other_inputs is None else first(other_inputs)
        if inputs and (other_inputs is None or other_inputs):
            other = inputs if other_inputs is None else other_inputs
            mixed = baseline.solve(-derivatives.mixed_equation_rhs(
                baseline, left[0], right[0],
                inputs.get("weight_directions", zeros), inputs.get("offset_directions", zeros),
                other.get("weight_directions", zeros), other.get("offset_directions", zeros),
            ))
            second = mixed, project_mode_mixed(snapshot, left[0], right[0], mixed)
        else:
            second = zero_response
        return left, right, second

    return jax.jit(evaluate)


def callback_arguments(
    snapshot: FittedSnapshot,
    beta: jax.Array,
    u: jax.Array,
    theta: jax.Array,
    weights: jax.Array,
    offsets: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Construct callback modes from explicit fitted fields."""
    return beta, u, theta, snapshot.ops.apply_lambda(theta, u), weights, offsets


def prepare_series_projection(
    snapshot: FittedSnapshot,
    function: ScalarTargetFunction | None = None,
) -> Callable[..., jax.Array]:
    """Compile mode and optional target derivatives along a state path."""
    point = snapshot.point
    p, q = snapshot.design.p, snapshot.design.q
    def evaluate(
        coordinates: jax.Array,
        weights: jax.Array,
        offsets: jax.Array,
        *,
        include_b: bool,
    ) -> jax.Array:
        coefficients = jnp.stack([taylor_coefficient(value, k)
                                  for k, value in enumerate(coordinates, 1)])

        def outputs(Psi: jax.Array, w: jax.Array, o: jax.Array) -> jax.Array:
            args = callback_arguments(snapshot, Psi[:p], Psi[p:p + q], Psi[p + q:], w, o)
            b = args[3]
            if function is None:
                return b
            h = real_scalar(function(*args))
            return jnp.concatenate((b, h[None])) if include_b else h

        return project_path(outputs, point, coefficients, weights, offsets)
    return jax.jit(evaluate, static_argnames=("include_b",))


def project_derivative_series(
    baseline: FittedBaseline,
    coordinates: jax.Array,
    weights: jax.Array | NDArray[np.float64],
    offsets: jax.Array | NDArray[np.float64],
    *,
    target: PreparedTarget | None = None,
    include_b: bool = True,
) -> tuple[jax.Array | None, jax.Array | None]:
    """Project b=Lambda(theta)u and an optional scalar through every order."""
    b: jax.Array | None
    h: jax.Array | None
    values: jax.Array | None
    if not bool(jnp.any(weights)) and not bool(jnp.any(offsets)):
        order = coordinates.shape[0]
        return (jnp.zeros((order, baseline.snapshot.design.q), dtype=jnp.float64) if include_b else None,
                None if target is None else jnp.zeros(order, dtype=jnp.float64))
    query = baseline._mode_series if target is None else target._series
    values = query(coordinates, jnp.asarray(weights), jnp.asarray(offsets), include_b=include_b)
    if target is None:
        b, h = values, None
    elif include_b:
        b, h = values[:, :baseline.snapshot.design.q], values[:, baseline.snapshot.design.q]
    else:
        b, h = None, values
    for name, values in (("model-scale modes", b), ("target", h)):
        if values is None:
            continue
        finite = jnp.isfinite(values)
        by_order = jnp.all(finite, axis=tuple(range(1, finite.ndim)))
        failed = np.flatnonzero(~np.asarray(by_order))
        if failed.size:
            raise ValueError(f"Non-finite {name} directional derivative at order {failed[0] + 1}.")
    return b, h


@dataclass(frozen=True, eq=False)
class PreparedTarget:
    """Retain a checked scalar value and its fitted baseline for projections."""

    baseline: FittedBaseline
    function: ScalarTargetFunction
    value: float

    @cached_property
    def gradients(self) -> tuple[jax.Array, jax.Array, jax.Array]:
        # First access may occur during another trace; retain concrete arrays.
        with jax.ensure_compile_time_eval():
            gradients = jax.grad(self.evaluate, argnums=(0, 1, 2))(*self.baseline.snapshot.point)
            finite = jnp.stack([jnp.all(jnp.isfinite(value)) for value in gradients])
            if not bool(jnp.all(finite)):
                raise ValueError("Target gradients must be finite.")
            return gradients

    @cached_property
    def adjoint(self) -> jax.Array:
        # Keep the cached solve concrete even if first requested during a trace.
        with jax.ensure_compile_time_eval():
            return self.baseline.solve_transpose(self.gradients[0])

    @cached_property
    def _series(self) -> Callable[..., jax.Array]:
        return prepare_series_projection(self.baseline.snapshot, self.function)

    @cached_property
    def _curvature(self) -> Callable[..., jax.Array]:
        """Compile scalar mixed derivatives once, using the retained adjoint."""
        baseline, adjoint = self.baseline, self.adjoint

        def contracted_output(Psi: jax.Array, weights: jax.Array, offsets: jax.Array) -> jax.Array:
            return self.evaluate(Psi, weights, offsets) - adjoint @ baseline.equations(Psi, weights, offsets)

        def curvature(
            left: jax.Array,
            right: jax.Array,
            dw: jax.Array,
            do: jax.Array,
            ew: jax.Array,
            eo: jax.Array,
        ) -> jax.Array:
            return jax.vmap(lambda s, t: second_directional(
                contracted_output, baseline.snapshot.point, s, t,
            ))((left.T, dw, do), (right.T, ew, eo))

        return jax.jit(curvature)

    @cached_property
    def _batch_curvature(self) -> Callable[..., tuple[jax.Array, jax.Array]]:
        """Retain complete scalar batches; absent components skip their partials."""
        baseline = self.baseline

        def evaluate(**inputs: jax.Array) -> tuple[jax.Array, jax.Array]:
            first, _ = baseline._first_order_response(include_b=False, **inputs)
            zeros = jnp.zeros_like(next(iter(inputs.values())))
            dw = inputs.get("weight_directions", zeros)
            do = inputs.get("offset_directions", zeros)
            return self.project_first(first, dw, do), self._curvature(first, first, dw, do, dw, do)

        return jax.jit(evaluate)

    def evaluate(self, Psi: jax.Array, weights: jax.Array, offsets: jax.Array) -> jax.Array:
        snapshot = self.baseline.snapshot
        p, q = snapshot.design.p, snapshot.design.q
        return real_scalar(self.function(*callback_arguments(
            snapshot, Psi[:p], Psi[p:p + q], Psi[p + q:], weights, offsets,
        )))

    def input_gradient(self, *, offset: bool = False) -> jax.Array:
        """Apply h_x - G_x.T lambda without constructing casewise state columns."""
        return self.gradients[2 if offset else 1] - self.baseline._input_transpose(self.adjoint, offset=offset)

    def project_first(
        self,
        response: jax.Array,
        weights: jax.Array,
        offsets: jax.Array,
    ) -> jax.Array:
        return (self.gradients[0] @ response + weights @ self.gradients[1]
                + offsets @ self.gradients[2])

    def project_input(
        self,
        partial: jax.Array,
        weights: jax.Array,
        offsets: jax.Array,
    ) -> jax.Array:
        """Contract input actions with the adjoint, including direct dependence."""
        return (-self.adjoint @ partial + weights @ self.gradients[1]
                + offsets @ self.gradients[2])


def target_curvature_matrix(
    target: PreparedTarget,
    weights: NDArray[np.float64] | None,
    offsets: NDArray[np.float64] | None,
) -> NDArray[np.float64]:
    """Compute each first response once, then evaluate bounded upper-triangle pairs."""
    baseline = target.baseline
    directions = weights if weights is not None else offsets
    assert directions is not None
    k, n = directions.shape
    if not any(value is not None and np.any(value) for value in (weights, offsets)):
        return np.zeros((k, k), dtype=np.float64)
    curvature = target._curvature
    matrix = np.zeros((k, k), dtype=np.float64)
    size = baseline.snapshot.settings.second_order_batch_size
    responses = np.empty((k, baseline.snapshot.point[0].size), dtype=np.float64)
    for start in range(0, k, size):
        stop = min(start + size, k)
        block = derivatives.first_response_batch(
            baseline, (weights, offsets), start, stop,
        )
        responses[start:stop] = np.asarray(block).T

    zero = np.zeros(n, dtype=np.float64)
    for i in range(k):
        dw, do = zero if weights is None else weights[i], zero if offsets is None else offsets[i]
        if not np.any(dw) and not np.any(do):
            continue
        for start in range(i, k, size):
            stop = min(start + size, k)
            count = stop - start
            ew = np.broadcast_to(zero, (count, n)) if weights is None else weights[start:stop]
            eo = np.broadcast_to(zero, (count, n)) if offsets is None else offsets[start:stop]
            if not np.any(ew) and not np.any(eo):
                continue
            values = curvature(
                np.broadcast_to(responses[i], (count, responses.shape[1])).T,
                responses[start:stop].T,
                np.broadcast_to(dw, (count, n)), np.broadcast_to(do, (count, n)), ew, eo,
            )
            matrix[i, start:stop] = matrix[start:stop, i] = values

    return matrix


def target_case_response(
    target: PreparedTarget,
    indices: NDArray[np.int32] | None,
    *,
    offset: bool = False,
) -> jax.Array:
    if indices is None:
        return target.input_gradient(offset=offset)
    baseline = target.baseline
    selected, inverse = np.unique(indices, return_inverse=True)
    if len(selected) == baseline.snapshot.design.n_obs:
        values = target.input_gradient(offset=offset)
    else:
        batches = []
        direct = target.gradients[2 if offset else 1]
        for start, stop, inputs in derivatives.input_batches(baseline, indices=selected, offset=offset):
            partial = baseline._input_partials(**inputs)
            batches.append(-target.adjoint @ partial + direct[selected[start:stop]])
        values = jnp.concatenate(batches) if batches else jnp.empty(0, dtype=jnp.float64)
    return values if np.array_equal(indices, selected) else values[inverse]


def _direction_input_partials(
    baseline: FittedBaseline,
    weights: NDArray[np.float64],
    offsets: NDArray[np.float64],
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
    """Assemble input actions; None denotes an all-zero input path."""
    has_weights, has_offsets = np.any(weights), np.any(offsets)
    dw, do = jnp.asarray(weights[None, :]), jnp.asarray(offsets[None, :])
    if not has_weights and not has_offsets:
        return None, dw, do
    partial = baseline._input_partials(
        weight_directions=dw if has_weights else None,
        offset_directions=do if has_offsets else None,
    )
    return partial, dw, do


def target_direction_response(
    target: PreparedTarget,
    weights: NDArray[np.float64],
    offsets: NDArray[np.float64],
) -> jax.Array:
    partial, dw, do = _direction_input_partials(target.baseline, weights, offsets)
    if partial is None:
        return jnp.asarray(0., dtype=jnp.float64)
    return target.project_input(partial, dw, do)[0]


def target_mixed_response(
    target: PreparedTarget,
    dw: NDArray[np.float64],
    do: NDArray[np.float64],
    ew: NDArray[np.float64],
    eo: NDArray[np.float64],
    *,
    same: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    baseline = target.baseline

    left, dw_jax, do_jax = _direction_input_partials(baseline, dw, do)
    right, ew_jax, eo_jax = ((left, dw_jax, do_jax) if same
                           else _direction_input_partials(baseline, ew, eo))
    if left is None or right is None:
        zero = jnp.asarray(0., dtype=jnp.float64)
        first = zero if left is None else target.project_input(left, dw_jax, do_jax)[0]
        other_first = first if same else (
            zero if right is None else target.project_input(right, ew_jax, eo_jax)[0]
        )
        return first, other_first, zero
    left = baseline.solve(-left)
    right = left if same else baseline.solve(-right)
    curvature = target._curvature
    first = target.project_first(left, dw_jax, do_jax)[0]
    other_first = first if same else target.project_first(right, ew_jax, eo_jax)[0]
    second = curvature(left, right, dw_jax, do_jax, ew_jax, eo_jax)[0]
    return first, other_first, second
