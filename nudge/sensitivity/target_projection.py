"""Scalar targets, chain-rule projections and bounded query execution."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cached_property, reduce
from itertools import combinations_with_replacement, islice
from operator import add
from typing import TYPE_CHECKING

from jax.typing import ArrayLike
from numpy.typing import NDArray
import jax
import jax.numpy as jnp
import numpy as np

from nudge.fitted.inputs import Inputs, TargetValues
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


ScalarTargetFunction = Callable[[TargetValues], ArrayLike]


def project_mode_first(snapshot: FittedSnapshot, coordinates: jax.Array) -> jax.Array:
    """Project fitted-coordinate columns into first derivatives of Lambda(theta)u."""
    p, q = snapshot.design.p, snapshot.design.q
    state = snapshot.state
    return jax.vmap(lambda du, dt: jax.jvp(
        snapshot.ops.apply_lambda, (state.theta, state.u), (dt, du),
    )[1])(coordinates[p:p + q].T, coordinates[p + q:].T).T


def prepare_first_response(baseline: FittedBaseline) -> Callable[..., tuple[jax.Array, jax.Array | None]]:
    """Compile complete first responses once per fitted owner and input shape."""
    def evaluate(*, include_b: bool = True, indices: jax.Array | None = None,
                 wrt: str = "weights", directions: dict[str, jax.Array] | None = None
                 ) -> tuple[jax.Array, jax.Array | None]:
        coordinates = derivatives.first_state_derivatives(baseline, indices, wrt=wrt, directions=directions)
        b = project_mode_first(baseline.snapshot, coordinates) if include_b else None
        return coordinates, b
    return jax.jit(evaluate, static_argnames=("include_b", "wrt"))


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
        zero_response = (jnp.zeros((snapshot.design.p + snapshot.design.q + snapshot.state.theta.size, count)),
                         jnp.zeros((snapshot.design.q, count)))

        def first(directions: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
            if not directions:
                return zero_response
            coordinates, b = first_response(directions=directions)
            assert b is not None
            return coordinates, b

        left = first(inputs)
        right = left if other_inputs is None else first(other_inputs)
        if inputs and (other_inputs is None or other_inputs):
            other = inputs if other_inputs is None else other_inputs
            rhs = derivatives.mixed_equation_rhs(baseline, left[0], right[0], inputs, other)
            mixed = baseline.solve(-rhs)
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
    inputs: Inputs,
) -> TargetValues:
    """Construct callback values with model-scale random effects."""
    return TargetValues(beta, u, theta, snapshot.ops.apply_lambda(theta, u), inputs)


def prepare_series_projection(
    snapshot: FittedSnapshot,
    function: ScalarTargetFunction | None = None,
) -> Callable[..., jax.Array]:
    """Compile mode and optional target derivatives along a state path."""
    point = snapshot.point
    p, q = snapshot.design.p, snapshot.design.q
    def evaluate(
        coordinates: jax.Array,
        terms: Inputs,
        *,
        include_b: bool,
    ) -> jax.Array:
        coefficients = jnp.stack([taylor_coefficient(value, k)
                                  for k, value in enumerate(coordinates, 1)])

        def outputs(Psi: jax.Array, inputs: Inputs) -> jax.Array:
            args = callback_arguments(snapshot, Psi[:p], Psi[p:p + q], Psi[p + q:], inputs)
            b = args.b
            if function is None:
                return b
            h = real_scalar(function(args))
            return jnp.concatenate((b, h[None])) if include_b else h

        return project_path(outputs, point, coefficients, terms)
    return jax.jit(evaluate, static_argnames=("include_b",))


def project_derivative_series(
    baseline: FittedBaseline,
    coordinates: jax.Array,
    terms: Inputs,
    *,
    target: PreparedTarget | None = None,
    include_b: bool = True,
) -> tuple[jax.Array | None, jax.Array | None]:
    """Project b=Lambda(theta)u and an optional scalar through every order."""
    b: jax.Array | None
    h: jax.Array | None
    values: jax.Array | None
    if not any(bool(jnp.any(d)) for d in terms):
        order = coordinates.shape[0]
        return (jnp.zeros((order, baseline.snapshot.design.q), dtype=jnp.float64) if include_b else None,
                None if target is None else jnp.zeros(order, dtype=jnp.float64))
    query = baseline._mode_series if target is None else target._series
    values = query(coordinates, terms, include_b=include_b)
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
    def gradients(self) -> tuple[jax.Array, Inputs]:
        # First access may occur during another trace; retain concrete arrays.
        with jax.ensure_compile_time_eval():
            gradients = jax.grad(self.evaluate, argnums=(0, 1))(*self.baseline.snapshot.point)
            finite = jnp.stack([jnp.all(jnp.isfinite(value)) for value in jax.tree.leaves(gradients)])
            if not bool(jnp.all(finite)):
                raise ValueError("Target gradients must be finite.")
            return gradients

    @cached_property
    def adjoint(self) -> jax.Array:
        # Keep the cached solve concrete even if first requested during a trace.
        with jax.ensure_compile_time_eval():
            return self.baseline._solve_adjoint(self.gradients[0])

    @cached_property
    def _series(self) -> Callable[..., jax.Array]:
        return prepare_series_projection(self.baseline.snapshot, self.function)

    @cached_property
    def _curvature(self) -> Callable[..., jax.Array]:
        """Compile scalar mixed derivatives once, using the retained adjoint."""
        baseline, adjoint = self.baseline, self.adjoint

        def contracted_output(psi: jax.Array, inputs: Inputs) -> jax.Array:
            return self.evaluate(psi, inputs) - adjoint @ baseline.equations(psi, inputs)

        def curvature(left: jax.Array, right: jax.Array, d: Inputs, e: Inputs) -> jax.Array:
            return jax.vmap(lambda s, t: second_directional(
                contracted_output, baseline.snapshot.point, s, t,
            ))((left.T, d), (right.T, e))

        return jax.jit(curvature)

    @cached_property
    def _batch_curvature(self) -> Callable[..., tuple[jax.Array, jax.Array]]:
        """Retain complete scalar batches; absent components skip their partials."""
        baseline = self.baseline

        def evaluate(directions: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
            first, _ = baseline._first_order_response(include_b=False, directions=directions)
            inputs = derivatives.complete_directions(self.baseline.snapshot.inputs, directions)
            return self.project_first(first, inputs), self._curvature(first, first, inputs, inputs)

        return jax.jit(evaluate)

    def evaluate(self, Psi: jax.Array, inputs: Inputs) -> jax.Array:
        snapshot = self.baseline.snapshot
        p, q = snapshot.design.p, snapshot.design.q
        return real_scalar(self.function(callback_arguments(
            snapshot, Psi[:p], Psi[p:p + q], Psi[p + q:], inputs,
        )))

    def input_gradient(self, *, wrt: str = "weights") -> jax.Array:
        """Apply h_x - G_x.T lambda without constructing casewise state columns."""
        return self.baseline._input_gradient(self.adjoint, getattr(self.gradients[1], wrt), wrt=wrt)

    def _direct(self, directions: Inputs) -> jax.Array:
        return reduce(add, (d @ g for d, g in zip(directions, self.gradients[1], strict=True)))

    def project_first(self, response: jax.Array, directions: Inputs) -> jax.Array:
        return self.gradients[0] @ response + self._direct(directions)

    def project_input(self, partial: jax.Array, directions: Inputs) -> jax.Array:
        return -self.adjoint @ partial + self._direct(directions)


def direction_pairs(
    indices: NDArray[np.intp], size: int,
) -> Iterator[tuple[NDArray[np.intp], NDArray[np.intp]]]:
    """Pack the upper triangle across row boundaries, with at most one short batch."""
    pairs = combinations_with_replacement(indices, 2)
    while batch := list(islice(pairs, size)):
        left, right = np.asarray(batch, dtype=np.intp).T
        yield left, right


def target_curvature_matrix(
    target: PreparedTarget,
    count: int,
    batch: Callable[[NDArray[np.intp]], dict[str, NDArray[np.float64]]],
    *, first_batch_size: int | None = None,
) -> NDArray[np.float64]:
    """Retain state responses once. Read input directions in bounded blocks."""
    baseline = target.baseline
    snapshot = baseline.snapshot
    matrix = np.zeros((count, count), dtype=np.float64)
    size = first_batch_size or snapshot.settings.second_order_batch_size
    responses = np.empty((count, snapshot.point[0].size), dtype=np.float64)
    active = np.zeros(count, dtype=bool)
    for start in range(0, count, size):
        stop = min(start + size, count)
        block = derivatives.active_directions(batch(np.arange(start, stop)))
        if not block:
            continue
        for values in block.values():
            active[start:stop] |= np.any(values, axis=1)
        first, _ = baseline._first_order_response(include_b=False, directions=block)
        responses[start:stop] = np.asarray(first).T

    for i, j in direction_pairs(np.flatnonzero(active), min(size, snapshot.settings.second_order_batch_size)):
        zero = np.broadcast_to(0., (len(i), snapshot.design.n_obs))

        def tangent(rows: NDArray[np.intp]) -> Inputs:
            values = batch(rows)
            return type(snapshot.inputs)._make(values.get(name, zero) for name in snapshot.inputs._fields)

        pair_values = target._curvature(responses[i].T, responses[j].T, tangent(i), tangent(j))
        matrix[i, j] = matrix[j, i] = pair_values
    return matrix


def target_case_response(
    target: PreparedTarget,
    indices: NDArray[np.int32] | None,
    *,
    wrt: str = "weights",
) -> jax.Array:
    if indices is None:
        return target.input_gradient(wrt=wrt)
    baseline = target.baseline
    selected, inverse = np.unique(indices, return_inverse=True)
    if len(selected) == baseline.snapshot.design.n_obs:
        values = target.input_gradient(wrt=wrt)
    else:
        batches = []
        direct = getattr(target.gradients[1], wrt)
        for start, stop, inputs in derivatives.input_batches(baseline, indices=selected, wrt=wrt):
            partial = baseline._input_partials(**inputs)
            batches.append(-target.adjoint @ partial + direct[selected[start:stop]])
        values = jnp.concatenate(batches) if batches else jnp.empty(0, dtype=jnp.float64)
    return values if np.array_equal(indices, selected) else values[inverse]


def _direction_input_partials(
    baseline: FittedBaseline, direction: Inputs,
) -> tuple[jax.Array | None, Inputs]:
    """Omit zero components from the compiled equation actions."""
    rows = jax.tree.map(lambda v: np.asarray(v)[None, :], direction)
    active = {name: row for name, row in rows._asdict().items() if np.any(row)}
    return (baseline._input_partials(directions=active) if active else None), rows


def target_direction_response(target: PreparedTarget, direction: Inputs) -> jax.Array:
    partial, inputs = _direction_input_partials(target.baseline, direction)
    if partial is None:
        return jnp.asarray(0., dtype=jnp.float64)
    return target.project_input(partial, inputs)[0]


def target_mixed_response(
    target: PreparedTarget,
    direction: Inputs,
    other: Inputs,
    *,
    same: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    baseline = target.baseline
    left, a = _direction_input_partials(baseline, direction)
    right, b = (left, a) if same else _direction_input_partials(baseline, other)
    if left is None or right is None:
        zero = jnp.asarray(0., dtype=jnp.float64)
        first = zero if left is None else target.project_input(left, a)[0]
        second = zero if right is None else target.project_input(right, b)[0]
        return first, second, zero
    left = baseline._solve_direction(-left)
    right = left if same else baseline._solve_direction(-right)
    first = target.project_first(left, a)[0]
    second = first if same else target.project_first(right, b)[0]
    return first, second, target._curvature(left, right, a, b)[0]
