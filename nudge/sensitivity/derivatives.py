"""Input partials, scalar adjoints and bounded first/mixed state derivatives."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING

from numpy.typing import ArrayLike, NDArray
import jax
import jax.numpy as jnp
import numpy as np

from nudge.sensitivity.implicit_derivatives import second_directional
from nudge.sensitivity.estimating_equations import inner_equations

if TYPE_CHECKING:
    from nudge.sensitivity.baseline import FittedBaseline


def _inner_weight_equation(
    baseline: FittedBaseline,
) -> tuple[Callable[[jax.Array], jax.Array], jax.Array]:
    """Return inner equations as a function of weights, with state and offsets fixed."""
    snapshot = baseline.snapshot
    state = snapshot.state

    def inner(raw: jax.Array) -> jax.Array:
        return inner_equations(state.theta, state.beta, state.u, raw, snapshot,
                               offset=snapshot.design.offset)

    return inner, snapshot.design.weights


def linearize_case_weights(
    baseline: FittedBaseline,
    indices: ArrayLike | None,
    *,
    directions: jax.Array | None = None,
) -> jax.Array:
    """Unique selected G_w columns; reuse retained outer partials without state arrays."""
    inner, weights = _inner_weight_equation(baseline)
    if directions is None:
        assert indices is not None
        indices = jnp.asarray(indices, dtype=jnp.int32)
        inner_partial = jax.jacfwd(
            lambda selected: inner(weights.at[indices].set(selected))
        )(weights[indices])
        outer_partial = baseline.outer.S_out_weights[:, indices]
    else:
        inner_partial = jax.vmap(lambda v: jax.jvp(inner, (weights,), (v,))[1])(directions).T
        outer_partial = baseline.outer.S_out_weights @ directions.T
    return jnp.concatenate((inner_partial, outer_partial), axis=0)


def transpose_inputs(
    baseline: FittedBaseline,
    equation_cotangent: jax.Array,
    *,
    offset: bool = False,
) -> jax.Array:
    """Apply G_x.T without constructing casewise Jacobian or state columns."""
    if offset:
        Psi, weights, offsets = baseline.snapshot.point
        _, pullback = jax.vjp(lambda o: baseline.equations(Psi, weights, o), offsets)
        return pullback(equation_cotangent)[0]
    inner, weights = _inner_weight_equation(baseline)
    _, pullback = jax.vjp(inner, weights)
    size = baseline.inner_size
    return (pullback(equation_cotangent[:size])[0]
            + baseline.outer.S_out_weights.T @ equation_cotangent[size:])


def linearize_offsets(baseline: FittedBaseline, directions: jax.Array) -> jax.Array:
    """G_o actions along rows of additive offset directions."""
    Psi, weights, offsets = baseline.snapshot.point
    return jax.vmap(
        lambda d: jax.jvp(lambda o: baseline.equations(Psi, weights, o),
                          (offsets,), (d,))[1]
    )(directions).T


def input_partials(
    baseline: FittedBaseline,
    indices: jax.Array | NDArray[np.int32] | None = None,
    *,
    weight_directions: jax.Array | None = None,
    offset_directions: jax.Array | None = None,
    offset_indices: jax.Array | None = None,
) -> jax.Array:
    """Return selected G_w columns or combined G_w/G_o directional actions."""
    snapshot = baseline.snapshot
    if offset_indices is not None:
        offset_directions = jnp.zeros((len(offset_indices), snapshot.design.n_obs), dtype=jnp.float64)
        offset_directions = offset_directions.at[jnp.arange(len(offset_indices)), offset_indices].set(1.)
    if offset_directions is not None:
        k = offset_directions.shape[0]
    elif weight_directions is not None:
        k = weight_directions.shape[0]
    else:
        assert indices is not None
        k = len(indices)
    if k == 0:
        return jnp.zeros((snapshot.design.p + snapshot.design.q + baseline.snapshot.state.theta.size, 0))
    partial = None
    if indices is not None or weight_directions is not None:
        partial = linearize_case_weights(baseline, indices, directions=weight_directions)
    if offset_directions is not None:
        offset_partial = linearize_offsets(baseline, offset_directions)
        partial = offset_partial if partial is None else partial + offset_partial
    assert partial is not None
    return partial


def first_state_derivatives(
    baseline: FittedBaseline,
    indices: jax.Array | NDArray[np.int32] | None = None,
    *,
    weight_directions: jax.Array | None = None,
    offset_directions: jax.Array | None = None,
    offset_indices: jax.Array | None = None,
) -> jax.Array:
    """Solve G_Psi dPsi = -G_x dx, combining input partials before one solve."""
    partial = baseline._input_partials(
        indices, weight_directions=weight_directions,
        offset_directions=offset_directions, offset_indices=offset_indices,
    )
    return baseline.solve(-partial) if partial.shape[1] else partial


def mixed_equation_rhs(
    baseline: FittedBaseline,
    left: jax.Array,
    right: jax.Array,
    dw: jax.Array,
    do: jax.Array,
    ew: jax.Array,
    eo: jax.Array,
) -> jax.Array:
    """Shared second-directional fitted-equation term before any state solve."""
    point = baseline.snapshot.point
    return jax.vmap(lambda s, t: second_directional(
        baseline.equations, point, s, t,
    ))((left.T, dw, do), (right.T, ew, eo)).T


def input_batches(
    baseline: FittedBaseline,
    *,
    indices: NDArray[np.int32] | None = None,
    directions: NDArray[np.float64] | None = None,
    offset: bool = False,
) -> Iterator[tuple[int, int, dict[str, jax.Array]]]:
    """Slice validated inputs; numerical work stays inside the retained kernels."""
    values = indices if indices is not None else directions
    assert values is not None
    name = (("offset_indices" if offset else "indices") if indices is not None else
            ("offset_directions" if offset else "weight_directions"))
    count = len(values)
    size = baseline.snapshot.settings.first_order_batch_size
    for start in range(0, count, size):
        stop = min(start + size, count)
        yield start, stop, {name: jnp.asarray(values[start:stop])}


def _direction_slice(
    components: Sequence[NDArray[np.float64] | None],
    start: int,
    stop: int,
) -> dict[str, jax.Array]:
    """Omit inactive components before tracing a bounded direction block."""
    inputs = {}
    for name, value in zip(("weight_directions", "offset_directions"), components):
        if value is not None:
            block = value[start:stop]
            if np.any(block):
                inputs[name] = jnp.asarray(block)
    return inputs


def first_response_batch(
    baseline: FittedBaseline,
    components: Sequence[NDArray[np.float64] | None],
    start: int,
    stop: int,
) -> jax.Array:
    """Compute a bounded first state response without separate mode outputs."""
    inputs = _direction_slice(components, start, stop)
    if inputs:
        return baseline._first_order_response(include_b=False, **inputs)[0]
    snapshot = baseline.snapshot
    return jnp.zeros((snapshot.design.p + snapshot.design.q + snapshot.state.theta.size,
                      stop - start), dtype=jnp.float64)


def second_order_batch(
    baseline: FittedBaseline,
    components: Sequence[NDArray[np.float64] | None],
    *,
    count: int,
    same: bool,
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    """Evaluate one paired batch through the retained coordinate/mode kernel."""
    inputs = _direction_slice(components[:2], 0, count)
    other_inputs = None if same else _direction_slice(components[2:], 0, count)
    if inputs or other_inputs:
        return baseline._second_order_response(inputs, other_inputs)
    snapshot = baseline.snapshot
    zero = (jnp.zeros((snapshot.design.p + snapshot.design.q + snapshot.state.theta.size, count)),
            jnp.zeros((snapshot.design.q, count)))
    return zero, zero, zero
