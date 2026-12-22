"""Input partials, scalar adjoints and bounded first/mixed state derivatives."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import TYPE_CHECKING

from numpy.typing import ArrayLike, NDArray
import jax
import jax.numpy as jnp
import numpy as np

from nudge.fitted.inputs import Inputs
from nudge.sensitivity.implicit_derivatives import second_directional
from nudge.sensitivity.estimating_equations import inner_equations

if TYPE_CHECKING:
    from nudge.sensitivity.baseline import FittedBaseline


def _inner_weight_equation(
    baseline: FittedBaseline,
) -> tuple[Callable[[jax.Array], jax.Array], jax.Array]:
    """Return inner equations as a function of weights, with state and offsets fixed."""
    snapshot = baseline.snapshot
    state, inputs = snapshot.state, snapshot.inputs

    def inner(raw: jax.Array) -> jax.Array:
        return inner_equations(state.theta, state.beta, state.u, inputs.replace(weights=raw), snapshot)

    return inner, inputs.weights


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


def complete_directions(inputs: Inputs, directions: Mapping[str, jax.Array]) -> Inputs:
    """Expand a sparse direction batch only where JAX needs a full tangent."""
    zero = jnp.zeros_like(next(iter(directions.values())))
    return type(inputs)(*(directions.get(name, zero) for name in inputs._fields))


def _active_equations(
    baseline: FittedBaseline, names: Iterable[str],
) -> tuple[Callable[..., jax.Array], jax.Array, dict[str, jax.Array]]:
    """Leave inactive inputs constant in every JVP, including mixed derivatives."""
    psi, inputs = baseline.snapshot.point

    def equation(state: jax.Array, active: dict[str, jax.Array]) -> jax.Array:
        return baseline.equations(state, inputs.replace(**active))

    return equation, psi, {name: getattr(inputs, name) for name in names}


def linearize_inputs(baseline: FittedBaseline, directions: Mapping[str, jax.Array]) -> jax.Array:
    """Differentiate all active nonweight inputs in one forward pass."""
    equation, psi, values = _active_equations(baseline, directions)
    return jax.vmap(lambda d: jax.jvp(lambda x: equation(psi, x), (values,), (d,))[1])(directions).T


def transpose_inputs(
    baseline: FittedBaseline,
    equation_cotangent: jax.Array,
    *,
    wrt: str = "weights",
) -> jax.Array:
    """Apply G_x.T for one named input without constructing casewise state columns."""
    if wrt != "weights":
        equation, psi, values = _active_equations(baseline, [wrt])
        _, pullback = jax.vjp(lambda x: equation(psi, x), values)
        return pullback(equation_cotangent)[0][wrt]
    inner, weights = _inner_weight_equation(baseline)
    _, pullback = jax.vjp(inner, weights)
    size = baseline.inner_size
    return (pullback(equation_cotangent[:size])[0]
            + baseline.outer.S_out_weights.T @ equation_cotangent[size:])


def input_partials(
    baseline: FittedBaseline,
    indices: jax.Array | NDArray[np.int32] | None = None,
    *,
    wrt: str = "weights",
    directions: Mapping[str, jax.Array] | None = None,
) -> jax.Array:
    """Sum selected columns or joint directions before a single state solve."""
    if indices is not None:
        if wrt == "weights":
            return linearize_case_weights(baseline, indices)
        directions = {wrt: jax.nn.one_hot(indices, baseline.snapshot.design.n_obs, dtype=jnp.float64)}
    if not directions:
        return jnp.zeros((baseline.snapshot.point[0].size, 0))
    active = dict(directions)
    weights = active.pop("weights", None)
    if weights is None:
        return linearize_inputs(baseline, active)
    partial = linearize_case_weights(baseline, None, directions=weights)
    return partial + linearize_inputs(baseline, active) if active else partial


def first_state_derivatives(
    baseline: FittedBaseline,
    indices: jax.Array | None = None,
    *,
    wrt: str = "weights",
    directions: Mapping[str, jax.Array] | None = None,
) -> jax.Array:
    """Solve G_Psi dPsi = -G_x dx."""
    partial = baseline._input_partials(indices, wrt=wrt, directions=directions)
    return baseline.solve(-partial) if partial.shape[1] else partial


def mixed_equation_rhs(
    baseline: FittedBaseline,
    left: jax.Array,
    right: jax.Array,
    left_inputs: Mapping[str, jax.Array],
    right_inputs: Mapping[str, jax.Array],
) -> jax.Array:
    """Contract the second derivative with two batched state/input directions."""
    equation, psi, active = _active_equations(baseline, left_inputs.keys() | right_inputs.keys())
    zero = jnp.zeros_like(next(iter(left_inputs.values())))

    def tangent(state: jax.Array, directions: Mapping[str, jax.Array]):
        return state.T, {name: directions.get(name, zero) for name in active}

    return jax.vmap(lambda s, t: second_directional(equation, (psi, active), s, t))(
        tangent(left, left_inputs), tangent(right, right_inputs),
    ).T


def input_batches(
    baseline: FittedBaseline,
    *,
    indices: NDArray[np.int32] | None = None,
    directions: NDArray[np.float64] | None = None,
    wrt: str = "weights",
) -> Iterator[tuple[int, int, dict[str, object]]]:
    """Slice validated inputs; numerical work stays inside the retained kernels."""
    values = indices if indices is not None else directions
    assert values is not None
    count = len(values)
    size = baseline.snapshot.settings.first_order_batch_size
    for start in range(0, count, size):
        stop = min(start + size, count)
        block = values[start:stop]
        if indices is not None:
            yield start, stop, {"indices": block, "wrt": wrt}
        else:
            yield start, stop, {"directions": {wrt: block}}


def active_directions(
    components: Mapping[str, NDArray[np.float64]],
) -> dict[str, NDArray[np.float64]]:
    """Let the compiled kernel transfer just the nonzero host arrays."""
    return {name: values for name, values in components.items() if np.any(values)}


def second_order_batch(
    baseline: FittedBaseline,
    components: Mapping[str, NDArray[np.float64]],
    other_components: Mapping[str, NDArray[np.float64]] | None,
    *,
    count: int,
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    """Evaluate one paired batch through the retained coordinate/mode kernel.

    ``other_components=None`` repeats the primary direction.
    """
    inputs = active_directions(components)
    other_inputs = None if other_components is None else active_directions(other_components)
    if inputs or other_inputs:
        return baseline._second_order_response(inputs, other_inputs)
    snapshot = baseline.snapshot
    zero = (jnp.zeros((snapshot.point[0].size, count)),
            jnp.zeros((snapshot.design.q, count)))
    return zero, zero, zero
