"""Owned Hu solves, matrix actions and bounded log-determinant derivatives."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, cast

from jax import lax
from numpy.typing import ArrayLike
import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from nudge.sensitivity.snapshot import FittedSnapshot


def logdet_hu_gradients(
    theta: jax.Array,
    u: jax.Array,
    effective_curvature: jax.Array,
    dcurvature_deta: jax.Array | None,
    snapshot: FittedSnapshot,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Partial theta/beta/u gradients using one live prepared curvature.

    Accumulate traces and leverage in bounded blocks at the fixed factor.
    """
    m_theta, q = int(theta.size), snapshot.design.q
    n_obs = snapshot.design.n_obs
    zt_csc = snapshot.ops.Zt_csc
    max_nnz = zt_csc.max_column_nnz
    settings = snapshot.settings
    if (q <= n_obs
        and max(q * q, n_obs * max_nnz**2) <= settings.hu_inverse_max_entries):
        # For n >> q, use q basis solves and sparse quadratic forms.
        # solve_hu retains the factor and all implicit matrix/weight tangents.
        Hu_inverse = solve_hu(theta, effective_curvature, jnp.eye(q, dtype=jnp.float64), snapshot)
        indices, values = zt_csc.column_entries(jnp.arange(n_obs, dtype=jnp.int32))

        def leverage_at(th: jax.Array) -> jax.Array:
            covariance = snapshot.ops.apply_lambda(th, Hu_inverse)
            covariance = snapshot.ops.apply_lambda(th, covariance.T).T
            entries = covariance[indices[:, :, None], indices[:, None, :]]
            return jnp.sum(
                values[:, :, None] * values[:, None, :] * entries, axis=(1, 2)
            )

        # Hu_inverse and effective_curvature are fixed for this partial theta derivative;
        # subsequent JVPs differentiate both captured arrays.
        leverage, pullback = jax.vjp(leverage_at, theta)
        logdet_theta = pullback(effective_curvature)[0]
        leverage_eta = None if dcurvature_deta is None else leverage * dcurvature_deta
    else:
        block_size = min(settings.hu_trace_block_size, n_obs)
        local_idx = jnp.arange(block_size, dtype=jnp.int32)

        def trace_block(
            carry: tuple[jax.Array, jax.Array | None],
            block: jax.Array,
        ) -> tuple[tuple[jax.Array, jax.Array | None], None]:
            lambda_total, leverage_eta = carry
            idx = block * block_size + local_idx
            valid = idx < n_obs
            safe = jnp.where(valid, idx, 0)
            zt = zt_csc.gather_columns(safe)
            v, pullback = jax.vjp(lambda th: snapshot.ops.apply_lambda_t(th, zt), theta)
            Hu_inv_v = solve_hu(theta, effective_curvature, v, snapshot)
            selected_weights = jnp.where(valid, effective_curvature[safe], 0.0)
            contribution = pullback(Hu_inv_v * selected_weights[None, :])[0]
            if dcurvature_deta is not None:
                leverage = jnp.sum(v * Hu_inv_v, axis=0)
                leverage_eta = cast(jax.Array, leverage_eta).at[safe].add(
                    jnp.where(valid, leverage * dcurvature_deta[safe], 0.0)
                )
            return (lambda_total + contribution, leverage_eta), None

        (lambda_total, leverage_eta), _ = lax.scan(
            trace_block,
            (jnp.zeros(m_theta, dtype=jnp.float64),
             None if dcurvature_deta is None else jnp.zeros(n_obs, dtype=jnp.float64)),
            jnp.arange((n_obs + block_size - 1) // block_size, dtype=jnp.int32),
        )
        logdet_theta = 2.0 * lambda_total

    if leverage_eta is None:
        return logdet_theta, jnp.zeros(snapshot.design.p), jnp.zeros(q)
    zt_leverage = snapshot.ops.apply_z_transpose(leverage_eta)
    _, pullback = jax.vjp(lambda th: snapshot.ops.apply_lambda(th, u), theta)
    return (
        logdet_theta + pullback(zt_leverage)[0],
        snapshot.design.X.T @ leverage_eta,
        snapshot.ops.apply_lambda_t(theta, zt_leverage),
    )


def apply_hu(
    theta: jax.Array,
    effective_curvature: jax.Array,
    snapshot: FittedSnapshot,
    vec: jax.Array,
) -> jax.Array:
    """Apply Hu using case-weighted row curvature after working safeguards."""
    # Coordinates, curvature and RHS are normalized by the solve/preparation
    # boundary. Sparse products own validation of their array-like operands.
    inner = snapshot.ops.apply_lambda(theta, vec)
    z = snapshot.ops.apply_z(inner)
    weighted = effective_curvature * z if z.ndim == 1 else effective_curvature[:, None] * z
    zt = snapshot.ops.apply_z_transpose(weighted)
    outer = snapshot.ops.apply_lambda_t(theta, zt)
    return vec + outer



def solve_hu(
    theta: ArrayLike,
    effective_curvature: ArrayLike,
    rhs: ArrayLike,
    snapshot: FittedSnapshot,
) -> jax.Array:
    """Apply the prepared inverse with live theta and effective-curvature derivatives.

    Primal coordinates/curvature must describe this snapshot. Arbitrary-state
    solves require a new fitted state and factor.
    """
    theta_arr = jnp.asarray(theta, dtype=jnp.float64)
    curvature_arr = jnp.asarray(effective_curvature, dtype=jnp.float64)
    rhs_arr = jnp.asarray(rhs, dtype=jnp.float64)
    vector = rhs_arr.ndim == 1
    if vector:
        rhs_arr = rhs_arr[:, None]

    def matvec(x: jax.Array) -> jax.Array:
        return apply_hu(theta_arr, curvature_arr, snapshot, x)

    def solve_fn(_matvec: Callable[[jax.Array], jax.Array], b: jax.Array) -> jax.Array:
        return jax.pure_callback(
            snapshot.solve_factor, jax.ShapeDtypeStruct(b.shape, jnp.float64),
            b, vmap_method="expand_dims",
        )

    result = lax.custom_linear_solve(
        matvec,
        rhs_arr,
        solve_fn,
        symmetric=True,
    )
    return result[:, 0] if vector else result
