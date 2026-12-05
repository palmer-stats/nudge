"""Inner Hessian and complete fitted-Jacobian/transpose solves."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

from numpy.typing import ArrayLike
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jla

from nudge.sensitivity.random_effect_precision import solve_hu

if TYPE_CHECKING:
    from nudge.sensitivity.baseline import FittedBaseline
    from nudge.sensitivity.snapshot import FittedSnapshot


@dataclass(frozen=True, eq=False)
class InnerSystem:
    """Retain Hu^{-1}R and beta's Schur factor for symmetric inner solves."""

    Hu_inv_R: jax.Array = field(repr=False)
    beta_schur_cholesky: jax.Array = field(repr=False)
    hessian_asymmetry: float

    def solve(
        self,
        theta: jax.Array,
        effective_curvature: jax.Array,
        rhs_beta: jax.Array,
        rhs_u: jax.Array,
        snapshot: FittedSnapshot,
    ) -> tuple[jax.Array, jax.Array]:
        """Differentiate the inner block action using effective curvature and retained factors."""
        X, ops = snapshot.design.X, snapshot.ops

        def action(blocks: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            beta, u = blocks
            eta = X @ beta + ops.apply_z(ops.apply_lambda(theta, u))
            weighted = effective_curvature * eta if eta.ndim == 1 else effective_curvature[:, None] * eta
            return X.T @ weighted, u + ops.apply_lambda_t(theta, ops.apply_z_transpose(weighted))

        def retained_solve(
            _: Callable[[tuple[jax.Array, jax.Array]], tuple[jax.Array, jax.Array]],
            rhs: tuple[jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array]:
            return self.solve_block_system(*rhs, snapshot)

        return jax.lax.custom_linear_solve(
            action, (rhs_beta, rhs_u), retained_solve, symmetric=True,
        )

    def solve_block_system(
        self,
        rhs_beta: jax.Array,
        rhs_u: jax.Array,
        snapshot: FittedSnapshot,
    ) -> tuple[jax.Array, jax.Array]:
        """Solve the positive PIRLS (beta, u) system with retained factors."""

        state = snapshot.state
        Hu_inv_rhs_u = solve_hu(state.theta, cast(jax.Array, state.factor_curvature), rhs_u, snapshot)
        sol_beta = jla.cho_solve((self.beta_schur_cholesky, True), rhs_beta - self.Hu_inv_R.T @ rhs_u)
        sol_u = Hu_inv_rhs_u - self.Hu_inv_R @ sol_beta
        return sol_beta, sol_u


def _rhs_columns(baseline: FittedBaseline, rhs: ArrayLike) -> tuple[jax.Array, bool]:
    rhs = jnp.asarray(rhs)
    n = baseline.snapshot.design.p + baseline.snapshot.design.q + baseline.snapshot.state.theta.size
    if rhs.ndim not in (1, 2) or rhs.shape[0] != n:
        raise ValueError(f"Full fitted-system RHS must have shape ({n},) or ({n}, K).")
    if jnp.iscomplexobj(rhs):
        raise TypeError("Full fitted-system RHS must be real-valued.")
    rhs = jnp.asarray(rhs, dtype=jnp.float64)
    return (rhs[:, None] if rhs.ndim == 1 else rhs), rhs.ndim == 1


def solve(baseline: FittedBaseline, rhs: ArrayLike) -> jax.Array:
    """Solve G_Psi dPsi = rhs; equation rows in, (beta,u,theta) rows out.

    G_Psi may be nonsymmetric; symmetric solves apply only to prepared symmetric blocks.
    """
    rhs, vector = _rhs_columns(baseline, rhs)
    p, q = baseline.snapshot.design.p, baseline.snapshot.design.q
    profile = baseline.outer
    if baseline.snapshot.outer_includes_beta:
        a0 = solve_hu(baseline.snapshot.state.theta, cast(jax.Array, baseline.snapshot.state.factor_curvature), rhs[:q], baseline.snapshot)
    else:
        beta0, u0 = cast(InnerSystem, baseline.snapshot.inner_system).solve_block_system(rhs[:p], rhs[p:p + q], baseline.snapshot)
        a0 = jnp.concatenate((beta0, u0), axis=0)
    outer_rhs = rhs[baseline.inner_size:] - profile.H_out_in @ a0
    c = jla.cho_solve((profile.profile_cholesky, True), outer_rhs)
    a = a0 + profile.dPsi_in_dPsi_out @ c
    result = (jnp.concatenate((c[:p], a, c[p:]), axis=0) if baseline.snapshot.outer_includes_beta
              else jnp.concatenate((a, c), axis=0))
    return result[:, 0] if vector else result


def solve_transpose(baseline: FittedBaseline, rhs: ArrayLike) -> jax.Array:
    """Solve G_Psi.T in (beta,u,theta) column order; return equation-row cotangents."""
    rhs, vector = _rhs_columns(baseline, rhs)
    pullback = jax.linear_transpose(
        lambda value: solve(baseline, value),
        jax.ShapeDtypeStruct(rhs.shape, rhs.dtype),
    )
    result, = pullback(rhs)
    return result[:, 0] if vector else result
