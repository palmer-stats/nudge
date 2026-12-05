"""Working curvature limits and residual activity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from jax import Array
from numpy.typing import ArrayLike
import jax.numpy as jnp

from nudge.constants import CalculationSettings
from nudge.sensitivity.likelihood import _family_curvature, guarded_mean, likelihood_weights

if TYPE_CHECKING:
    from nudge.sensitivity.snapshot import FittedSnapshot


@dataclass(frozen=True, eq=False)
class WorkingState:
    """Effective curvature and frozen row activity at the fitted point."""

    effective_curvature: Array
    mask: Array


def _limited_curvature(curvature: Array, cap: float, *, floor: float) -> Array:
    """Freeze floor/cap derivatives at their boundaries, as in the chain rule."""
    limited = jnp.where(curvature > floor, curvature, floor)
    return jnp.where(limited < cap, limited, cap)


def working_state(
    *,
    family_name: str,
    eta: ArrayLike,
    obs_weights: ArrayLike,
    y: ArrayLike,
    settings: CalculationSettings,
) -> WorkingState:
    """Construct effective curvature and row activity with the supplied policy."""
    cap = cast(float, settings.working_curvature_cap)
    residual_limit = settings.working_residual_limit
    eta = jnp.asarray(eta, dtype=jnp.float64)
    mu = guarded_mean(family_name, eta, settings=settings)
    obs = jnp.asarray(obs_weights, dtype=jnp.float64)
    response = jnp.asarray(y, dtype=jnp.float64)
    curvature = _family_curvature(family_name, mu)
    raw_curvature = obs * curvature
    # Cancel the case weight before division; tiny weights can underflow weighted curvature.
    residual = jnp.where(obs > 0, (response - mu) / curvature, 0)
    limited = _limited_curvature(raw_curvature, cap, floor=settings.working_curvature_floor)
    mask = jnp.abs(residual) < residual_limit
    effective = jnp.where(mask, limited, 0)
    return WorkingState(effective, mask)


def _effective_curvature_from_eta(eta: Array, weights_raw: Array, snapshot: FittedSnapshot) -> Array:
    """Recompute curvature using the prepared baseline's fixed mask and cap."""
    obs = likelihood_weights(snapshot.design, weights_raw)
    mu = guarded_mean(snapshot.family.name, eta, settings=snapshot.settings)
    limited = _limited_curvature(obs * _family_curvature(snapshot.family.name, mu), cast(float, snapshot.settings.working_curvature_cap),
                               floor=snapshot.settings.working_curvature_floor)
    return jnp.where(snapshot.working_state.mask, limited, 0)
