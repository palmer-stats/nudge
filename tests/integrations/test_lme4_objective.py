"""Integration tests for the prepared full-state sensitivity workflow."""

from nudge.constants import CalculationSettings

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import rpy2.robjects as ro
from tests.fixtures.r_datasets import get_dataset_config, load_dataset_frame

import nudge
from nudge.fitted.state import FittedState
from nudge.sensitivity.estimating_equations import outer_equation


jax.config.update("jax_enable_x64", True)


def _as_np(value, *, dtype=np.float64):
    return np.asarray(jax.device_get(value), dtype=dtype)


@pytest.mark.slow
def test_nagq1_outer_score_and_hessian_match_lme4_stage2() -> None:
    cfg = get_dataset_config("cbpp")
    frame = load_dataset_frame(get_dataset_config("cbpp"))
    prepared = nudge.prepare_sensitivity_model(
        formula=cfg.formula,
        data=frame,
        family=cfg.family,
        mode=cfg.mode,
        n_agq=1,
        control=nudge.make_fit_control(family=cfg.family, strict=True),
        settings=CalculationSettings(factor_consistency_tolerance=1e-10),

    )
    result = ro.r(cfg.build_r_script())
    joint_devfun = result.rx2("joint_devfun")
    snapshot = prepared._baseline.snapshot
    beta = _as_np(snapshot.state.beta)
    theta = np.asarray(prepared.theta, dtype=np.float64)
    p_dim = beta.size

    shifted_beta = beta + np.linspace(0.05, 0.15, beta.size)
    # lme4 provides conditional modes at the shifted joint point. Python only
    # imports that state; this independent oracle does not use a production loop.
    r_modes = ro.r("""function(devfun, pars) {
        devfun(pars)
        as.numeric(environment(devfun)$pp$u(1))
    }""")(joint_devfun, ro.FloatVector(np.concatenate([theta, shifted_beta])))
    shifted_bundle = replace(prepared.bundle, fit=replace(
        prepared.bundle.fit, state=FittedState(
            beta=shifted_beta, u=np.asarray(r_modes), theta=theta)))
    shifted = nudge.prepare_sensitivity_model(bundle=shifted_bundle, settings=CalculationSettings(factor_consistency_tolerance=1e-10))
    assert shifted.diagnostics()["outer_stationarity_residual"] > prepared.diagnostics()["outer_stationarity_residual"]
    shifted_snapshot = shifted._baseline.snapshot
    shifted_profile = shifted._baseline.outer
    np.testing.assert_allclose(shifted_snapshot.state.beta, shifted_beta, rtol=0.0, atol=0.0)
    assert np.linalg.norm(_as_np(shifted_snapshot.state.u) - _as_np(snapshot.state.u)) > 1e-6
    outer = np.concatenate([shifted_beta, theta])

    def r_value(outer_value):
        pars = np.concatenate([outer_value[p_dim:], outer_value[:p_dim]])
        return float(np.asarray(joint_devfun(ro.FloatVector(pars.tolist())))[0])

    def central_gradient(point, step=1e-5):
        gradient = np.zeros_like(point)
        for column in range(point.size):
            delta = np.zeros_like(point)
            delta[column] = step
            gradient[column] = (r_value(point + delta) - r_value(point - delta)) / (2.0 * step)
        return gradient

    score = _as_np(
        outer_equation(
            jnp.asarray(theta),
            jnp.asarray(shifted_beta),
            shifted_snapshot.state.u,
            shifted_snapshot.design.weights,
            shifted_snapshot,
            offset=shifted_snapshot.design.offset,
        )
    )
    np.testing.assert_allclose(score, central_gradient(outer), rtol=2e-3, atol=2e-4)
    fixed_beta_theta_hessian = (shifted_profile.profile_cholesky @ shifted_profile.profile_cholesky.T)[-theta.size:, -theta.size:]
    theta_direction = np.ones(theta.size) / np.sqrt(theta.size)
    fixed_beta_direction = np.concatenate([np.zeros(p_dim), theta_direction])
    theta_step = 2e-4
    r_theta_hvp = (
        central_gradient(outer + theta_step * fixed_beta_direction)
        - central_gradient(outer - theta_step * fixed_beta_direction)
    )[-theta.size:] / (2 * theta_step)
    np.testing.assert_allclose(_as_np(fixed_beta_theta_hessian) @ theta_direction,
                               r_theta_hvp, rtol=8e-3, atol=8e-4)
    direction = np.linspace(-0.4, 0.6, outer.size)
    direction /= np.linalg.norm(direction)
    step = 2e-4
    r_hvp = (central_gradient(outer + step * direction) - central_gradient(outer - step * direction)) / (2.0 * step)
    py_hvp = _as_np(shifted_profile.profile_cholesky @ shifted_profile.profile_cholesky.T) @ direction
    np.testing.assert_allclose(py_hvp, r_hvp, rtol=8e-3, atol=8e-4)
