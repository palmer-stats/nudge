"""Supported families, fitted approximations and response interpretation."""

from __future__ import annotations

from dataclasses import dataclass

from jax.scipy.special import gammaln
from numpy.typing import ArrayLike
import jax
import jax.numpy as jnp
import numpy as np

from nudge.runtime import configure
from nudge.validation import float_vector

_LINKS = {"gaussian": "identity", "binomial": "logit", "poisson": "log"}


@dataclass(frozen=True)
class GLMMFamily:
    """Supported family and its canonical link."""

    name: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("family must be a string.")
        name = self.name.lower()
        if name not in _LINKS:
            raise ValueError(f"Unsupported family: {self.name}")
        object.__setattr__(self, "name", name)

    @property
    def link(self) -> str:
        return _LINKS[self.name]


def _normalize_mode(mode: str | None) -> str:
    if mode is not None and not isinstance(mode, str):
        raise TypeError("mode must be a string or None.")
    if mode is not None and mode.upper() != "ML":
        raise ValueError("Only ML fits are supported; REML is unsupported.")
    return "ML"


def _validate_n_agq(n_agq: int | np.integer | None) -> int | None:
    if n_agq is None:
        return None
    if isinstance(n_agq, (bool, np.bool_)) or not isinstance(n_agq, (int, np.integer)):
        raise TypeError("n_agq must be the integer 0 or 1.")
    value = int(n_agq)
    if value not in (0, 1):
        raise ValueError("n_agq must be 0 or 1; adaptive quadrature above 1 is unsupported.")
    return value


def _normalize_fit_options(
    family: GLMMFamily | str,
    mode: str | None,
    n_agq: int | np.integer | None,
) -> tuple[GLMMFamily, str, int | None]:
    """Validate the supported family and fitted approximation in one place."""
    family = family if isinstance(family, GLMMFamily) else GLMMFamily(family)
    mode = _normalize_mode(mode)
    n_agq = _validate_n_agq(n_agq)
    if family.name == "gaussian":
        if n_agq is not None:
            raise ValueError("n_agq is only valid for non-Gaussian models.")
    elif n_agq is None:
        n_agq = 1
    return family, mode, n_agq


def _response_vector(raw: ArrayLike, name: str) -> jax.Array:
    if jnp.iscomplexobj(raw):
        raise ValueError(f"Normalized response {name} must be real-valued.")
    value = (jnp.asarray(raw, dtype=jnp.float64) if isinstance(raw, jax.Array)
             else jnp.array(raw, dtype=jnp.float64, copy=True))
    if value.ndim != 1 or not bool(jnp.all(jnp.isfinite(value))):
        raise ValueError(f"Normalized response {name} must be a finite one-dimensional vector.")
    return value


@dataclass(frozen=True, eq=False)
class NormalizedResponse:
    """Immutable numerical response, fixed trials and per-trial constants."""

    y: jax.Array
    trials: jax.Array
    weight_scale: jax.Array
    likelihood_constant: jax.Array
    binomial_trials_from_weights: bool

    def __post_init__(self) -> None:
        configure()
        y = _response_vector(self.y, "y")
        trials = _response_vector(self.trials, "trials")
        weight_scale = _response_vector(self.weight_scale, "weight_scale")
        constant = _response_vector(self.likelihood_constant, "likelihood_constant")
        if not (y.shape == trials.shape == weight_scale.shape == constant.shape):
            raise ValueError("Normalized response fields must have the same length.")
        if bool(jnp.any(trials < 0)) or bool(jnp.any(weight_scale < 0)):
            raise ValueError("Normalized trials and weight scaling must be nonnegative.")
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "trials", trials)
        object.__setattr__(self, "weight_scale", weight_scale)
        object.__setattr__(self, "likelihood_constant", constant)


def _binomial_constant(trials: jax.Array, successes: jax.Array, failures: jax.Array) -> jax.Array:
    log_choose = gammaln(trials + 1) - gammaln(successes + 1) - gammaln(failures + 1)
    return log_choose / jnp.where(trials > 0, trials, 1.)


def normalize_response(
    response: ArrayLike,
    family: GLMMFamily,
    *,
    n_obs: int,
    weights: ArrayLike | None = None,
) -> NormalizedResponse:
    """Decode vectors or binomial counts; weights on proportions specify trials."""
    configure()
    weights = float_vector(weights, "weights", n_obs)
    if weights is not None and np.any(weights < 0):
        raise ValueError("weights must be nonnegative.")
    raw = np.asarray(response)
    if raw.ndim == 2 and raw.shape[1] == 2:
        if family.name != "binomial":
            raise ValueError("Count-pair responses require the binomial family.")
        successes = float_vector(raw[:, 0], "successes", n_obs)
        failures = float_vector(raw[:, 1], "failures", n_obs)
        if np.any(successes < 0) or np.any(failures < 0):
            raise ValueError("Binomial successes/failures must be non-negative.")
        if not (np.any(successes > 0) or np.any(failures > 0)):
            raise ValueError("Binomial trials are all zero; at least one trial is required.")
        s, f = jnp.array(successes, copy=True), jnp.array(failures, copy=True)
        trials = s + f
        y = s / jnp.where(trials > 0, trials, 1.)
        return NormalizedResponse(y, trials, trials, _binomial_constant(trials, s, f), False)

    raw_y = float_vector(response, "response", n_obs)
    if raw_y is None:
        raise ValueError("Response vector is required.")
    if family.name == "binomial" and (np.any(raw_y < 0) or np.any(raw_y > 1)):
        raise ValueError("Binomial response must be 0/1 or proportions in [0, 1].")
    if family.name == "poisson" and np.any(raw_y < 0):
        raise ValueError("Poisson response must be non-negative.")
    if family.name == "binomial" and not np.all((raw_y == 0) | (raw_y == 1)):
        if weights is None:
            raise ValueError("Binomial proportions require weights to specify trials.")
        if not np.any(weights > 0):
            raise ValueError("Binomial trials are all zero; at least one trial is required.")
        # Reconstructing trials from two rounded counts can move an exact endpoint outside [0, 1].
        trials = jnp.array(weights, copy=True)
        y = jnp.where(trials > 0, jnp.array(raw_y, copy=True), 0.)
        constant = _binomial_constant(trials, y * trials, (1 - y) * trials)
        return NormalizedResponse(y, trials, jnp.ones_like(trials), constant, True)

    y = jnp.array(raw_y, copy=True)
    ones = jnp.ones(n_obs, dtype=jnp.float64)
    constant = gammaln(y + 1) if family.name == "poisson" else jnp.zeros(n_obs, dtype=jnp.float64)
    return NormalizedResponse(y, ones, ones, constant, False)
