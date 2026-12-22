"""Differentiable inputs, separate from the fitted design and trial metadata."""

from __future__ import annotations

from typing import NamedTuple

from jax import Array


class Inputs(NamedTuple):
    """Immutable fitted-row arrays. Responses use proportions for binomial data."""

    weights: Array
    offsets: Array
    responses: Array

    def replace(self, **updates: Array) -> Inputs:
        """Return a new value with the named leaves replaced."""
        return self._replace(**updates)


class TargetValues(NamedTuple):
    """Fitted coordinates, model-scale random effects and live observation inputs."""

    beta: Array
    u: Array
    theta: Array
    b: Array
    inputs: Inputs
