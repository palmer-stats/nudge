"""Validated additive changes relative to the original fitted inputs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

from numpy.typing import ArrayLike, NDArray
import numpy as np

from nudge.api.validation import _keep_fraction, _real, _rows, require_case_weights
from nudge.validation import float_vector

if TYPE_CHECKING:
    from nudge.api.model import SensitivityModel


@dataclass(frozen=True, eq=False)
class Change:
    """Factory-created edit; construct through the owning model's change methods."""
    _owner: SensitivityModel = field(repr=False)
    _weights: tuple[tuple[int, float], ...] = field(repr=False)
    _offsets: tuple[tuple[int, float], ...] = field(repr=False)
    _weight_values: tuple[tuple[int, float], ...] = field(default=(), repr=False)

    def __repr__(self) -> str:
        return f"Change(weight_rows={len(self._weights)}, offset_rows={len(self._offsets)})"

    def directions(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Copy additive weight and offset deltas in fitted-row order."""
        n = self._owner.design.n_obs
        weights, offsets = np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
        for entries, array in ((self._weights, weights), (self._offsets, offsets)):
            for i, delta in entries:
                array[i] = delta
        return weights, offsets

    def inputs(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Copy changed raw weights and total offsets, retaining exact keep endpoints."""
        dw, do = self.directions()
        weights = np.asarray(self._owner.design.weights) + dw
        for row, value in self._weight_values:
            weights[row] = value
        return weights, np.asarray(self._owner.design.offset) + do


def change(
    model: SensitivityModel,
    *,
    weight_deltas: Mapping[int | np.integer, ArrayLike] | ArrayLike | None = None,
    offset_deltas: Mapping[int | np.integer, ArrayLike] | ArrayLike | None = None,
) -> Change:
    """Describe additive deltas as {fitted_row: delta} or dense fitted-row vectors."""
    components: list[tuple[tuple[int, float], ...]] = []
    for values, name in (
        (weight_deltas, "weight_deltas"),
        (offset_deltas, "offset_deltas"),
    ):
        if values is None:
            components.append(())
            continue
        if not isinstance(values, Mapping):
            if np.asarray(values).dtype.kind == "b":
                raise TypeError(f"{name} must be real numeric deltas, not booleans.")
            array = float_vector(values, name, model.design.n_obs)
            indices = np.flatnonzero(array)
            # Keep an explicit zero edit valid, just as with sparse mappings.
            if not indices.size and array.size:
                indices = np.array([0])
            components.append(tuple((int(i), float(array[i])) for i in indices))
            continue
        items = tuple(values.items())
        indices = _rows(model, [cast(int, i) for i, _ in items], unique=True)
        entries = []
        for i, (_, value) in zip(indices, items, strict=True):
            delta = _real(value, name)
            entries.append((int(i), delta))
        components.append(tuple(entries))
    return _build_change(model, *components)


def _build_change(
    model: SensitivityModel,
    weights: tuple[tuple[int, float], ...] = (),
    offsets: tuple[tuple[int, float], ...] = (),
    *,
    weight_values: tuple[tuple[int, float], ...] = (),
) -> Change:
    """Check endpoints of normalized entries and build one additive change."""
    components = (weights, offsets)
    if not any(components):
        raise ValueError("Supply at least one row edit; an explicit zero delta is allowed.")
    for entries, name, baseline in (
        (weights, "weight_deltas", model.design.weights),
        (offsets, "offset_deltas", model.design.offset),
    ):
        baseline_values = np.asarray(baseline)
        for i, delta in entries:
            endpoint = float(baseline_values[i]) + delta
            if not np.isfinite(endpoint) or (name == "weight_deltas" and endpoint < 0):
                raise ValueError(f"Invalid finite endpoint for {name} at row {i}.")
    if any(v != 0 for _, v in weights):
        require_case_weights(model.design)
    return Change(model, *components, weight_values)


def weight_change(model: SensitivityModel, *, rows: ArrayLike, keep: ArrayLike) -> Change:
    """Retain a fraction of each selected row's ORIGINAL weight (0 <= keep <= 1).

    rows uses zero-based fitted positions. keep=0 is zero weighting, not
    literal row deletion for Gaussian models. The selected rows change jointly.
    """
    keep = _keep_fraction(keep)
    selected = _rows(model, rows, unique=True, nonempty=True)
    w = np.asarray(model.design.weights)
    return _build_change(model, weights=tuple((int(i), (keep - 1.) * float(w[i])) for i in selected),
                         weight_values=tuple((int(i), keep * float(w[i])) for i in selected))


def offset_change(model: SensitivityModel, *, rows: ArrayLike, add: ArrayLike) -> Change:
    """Describe a joint additive offset change on the linear-predictor scale."""
    add = _real(add, "add")
    selected = _rows(model, rows, unique=True, nonempty=True)
    return _build_change(model, offsets=tuple((int(i), add) for i in selected))
