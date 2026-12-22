"""Validated additive changes relative to the original fitted inputs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from typing import TYPE_CHECKING, cast

from numpy.typing import ArrayLike, NDArray
import jax.numpy as jnp
import numpy as np

from nudge.api.validation import (
    ResponseUnits, _numeric_array, _real, _rows, _weight_multiplier, response_divisor,
    validate_input_edits,
)
from nudge.fitted.inputs import Inputs
from nudge.validation import float_vector

if TYPE_CHECKING:
    from nudge.api.model import SensitivityModel

_Deltas = Mapping[int | np.integer, ArrayLike] | ArrayLike | None
_Entries = tuple[tuple[int, float], ...]


def inputs(model: SensitivityModel) -> Inputs:
    """Baseline raw weights, total offsets and normalized responses in fitted order."""
    return model._baseline.snapshot.inputs


@dataclass(frozen=True, eq=False)
class Change:
    """Factory-created edit; construct through the owning model's change methods."""
    _owner: SensitivityModel = field(repr=False)
    _weights: _Entries = field(repr=False)
    _offsets: _Entries = field(repr=False)
    _responses: _Entries = field(default=(), repr=False)
    _endpoint: Inputs | None = field(default=None, repr=False)
    _weight_values: _Entries = field(default=(), repr=False)

    def __repr__(self) -> str:
        return (f"Change(weight_rows={len(self._weights)}, offset_rows={len(self._offsets)}, "
                f"response_rows={len(self._responses)})")

    @property
    def changes_response(self) -> bool:
        return bool(self._responses)

    def _dense(self, entries: _Entries) -> NDArray[np.float64]:
        array = np.zeros(self._owner.design.n_obs, dtype=np.float64)
        for i, delta in entries:
            array[i] = delta
        return array

    def _edits(self) -> dict[str, _Entries]:
        return dict(weights=self._weights, offsets=self._offsets, responses=self._responses)

    def input_deltas(self) -> Inputs:
        """All three additive directions, including zero omitted components."""
        return Inputs(**{name: jnp.asarray(self._dense(entries)) for name, entries in self._edits().items()})

    def input_values(self) -> Inputs:
        """Return the exact endpoint, sharing immutable leaves that did not change."""
        if self._endpoint is not None:
            return self._endpoint
        baseline = self._owner.inputs()
        updated = {}
        for name, entries in self._edits().items():
            if not entries:
                continue
            values = np.array(getattr(baseline, name), copy=True)
            if name == "weights" and self._weight_values:
                # Reconstructing tiny products from a delta can round them to zero.
                for i, weight in self._weight_values:
                    values[i] = weight
            else:
                for i, delta in entries:
                    values[i] += delta
            updated[name] = jnp.asarray(values)
        return baseline.replace(**updated)


def _entries(deltas: NDArray[np.float64]) -> _Entries:
    return tuple((int(i), float(deltas[i])) for i in np.flatnonzero(deltas))


def _response_entries(
    model: SensitivityModel, entries: _Entries | None, units: ResponseUnits | None,
) -> _Entries:
    rows = [i for i, _ in entries or ()] if units is not None else None
    divisor = response_divisor(model, units, supplied=entries is not None, rows=rows)
    if divisor is None or not entries:
        return entries or ()
    return tuple((i, delta / float(m)) for (i, delta), m in zip(entries, divisor, strict=True))


def change(
    model: SensitivityModel,
    *,
    weight_deltas: _Deltas = None,
    offset_deltas: _Deltas = None,
    response_deltas: _Deltas = None,
    response_units: ResponseUnits | None = None,
) -> Change:
    """Describe additive deltas as {fitted_row: delta} or dense fitted-row vectors."""
    supplied = (weight_deltas, offset_deltas, response_deltas)
    if all(v is None or (isinstance(v, Mapping) and not v) for v in supplied):
        raise ValueError("Supply at least one row edit; an explicit zero delta is allowed.")

    def edits(values: _Deltas, name: str) -> _Entries:
        if values is None:
            return ()
        if isinstance(values, Mapping):
            keys = list(values)
            rows = _rows(model, cast(ArrayLike, keys), unique=True)
            return tuple((int(i), delta) for i, key in zip(rows, keys, strict=True)
                         if (delta := _real(values[key], name)) != 0)
        return _entries(float_vector(_numeric_array(values, name), name, model.design.n_obs))

    responses = None if response_deltas is None else edits(response_deltas, "response_deltas")
    return _build_change(model, weights=edits(weight_deltas, "weight_deltas"),
                         offsets=edits(offset_deltas, "offset_deltas"),
                         responses=_response_entries(model, responses, response_units))


def _build_change(
    model: SensitivityModel,
    weights: _Entries = (),
    offsets: _Entries = (),
    responses: _Entries = (),
    *,
    endpoint_values: Inputs | None = None,
    weight_values: _Entries = (),
) -> Change:
    """Check endpoints of normalized entries and build one additive change."""
    if any(not isfinite(v) for _, v in weight_values):
        raise ValueError("Scaled weight endpoints must be finite.")
    result = Change(model, weights, offsets, responses, endpoint_values, weight_values)
    for name, entries in result._edits().items():
        if entries:
            validate_input_edits(model, name, entries, endpoint_values)
    return result


def weight_change(model: SensitivityModel, *, rows: ArrayLike, keep: ArrayLike) -> Change:
    """Multiply each selected original weight by finite keep >= 0.

    rows uses zero-based fitted positions. keep=0 is zero weighting, not
    literal row deletion for Gaussian models. The selected rows change jointly.
    """
    keep = _weight_multiplier(keep)
    selected = _rows(model, rows, unique=True, nonempty=True)
    if keep == 1:
        return _build_change(model)
    w = np.asarray(model.design.weights)
    selected = selected[w[selected] != 0]
    return _build_change(model, weights=tuple((int(i), (keep - 1.) * float(w[i])) for i in selected),
                         weight_values=tuple((int(i), keep * float(w[i])) for i in selected))


def offset_change(model: SensitivityModel, *, rows: ArrayLike, add: ArrayLike) -> Change:
    """Describe a joint additive offset change on the linear-predictor scale."""
    add = _real(add, "add")
    selected = _rows(model, rows, unique=True, nonempty=True)
    return _build_change(model, offsets=tuple((int(i), add) for i in selected) if add else ())


def response_change(
    model: SensitivityModel, *, rows: ArrayLike, add: ArrayLike,
    response_units: ResponseUnits | None = None,
) -> Change:
    """Add to each selected outcome. Binomial defaults to proportion at fixed trials."""
    delta = _real(add, "add")
    selected = _rows(model, rows, unique=True, nonempty=True)
    entries = tuple((int(i), delta) for i in selected) if delta else ()
    return _build_change(model, responses=_response_entries(model, entries, response_units))
