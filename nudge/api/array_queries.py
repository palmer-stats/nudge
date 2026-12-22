"""Validated array queries and result conversion at the public boundary."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import cast
from weakref import ref

from jax import Array
from numpy.typing import ArrayLike, NDArray
import numpy as np

from nudge.api.model import SensitivityModel
from nudge.api.changes import Change
from nudge.api.targets import Target
from nudge.api.validation import (
    ResponseUnits, _direction_arrays, _input_direction, require_case_weights, require_input_rows,
    require_model_owner, response_divisor,
)
from nudge.sensitivity import derivatives
from nudge.sensitivity.baseline import FittedBaseline
from nudge.validation import _validated_indices


@dataclass(frozen=True)
class CasewiseSensitivity:
    """Casewise derivatives with one row per requested observation."""

    indices: NDArray[np.int32]
    beta: NDArray[np.float64]
    u: NDArray[np.float64]
    theta: NDArray[np.float64]
    b: NDArray[np.float64]


@dataclass(frozen=True)
class DirectionalSensitivity:
    """Fitted-state derivatives with one row per supplied input direction."""

    beta: NDArray[np.float64]
    u: NDArray[np.float64]
    theta: NDArray[np.float64]
    b: NDArray[np.float64]


@dataclass(frozen=True)
class SecondOrderSensitivity:
    """Paired first derivatives and the mixed second derivative, one row per pair.

    When all other-direction inputs are omitted, ``other_first is first``.
    Their NumPy arrays are shared and writable; copy an array before modifying
    it independently.
    """

    first: DirectionalSensitivity
    other_first: DirectionalSensitivity
    second: DirectionalSensitivity


@dataclass(frozen=True)
class ScalarSensitivity:
    """Scalar baseline value and derivatives in raw observation-weight order."""

    value: float
    weight_gradient: NDArray[np.float64]


def _require_prepared(model: SensitivityModel) -> None:
    if not isinstance(model, SensitivityModel):
        raise TypeError("prepared must come from prepare_sensitivity_model(...).")


def _validate_changes(model: SensitivityModel, changes: Sequence[Change]) -> None:
    if not len(changes):
        raise ValueError("Supply at least one Change.")
    for change in changes:
        require_model_owner(model, change, Change)
    if any(change._weights for change in changes):
        require_case_weights(model.design)


Components = dict[str, NDArray[np.float64]]


def _direction_batches(
    components: Components,
    *,
    count: int,
    batch_size: int,
    changes: Sequence[Change] | None = None,
) -> Iterator[tuple[int, int, Components]]:
    """Expand sparse edits in host memory for the current batch only."""
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        if changes is None:
            batch = {name: a[start:stop] for name, a in components.items()}
        else:
            batch = {}
            for row, change in enumerate(changes[start:stop]):
                for name, entries in change._edits().items():
                    if not entries:
                        continue
                    if name not in batch:
                        batch[name] = np.zeros((stop - start, change._owner.design.n_obs))
                    for i, delta in entries:
                        batch[name][row, i] = delta
        yield start, stop, batch


def _result_arrays(baseline: FittedBaseline, count: int) -> dict[str, NDArray[np.float64]]:
    return {name: np.empty((count, size), dtype=np.float64)
            for name, size in (("beta", baseline.snapshot.design.p), ("u", baseline.snapshot.design.q),
                               ("theta", baseline.snapshot.state.theta.size), ("b", baseline.snapshot.design.q))}


def _put_blocks(
    destination: Mapping[str, NDArray[np.float64]],
    coordinates: Array | NDArray[np.float64],
    b: Array | NDArray[np.float64],
    start: int,
    stop: int,
) -> None:
    p, q = destination["beta"].shape[1], destination["u"].shape[1]
    # Trim any padding after the transfer. Slicing device arrays dispatches
    # a separate operation for each output and short final batch length.
    count = stop - start
    coordinate_rows = np.asarray(coordinates, dtype=np.float64).T[:count]
    modes = np.asarray(b, dtype=np.float64).T[:count]
    for name, value in (("beta", coordinate_rows[:, :p]), ("u", coordinate_rows[:, p:p + q]),
                        ("theta", coordinate_rows[:, p + q:]), ("b", modes)):
        if not np.isfinite(value).all():
            raise ValueError(f"Non-finite sensitivity result in {name}.")
        destination[name][start:stop] = value


def _first_order_arrays(
    baseline: FittedBaseline,
    *,
    indices: NDArray[np.int32] | None = None,
    directions: NDArray[np.float64] | None = None,
    wrt: str = "weights",
    changes: Sequence[Change] | None = None,
) -> dict[str, NDArray[np.float64]]:
    if indices is not None:
        query_indices, inverse = np.unique(indices, return_inverse=True)
        count = len(query_indices)
    elif changes is not None:
        count = len(changes)
    else:
        assert directions is not None
        count = len(directions)
    arrays = _result_arrays(baseline, count)
    if directions is not None and not np.any(directions):
        for value in arrays.values():
            value.fill(0.)
        return arrays
    if changes is None:
        batches = derivatives.input_batches(
            baseline, indices=None if indices is None else query_indices,
            directions=directions, wrt=wrt,
        )
    else:
        def change_batches() -> Iterator[tuple[int, int, dict[str, object]]]:
            for start, stop, batch in _direction_batches({}, count=count, changes=changes,
                    batch_size=baseline.snapshot.settings.first_order_batch_size):
                active = derivatives.active_directions(batch)
                yield start, stop, {"directions": active} if active else {}
        batches = change_batches()
    for start, stop, inputs in batches:
        if inputs:
            coordinates, b = baseline._first_order_response(**inputs)
            assert b is not None
            _put_blocks(arrays, coordinates, b, start, stop)
        else:
            for value in arrays.values():
                value[start:stop] = 0.
    if indices is not None and not np.array_equal(indices, query_indices):
        arrays = {name: value[inverse] for name, value in arrays.items()}
    return arrays


def compute_directional_sensitivity(
    prepared: SensitivityModel,
    directions: ArrayLike | None = None,
    *,
    changes: Sequence[Change] | None = None,
) -> DirectionalSensitivity:
    """Return state derivatives for weight arrays or joint changes."""
    if changes is not None:
        _require_prepared(prepared)
        if directions is not None:
            raise ValueError("Supply changes or directions, not both.")
        _validate_changes(prepared, changes)
        return DirectionalSensitivity(**_first_order_arrays(prepared._baseline, changes=changes))
    if directions is None:
        raise ValueError("Supply changes or directions.")
    return cast(DirectionalSensitivity, _state_sensitivity(prepared, "weights", None, directions))


def _state_sensitivity(
    prepared: SensitivityModel, wrt: str, indices: ArrayLike | None, directions: ArrayLike | None,
    response_units: ResponseUnits | None = None,
) -> CasewiseSensitivity | DirectionalSensitivity:
    """All native inputs use the same selectors and bounded first-order kernels."""
    _require_prepared(prepared)
    divisor = response_divisor(prepared, response_units, supplied=wrt == "responses")
    if directions is not None:
        if indices is not None:
            raise ValueError("Supply indices or directions, not both.")
        array = _input_direction(prepared.design, directions, wrt, divisor=divisor)
        return DirectionalSensitivity(**_first_order_arrays(prepared._baseline, directions=array, wrt=wrt))
    n = prepared.design.n_obs
    selected = np.arange(n, dtype=np.int32) if indices is None else _validated_indices(indices, n)
    require_input_rows(prepared.design, wrt, selected)
    arrays = _first_order_arrays(prepared._baseline, indices=selected, wrt=wrt)
    if divisor is not None:
        for values in arrays.values():
            values /= divisor[selected, None]
    return CasewiseSensitivity(indices=selected.copy(), **arrays)


def compute_scalar_sensitivity(
    prepared: SensitivityModel,
    target: Target,
) -> ScalarSensitivity:
    """Return a same-model target's value and all raw-weight derivatives."""
    _require_prepared(prepared)
    require_model_owner(prepared, target, Target)
    baseline = prepared._baseline
    require_case_weights(baseline.snapshot.design)
    target_derivatives = target._derivatives
    gradient = target_derivatives.input_gradient()
    result = np.array(gradient, dtype=np.float64, copy=True)
    if not np.isfinite(result).all():
        raise ValueError("Scalar weight derivatives must be finite.")
    return ScalarSensitivity(target_derivatives.value, result)


def compute_second_order_sensitivity(
    prepared: SensitivityModel,
    *,
    changes: Sequence[Change] | None = None,
    weight_directions: ArrayLike | None = None,
    offset_directions: ArrayLike | None = None,
    response_directions: ArrayLike | None = None,
    other_weight_directions: ArrayLike | None = None,
    other_offset_directions: ArrayLike | None = None,
    other_response_directions: ArrayLike | None = None,
    response_units: ResponseUnits | None = None,
) -> SecondOrderSensitivity:
    """Differentiate jointly in additive weight, offset and response directions.

    Supply model-owned changes in result-row order, or direction arrays with
    shape (k, n). Changes cannot be combined with primary direction arrays.
    Missing components are zero.
    If all other_* inputs are omitted, compute directional second derivatives.
    Otherwise pair corresponding rows; do not form all pair combinations.
    The `second` result contains the derivative, not half the Taylor correction.
    Safeguard and boundary activity is reported in prepared.diagnostics().
    """
    _require_prepared(prepared)
    divisor = response_divisor(prepared, response_units, supplied=(
        response_directions is not None or other_response_directions is not None))
    primary = _direction_arrays(prepared.design, dict(weights=weight_directions,
        offsets=offset_directions, responses=response_directions), divisor)
    other = _direction_arrays(prepared.design, dict(weights=other_weight_directions,
        offsets=other_offset_directions, responses=other_response_directions), divisor, other=True)
    if changes is not None:
        if primary:
            raise ValueError("Supply changes or primary direction arrays, not both.")
        _validate_changes(prepared, changes)
        k = len(changes)
    elif primary:
        k = len(next(iter(primary.values())))
    else:
        raise ValueError("Supply at least one primary direction array.")
    if other and len(next(iter(other.values()))) != k:
        if changes is not None:
            raise ValueError("Other direction arrays must have one row per Change.")
        raise ValueError("All supplied direction arrays must have identical shapes.")
    same = not other
    baseline = prepared._baseline
    first_arrays = _result_arrays(baseline, k)
    other_arrays = first_arrays if same else _result_arrays(baseline, k)
    second_arrays = _result_arrays(baseline, k)
    size = baseline.snapshot.settings.second_order_batch_size
    width = min(size, k)
    for start, stop, batch in _direction_batches(primary, count=k, batch_size=size, changes=changes):
        paired = {name: a[start:stop] for name, a in other.items()}
        padding = width - (stop - start)
        if padding:
            for group in (batch, paired):
                for name, value in group.items():
                    group[name] = np.pad(value, ((0, padding), (0, 0)))
        left, right, mixed = derivatives.second_order_batch(baseline, batch, paired or None, count=width)
        outputs = [(first_arrays, left), (second_arrays, mixed)]
        if not same:
            outputs.append((other_arrays, right))
        for destination, (coordinates, modes) in outputs:
            _put_blocks(destination, coordinates, modes, start, stop)
    first = DirectionalSensitivity(**first_arrays)
    other_first = first if same else DirectionalSensitivity(**other_arrays)
    second = DirectionalSensitivity(**second_arrays)
    return SecondOrderSensitivity(first=first, other_first=other_first, second=second)


class TargetCurvature:
    """Retained batch queries for a same-model scalar Target.

    ``evaluate(directions)`` returns first and second derivatives along each
    row of directions, including the target's gradient and Hessian terms.
    """

    def __init__(
        self,
        model: SensitivityModel,
        target: Target,
        *,
        batch_size: int | np.integer | None = None,
    ) -> None:
        _require_prepared(model)
        require_model_owner(model, target, Target)
        batch_size = model.settings.second_order_batch_size if batch_size is None else batch_size
        if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)):
            raise TypeError("batch_size must be a positive integer.")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        baseline = model._baseline
        target_derivatives = target._derivatives
        # Own the factor's lifetime; the compiled callback keeps a weak reference.
        self._snapshot = baseline.snapshot
        self._model = ref(model)
        self._query = target_derivatives._batch_curvature
        self.n = baseline.snapshot.design.n_obs
        self.batch_size = int(batch_size)

    def diagonal(self, indices: ArrayLike | None = None) -> NDArray[np.float64]:
        """Return raw-weight second derivatives in requested row order."""
        selected = _validated_indices(np.arange(self.n) if indices is None else indices, self.n)
        if len(selected):
            require_case_weights(self._snapshot.design)
        result = np.empty(len(selected), dtype=np.float64)
        for start in range(0, len(selected), self.batch_size):
            rows = selected[start:start + self.batch_size]
            basis = np.zeros((len(rows), self.n))
            basis[np.arange(len(rows)), rows] = 1.
            _, result[start:start + len(rows)] = self.evaluate(basis)
        return result

    def evaluate(
        self,
        directions: ArrayLike | None = None,
        *,
        changes: Sequence[Change] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return float64 (first, second) arrays for weight arrays or joint changes.

        N counts fitted rows; second has no Taylor factor of one half.
        """
        components: Components
        if changes is not None:
            if directions is not None:
                raise ValueError("Supply changes or directions, not both.")
            model = self._model()
            if model is None:
                raise ValueError("Changes must belong to this query's prepared model.")
            _validate_changes(model, changes)
            count, components = len(changes), {}
        else:
            if directions is None:
                raise ValueError("Supply changes or directions.")
            directions = _input_direction(self._snapshot.design, directions, "weights")
            count, components = len(directions), {"weights": directions}
        first, second = np.zeros(count), np.zeros(count)
        for start, stop, batch in _direction_batches(components, count=count,
            batch_size=self.batch_size, changes=changes,
        ):
            inputs = derivatives.active_directions(batch)
            if not inputs:
                continue
            padding = self.batch_size - (stop - start)
            if padding:
                inputs = {name: np.pad(value, ((0, padding), (0, 0))) for name, value in inputs.items()}
            slope, curvature = self._query(inputs)
            first[start:stop] = np.asarray(slope)[:stop - start]
            second[start:stop] = np.asarray(curvature)[:stop - start]
        if not np.isfinite(first).all() or not np.isfinite(second).all():
            raise ValueError("Curvature results must be finite.")
        return first, second
