"""Model-bound targets and changes, rankings, effects and derivative queries."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING, Literal, cast, overload

from jax import Array
import jax.numpy as jnp
from numpy.typing import ArrayLike, NDArray
import numpy as np
import pandas as pd

from nudge.api.changes import Change
from nudge.fitted.inputs import Inputs, TargetValues
from nudge.api.perturbations import PathDirection, Perturbation
from nudge.api.reporting import _table, group_codes_and_levels, source_row_names
from nudge.api.targets import Target
from nudge.api.validation import (
    ResponseUnits,
    response_divisor,
    _direction_array,
    _direction_arrays,
    _weight_multiplier,
    _positive_order,
    _rows,
    require_input_rows,
    require_model_owner,
)
from nudge.sensitivity.implicit_derivatives import taylor_coefficient
from nudge.sensitivity.target_projection import (
    direction_pairs,
    project_derivative_series,
    target_case_response,
    target_curvature_matrix,
    target_direction_response,
    target_mixed_response,
)
from nudge.validation import require_finite

if TYPE_CHECKING:
    from nudge.api.array_queries import CasewiseSensitivity, DirectionalSensitivity, SecondOrderSensitivity
    from nudge.api.model import SensitivityModel
    from nudge.lme4.results import Lme4FitResult


def evaluate(
    model: SensitivityModel,
    target: Target,
    *,
    fit: Lme4FitResult | None = None,
    change: Change | None = None,
) -> float:
    """Evaluate a target at baseline or refitted parameters and selected inputs."""
    require_model_owner(model, target, Target)
    values = model.inputs()
    if change is not None:
        require_model_owner(model, change, Change)
        values = change.input_values()
    state = model.fit_state(fit)
    args = TargetValues(jnp.asarray(state["beta"]), jnp.asarray(state["u"]),
                        jnp.asarray(state["theta"]), jnp.asarray(state["b"]), values)
    return float(target._checked_value(args))


@dataclass(frozen=True)
class DerivativeSeries:
    """Actual derivatives with (order,coordinate) axes; target has shape (order,).

    Entry zero is derivative one; Taylor terms divide derivative k by k!.
    """

    beta: NDArray[np.float64]
    u: NDArray[np.float64]
    theta: NDArray[np.float64]
    b: NDArray[np.float64]
    target: NDArray[np.float64] | None
    target_value: float | None

    @property
    def order(self) -> int:
        return self.beta.shape[0]


def _sensitivity_values(
    target: Target,
    *,
    rows: ArrayLike | None = None,
    wrt: str = "weights",
) -> tuple[NDArray[np.int32] | None, float | None, NDArray[np.float64]]:
    model = target._owner
    selected = None if rows is None else _rows(model, rows)
    if selected is not None and not selected.size:
        return selected, None, np.empty(0)
    require_input_rows(model.design, wrt, selected)
    derivatives = target._derivatives
    values = target_case_response(derivatives, selected, wrt=wrt)
    require_finite(derivatives.value, values)
    return selected, derivatives.value, np.asarray(values)


Scenario = Change | Perturbation | PathDirection


def _direction(model: SensitivityModel, value: Scenario) -> Change | PathDirection:
    if isinstance(value, (Perturbation, PathDirection)):
        if value._owner is not model:
            raise ValueError("Perturbation must be created by this prepared model.")
        return value._unit() if isinstance(value, Perturbation) else value
    require_model_owner(model, value, Change)
    return value


def _velocity(value: Change | PathDirection) -> Inputs:
    if isinstance(value, Change):
        return value.input_deltas()
    return value.path._velocity(value.direction)


def _second_projection(
    value: Change | PathDirection,
    output: Target,
    other: Change | PathDirection | None,
) -> tuple[float, float, float, float]:
    same = other is None or other is value
    right = value if other is None else other
    acceleration = None
    if isinstance(value, PathDirection) and isinstance(right, PathDirection) and value.path is right.path:
        acceleration = value.path._mixed(value.direction, right.direction)
    elif not (isinstance(value, Change) and isinstance(right, Change)):
        raise ValueError("Use two changes or define both directions on one joint perturbation map.")
    direction = _velocity(value)
    derivatives = output._derivatives
    first, other_first, mixed = target_mixed_response(
        derivatives, direction, direction if same else _velocity(right), same=same,
    )
    if acceleration is not None:
        mixed += target_direction_response(derivatives, acceleration)
    require_finite(first, other_first, mixed)
    return derivatives.value, float(first), float(other_first), float(mixed)


def _compute_directional_series(
    change: Change | PathDirection,
    *,
    order: int,
    target: Target | None = None,
    include_b: bool = True,
) -> tuple[Array, Array | None, Array | None, float | None]:
    """Compute an already validated path and its requested projections."""
    terms = (change.path._coefficients(change.direction, order)
             if isinstance(change, PathDirection) else change.input_deltas())
    projected = None if target is None else target._derivatives
    baseline = change._owner._baseline
    coordinates = baseline.directional_derivatives(terms, order=order)
    b, h = project_derivative_series(baseline, coordinates, terms, target=projected,
                                     include_b=include_b)
    return coordinates, b, h, None if projected is None else projected.value


@overload
def derivatives(model: SensitivityModel, change: Scenario, *, order: int | np.integer,
                target: Target | None = None) -> DerivativeSeries: ...


@overload
def derivatives(model: SensitivityModel, change: Sequence[Change], *, order: Literal[2],
                target: None = None) -> SecondOrderSensitivity: ...


def derivatives(
    model: SensitivityModel,
    change: Scenario | Sequence[Change],
    *,
    order: int | np.integer,
    target: Target | None = None,
) -> DerivativeSeries | SecondOrderSensitivity:
    """Differentiate one change through order, or a batch of state changes to order two."""
    order = _positive_order(order)
    if isinstance(change, Sequence):
        if order != 2 or target is not None:
            raise ValueError("A batch of changes requires order=2 and no target.")
        from nudge.api.array_queries import compute_second_order_sensitivity
        return compute_second_order_sensitivity(model, changes=change)
    change = _direction(model, change)
    if target is not None:
        require_model_owner(model, target, Target)
    coordinates, b, h, value = _compute_directional_series(change, order=order, target=target)
    baseline = model._baseline
    p, q = baseline.snapshot.design.p, baseline.snapshot.design.q
    return DerivativeSeries(
        beta=np.array(coordinates[:, :p], dtype=np.float64, copy=True),
        u=np.array(coordinates[:, p:p + q], dtype=np.float64, copy=True),
        theta=np.array(coordinates[:, p + q:], dtype=np.float64, copy=True),
        b=np.array(b, dtype=np.float64, copy=True),
        target=None if h is None else np.array(h, dtype=np.float64, copy=True),
        target_value=value,
    )


_SENSITIVITY_SCHEMA = {
    "row": "int64", "source_row": "string", "target": "string",
    "baseline": "float64", "wrt": "string", "derivative": "float64",
}


@overload
def sensitivity(model: SensitivityModel, *, target: Target, rows: ArrayLike | None = None,
                wrt: str | Perturbation = "weights", response_units: ResponseUnits | None = None,
                as_array: Literal[False] = False) -> pd.DataFrame: ...


@overload
def sensitivity(model: SensitivityModel, *, target: Target, rows: ArrayLike | None = None,
                wrt: str | Perturbation = "weights", response_units: ResponseUnits | None = None,
                as_array: Literal[True]) -> NDArray[np.float64]: ...


@overload
def sensitivity(model: SensitivityModel, *, target: None = None, rows: ArrayLike | None = None,
                wrt: str = "weights", response_units: ResponseUnits | None = None) -> CasewiseSensitivity: ...


@overload
def sensitivity(model: SensitivityModel, *, target: None = None, directions: ArrayLike,
                wrt: str = "weights", response_units: ResponseUnits | None = None) -> DirectionalSensitivity: ...


def sensitivity(
    model: SensitivityModel,
    *,
    target: Target | None = None,
    rows: ArrayLike | None = None,
    wrt: str | Perturbation = "weights",
    directions: ArrayLike | None = None,
    as_array: bool = False,
    response_units: ResponseUnits | None = None,
) -> pd.DataFrame | NDArray[np.float64] | CasewiseSensitivity | DirectionalSensitivity:
    """Return a scalar target table, or all four derivative blocks without a target.

    With a target, as_array=True returns only its derivatives in row order.
    Each selected row gives a separate unit derivative. For joint changes, pass
    one additive weight, offset or response direction per row of a (K, N) matrix.
    """
    if not isinstance(wrt, Perturbation) and (not isinstance(wrt, str) or wrt not in Inputs._fields):
        raise ValueError("wrt must be 'weights', 'offsets', 'responses' or a perturbation.")
    if directions is not None and (rows is not None or target is not None):
        raise ValueError("Supply directions without rows or target.")
    if not isinstance(as_array, bool):
        raise TypeError("as_array must be a boolean.")
    if as_array and target is None:
        raise ValueError("as_array requires a scalar target.")
    if target is None and isinstance(wrt, str):
        from nudge.api.array_queries import _state_sensitivity

        if isinstance(rows, Integral):
            rows = [rows]
        return _state_sensitivity(model, wrt, rows, directions, response_units)
    divisor = response_divisor(model, response_units, supplied=wrt == "responses")
    if isinstance(wrt, Perturbation):
        if wrt._owner is not model:
            raise ValueError("Perturbation must be created by this prepared model.")
        if target is None or rows is not None or directions is not None:
            raise ValueError("A parameter gradient requires a scalar target without rows or directions.")
        require_model_owner(model, target, Target)
        output = target._derivatives
        gradient = wrt._gradient(output)
        if as_array:
            return gradient
        return _table(dict(parameter=np.arange(gradient.size), target=[target.label] * gradient.size,
                           baseline=[output.value] * gradient.size, wrt=[wrt.label] * gradient.size,
                           derivative=gradient),
                      dict(parameter="int64", target="string", baseline="float64",
                           wrt="string", derivative="float64"))
    assert target is not None
    require_model_owner(model, target, Target)
    selected, baseline, derivatives = _sensitivity_values(target, rows=rows, wrt=wrt)
    if divisor is not None:
        derivatives = derivatives / (divisor if selected is None else divisor[selected])
    if as_array:
        return derivatives.copy()
    if selected is None:
        selected = np.arange(len(derivatives), dtype=np.int32)
    source = source_row_names(model)
    count = len(selected)
    columns = dict(row=selected, source_row=[source[i] for i in selected],
                   target=[target.label] * count, baseline=[baseline] * count,
                   wrt=[wrt] * count, derivative=derivatives)
    schema = _SENSITIVITY_SCHEMA
    if wrt == "responses":
        family = model._baseline.snapshot.family.name
        unit = response_units or {"binomial": "proportion", "poisson": "count", "gaussian": "outcome"}[family]
        columns["response_units"] = [unit] * count
        schema = dict(schema, response_units="string")
    return _table(columns, schema)


def _rank_indices(
    predictions: NDArray[np.number],
    ties: NDArray[np.integer],
    direction: str,
    top: int | np.integer | None,
) -> NDArray[np.intp]:
    if direction == "increase":
        eligible = np.flatnonzero(predictions > 0)
        scores = -predictions[eligible]
    elif direction == "decrease":
        eligible = np.flatnonzero(predictions < 0)
        scores = predictions[eligible]
    else:
        eligible = np.arange(len(predictions))
        scores = -np.abs(predictions)
    selected = eligible[np.lexsort((ties[eligible], scores))]
    return selected if top is None else selected[:int(top)]


def rank(
    model: SensitivityModel,
    *,
    target: Target,
    by: str | None = None,
    keep: ArrayLike = 0.0,
    direction: str = "absolute",
    top: int | np.integer | None = 10,
) -> pd.DataFrame:
    """Screen first-order weight effects on one target.

    by=None ranks cases; by="Subject" ranks whole groups. direction is
    absolute, increase or decrease. top=None returns all eligible candidates.
    """
    require_model_owner(model, target, Target)
    keep = _weight_multiplier(keep)
    if direction not in ("absolute", "increase", "decrease"):
        raise ValueError("direction must be 'absolute', 'increase' or 'decrease'.")
    if top is not None and (not isinstance(top, Integral) or isinstance(top, (bool, np.bool_)) or top <= 0):
        raise ValueError("top must be a positive integer or None.")
    group_data = None if by is None else group_codes_and_levels(model, by)
    _, baseline, derivatives = _sensitivity_values(target)
    w = np.asarray(model.design.weights, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        endpoints = keep * w
        deltas = (keep - 1.) * w
        predictions = deltas * derivatives
    require_finite(endpoints, deltas, predictions)
    base = dict(target=target.label, baseline=baseline, keep=keep,
                result_type="taylor_prediction")
    if by is None:
        schema = dict(rank="int64", row="int64", source_row="string", target="string",
                      baseline="float64", weight="float64", keep="float64", weight_change="float64",
                      derivative="float64", predicted_change="float64", result_type="string")
        source_rows = source_row_names(model)
        selected = _rank_indices(predictions, np.arange(len(w)), direction, top)
        count = len(selected)
        columns = dict(rank=np.arange(1, count + 1), row=selected,
                       source_row=[source_rows[i] for i in selected], weight=w[selected],
                       weight_change=deltas[selected], derivative=derivatives[selected],
                       predicted_change=predictions[selected])
    else:
        codes, levels = cast(tuple[NDArray[np.int32], tuple[str | None, ...] | None], group_data)
        schema = dict(rank="int64", group="string", group_code="int64", level="string", n_rows="int64",
                      target="string", baseline="float64", keep="float64", predicted_change="float64",
                      result_type="string")
        group_codes, inverse = np.unique(codes, return_inverse=True)
        group_counts = np.bincount(inverse)
        group_predictions = np.bincount(inverse, weights=predictions)
        require_finite(group_predictions)
        selected = _rank_indices(group_predictions, group_codes, direction, top)
        count = len(selected)
        columns = dict(rank=np.arange(1, count + 1), group=[by] * count,
                       group_code=group_codes[selected],
                       level=[None if levels is None else levels[group_codes[i]] for i in selected],
                       n_rows=group_counts[selected], predicted_change=group_predictions[selected])
    columns.update({key: [value] * count for key, value in base.items()})
    return _table(columns, schema)


def effect(
    model: SensitivityModel,
    change: Scenario,
    *,
    target: Target,
    order: int | np.integer = 1,
) -> pd.DataFrame:
    """Predict a joint target change with a Taylor approximation of the requested order."""
    change = _direction(model, change)
    require_model_owner(model, target, Target)
    order = _positive_order(order)
    if isinstance(change, PathDirection):
        change.endpoint_change()
    higher = {}
    if order >= 3:
        _, _, series, baseline = _compute_directional_series(change, order=order, target=target, include_b=False)
        series = cast(Array, series)
        baseline = cast(float, baseline)
        first, correction = float(series[0]), float(series[1]) / 2.
        higher = dict(higher_order_correction=sum(
            taylor_coefficient(float(derivative), k) for k, derivative in enumerate(series[2:], 3)
        ))
    elif order == 2:
        baseline, first, _, mixed = _second_projection(change, target, None)
        correction = 0.5 * mixed
    else:
        motion = _velocity(change)
        derivatives = target._derivatives
        baseline = derivatives.value
        first = float(target_direction_response(derivatives, motion))
        correction = None
    predicted = first if correction is None else first + correction
    if higher:
        predicted += higher["higher_order_correction"]
    require_finite(first, predicted, baseline + predicted)
    return _table([dict(target=target.label, baseline=baseline, order=int(order),
                        first_order_change=first, second_order_correction=correction,
                        **higher,
                        predicted_change=predicted, predicted_value=baseline + predicted,
                        result_type="taylor_prediction")],
                  dict(target="string", baseline="float64", order="int64", first_order_change="float64",
                       second_order_correction="Float64", **{name: "float64" for name in higher},
                       predicted_change="float64", predicted_value="float64",
                       result_type="string"))


def curvature(
    model: SensitivityModel,
    change: Scenario,
    *,
    target: Target,
    other: Scenario | None = None,
) -> pd.DataFrame:
    """Return local mixed curvature; other=None repeats change."""
    change = _direction(model, change)
    require_model_owner(model, target, Target)
    if other is not None:
        other = _direction(model, other)
    baseline, first, other_first, mixed = _second_projection(change, target, other)
    return _table([dict(target=target.label, baseline=baseline, first_derivative=first,
                        other_first_derivative=other_first, mixed_second_derivative=mixed,
                        result_type="local_derivative")],
                  dict(target="string", baseline="float64", first_derivative="float64",
                       other_first_derivative="float64", mixed_second_derivative="float64",
                       result_type="string"))


def curvature_matrix(
    model: SensitivityModel,
    weight_directions: ArrayLike | None = None,
    *,
    target: Target,
    offset_directions: ArrayLike | None = None,
    response_directions: ArrayLike | None = None,
    response_units: ResponseUnits | None = None,
    perturbation: Perturbation | None = None,
    directions: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Return the target Hessian along native input rows or parameter directions."""
    require_model_owner(model, target, Target)
    divisor = response_divisor(model, response_units, supplied=response_directions is not None)
    native = dict(weights=weight_directions, offsets=offset_directions, responses=response_directions)
    if perturbation is not None or directions is not None:
        if (not isinstance(perturbation, Perturbation) or directions is None
                or any(v is not None for v in native.values())):
            raise ValueError("Supply perturbation and directions together, without native arrays.")
        if perturbation._owner is not model:
            raise ValueError("Perturbation must be created by this prepared model.")
        parameters = _direction_array(directions, n_observations=perturbation.at.size, name="directions")
        if not len(parameters):
            return np.empty((0, 0), dtype=np.float64)
        vectors = parameters.reshape(len(parameters), *perturbation.at.shape)

        def velocity(rows: NDArray[np.intp]) -> dict[str, NDArray[np.float64]]:
            motion = perturbation._velocity(jnp.asarray(vectors[rows]))
            return {name: np.asarray(block) for name, block in motion._asdict().items()}

        output = target._derivatives
        width = model.settings.first_order_batch_size
        cached = velocity(np.arange(len(vectors))) if len(vectors) <= width else None

        def batch(rows: NDArray[np.intp]) -> dict[str, NDArray[np.float64]]:
            if cached is None:
                return velocity(rows)
            return {name: block[rows] for name, block in cached.items()}

        matrix = target_curvature_matrix(output, len(vectors), batch, first_batch_size=width)
        # Contract D²p with each active input gradient once per batch. A zero
        # velocity can still have nonzero acceleration, so include every pair.
        gradients = {}
        for i, j in direction_pairs(np.arange(len(vectors)), model.settings.second_order_batch_size):
            mixed = perturbation._mixed(jnp.asarray(vectors[i]), jnp.asarray(vectors[j]))
            values = matrix[i, j]
            for name, block in mixed._asdict().items():
                deltas = np.asarray(block)
                if np.any(deltas):
                    if name not in gradients:
                        gradients[name] = np.asarray(output.input_gradient(wrt=name))
                    values += deltas @ gradients[name]
            matrix[i, j] = matrix[j, i] = values
    else:
        components = _direction_arrays(model.design, native, divisor)
        if not components:
            raise ValueError("Supply weight_directions, offset_directions or response_directions.")
        count = len(next(iter(components.values())))
        if not count:
            return np.empty((0, 0), dtype=np.float64)
        matrix = target_curvature_matrix(target._derivatives, count,
            lambda rows: {name: block[rows] for name, block in components.items()})
    require_finite(matrix)
    return matrix
