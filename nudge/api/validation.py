"""Validate row selections, direction arrays and model-owned changes."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from numbers import Integral
from typing import TYPE_CHECKING, Literal, cast

from numpy.typing import ArrayLike, NDArray
import numpy as np

from nudge.fitted.design import FittedDesign
from nudge.validation import _contains_boolean, _validated_indices

if TYPE_CHECKING:
    from nudge.fitted.inputs import Inputs
    from nudge.api.changes import Change
    from nudge.api.model import SensitivityModel
    from nudge.api.targets import Target


def _positive_order(order: int | np.integer) -> int:
    if not isinstance(order, Integral) or isinstance(order, (bool, np.bool_)) or order <= 0:
        raise ValueError("order must be a concrete positive integer.")
    return int(order)


def _numeric_array(value: ArrayLike, name: str) -> NDArray[np.float64]:
    """Validate before conversion so strings and booleans cannot become directions."""
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf" or _contains_boolean(value):
        raise TypeError(f"{name} must contain real numbers, excluding booleans.")
    return np.asarray(raw, dtype=np.float64)


def _direction_array(value: ArrayLike, *, n_observations: int, name: str) -> NDArray[np.float64]:
    array = _numeric_array(value, name)
    if array.ndim != 2 or array.shape[1] != n_observations:
        raise ValueError(f"{name} must have shape (n_directions, {n_observations}).")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite.")
    return array


def _input_direction(
    design: FittedDesign, value: ArrayLike, wrt: str, name: str = "directions",
    *, divisor: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    array = _direction_array(value, n_observations=design.n_obs, name=name)
    require_input_motion(design, wrt, array)
    if wrt == "responses" and divisor is not None:
        return array / divisor
    return array


ResponseUnits = Literal["proportion", "successes"]


def response_divisor(model: SensitivityModel, units: ResponseUnits | None,
                     *, supplied: bool, rows: list[int] | None = None) -> NDArray[np.float64] | None:
    """Convert a binomial success direction to the fitted proportion coordinate."""
    if units is None:
        return None
    if not supplied or model._baseline.snapshot.family.name != "binomial":
        raise ValueError("response_units requires a binomial response input.")
    if not isinstance(units, str) or units not in ("proportion", "successes"):
        raise ValueError("response_units must be 'proportion' or 'successes'.")
    if units == "proportion":
        return None
    # All selectors reject motion on zero-trial rows. Leave zero components zero.
    trials = np.asarray(model.design.response.trials)
    if rows is not None:
        trials = trials[rows]
    return np.where(trials > 0, trials, 1.)


def _direction_arrays(
    design: FittedDesign, values: Mapping[str, ArrayLike | None],
    divisor: NDArray[np.float64] | None, *, other: bool = False,
) -> dict[str, NDArray[np.float64]]:
    """Validate a batch of active directions in their named input coordinates."""
    arrays = {}
    for name, value in values.items():
        if value is None:
            continue
        label = ("other " if other else "") + name + " directions"
        arrays[name] = _input_direction(design, value, name, label, divisor=divisor)
    if len({a.shape for a in arrays.values()}) > 1:
        raise ValueError("All supplied direction arrays must have identical shapes.")
    return arrays


def require_input_rows(
    design: FittedDesign, wrt: str, rows: NDArray[np.int32] | list[int] | None,
) -> None:
    if rows is not None and not len(rows):
        return
    if wrt == "weights":
        require_case_weights(design)
    if wrt == "responses":
        require_response_rows(design, rows)


def _real(value: ArrayLike, name: str) -> float:
    raw = np.asarray(value)
    if raw.ndim != 0:
        raise TypeError(f"{name} must be a real numeric scalar, not a boolean.")
    scalar = raw.item()
    if isinstance(scalar, (bool, np.bool_)) or not isinstance(
        scalar, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real numeric scalar, not a boolean.")
    try:
        result = float(scalar)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite.") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


def _weight_multiplier(value: ArrayLike) -> float:
    keep = _real(value, "keep")
    if keep < 0:
        raise ValueError("keep must be nonnegative.")
    return keep


def _rows(
    model: SensitivityModel,
    values: ArrayLike | None,
    *,
    unique: bool = False,
    nonempty: bool = False,
) -> NDArray[np.int32]:
    n = int(model.design.n_obs)
    if values is None:
        raise TypeError("Supply fitted-row positions.")
    if isinstance(values, Integral) and not isinstance(values, (bool, np.bool_)):
        values = [cast(int, values)]
    result = _validated_indices(values, n)
    if nonempty and not result.size:
        raise ValueError("Select at least one fitted row.")
    if unique and len(np.unique(result)) != len(result):
        raise ValueError("A simultaneous change cannot contain duplicate rows.")
    return result


def require_model_owner(
    model: SensitivityModel,
    value: Change | Target,
    cls: type[Change] | type[Target],
) -> None:
    if not isinstance(value, cls) or value._owner is not model:
        raise ValueError(f"{cls.__name__} must be created by this prepared model.")


def require_case_weights(design: FittedDesign) -> None:
    if design.response.binomial_trials_from_weights:
        raise ValueError("Weight derivatives require explicit fixed binomial counts; "
                         "trial-count weights are not independent case weights.")


def require_response_rows(design: FittedDesign, rows: ArrayLike | None = None) -> None:
    """Only positive trials define a proportion. A zero case weight is allowed."""
    trials = np.asarray(design.response.trials)
    if rows is None:
        invalid = np.flatnonzero(trials == 0)
    else:
        selected = np.asarray(rows, dtype=np.intp)
        invalid = selected[trials[selected] == 0]
    if invalid.size:
        raise ValueError(f"Undefined proportion at zero-trial rows {np.unique(invalid).tolist()}. "
                         "Select positive-trial rows and leave zero-trial responses fixed.")


def require_input_motion(design: FittedDesign, name: str, motion: ArrayLike) -> None:
    """Validate dense directions, including derivatives of a smooth input map."""
    if name == "weights" and design.response.binomial_trials_from_weights and np.any(motion):
        require_case_weights(design)
    if name == "responses" and np.any(np.asarray(design.response.trials) == 0):
        moved = np.any(np.asarray(motion).reshape(-1, design.n_obs) != 0, axis=0)
        require_response_rows(design, np.flatnonzero(moved))


def validate_input_edits(
    model: SensitivityModel, name: str, entries: tuple[tuple[int, float], ...], endpoint: Inputs | None,
) -> None:
    """Check only edited rows. Unlike local directions, finite edits must be feasible."""
    baseline = np.asarray(getattr(model.inputs(), name))
    exact = None if endpoint is None else np.asarray(getattr(endpoint, name))
    family = model._baseline.snapshot.family.name
    for i, delta in entries:
        value = float(baseline[i]) + delta if exact is None else float(exact[i])
        if not isfinite(delta) or not isfinite(value) or (name == "weights" and value < 0):
            raise ValueError(f"Invalid {name} endpoint at row {i}.")
        if name == "responses" and (
            (family == "binomial" and not 0 <= value <= 1) or (family == "poisson" and value < 0)
        ):
            raise ValueError(f"Invalid {family} response endpoint at row {i}.")
    rows = [i for i, _ in entries] if name == "responses" else None
    require_input_rows(model.design, name, rows)
