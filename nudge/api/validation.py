"""Validate row selections, direction arrays and model-owned changes."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral
from typing import TYPE_CHECKING, cast

from numpy.typing import ArrayLike, NDArray
import numpy as np

from nudge.fitted.design import FittedDesign
from nudge.validation import _validated_indices

if TYPE_CHECKING:
    from nudge.api.changes import Change
    from nudge.api.model import SensitivityModel
    from nudge.api.targets import Target


def _positive_order(order: int | np.integer) -> int:
    if not isinstance(order, Integral) or isinstance(order, (bool, np.bool_)) or order <= 0:
        raise ValueError("order must be a concrete positive integer.")
    return int(order)


def _direction_array(value: ArrayLike, *, n_observations: int, name: str) -> NDArray[np.float64]:
    raw = np.asarray(value)
    if np.iscomplexobj(raw):
        raise TypeError(f"{name} must be real-valued.")
    array = np.asarray(raw, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != n_observations:
        raise ValueError(f"{name} must have shape (n_directions, n_observations).")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite.")
    return array


def _direction_arrays(
    values: Sequence[ArrayLike | None],
    names: Sequence[str],
    *,
    n_observations: int,
) -> tuple[list[NDArray[np.float64] | None], tuple[int, int]]:
    """Validate paired direction shapes while keeping omitted components absent."""
    arrays = []
    shape = None
    for value, name in zip(values, names, strict=True):
        array = None if value is None else _direction_array(
            value, n_observations=n_observations, name=name,
        )
        if array is not None:
            if shape is not None and array.shape != shape:
                raise ValueError("All supplied direction arrays must have identical shapes (n_directions, n_observations).")
            shape = array.shape
        arrays.append(array)
    assert shape is not None
    return arrays, shape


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


def _keep_fraction(value: ArrayLike) -> float:
    keep = _real(value, "keep")
    if not 0 <= keep <= 1:
        raise ValueError("keep must lie in [0, 1].")
    return keep


def _rows(
    model: SensitivityModel,
    values: ArrayLike | None,
    *,
    all_allowed: bool = False,
    unique: bool = False,
    nonempty: bool = False,
) -> NDArray[np.int32]:
    n = int(model.design.n_obs)
    if values is None:
        if not all_allowed:
            raise TypeError("Supply fitted-row positions.")
        values = np.arange(n, dtype=np.int64)
    elif isinstance(values, Integral) and not isinstance(values, (bool, np.bool_)):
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
