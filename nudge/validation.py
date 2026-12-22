"""Shared vector, index, scalar, and finite-output validation."""

from __future__ import annotations

from typing import overload

from jax import Array
from numpy.typing import ArrayLike, NDArray
import jax.numpy as jnp
import numpy as np


@overload
def float_vector(values: None, name: str, expected_length: int) -> None: ...


@overload
def float_vector(values: ArrayLike, name: str, expected_length: int) -> NDArray[np.float64]: ...


def float_vector(
    values: ArrayLike | None,
    name: str,
    expected_length: int,
) -> NDArray[np.float64] | None:
    """Normalize an optional finite real vector, accepting a column or scalar."""
    if values is None:
        return None

    arr_np = np.asarray(values)
    if np.iscomplexobj(arr_np):
        raise ValueError(f"{name} must be real-valued.")
    if arr_np.ndim == 0 and expected_length == 1:
        arr_np = arr_np.reshape(1)
    elif arr_np.ndim == 2 and arr_np.shape[1] == 1:
        arr_np = arr_np[:, 0]
    if arr_np.ndim != 1:
        raise ValueError(f"{name} has invalid shape {arr_np.shape}, expected 1D array")
    if arr_np.size != expected_length:
        raise ValueError(f"{name} has length {arr_np.size}, expected {expected_length}")
    result = np.asarray(arr_np, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite.")
    return result


def _int32_vector(values: ArrayLike, name: str) -> NDArray[np.int32]:
    """Validate nonnegative indices at their original width before narrowing."""
    raw = np.asarray(values)
    if raw.ndim != 1 or (raw.size and raw.dtype.kind not in "iu"):
        raise ValueError(f"{name} must be a one-dimensional integer array.")
    if np.any(raw < 0) or np.any(raw > np.iinfo(np.int32).max):
        raise ValueError(f"{name} must contain nonnegative int32 indices.")
    return np.asarray(raw, dtype=np.int32)


def _contains_boolean(value: object) -> bool:
    """Check sequences before NumPy promotes mixed booleans and numbers."""
    if isinstance(value, (list, tuple)):
        return any(_contains_boolean(item) for item in value)
    return isinstance(value, (bool, np.bool_)) or getattr(value, "dtype", None) == np.bool_


def _validated_indices(indices: ArrayLike, n_obs: int) -> NDArray[np.int32]:
    if _contains_boolean(indices):
        raise TypeError("Row selectors cannot contain booleans.")
    raw = np.asarray(indices)
    if raw.ndim != 1:
        raise ValueError("indices must be a one-dimensional integer sequence.")
    if raw.size == 0:
        return np.empty((0,), dtype=np.int32)
    if not np.issubdtype(raw.dtype, np.integer) or np.issubdtype(raw.dtype, np.bool_):
        raise TypeError("indices must contain integers.")
    if np.any(raw < 0) or np.any(raw >= int(n_obs)):
        raise IndexError(f"indices must satisfy 0 <= index < {int(n_obs)}.")
    if np.any(raw > np.iinfo(np.int32).max):
        raise IndexError("indices exceed the supported int32 range.")
    return np.asarray(raw, dtype=np.int32)


def real_scalar(value: ArrayLike) -> Array:
    """Normalize a real numeric scalar before applying JAX differentiation."""
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)):
        try:
            value = float(value)
        except OverflowError as exc:
            raise ValueError("Target must return a finite float64 scalar.") from exc
    value = jnp.asarray(value)
    if value.ndim != 0:
        raise TypeError("Target must return one real numeric scalar.")
    if jnp.iscomplexobj(value) or not jnp.issubdtype(value.dtype, jnp.number):
        raise TypeError("Target must return one real numeric scalar.")
    return jnp.asarray(value, dtype=jnp.float64)


def require_finite(*values: ArrayLike) -> None:
    """Check concrete numerical outputs at the public query boundary."""
    if not all(np.isfinite(np.asarray(value)).all() for value in values):
        raise ValueError("Target values, evaluated derivatives and predictions must be finite.")
