"""Validated fitted designs and response inputs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from types import MappingProxyType

import jax
import jax.numpy as jnp
from numpy.typing import ArrayLike, NDArray
import numpy as np

from nudge.fitted.family import NormalizedResponse
from nudge.fitted.metadata import _DesignMetadata, _validate_labels
from nudge.runtime import configure
from nudge.sparse.csc import CSCMatrix
from nudge.sparse.random_effects import RandomEffectDesign
from nudge.validation import _int32_vector, float_vector


@dataclass(frozen=True, eq=False, init=False)
class FittedDesign:
    """Canonical, immutable numerical inputs in fitted row and parameter order."""

    X: jax.Array
    Zt: CSCMatrix
    Lambdat: CSCMatrix
    Lind: jax.Array
    grouping_factors: Mapping[str, NDArray[np.int32]]
    response: NormalizedResponse
    weights: jax.Array
    offset: jax.Array
    labels: _DesignMetadata | None = field(default=None, kw_only=True, repr=False, compare=False)
    n_obs: int = field(init=False)
    p: int = field(init=False)
    q: int = field(init=False)

    @cached_property
    def random_effects(self) -> RandomEffectDesign:
        """Operational view of this design's validated sparse buffers."""
        return RandomEffectDesign(self.Lind, self.Zt, self.Lambdat)

    def __init__(
        self,
        X: ArrayLike,
        Zt: CSCMatrix,
        Lambdat: CSCMatrix,
        Lind: ArrayLike,
        grouping_factors: Mapping[str, ArrayLike],
        response: NormalizedResponse,
        weights: ArrayLike,
        offset: ArrayLike,
        *,
        labels: _DesignMetadata | None = None,
    ) -> None:
        configure()
        if np.iscomplexobj(X):
            raise ValueError("X must be real-valued.")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or not np.isfinite(X).all():
            raise ValueError("X must be a finite 2D array.")
        n, p = X.shape
        if not isinstance(Zt, CSCMatrix) or not isinstance(Lambdat, CSCMatrix):
            raise TypeError("Zt and Lambdat must be CSCMatrix instances.")
        object.__setattr__(self, "Zt", Zt)
        object.__setattr__(self, "Lambdat", Lambdat)
        q = Zt.n_rows
        if Zt.n_cols != n or (Lambdat.n_rows, Lambdat.n_cols) != (q, q):
            raise ValueError("Zt and Lambdat dimensions must agree with X and q.")
        lind = _int32_vector(Lind, "Lind")
        if lind.size != Lambdat.nnz:
            raise ValueError("Lind must contain one nonnegative int32 index per Lambdat entry.")
        object.__setattr__(self, "X", jnp.array(X, dtype=jnp.float64))
        object.__setattr__(self, "Lind", jnp.array(lind, dtype=jnp.int32))
        object.__setattr__(self, "n_obs", n)
        object.__setattr__(self, "p", p)
        object.__setattr__(self, "q", q)
        if weights is None or offset is None:
            raise ValueError("FittedDesign requires normalized weights and offsets.")
        weights = float_vector(weights, "weights", n)
        if np.any(weights < 0):
            raise ValueError("weights must be nonnegative.")
        object.__setattr__(self, "weights", jnp.array(weights))
        offset = float_vector(offset, "offset", n)
        object.__setattr__(self, "offset", jnp.array(offset))
        if not isinstance(response, NormalizedResponse):
            raise TypeError("response must be a NormalizedResponse instance.")
        object.__setattr__(self, "response", response)
        if response.y.size != n:
            raise ValueError(f"Normalized response must have length {n}.")
        if not isinstance(grouping_factors, Mapping):
            raise TypeError("grouping_factors must be a mapping.")
        groups = {}
        for name, values in grouping_factors.items():
            if not isinstance(name, str):
                raise TypeError("Grouping factor names must be strings.")
            codes = np.asarray(values)
            if codes.dtype.kind not in "iu":
                raise ValueError(f"Grouping factor {name!r} must contain one nonnegative int32 code per row.")
            codes = _int32_vector(codes, f"Grouping factor {name!r}")
            if codes.size != n:
                raise ValueError(f"Grouping factor {name!r} must contain one nonnegative int32 code per row.")
            codes = np.array(codes, copy=True)
            codes.flags.writeable = False
            groups[name] = codes
        object.__setattr__(self, "grouping_factors", MappingProxyType(groups))
        object.__setattr__(self, "labels", labels)
        _validate_labels(
            labels, n_obs=n, p=p, q=q,
            n_theta=int(lind.max()) + 1 if lind.size else 0,
            grouping_factors=groups,
        )
