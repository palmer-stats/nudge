"""Parameter identities and differentiable value formulas."""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING, TypedDict, cast

from jax import Array
import jax.numpy as jnp

if TYPE_CHECKING:
    from nudge.api.model import SensitivityModel


class ParameterEntry(TypedDict):
    index: int
    name: str | None
    block: int | None
    group: str | None
    level: str | None
    term: str | None
    other_term: str | None
    _coordinate_indices: tuple[int, ...]


_PARAMETER_KINDS = ("fixed", "random", "theta", "spherical",
                    "sd", "variance", "correlation", "residual_sd")


def _joined(*parts: str | None) -> str | None:
    return None if any(part is None for part in parts) else " / ".join(cast(tuple[str, ...], parts))

def parameter_entries(model: SensitivityModel, kind: str) -> list[ParameterEntry]:
    """Resolve identities only; do not evaluate estimates or derivatives."""
    if not isinstance(kind, str) or kind not in _PARAMETER_KINDS:
        raise ValueError(f"kind must be one of {_PARAMETER_KINDS}.")
    labels = model.design.labels
    terms = None if labels is None else labels.random_terms
    records: list[ParameterEntry] = []

    def add(
        index: int,
        name: str | None = None,
        *,
        block: int | None = None,
        group: str | None = None,
        level: str | None = None,
        term: str | None = None,
        other_term: str | None = None,
        args: tuple[int, ...] | None = None,
    ) -> None:
        records.append(dict(index=index, name=name, block=block, group=group,
                            level=level, term=term, other_term=other_term,
                            _coordinate_indices=(index,) if args is None else args))

    if kind in ("fixed", "theta"):
        count = int(model._state.beta.size) if kind == "fixed" else int(model._state.theta.size)
        names = None if labels is None else (
            labels.fixed_names if kind == "fixed" else labels.theta_names
        )
        for i, name in enumerate((None,) * count if names is None else names):
            add(i, name)
    elif kind in ("random", "spherical"):
        if terms is None:
            for i in range(int(model._state.u.size)):
                add(i)
        else:
            for term in terms:
                for level_pos, level in enumerate(term.levels):
                    for term_pos, name in enumerate(term.names):
                        i = term.start + level_pos * len(term.names) + term_pos
                        add(i, _joined(term.group, level, name), block=term.block,
                            group=term.group, level=level, term=name)
    elif kind in ("sd", "variance", "correlation"):
        if terms is None:
            raise ValueError("Random-term metadata is unavailable for this bundle.")
        for term in terms:
            if kind == "correlation":
                for i, j in combinations(range(len(term.names)), 2):
                    add(len(records), _joined(term.group, term.names[i], term.names[j]), block=term.block,
                        group=term.group, term=term.names[i], other_term=term.names[j],
                        args=(term.start+i, term.start+j))
            else:
                for i, name in enumerate(term.names):
                    add(len(records), _joined(term.group, name), block=term.block,
                        group=term.group, term=name, args=(term.start+i,))
    elif kind == "residual_sd":
        if model.bundle.family.name != "gaussian":
            raise ValueError("residual_sd is available only for Gaussian models.")
        add(0, "residual_sd", args=())
    return records


def _covariance_estimate(kind: str, rows: tuple[Array, ...], scale2: Array | None) -> Array:
    variance = jnp.dot(rows[0], rows[0])
    if kind == "correlation":
        return jnp.dot(rows[0], rows[1]) / jnp.sqrt(variance * jnp.dot(rows[1], rows[1]))
    variance = variance * cast(Array, scale2)
    return jnp.sqrt(variance) if kind == "sd" else variance

def _parameter_value(
    kind: str,
    args: tuple[int, ...],
    beta: Array,
    u: Array,
    theta: Array,
    b: Array | None,
    *,
    lambda_rows: tuple[Array, ...] = (),
    scale2: Array | None = None,
) -> Array:
    """Evaluate parameter estimates for both catalogs and differentiable targets."""
    match kind:
        case "fixed":
            return beta[args[0]]
        case "theta":
            return theta[args[0]]
        case "spherical":
            return u[args[0]]
        case "random":
            return cast(Array, b)[args[0]]
        case "residual_sd":
            return jnp.sqrt(cast(Array, scale2))
        case "sd" | "variance" | "correlation":
            return _covariance_estimate(kind, lambda_rows, scale2)
        case _:
            raise ValueError(f"Unsupported parameter kind {kind!r}.")
