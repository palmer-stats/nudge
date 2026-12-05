"""Validated design metadata and random-term identities."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral

from numpy.typing import NDArray
import numpy as np


@dataclass(frozen=True)
class RandomTerm:
    """One random-effect block in fitted coordinate order."""

    block: int
    group: str
    start: int
    names: tuple[str | None, ...]
    levels: tuple[str | None, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "names", tuple(self.names))
        object.__setattr__(self, "levels", tuple(self.levels))


@dataclass(frozen=True)
class _DesignMetadata:
    """Names and grouping layout in the imported fitted-design order."""

    row_names: tuple[str | None, ...] | None
    fixed_names: tuple[str | None, ...] | None
    theta_names: tuple[str | None, ...] | None
    group_levels: tuple[tuple[str, tuple[str | None, ...] | None], ...]
    random_terms: tuple[RandomTerm, ...] | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "row_names", (
            None if self.row_names is None else tuple(self.row_names)
        ))
        object.__setattr__(self, "fixed_names", (
            None if self.fixed_names is None else tuple(self.fixed_names)
        ))
        object.__setattr__(self, "theta_names", (
            None if self.theta_names is None else tuple(self.theta_names)
        ))
        object.__setattr__(self, "group_levels", tuple(
            (group, None if levels is None else tuple(levels)) for group, levels in self.group_levels
        ))
        if self.random_terms is not None:
            object.__setattr__(self, "random_terms", tuple(self.random_terms))


def _validate_names(values: Sequence[str | None] | None, count: int, name: str) -> None:
    if values is not None and (len(values) != count or any(
        v is not None and not isinstance(v, str) for v in values
    )):
        raise ValueError(f"Invalid {name} display metadata.")


def _validate_labels(
    labels: _DesignMetadata | None,
    *,
    n_obs: int,
    p: int,
    q: int,
    n_theta: int,
    grouping_factors: Mapping[str, NDArray[np.int32]],
) -> None:
    """Validate optional names and the decoded random-term coordinate layout."""
    if labels is None:
        return None
    if not isinstance(labels, _DesignMetadata):
        raise TypeError("labels must be a _DesignMetadata instance or None.")
    _validate_names(labels.row_names, n_obs, "row names")
    _validate_names(labels.fixed_names, p, "fixed")
    _validate_names(labels.theta_names, n_theta, "theta")
    groups = [name for name, _ in labels.group_levels]
    if len(set(groups)) != len(groups) or set(groups) != set(grouping_factors):
        raise ValueError("Missing or duplicate group display metadata.")
    for group, levels in labels.group_levels:
        if levels is not None:
            _validate_names(levels, len(levels), "factor levels")
            known = [x for x in levels if x is not None]
            if len(known) != len(set(known)) or np.any(grouping_factors[group] >= len(levels)):
                raise ValueError(f"Invalid level/code mapping for group {group!r}.")
    if labels.random_terms is None:
        return
    levels_by_group = dict(labels.group_levels)
    position = 0
    for expected_block, term in enumerate(labels.random_terms):
        if (any(not isinstance(x, Integral) or isinstance(x, (bool, np.bool_))
                for x in (term.block, term.start)) or term.block != expected_block or term.start != position
                or term.group not in grouping_factors or not term.names or not term.levels):
            raise ValueError("Invalid random-term coordinates or grouping assignment.")
        _validate_names(term.names, len(term.names), "random terms")
        _validate_names(term.levels, len(term.levels), "random-term levels")
        if (np.any(grouping_factors[term.group] >= len(term.levels))
                or (levels_by_group[term.group] is not None
                    and term.levels != levels_by_group[term.group])):
            raise ValueError("Invalid random-term level/code mapping.")
        position += len(term.names) * len(term.levels)
    if position != q:
        raise ValueError("Random-term coordinates must cover the fitted random effects.")
