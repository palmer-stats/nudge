"""Typed tables of fitted rows, metadata and parameter estimates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from jax import Array
from numpy.typing import NDArray
import jax.numpy as jnp
import numpy as np
import pandas as pd

from nudge.api.parameters import _parameter_value, parameter_entries
from nudge.sensitivity.likelihood import scale_variance
from nudge.validation import require_finite

if TYPE_CHECKING:
    from nudge.api.model import SensitivityModel


_PARAMETER_SCHEMA = {
    "index": "int64", "name": "string", "estimate": "float64",
    "block": "Int64", "group": "string", "level": "string",
    "term": "string", "other_term": "string",
}


def source_row_names(model: SensitivityModel) -> tuple[str | None, ...]:
    labels = model.design.labels
    names = None if labels is None else labels.row_names
    return (None,) * int(model.design.n_obs) if names is None else names


def group_codes_and_levels(
    model: SensitivityModel,
    group: str,
) -> tuple[NDArray[np.int32], tuple[str | None, ...] | None]:
    design = model.design
    if not isinstance(group, str) or group not in design.grouping_factors:
        raise KeyError(f"Unknown grouping factor {group!r}.")
    codes = design.grouping_factors[group]
    labels = design.labels
    levels = None if labels is None else dict(labels.group_levels)[group]
    return codes, levels


def summary(model: SensitivityModel) -> pd.DataFrame:
    """Return fitted-model metadata as a one-row table."""
    snapshot, state = model._baseline.snapshot, model._state
    record = dict(formula=model.bundle.formula, family=snapshot.family.name, mode=model.bundle.mode,
                  n_agq=snapshot.n_agq, n_obs=int(model.design.n_obs), n_fixed=int(state.beta.size),
                  n_random=int(state.u.size), n_theta=int(state.theta.size),
                  labels_available=model.design.labels is not None)
    schema = dict(formula="string", family="string", mode="string", n_agq="Int64",
                  n_obs="int64", n_fixed="int64", n_random="int64", n_theta="int64",
                  labels_available="bool")
    return _table([record], schema)


def rows(model: SensitivityModel) -> pd.DataFrame:
    """Return fitted rows: zero-based row, original R source_row, weights and groups."""
    design = model.design
    n = int(design.n_obs)
    source = source_row_names(model)
    schema = dict(row="int64", source_row="string", weight="float64", offset="float64")
    columns = {"row": np.arange(n), "source_row": source,
               "weight": np.asarray(design.weights), "offset": np.asarray(design.offset)}
    for group in model.design.grouping_factors:
        codes, levels = group_codes_and_levels(model, group)
        schema[f"group_code:{group}"], schema[f"group:{group}"] = "int64", "string"
        columns[f"group_code:{group}"] = codes
        columns[f"group:{group}"] = [None if levels is None else levels[c] for c in codes]
    return _table(columns, schema)


def parameters(model: SensitivityModel, kind: str = "fixed") -> pd.DataFrame:
    """Return labeled baseline estimates; choose a kind to keep the table small.

    fixed: fixef; random: ranef deviations, not coef; theta/spherical: getME.
    sd/variance/correlation: VarCorr components; residual_sd: Gaussian sigma.
    """
    catalog = parameter_entries(model, kind)
    snapshot = model._baseline.snapshot
    ops = snapshot.ops
    beta, u, theta = snapshot.state.beta, snapshot.state.u, snapshot.state.theta
    weights, offsets = snapshot.design.weights, snapshot.design.offset
    b = ops.apply_lambda(theta, u) if kind == "random" else None
    scale2 = None
    if kind in ("residual_sd", "sd", "variance"):
        scale2 = scale_variance(beta, u, theta, weights, offsets, snapshot)
    lambda_rows = {}

    def lambda_row(index: int) -> Array:
        if index not in lambda_rows:
            lambda_rows[index] = ops.lambda_row(theta, index)
        return lambda_rows[index]

    if kind == "fixed":
        estimates = np.asarray(beta)
    elif kind == "theta":
        estimates = np.asarray(theta)
    elif kind == "spherical":
        estimates = np.asarray(u)
    elif kind == "random":
        estimates = np.asarray(b)
    else:
        values = []
        for record in catalog:
            args = record["_coordinate_indices"]
            selected_rows = (tuple(lambda_row(i) for i in args)
                             if kind in ("sd", "variance", "correlation") else ())
            values.append(_parameter_value(kind, args, beta, u, theta, b,
                                          lambda_rows=selected_rows, scale2=scale2))
        estimates = np.asarray(jnp.stack(values) if values else jnp.empty(0, dtype=jnp.float64))
    require_finite(estimates)
    records = [{**record, "estimate": estimate}
               for record, estimate in zip(catalog, estimates, strict=True)]
    columns = ["index", "name", "estimate"]
    if kind in ("random", "spherical"):
        columns += ["block", "group", "level", "term"]
    elif kind in ("sd", "variance"):
        columns += ["block", "group", "term"]
    elif kind == "correlation":
        columns += ["block", "group", "term", "other_term"]
    return _table(records, {name: _PARAMETER_SCHEMA[name] for name in columns})


def group_rows(model: SensitivityModel, group: str, level: str) -> list[int]:
    """Select fitted rows by an exact factor-level string, e.g. ("Subject", "308")."""
    if not isinstance(level, str):
        raise TypeError("level must be the exact string shown in rows().")
    codes, levels = group_codes_and_levels(model, group)
    if levels is None:
        raise ValueError("Factor-level labels are unavailable.")
    matches = [i for i, value in enumerate(levels) if value == level]
    if len(matches) != 1:
        raise ValueError(f"Unknown or ambiguous level {level!r}.")
    selected = np.flatnonzero(codes == matches[0])
    if not selected.size:
        raise ValueError("The selected level has no fitted rows.")
    return selected.tolist()



def _table(
    data: Mapping[str, object] | Sequence[Mapping[str, object]],
    schema: Mapping[str, str],
) -> pd.DataFrame:
    return pd.DataFrame(data, columns=list(schema), copy=True).astype(schema)
