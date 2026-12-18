"""Adapter result metadata referencing independently owned numerical data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from numpy.typing import NDArray
import numpy as np
import pandas as pd

from nudge.fitted.family import GLMMFamily, _normalize_fit_options
from nudge.fitted.state import FittedState

# Parameter-only summaries need no design or bundle extraction.
if TYPE_CHECKING:
    from nudge.fitted.design import FittedDesign


@dataclass(frozen=True, eq=False)
class Lme4FitResult:
    """Optimizer metadata around one FittedState; parameter accessors return copies."""

    state: FittedState
    deviance: float
    converged: bool | None = True  # None for estimates supplied without an optimizer run.
    optimizer: str | None = None
    message: str | None = None
    n_agq: int | None = None
    optimizer_code: int | None = None
    convergence_message_count: int | None = None

    @property
    def finite_parameters(self) -> bool:
        """Whether beta, u and theta are all finite, independently of convergence."""
        return all(np.isfinite(value).all() for value in (self.state.beta, self.state.u, self.state.theta))

    @property
    def has_boundary_warning(self) -> bool:
        """Whether lme4 reported its boundary (singular) warning."""
        return "boundary (singular)" in (self.message or "").lower()

    @property
    def theta(self) -> NDArray[np.float64]:
        return np.array(self.state.theta, dtype=np.float64, copy=True)

    @property
    def beta(self) -> NDArray[np.float64]:
        return np.array(self.state.beta, dtype=np.float64, copy=True)

    @property
    def u(self) -> NDArray[np.float64]:
        return np.array(self.state.u, dtype=np.float64, copy=True)

@dataclass(frozen=True, eq=False)
class Lme4ModelBundle:
    """Fitted frame and numerical design/state; no R fit is retained.

    Refit source data belongs to the caller.
    """

    formula: str
    family: GLMMFamily
    mode: str
    model_frame: pd.DataFrame
    design: FittedDesign
    fit: Lme4FitResult

    def __post_init__(self) -> None:
        options = _normalize_fit_options(self.family, self.mode, self.fit.n_agq)
        if options[0].name != "gaussian" and self.fit.n_agq is None:
            raise ValueError("Non-Gaussian bundles must specify the fitted n_agq (0 or 1).")
        object.__setattr__(self, "family", options[0])
        object.__setattr__(self, "mode", options[1])
