"""Numerical safeguards, consistency tolerances and execution defaults.

Values define the fitted equations or their preparation. Equal values with
different meanings stay separate so changing one policy cannot change another.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
import math


# Relative residual threshold for rebuilding an imported Hu factor.
DEFAULT_FACTOR_TOLERANCE = 1e-6


# Distance from 0 and 1 used to guard the binomial mean probability.
BINOMIAL_MEAN_MARGIN = 1e-8

# Minimum IRLS curvature before applying the residual activity mask.
WORKING_CURVATURE_FLOOR = 1e-12

# Working residuals reaching this magnitude contribute zero working curvature.
WORKING_RESIDUAL_LIMIT = 1e6


# Symmetric predictor bound used before exponentiating Poisson means.
POISSON_ETA_LIMIT = 700.0

# Minimum Poisson mean after the predictor guard.
POISSON_MEAN_FLOOR = 1e-12

# Minimum penalized weighted residual sum of squares in Gaussian deviance.
PWRSS_FLOOR = 1e-12

# Float64 roundoff allowance for baseline curvature and factor residual checks.
FACTOR_ROUNDOFF_MULTIPLIER = 64

# Maximum rows per first-order response batch; bounds temporary solve columns.
FIRST_ORDER_BATCH_SIZE = 32

# Maximum pairs per mixed response batch and the default TargetCurvature batch.
SECOND_ORDER_BATCH_SIZE = 8

# Maximum observation rows per Hu trace/leverage block.
HU_TRACE_BLOCK_SIZE = 256


# Maximum float64 entries in the Hu inverse or gathered leverage values; 0 disables this path.
HU_INVERSE_MAX_ENTRIES = 1_000_000

# Default lme4 optimizer used when constructing strict fit controls.
LME4_DEFAULT_OPTIMIZER = "bobyqa"

# Maximum objective evaluations in strict lme4 optimization controls.
LME4_MAX_EVALUATIONS = 1_000_000

# Absolute parameter stopping tolerance for the strict nloptwrap optimizer.
LME4_NLOPT_PARAMETER_TOLERANCE = 1e-12

# Absolute objective stopping tolerance for the strict nloptwrap optimizer.
LME4_NLOPT_OBJECTIVE_TOLERANCE = 1e-12

# Final trust-region radius used by other strict lme4 optimizers.
LME4_TRUST_REGION_TOLERANCE = 1e-10

# Relative PIRLS PWRSS stopping tolerance for strict non-Gaussian fits.
LME4_PWRSS_TOLERANCE = 1e-10


def _positive_real(name: str, value: float) -> None:
    if (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
        or value <= 0):
        raise ValueError(f"{name} must be a finite positive real value.")


@dataclass(frozen=True)
class CalculationSettings:
    """Calculation parameters captured by a prepared model and its JAX closures."""
    binomial_mean_margin: float = BINOMIAL_MEAN_MARGIN
    working_curvature_floor: float = WORKING_CURVATURE_FLOOR
    working_residual_limit: float = WORKING_RESIDUAL_LIMIT
    # None is normalized to infinity, leaving curvature unbounded above.
    working_curvature_cap: float | None = None
    poisson_eta_limit: float = POISSON_ETA_LIMIT
    poisson_mean_floor: float = POISSON_MEAN_FLOOR
    pwrss_floor: float = PWRSS_FLOOR
    factor_consistency_tolerance: float = DEFAULT_FACTOR_TOLERANCE
    factor_roundoff_multiplier: int = FACTOR_ROUNDOFF_MULTIPLIER
    first_order_batch_size: int = FIRST_ORDER_BATCH_SIZE
    second_order_batch_size: int = SECOND_ORDER_BATCH_SIZE
    hu_trace_block_size: int = HU_TRACE_BLOCK_SIZE
    hu_inverse_max_entries: int = HU_INVERSE_MAX_ENTRIES

    def __post_init__(self) -> None:
        for name, value in (
            ("binomial_mean_margin", self.binomial_mean_margin),
            ("working_curvature_floor", self.working_curvature_floor),
            ("working_residual_limit", self.working_residual_limit),
            ("poisson_eta_limit", self.poisson_eta_limit),
            ("poisson_mean_floor", self.poisson_mean_floor),
            ("pwrss_floor", self.pwrss_floor),
            ("factor_consistency_tolerance", self.factor_consistency_tolerance),
        ):
            _positive_real(name, value)
        for name, value in (
            ("factor_roundoff_multiplier", self.factor_roundoff_multiplier),
            ("first_order_batch_size", self.first_order_batch_size),
            ("second_order_batch_size", self.second_order_batch_size),
            ("hu_trace_block_size", self.hu_trace_block_size),
            ("hu_inverse_max_entries", self.hu_inverse_max_entries),
        ):
            minimum = 0 if name == "hu_inverse_max_entries" else 1
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        if self.binomial_mean_margin >= 0.5:
            raise ValueError("binomial_mean_margin must be below 0.5.")
        if self.poisson_eta_limit > math.log(float.fromhex("0x1.fffffffffffffp+1023")):
            raise ValueError("poisson_eta_limit must permit finite float64 exponentiation.")
        cap = self.working_curvature_cap
        if cap is None:
            cap = float("inf")
            object.__setattr__(self, "working_curvature_cap", cap)
        if (isinstance(cap, bool) or not isinstance(cap, Real)
            or math.isnan(cap) or cap < self.working_curvature_floor):
            raise ValueError("working_curvature_cap must be None or at least working_curvature_floor.")
