"""Configured native datasets and independent R objective references."""

from dataclasses import dataclass
from textwrap import dedent
from collections.abc import Callable

import pandas as pd
from rpy2.robjects import default_converter, pandas2ri
import rpy2.robjects as ro
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.packages import importr

from nudge.lme4.fitting import fit_bundle
from nudge.lme4.fitting import make_fit_control
from nudge.lme4.results import Lme4ModelBundle


@dataclass(frozen=True)
class GLMMDataset:
    bundle: Lme4ModelBundle
    df: pd.DataFrame


def _preprocess_cbpp(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(period=df["period"].astype(str).astype("category"))


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    dataset: str
    family: str
    formula: str
    preprocess: Callable[[pd.DataFrame], pd.DataFrame] | None = None
    mode: str = "ML"

    def build_r_script(self) -> str:
        if self.family == "gaussian":
            return dedent(
                f"""
                pf <- lFormula({self.formula}, {self.dataset}, REML = FALSE)
                devfun <- do.call(mkLmerDevfun, pf)
                list(devfun=devfun)
                """
            )
        return dedent(
            f"""
            pf <- glFormula({self.formula}, data = {self.dataset}, family = {self.family})
            stage1 <- do.call(mkGlmerDevfun, pf)
            joint_devfun <- updateGlmerDevfun(stage1, pf$reTrms, nAGQ = 1L)
            list(joint_devfun=joint_devfun)
            """
        )


DATASET_CONFIGS: dict[str, DatasetConfig] = {
    cfg.name: cfg
    for cfg in (
        DatasetConfig(
            name="sleepstudy",
            dataset="sleepstudy",
            family="gaussian",
            formula="Reaction ~ Days + (Days | Subject)",
        ),
        DatasetConfig(
            name="cbpp",
            dataset="cbpp",
            family="binomial",
            formula="cbind(incidence, size - incidence) ~ period + (1 | herd)",
            preprocess=_preprocess_cbpp,
        ),
        DatasetConfig(
            name="grouseticks",
            dataset="grouseticks",
            family="poisson",
            formula="TICKS ~ 1 + (1 | BROOD)",
        ),
    )
}


def get_dataset_config(name: str) -> DatasetConfig:
    try:
        return DATASET_CONFIGS[name]
    except KeyError as exc:
        raise KeyError(f"Unknown dataset config: {name}") from exc


def load_configured_dataset(
    config: DatasetConfig,
    *,
    n_agq: int | None = None,
    strict: bool = False,
) -> GLMMDataset:
    """Load, preprocess and fit once; retain the inputs used by numerical tests."""
    df = load_dataset_frame(config)
    bundle = fit_bundle(
        formula=config.formula,
        data=df,
        family=config.family,
        mode=config.mode,
        n_agq=n_agq,
        control=make_fit_control(family=config.family, strict=True) if strict else None,
    )
    return GLMMDataset(bundle=bundle, df=df)


def load_dataset_frame(config: DatasetConfig) -> pd.DataFrame:
    """Load and preprocess a configured lme4 data frame without fitting it."""
    importr("lme4")
    ro.r(f"library(lme4); data({config.dataset})")
    with localconverter(default_converter + pandas2ri.converter):
        data_obj = ro.r(config.dataset)
    frame = data_obj if isinstance(data_obj, pd.DataFrame) else pandas2ri.rpy2py(data_obj)
    if config.preprocess is not None:
        frame = config.preprocess(frame)
    return frame.reset_index(drop=True)
