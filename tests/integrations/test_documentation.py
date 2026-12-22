"""Exercise the published examples with their own data and working directory."""

from pathlib import Path
import re

import jax
import numpy as np
import pandas as pd

DOCS = Path(__file__).resolve().parents[2] / "docs"


def run_examples(filename):
    from rpy2.robjects import r

    scope = {}
    text = (DOCS / filename).read_text()
    for language, source in re.findall(r"```(python|r)\n(.*?)\n```", text, re.S):
        if language == "r":
            r(source)
        else:
            exec(compile(source, filename, "exec"), scope)
    return scope


def test_api_examples(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    api = run_examples("api.md")
    series = api["series"]
    assert series.order == 4 and np.isfinite(series.target).all()
    np.testing.assert_allclose(api["gradient"].derivative.item(), series.target[0])
    row = api["data"].iloc[api["case"]]
    fitted = api["model"].evaluate(api["probability"], fit=api["fit"])
    np.testing.assert_allclose(api["actual"], (row.incidence + 1) / row["size"] - fitted)
    proportion = api["model"].sensitivity(target=api["residual"], wrt="responses", as_array=True)
    np.testing.assert_allclose(api["per_success"].derivative, proportion / api["data"]["size"].to_numpy())
    jax.clear_caches()


def test_guide_examples(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    guide = run_examples("sensitivity.md")
    pd.testing.assert_frame_equal(pd.read_csv("ranking.csv", dtype={"source_row": str}),
                                  guide["ranking"], check_dtype=False)
    model = guide["model"]
    complement = model.sensitivity(target=model.target("mean", 0), wrt="responses", as_array=True)
    np.testing.assert_allclose(guide["g"] + complement, np.eye(1, model.design.n_obs)[0], atol=1e-10)
    jax.clear_caches()
