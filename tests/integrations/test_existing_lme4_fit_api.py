"""Native approximation, import reuse, total offsets and response encodings."""

import jax
import numpy as np
import pytest
import rpy2.robjects as ro
from rpy2.robjects.packages import importr
from tests.fixtures.r_datasets import get_dataset_config, load_dataset_frame

import nudge
from nudge.lme4.fitting import fit_bundle

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def lme4():
    return importr("lme4")


@pytest.fixture(scope="module")
def sleepstudy_lmer_fit(lme4):
    ro.r('data(sleepstudy, package="lme4")')
    return ro.r(
        'lme4::lmer(Reaction ~ Days + (Days | Subject), data=sleepstudy, REML=FALSE)'
    )


@pytest.fixture(scope="module")
def cbpp_glmer_fit(lme4):
    ro.r('data(cbpp, package="lme4")')
    return ro.r(
        "lme4::glmer("
        "cbind(incidence, size - incidence) ~ period + (1 | herd), "
        "data=cbpp, family=binomial)"
    )


def test_non_gaussian_nagq_contract(cbpp_glmer_fit) -> None:
    cfg = get_dataset_config("cbpp")
    frame = load_dataset_frame(get_dataset_config("cbpp"))
    assert fit_bundle(
        formula=cfg.formula,
        data=frame,
        family=cfg.family,
        n_agq=0,
    ).fit.n_agq == 0
    control = nudge.make_fit_control(family=cfg.family, strict=True)
    joint = fit_bundle(
        formula=cfg.formula,
        data=frame,
        family=cfg.family,
        control=control,
    )
    assert joint.fit.n_agq == 1
    refitter = nudge.WeightedRefitter(formula=cfg.formula, data=frame, family=cfg.family,
                                    mode="ML", control=control)
    repeated = refitter.fit(np.ones(len(frame)), start_theta=joint.fit.theta, start_beta=joint.fit.beta)
    assert repeated.n_agq == 1 and repeated.converged
    np.testing.assert_allclose(repeated.deviance, joint.fit.deviance, rtol=0., atol=1e-5)
    for family, approximation in (("gaussian", None), (cfg.family, 0)):
        with pytest.raises(ValueError, match="non-Gaussian n_agq=1"):
            fit_bundle(formula=cfg.formula, data=frame, family=family,
                       n_agq=approximation, start_beta=joint.fit.beta)
        invalid = nudge.WeightedRefitter(formula=cfg.formula, data=frame, family=family,
                                        mode="ML", n_agq=approximation)
        with pytest.raises(ValueError, match="non-Gaussian n_agq=1"):
            invalid.fit(np.ones(len(frame)), start_beta=joint.fit.beta)
    with pytest.raises(ValueError, match="above 1"):
        fit_bundle(formula=cfg.formula, data=frame, family=cfg.family, n_agq=2)
    with pytest.raises(TypeError, match="integer 0 or 1"):
        fit_bundle(formula=cfg.formula, data=frame, family=cfg.family, n_agq=True)
    with pytest.raises(ValueError, match="start_beta"):
        fit_bundle(
            formula=cfg.formula,
            data=frame,
            family=cfg.family,
            n_agq=0,
            start_beta=np.zeros(4),
        )
    with pytest.raises(ValueError, match="does not match"):
        fit_bundle(fit=cbpp_glmer_fit, n_agq=0)
    ro.globalenv["nudge_cbpp_nagq1"] = cbpp_glmer_fit
    try:
        nagq2_fit = ro.r("update(nudge_cbpp_nagq1, nAGQ = 2L)")
    finally:
        ro.r("rm(nudge_cbpp_nagq1, envir = .GlobalEnv)")
    with pytest.raises(ValueError, match="above 1"):
        fit_bundle(fit=nagq2_fit)


def test_existing_fit_path_does_not_refit(
    sleepstudy_lmer_fit,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rds_path = tmp_path / "sleepstudy_fit.rds"
    serialize = ro.r("function(fit) serialize(fit, NULL)")
    before = bytes(serialize(sleepstudy_lmer_fit))
    ro.r["saveRDS"](sleepstudy_lmer_fit, str(rds_path))

    def fail_refit(*args, **kwargs):
        raise AssertionError("existing-fit mode must not call _fit_lme4_raw")

    monkeypatch.setattr(
        'nudge.lme4.calls._fit_lme4_raw',
        fail_refit,
    )

    assert fit_bundle(fit=sleepstudy_lmer_fit).family.name == "gaussian"
    assert fit_bundle(rds_path=rds_path).family.name == "gaussian"
    assert nudge.prepare_sensitivity_model(fit=sleepstudy_lmer_fit).bundle.family.name == "gaussian"
    assert nudge.prepare_sensitivity_model(rds_path=rds_path).bundle.family.name == "gaussian"
    assert bytes(serialize(sleepstudy_lmer_fit)) == before


def test_summed_offsets_follow_fitted_rows_after_rds_import(lme4, tmp_path):
    fit = ro.r('''
        data(sleepstudy, package="lme4")
        d <- sleepstudy
        d$off1 <- seq_len(nrow(d))/100
        d$off2 <- cos(seq_len(nrow(d)))/3
        d$Days[c(3, 21)] <- NA_real_
        lmer(Reaction ~ Days + (Days | Subject) + offset(off1), d,
             offset=off2, subset=seq_len(nrow(d)) %% 7 != 0, REML=FALSE)
    ''')
    frame = ro.r("model.frame")(fit)
    row_indices = np.asarray(ro.r("as.integer")(ro.r("rownames")(frame)), dtype=int)
    expected = row_indices / 100. + np.cos(row_indices) / 3.
    assert 3 not in row_indices and 21 not in row_indices
    assert np.all(row_indices % 7 != 0)
    np.testing.assert_allclose(ro.r("stats::model.offset")(frame), expected, rtol=0., atol=1e-15)
    path = tmp_path / "offset-fit.rds"
    ro.r("saveRDS")(fit, str(path))
    bundle = fit_bundle(rds_path=path)
    np.testing.assert_allclose(bundle.design.offset, expected, rtol=0., atol=1e-15)
    prepared = nudge.prepare_sensitivity_model(bundle=bundle)
    np.testing.assert_allclose(prepared.design.offset, expected, rtol=0., atol=1e-15)


def test_native_factor_response_adapter_preserves_level_order():
    from nudge.lme4.extraction import _extract_response_from_model_frame
    from nudge.fitted.family import GLMMFamily, normalize_response
    frame = ro.r('model.frame(y~1, data.frame(y=factor(c("no","yes","no"), levels=c("no","yes"))))')
    raw, weights, _ = _extract_response_from_model_frame(frame)
    response = normalize_response(raw, GLMMFamily("binomial"), n_obs=3, weights=weights)
    np.testing.assert_array_equal(response.y, [0, 1, 0])
    np.testing.assert_array_equal(response.trials, [1, 1, 1])
    np.testing.assert_array_equal(response.weight_scale, [1, 1, 1])
    assert response.binomial_trials_from_weights is False
    np.testing.assert_array_equal(response.likelihood_constant, [0., 0., 0.])
