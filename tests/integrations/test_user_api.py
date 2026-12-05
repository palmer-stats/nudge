"""User-facing tables and predictions on fitted lme4 models."""

import numpy as np
import pytest
import rpy2.robjects as ro
from rpy2.robjects.packages import importr

import nudge
from nudge.fitted.metadata import RandomTerm


@pytest.fixture(scope="module")
def sleepstudy_model(tmp_path_factory):
    importr("lme4")
    ro.r('data(sleepstudy, package="lme4")')
    fit = ro.r('lmer(Reaction ~ Days + (Days | Subject), data=sleepstudy, REML=FALSE)')
    path = tmp_path_factory.mktemp("user_api") / "sleepstudy_fit.rds"
    ro.r["saveRDS"](fit, str(path))
    return nudge.prepare_sensitivity_model(rds_path=path), fit


@pytest.mark.slow
def test_rds_parameter_catalogs(sleepstudy_model):
    model, fit = sleepstudy_model
    assert model.summary().loc[0, "labels_available"]
    fixed = model.parameters("fixed")
    assert fixed["name"].tolist() == ["(Intercept)", "Days"]
    np.testing.assert_allclose(fixed["estimate"], model.state()["beta"])
    np.testing.assert_allclose(model.parameters("random")["estimate"], model.state()["b"])
    assert model.parameters("random").loc[0, "name"] == "Subject / 308 / (Intercept)"
    assert model.group_rows("Subject", "308") == list(range(10))
    np.testing.assert_allclose(model.parameters("variance")["estimate"],
                               model.parameters("sd")["estimate"] ** 2)
    covariance = np.asarray(ro.r("function(fit) as.matrix(VarCorr(fit)$Subject)")(fit))
    np.testing.assert_allclose(model.parameters("variance")["estimate"],
                               np.diag(covariance), rtol=1e-6, atol=1e-8)
    expected_correlation = covariance[0, 1] / np.sqrt(covariance[0, 0] * covariance[1, 1])
    np.testing.assert_allclose(model.parameters("correlation")["estimate"].iloc[0],
                               expected_correlation, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(model.parameters("residual_sd")["estimate"].iloc[0],
                               float(ro.r["sigma"](fit)[0]), rtol=1e-6, atol=1e-8)


def test_display_labels_preserve_fitted_r_structure():
    importr("lme4")
    ro.r('data(sleepstudy, package="lme4")')
    fit = ro.r('''
        d <- sleepstudy[seq(2, nrow(sleepstudy), by=2), ]
        d$Subject <- factor(d$Subject, levels=c("unused", rev(levels(d$Subject))))
        d$batch <- factor(rep(letters[1:3], length.out=nrow(d)))
        d$Reaction[4] <- NA_real_
        lmer(Reaction ~ Days + (1 | Subject) + (0 + Days | Subject) +
             (1 | batch), data=d, REML=FALSE)
    ''')
    design = nudge.fit_bundle(fit=fit).design
    labels = design.labels
    get_me = ro.r["getME"]
    frame = ro.r["model.frame"](fit)
    assert labels.row_names == tuple(map(str, ro.r["rownames"](frame)))
    assert labels.fixed_names == tuple(map(str, ro.r["colnames"](get_me(fit, "X"))))
    assert labels.theta_names == tuple(map(str, ro.r["names"](get_me(fit, "theta"))))
    flist = get_me(fit, "flist")
    assert labels.group_levels == tuple(
        (str(name), tuple(map(str, ro.r["levels"](flist.rx2(name)))))
        for name in flist.names
    )
    names = tuple(tuple(map(str, term)) for term in get_me(fit, "cnms"))
    assignments = tuple(int(x)-1 for x in ro.r["attr"](flist, "assign"))
    pointers = tuple(map(int, get_me(fit, "Gp")))
    expected = tuple(RandomTerm(
                         block=block, group=str(flist.names[group]), start=pointers[block],
                         names=names[block], levels=tuple(map(str, ro.r["levels"](flist[group]))),
                     )
                     for block, group in enumerate(assignments))
    assert labels.random_terms == expected
    assert len(labels.row_names) == design.n_obs == 89
    assert len(labels.random_terms) == 3
