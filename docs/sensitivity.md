# Sensitivity user guide

This guide follows a fitted model from individual case rankings to joint
changes in weights, offsets and responses. For argument shapes, units and
return values, see the [API reference](api.md#changes-and-queries).

## R to Python

Save a Gaussian ML fit or a binomial/Poisson fit with `nAGQ=0` or `1` in R:

```r
library(lme4)
fit <- lmer(Reaction ~ Days + (Days | Subject), data=sleepstudy, REML=FALSE)
saveRDS(fit, "sleepstudy_fit.rds")
```

Run in Python from the directory containing that RDS:

```python
import nudge

model = nudge.prepare_sensitivity_model(rds_path="sleepstudy_fit.rds")
print(model.summary().to_string(index=False))
print(model.parameters("fixed").to_string(index=False))

target = model.target("fixed", "Days")
ranking = model.rank(target=target, keep=0.5, top=10)
print(ranking.to_string(index=False))
ranking.to_csv("ranking.csv", index=False)
# Top cases are ranked individually; their joint effects may cancel.
leading_rows = ranking["row"].head(3).tolist()
leading_change = model.weight_change(rows=leading_rows, keep=0.5)
print(model.effect(leading_change, target=target).to_string(index=False))

subject_rows = model.group_rows("Subject", "308")
change = model.weight_change(rows=subject_rows, keep=0.5)
print(model.effect(change, target=target).to_string(index=False))
print(model.effect(change, target=target, order=2).to_string(index=False))
```

### lme4 correspondence

Use `model.fit_state()` for copies of fitted parameters and `model.diagnostics()`
to inspect optimizer status, stationarity, solve accuracy and safeguard activity.
See the [API reference](api.md#prepare-a-model) for preparation options and
[backend](backend.md#preparation-and-solves) for factor repair and failure conditions.

| In R | In this API |
|---|---|
| [`fixef(fit)`][fixef-doc] | `model.parameters("fixed")` |
| [`ranef(fit, condVar=FALSE)`][ranef-doc] | `model.parameters("random")` (long table, separate block IDs) |
| [`VarCorr(fit)`][varcorr-doc] random-effect SDs, variances, correlations | `model.parameters("sd")`, `"variance"`, `"correlation"` |
| `sigma(fit)` for Gaussian fits | `model.parameters("residual_sd")` |
| [`getME(fit,"theta")`, `getME(fit,"u")`][getme-doc] | `model.parameters("theta")`, `"spherical"` |
| [`predict(fit,type="response",re.form=NULL)`][predict-doc] at a fitted row | `model.target("mean", row)` |
| [`predict(fit,type="link",re.form=NULL)`][predict-doc] at a fitted row | `model.target("link", row)` |

`random` gives conditional deviations `b`; `coef(fit)` adds fixed effects.
`sd` gives VarCorr distribution SDs, including Gaussian scale. These are
parameter estimates, not standard errors, confidence intervals, or conditional
SDs from `ranef(..., condVar=TRUE)`.

### Selection and interpretation

`model.rows()` maps zero-based fitted positions (`row`) to original R row names
(`source_row`). Select positions from the `row` column, including in rankings.
After NA removal or subsetting, subtracting one from R row names will not recover
these positions. Factor levels use exact strings, such as `"308"`.

Select outputs using names actually shown by the catalogs:

```python
print(model.parameters("sd").to_string(index=False))
subject_sd = model.target("sd", "Subject / (Intercept)")
subject_mode = model.target("random", "Subject / 308 / (Intercept)")
print(model.rank(target=subject_sd, by="Subject", keep=0.5).to_string(index=False))
```

`keep=0.5` halves original weights, `keep=0` sets them to zero and `keep=2`
doubles them. Both `weight_change` and `rank` allow any finite nonnegative
multiplier. An additive `weight_deltas` entry uses raw weight units. Selected rows
change jointly relative to the original fit. Gaussian zero weighting retains
the original row count, so it differs from deleting rows.

For a binary response, one row represents one trial and the weights are case
weights. For R factors, the first level represents failure and other levels
represent success. If a binomial vector contains any proportion strictly
between zero and one, its weights specify fixed trial counts. In that case
use offset or response queries. For grouped observations, supply
`cbind(successes, failures)` to distinguish trial counts from case weights
even when every observed proportion is zero or one. Rows with zero trials
contribute nothing to the likelihood.

`sensitivity` returns local derivatives, `rank` screens first-order predictions,
and `effect` gives a Taylor prediction. Check selected finite changes by refitting
in R. Predictions and second-order corrections do not establish causal effects
or confidence bounds.

### Arithmetic targets

Combine targets from one model with `+`, `-`, `*`, `/`, unary signs, or `sum`.
Finite Python and NumPy real scalar constants work in either operand order.
Use `.named(...)` to label the result.

```python
fixed_slope = model.target("fixed", "Days")
a = fixed_slope + model.target("random", "Subject / 308 / Days")
b = fixed_slope + model.target("random", "Subject / 309 / Days")
c = model.target("residual_sd")
contrast = ((a - b) / c).named("Subject slope difference / residual SD")

print(model.sensitivity(target=contrast, wrt="weights").to_string(index=False))
print(model.rank(target=contrast, keep=0.8, top=5).to_string(index=False))
change = model.offset_change(rows=[0, 2], add=0.01)
print(model.effect(change, target=contrast, order=2).to_string(index=False))
```

The complete expression is differentiated, including changes to fitted
denominators and product/quotient curvature. Target operands vary with the fit;
numeric constants, including captured values from `model.fit_state()`, stay fixed.
Combine targets before querying effects.

Zero literal denominators fail at construction. Zero target denominators or
nonfinite intermediate values raise `ValueError` at baseline evaluation. Small
nonzero denominators are not clipped and can produce large sensitivities;
ratios valid at baseline can fail under finite changes.

Arrays, booleans, complex constants, NumPy ufunc calls, and targets from another
model are unsupported operands. Use `float(value)` to freeze a scalar array
as a constant.

### Callable combinations and directional orders

`combine` applies a pure JAX scalar function to targets from the same model.
Finite real constants are also accepted, with at least one Target operand.
For example, with a positive random-effect SD:

```python
import jax.numpy as jnp

combined = model.combine(
    lambda a, s, c: jnp.exp(c * a) + jnp.log(s),
    fixed_slope, subject_sd, 0.3,
    label="exp(0.3 * Days) + log(subject SD)",
)
series = model.derivatives(leading_change, order=4, target=combined)
print(series.target[3])
```

`series.target[3]` gives the fourth derivative along the joint change.
The baseline is `series.target_value`. For a prediction alone, call
`model.effect(leading_change, target=combined, order=4)`. It divides each
derivative by its factorial and sums the terms at `t=1`. Choose the call
that gives the quantity you need. Each computes the directional series.

Use a smooth JAX function whose intermediate values are finite at the
baseline. See the [API reference](api.md#changes-and-queries) for derivative
orders and the [numerical checks](backend.md#accuracy-checks-and-cost) for
tested workloads and first-use cost.

## Response sensitivity

A residual changes both through the observation and through the fitted mean.
Use the live inputs in a `nudge.TargetValues` callback to include the direct
term. Here the Gaussian response at row 0 changes by 0.1.

```python
observed = model.custom_target(
    lambda v: v.inputs.responses[0], label="First observation",
)
residual = observed - model.target("mean", 0)
g = model.sensitivity(target=residual, wrt="responses", as_array=True)
edit = model.response_change(rows=[0], add=.1)
print(model.effect(edit, target=residual, order=2))
```

The first entry of `g` includes +1 from the observation. Selecting
`rows=[5, 1, 5]` preserves order and duplicates. For a group moving
together, sum the derivatives of its rows, or use a row of a direction
matrix for the fitted-state response.

For Poisson data one unit is a count. For grouped binomial data compare
rows on the scale of the question. A common change in success proportion
uses the default. To replace one failure by one success at fixed trials,
pass `response_units="successes"` to both `sensitivity` and `response_change`.
The two scales coincide for binary responses. A finite flip may differ
from its local prediction. The [API example](api.md#input-values-and-units)
checks a one-success change in grouped data with `WeightedRefitter`.

## Smooth scenarios

The [calibration example](../examples/custom_perturbation.py) changes the
case weights in the grouped binomial `cbpp` model. Each weight is multiplied
by `size ** a[0]` and, in period 2, by `exp(a[1])`. The weights are then
rescaled to their original sum. The number of trials in each row stays fixed.
Run `python -m examples.custom_perturbation` from the repository root to see
the gradient, mixed derivative and fourth-order prediction for the herd
random-intercept standard deviation.

The mixed derivative includes the effect of normalizing the weights.
`path.along([.1, -.15])` follows both tilts together. Its `endpoint_change()`
gives the same final weights for a native refit. The straight path to those
weights can have different derivatives. See [smooth perturbations](api.md#smooth-perturbations).

## Offset sensitivity

Offsets add on the link scale: `add=0.1` is not a probability increment, and
`offset(log(exposure))` changes log exposure. Responses, weights, and trial counts
stay fixed.

```python
change = model.offset_change(rows=[0, 2], add=0.1)
print(model.sensitivity(target=target, rows=[0, 2], wrt="offsets"))
print(model.effect(change, target=target))
```

## Mixed second-order sensitivity

```python
weights = model.weight_change(rows=[0, 2], keep=0.8)
offsets = model.offset_change(rows=[1], add=0.01)
joint = model.change(weight_deltas={0: -0.2, 2: -0.2},
                     offset_deltas={1: 0.01})
print(model.effect(joint, target=target, order=2))
print(model.curvature(weights, other=offsets, target=target))
```

The deltas above assume unit weights; use `weight_change` for fractional changes.
`curvature` returns a derivative; `effect(order=2)` includes half the directional
second derivative as the Taylor correction.

### Second-order limitations

Queries above first order remain available with zero baseline weights, boundary
covariance coordinates and active safeguards. Diagnostics report their counts
and raw Gaussian PWRSS. Derivatives follow the implemented guarded equations and
the frozen baseline residual mask. At a safeguard boundary, the reported local
derivative need not describe a perturbation that crosses into another branch.
Nonfinite results and failed required factorizations still raise errors without
refitting or reducing the requested order.

Higher order need not improve a large-change prediction, including when the
endpoint sets weights to zero. These are local Taylor approximations. See the
[derivative equations](backend.md).

[fixef-doc]: https://lme4.github.io/lme4/reference/fixef.html
[ranef-doc]: https://lme4.github.io/lme4/reference/ranef.html
[varcorr-doc]: https://lme4.github.io/lme4/reference/VarCorr.html
[getme-doc]: https://lme4.github.io/lme4/reference/getME.html
[predict-doc]: https://lme4.github.io/lme4/reference/predict.merMod.html
