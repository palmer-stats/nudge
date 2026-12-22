# API reference

Rows are zero-based positions retained by the fit. A prepared model supports
case gradients, mixed second derivatives and directional derivatives of any
positive order. To combine inputs, see [smooth perturbations](#smooth-perturbations).

| Question | Method |
|---|---|
| How does the target respond to each input? | `model.sensitivity(target=t, wrt=...)` |
| Which cases have the largest predicted effects? | `model.rank(target=t)` |
| What are the actual derivatives along a path? | `model.derivatives(path, order=k, target=t)` |
| What change does the Taylor series predict? | `model.effect(path, order=k, target=t)` |
| How do two directions interact? | `model.curvature(u, other=v, target=t)` |

The [user guide](sensitivity.md) walks through a fitted model. The examples
below use the grouped binomial `cbpp` model from lme4. Run the blocks in
order from the repository root. The [fitting example](../examples/custom_perturbation.py)
uses `cbind(incidence, size - incidence) ~ period + (1 | herd)` and keeps
the original data for checking predictions by refitting.

```python
import nudge
from examples.custom_perturbation import fit_cbpp

model, data = fit_cbpp()
```

## Prepare a model

Supply one source: `fit=`, `rds_path=`, `bundle=`, or `formula=`, `data=`, `family=`.
`data` is a pandas DataFrame; formula/data models are fitted by lme4. Supported
models use Gaussian identity (ML), binomial logit or Poisson log; REML and other
links are rejected. Imports retain fitted parameters and nAGQ.
See [preparation and solves](backend.md#preparation-and-solves) for factor repair,
finite-block requirements and diagnostic interpretation.

When importing a binomial model with `fit=` or `rds_path=`, Nudge warns if
lme4 may have rounded a positive case weight of 0.5 or less to zero in the
likelihood. The imported estimates are preserved. Even a converged fit can
be affected. Refit with Nudge using the original formula, data and weights
before interpreting sensitivities. See [binary case weights](backend.md#accuracy-checks-and-cost).

| Argument | Meaning |
|---|---|
| `mode` | `"ML"`; an imported fit's mode must match. |
| `n_agq` | Non-Gaussian approximation, integer 0 or 1; must match an imported fit. |
| `weights` | Raw weights in input-data order, for a new fit. |
| `control` | lme4 control for a new fit. |
| `start_theta` | Real, finite covariance starting values for a new fit. |
| `start_beta` | Real, finite fixed-effect starting values for a new non-Gaussian `n_agq=1` fit. |
| `settings` | Immutable `CalculationSettings` for factor consistency, numerical safeguards and batch sizes. |

Returns a `SensitivityModel`. `nudge.fit_bundle(...)` extracts a fit and design
without sensitivity preparation.

`WeightedRefitter.from_model(model, data=frame, control=control)` takes a
private snapshot of the source data. Supply the fitted rows in their original
order, with the same formula inputs and grouping levels. At construction
Nudge checks the response, trial counts, fixed and random effects designs,
group membership and level order against the fit. A new DataFrame index
is fine. Each call to
`refitter.fit(weights)` starts independently and accepts either raw weights
or a `Change` from that model. A change can move weights, total offsets and
responses together. The refitter accounts for both formula and external offsets.

Response edits support numeric columns and binomial count pairs, including
`cbind(incidence, size - incidence)`. They replace the formula response while
keeping predictors fixed. List predictors explicitly. The refitter rejects
dot expansion and a response repeated as a predictor because renaming the
response can change the fitted design. Factor and transformed
responses require a separate source-data fit. Integer counts
use the standard family. Fractional counts use a [continuous likelihood](backend.md#accuracy-checks-and-cost)
for checking local derivatives. Inspect `fit.converged` and `fit.message` before
interpreting the result.

Omitting an argument uses its stored value.

| Optional argument to `fit` | Stored value | Explicit `None` |
|---|---|---|
| `start_theta` | Fitted covariance parameters | Omit this start |
| `start_beta` | Fitted fixed effects for a non-Gaussian `n_agq=1` fit | Omit this start |
| `control` (keyword only) | Control passed to `from_model` | Use lme4 defaults |

For native refits alone, pass a `fit_bundle()` result to
`WeightedRefitter.from_model(bundle, data=frame, control=control)`.
This keeps the same starts and offsets without preparing sensitivity calculations.
Use `refitter.fit(weights)` with raw weights in fitted-row order. Passing a
`Change` requires the prepared model that created it.

Pass calculation limits in one immutable settings record, for example
`prepare_sensitivity_model(rds_path="model.rds", settings=nudge.CalculationSettings(hu_trace_block_size=128))`.
`factor_consistency_tolerance` defaults to `1e-6` and controls rebuilding an
inconsistent imported sparse factor at unchanged parameters.
Available settings and defaults are documented in [constants.py](../nudge/constants.py).
Settings are fixed for each prepared model.
`first_order_batch_size` defaults to 32 and bounds temporary derivative and
solve columns. Larger batches use more temporary memory. First-order batch
calculations compile on first use and reuse the compiled function for later
inputs of the same shape; each call computes new results.
Second-order batches similarly retain a compiled calculation, including mode
projections, and use `second_order_batch_size` (default 8). Curvature matrices
reuse the first-response kernel while omitting separate mode outputs.
`make_fit_control(...)` separately accepts optimizer evaluation and stopping limits.

`model.design` is the immutable fitted design.
`bundle.model_frame` contains the R model frame after formula transformations
and row omission. Refitting requires the caller's source data.

## Inspect and select

| Method | Return value and selection |
|---|---|
| `summary()` | One-row DataFrame of model metadata and label availability. |
| `inputs()` | Immutable `Inputs(weights, offsets, responses)` in fitted order. |
| `rows()` | DataFrame: `row`, original R `source_row`, `weight`, `offset`, and group codes/labels. |
| `parameters(kind="fixed")` | DataFrame: `index`, `name`, `estimate`, and group/block/term columns. |
| `group_rows(group, level)` | Fitted-row list for an exact level string, e.g. `("Subject", "308")`. |
| `target(kind, key=None)` | Scalar target selected by parameter name or zero-based catalog index. |
| `custom_target(function, label=...)` | Scalar from a pure JAX callback taking one `nudge.TargetValues`. |
| `combine(function, *targets, label=...)` | Smooth JAX scalar function of same-model targets and finite real constants; at least one target is required. |
| `evaluate(target, fit=None, change=None)` | Scalar target value at baseline or supplied fitted parameters, using baseline or changed inputs. |

Kinds are `fixed`, `random`, `theta`, `spherical`, `sd`, `variance`, `correlation`,
and Gaussian-only `residual_sd`. `random` gives conditional deviations;
SD/variance/correlation describe random-effect distributions, not standard errors.
`combine` accepts any real scalar JAX function differentiable through the
requested order. Target operands vary along the fitted path; numeric constants
and numerically captured baseline parameters stay fixed. Use `custom_target`
for scalar functions of parameter arrays or direct dependence on any live input.
The callback receives one `TargetValues` argument. It exposes `v.beta`, `v.u`,
`v.theta`, model-scale random effects `v.b` and the live inputs
`v.inputs.weights`, `v.inputs.offsets` and `v.inputs.responses`.
Nonscalar callbacks raise `TypeError`.

`target("mean", row)` and `target("link", row)` select the fitted mean or linear
predictor, including random effects. Binomial means are probabilities.
`target("residual_sd")` takes no key.

Targets from the same model support `+`, `-`, `*`, `/`, unary signs, and finite
real constants. Use `.named(label)` for a readable name.

For example, differentiate the entropy of a fitted binomial probability.

```python
import jax.numpy as jnp

case = model.rows().iloc[0]["row"]
change = model.weight_change(rows=[case], keep=0.8)
probability = model.target("mean", case)
entropy = model.combine(
    lambda p: -p * jnp.log(p) - (1 - p) * jnp.log1p(-p),
    probability,
    label="Prediction entropy",
)
entropy_effect = model.effect(change, target=entropy, order=2)
```

## Changes and queries

| Method | Arguments and result |
|---|---|
| `weight_change(rows=..., keep=...)` | Multiply each original weight by a finite `keep >= 0`. Rows must be nonempty and unique. |
| `offset_change(rows=..., add=...)` | Finite additive offset change on the linear-predictor scale. |
| `response_change(rows=..., add=..., response_units=None)` | Add the same amount to each selected response. |
| `change(weight_deltas=..., offset_deltas=..., response_deltas=..., response_units=None)` | Additive `{row: delta}` mappings or dense fitted-row vectors; resulting weights must be nonnegative. |
| `sensitivity(target=..., rows=None, wrt="weights", as_array=False, response_units=None)` | Select `"weights"`, `"offsets"` or `"responses"`. Omit rows for all cases. Explicit rows retain order and duplicates. Use `as_array=True` for just the derivative vector. |
| `sensitivity(rows=None, wrt="weights", response_units=None)` | Without a target, return a `CasewiseSensitivity` with one row per selected observation for each parameter block. |
| `sensitivity(directions=..., wrt="weights", response_units=None)` | Return a `DirectionalSensitivity` with one row per joint direction in a `(K, N)` matrix. |
| `rank(target=..., by=None, keep=0, direction="absolute", top=10)` | First-order weight screening by row or group. Choose absolute/increase/decrease. `top=None` returns all. |
| `derivatives(change, order=..., target=None)` | `DerivativeSeries` of actual directional derivatives through the requested positive integral order. |
| `derivatives(changes, order=2)` | For a sequence of changes, return `SecondOrderSensitivity`. Each block in `first` and `second` has one row per change in input order. |
| `effect(change, target=..., order=1)` | One-row Taylor prediction through the requested positive integral order. |
| `curvature(change, target=..., other=None)` | Mixed derivative; omitted `other` repeats the direction. |
| `curvature_matrix(weight_directions=None, target=..., offset_directions=None, response_directions=None, response_units=None, perturbation=None, directions=None)` | Symmetric NumPy `(K, K)` array for `(K, N)` direction rows. |

`N` counts fitted rows. Directions are additive deltas; omitted components are
zero. Changes use original weights, offsets and responses and leave the model unchanged.
Create changes with the model factories. Use finite real numbers for edits,
parameters and directions. Booleans and text are rejected, including in
mixed lists. Explicit zero deltas, `keep=1` and scaling a zero weight
leave the corresponding rows unchanged and omit them from the edit counts.
An explicitly supplied `(0,N)` direction collection returns a float64 `(0,0)`
curvature matrix. Omitting all direction arguments is invalid. A zero
direction still validates its target baseline.
Scalar curvature kernels are compiled lazily and reused by the target.
`curvature_matrix` computes each first response once and retains it only for
that query, using `O(K * (p + q + dim(theta)))` additional memory. Pair
evaluations are bounded by `second_order_batch_size`.


### Input values and units

`model.inputs()`, `change.input_values()` and `change.input_deltas()` give
the baseline, endpoint and additive movement respectively. Each has
`weights`, `offsets` and `responses` fields containing float64 JAX arrays of
length `N`. Use `x.replace(responses=...)` to return a new value. To
evaluate a target at changed inputs with the original parameters use
`model.evaluate(t, change=c)`. Supply `fit=` for a compatible refitted state.

| Input | Derivative unit | Finite change endpoint |
|---|---|---|
| Weight | One raw weight unit | Nonnegative |
| Offset | One link-scale unit | Any finite real |
| Gaussian response | One outcome unit | Any finite real |
| Poisson response | One count on the continuous score | Nonnegative |
| Binomial response | One unit of success proportion at fixed trials | Between zero and one, inclusive |

For a binomial response, `response_units="successes"` measures the local
effect of replacing a failure by a success. With `m` fixed trials this divides
the proportion derivative by `m`. Use `"proportion"` or omit the keyword for
the default. The keyword applies to response selectors, deltas and direction
arrays on either side of a mixed derivative. Supply it only for binomial
responses. Scalar response tables report `response_units`. The arrays in
`Inputs`, including those in a callback or change, always use proportions for
binomial models.

In the first herd and period, replace one failure by a success, holding
the number of trials fixed. The residual is the observed proportion minus
the fitted probability. Its derivative per additional success includes the
direct increase of `1 / size` in the observed proportion.

```python
observed = model.custom_target(
    lambda v: v.inputs.responses[case], label="Observed proportion",
)
residual = observed - probability
per_success = model.sensitivity(target=residual, wrt="responses",
                                response_units="successes")
extra = model.response_change(rows=[case], add=1, response_units="successes")
refitter = nudge.WeightedRefitter.from_model(model, data=data)
fit = refitter.fit(extra)
if not fit.converged:
    raise RuntimeError(fit.message)
actual = model.evaluate(residual, fit=fit, change=extra)
```

Pass the same change to `evaluate` so the observed proportion and fitted
probability both refer to the edited data.

Exclude zero-trial rows from response selectors and give them zero response
movement in joint directions. A zero case weight with positive trials still
admits a direct target derivative.

For a binomial vector containing only zeros and ones, Nudge treats each row
as one trial and the supplied weights as case weights. If any proportion lies
strictly between zero and one, the weights give the fixed trial counts.
Use `cbind(successes, failures)` for grouped data to make the trial counts
explicit and allow separate case weights. This matters when every group has
only successes or only failures.

`weight_change` and `rank` accept the same multiplier. A weight of 3
becomes 6 under `keep=2` and 5 under `weight_deltas={i: 2}`. Add a raw
increment to give a zero-weight case mass.
Direction arrays may have either sign, including when a unit step would
produce an invalid weight. A finite `Change` or `effect` requires a valid endpoint.

Use `change.input_values().weights` for the exact `keep * original_weight`
endpoint. Reconstructing it from a delta can introduce cancellation.

For first derivatives of the whole fitted state, omit the target. Both batch
forms return `beta`, `u`, `theta`, and `b` arrays with one derivative per row.
Use `rows` for separate unit changes. A `directions` matrix moves any number
of rows of **one** input type per call, selected by `wrt`. To move weights,
offsets and responses jointly, use `compute_directional_sensitivity(model,
changes=[...])`. Each call uses the model's first-order batch size.

```python
import numpy as np

cases = model.sensitivity(rows=[2, 9, 2])
theta_derivatives = cases.theta[:, 0]
directions = np.zeros((2, len(model.rows())))
directions[0, [2, 9]] = -0.2
directions[1, [3, 4]] = -0.5
joint = model.sensitivity(directions=directions)
```

By default, `sensitivity(target=...)`, `rank`, `effect`, and `curvature` return pandas DataFrames.
For repeated numerical work, `model.sensitivity(target=target, as_array=True)` returns
an independent, writable float64 vector without constructing the table. This option
requires a scalar target and supports all three inputs.
`effect` reports `baseline`, `predicted_change`, and `predicted_value`;
`second_order_correction` is missing for order 1. Curvature includes both first
derivatives and the mixed second derivative.
For order 3 and above, `effect` retains `first_order_change` and
`second_order_correction`, and adds `higher_order_correction` for terms 3 through
the requested order. Each kth derivative is divided by k! in the prediction.

For one path, `derivatives` returns independent float64 NumPy arrays `beta (order,p)`,
`u (order,q)`, `theta (order,m)`, and `b (order,q)`. With a target, it also returns
`target (order,)` and the scalar `target_value`; otherwise both are `None`.
`series.order` is the leading array dimension. Index 0 is derivative one and
index 6 is derivative seven. Orders reject booleans, floating values and
nonpositive integers. There is no fixed order cap. See
[accuracy checks and cost](backend.md#accuracy-checks-and-cost) for tested orders
and workloads.

Weight derivatives use raw weights. Gaussian zero weighting retains the fitted
row count. See [binomial weight restrictions](sensitivity.md#selection-and-interpretation)
and [second-order limitations](sensitivity.md#second-order-limitations).

## Smooth perturbations

`model.custom_perturbation(function, at=0.0, label="perturbation")` creates
a model-owned `Perturbation`. Define a pure JAX function `function(a, x)`
that returns `Inputs` in the same order, shape and float64 dtype. Each leaf
at `at` must match the fitted baseline to relative and absolute tolerance
`1e-12`. Nudge uses the exact fitted values for the solve. The callback
must be smooth through the requested order. It cannot change design columns,
groups, trial definitions or model family. Preserve the original weights
leaf when it represents trials.

```python
import jax.numpy as jnp

target = model.target("fixed", 0)
shift = jnp.linspace(0., .1, len(model.rows()))
path = model.custom_perturbation(
    lambda a, x: x.replace(offsets=x.offsets + jnp.log1p(a * shift)),
    label="Exposure change",
)
gradient = model.sensitivity(target=target, wrt=path)
series = model.derivatives(path, target=target, order=4)
endpoint = path.endpoint_change()
```

For a prediction alone use `model.effect(path, target=target, order=4)` in place of `derivatives`.

- `at` is a finite scalar or a nonempty vector of length `P`. The scalar
  path advances by one by default. `path.along(v)` creates a `PathDirection`
  at `at + t*v`. Match the shape of `at`. A vector requires an explicit
  direction for a series, prediction or endpoint.
- `sensitivity(target=t, wrt=path)` returns `parameter`, `target`, `baseline`,
  `wrt` (the label) and `derivative`. With `as_array=True` the shape is
  `(P,)`, including `(1,)` for a scalar. Omit fitted `rows` and `directions`.
  This derivative is local to `at` and does not require a feasible unit step.
- `curvature(path.along(u), other=path.along(v), target=t)` differentiates
  the same map at `at + s*u + r*v`. `other` defaults to the first direction.
  For K parameter directions pass `curvature_matrix(perturbation=path,
  directions=D, target=t)` with `D.shape == (K,P)`. Use either parameter
  directions or native arrays in a query. Combine interacting scenarios
  in a single map.
- `effect` checks the actual endpoint at one. This check cannot certify
  intermediate inputs or Taylor accuracy. `endpoint_change()` gives an
  additive edit for evaluation and eligible refits. Differentiate the
  original map to preserve its higher derivatives.
- Targets, changes and paths must have the same owner. After `at_state`
  construct new objects. Batches of changes accept additive edits only.
  Higher orders follow one path at a time.

## Raw-array APIs

`p`, `q`, and `m` denote fixed-effect, random-effect, and covariance dimensions.
These queries support Gaussian ML and binomial/Poisson `nAGQ=0` or `1`.
For binomial models whose weights encode trial counts, supplied raw-weight
directions may be all zero. Nonzero trial-count-weight movement, independent
case-weight columns and the full weight gradient remain unsupported.
See the [fixed-trial restriction](sensitivity.md#selection-and-interpretation).

| Function | Inputs and returned arrays |
|---|---|
| `model.sensitivity(wrt="weights", rows=None)` | Choose `"weights"`, `"offsets"` or `"responses"`. Omit `rows` to select all fitted rows. Returns `CasewiseSensitivity` with `indices` and `beta (K,p)`, `u (K,q)`, `theta (K,m)`, `b (K,q)`. |
| `model.sensitivity(wrt=..., directions=...)` | A `(K,N)` direction matrix for one input. Returns `DirectionalSensitivity` with the same blocks. Both forms accept `response_units` for binomial responses. |
| `compute_directional_sensitivity(model, directions=None, changes=None)` | Weight directions `(K,N)` or model-owned joint changes; `DirectionalSensitivity` with the same blocks. |
| `compute_second_order_sensitivity(model, weight_directions=..., offset_directions=..., response_directions=..., other_weight_directions=..., other_offset_directions=..., other_response_directions=..., response_units=None)` | Paired `(K,N)` directions; `first`, `other_first`, `second`. Omit all `other_*` arguments to repeat the primary direction. Otherwise omitted components are zero. `second` is the unscaled derivative. |
| `compute_second_order_sensitivity(model, changes=[change, ...])` | Model-owned changes replace the primary direction arrays; output rows preserve their order and duplicates. The same batch computation is reused. |
| `compute_scalar_sensitivity(model, target)` | Same-model `Target`; `value` and all-case `weight_gradient (N,)`. |
| `TargetCurvature(model, target, batch_size=None).evaluate(directions=None, changes=None)` | Weight directions `(K,N)` or model-owned joint changes; two arrays `(K,)` of first and second derivatives. Batch size defaults to the model's `second_order_batch_size`. |
| `TargetCurvature(...).diagonal(indices=None)` | Raw-weight second derivatives `(K,)` in requested row order, including duplicates. Omitted indices select all fitted rows; basis directions use bounded batches. |

Derivative arrays are float64. `compute_scalar_sensitivity` also returns the
baseline target `value`.

`changes=` is keyword-only. Supply a nonempty sequence instead of primary
direction arrays; result rows preserve its order and duplicates. Changes are
expanded only within each batch. First-order queries use `first_order_batch_size`;
second-order queries use `second_order_batch_size`.

`TargetCurvature` checks the target baseline at construction and retains the
target's lazily compiled scalar batch kernel. Weight-only queries skip offset
partials. Offset and response changes support fixed-trial binomial models. Nonzero weight
movement and nonempty raw-weight diagonals require independent case weights.

## Numerical state and audits

`model.fit_state()` returns independent beta/u/theta/b arrays in fitted
coordinate order. Pass a compatible fit to `model.fit_state(fit)` for its
parameters. The baseline alias `state()` remains available. `model_scale_modes(theta, u)` applies Lambda and supports
JAX targets. `random_effect_design(theta=None, indices=None)` returns a copied
sparse Z, or Z Lambda(theta), with optional fitted-row selection.

`model.at_state(state)` prepares a new model at externally supplied estimates
for the original design, weights, offsets and responses. Pass `beta`, `u` and `theta` in
fitted order, or a dictionary from `fit_state()`. Nudge recomputes `b` from
`theta` and `u`, ignoring any supplied `b`. It keeps the calculation settings
and rebuilds the factor and derivatives without running an optimizer.

```python
state = model.fit_state()
refined = model.at_state(state)
change = refined.weight_change(rows=[3], keep=0.8)
prediction = refined.effect(change, target=refined.target("fixed", 0))
```

Create targets and changes on the new model. Check stationarity with
`refined.diagnostics()` when using external estimates. Optimizer convergence
is unknown (`None`) and the native deviance is unavailable (`NaN`).

`outer_hessian()` copies the prepared Hessian: theta coordinates for Gaussian
ML/nAGQ=0, beta then theta for nAGQ=1. `diagnostics()` returns objective,
inner/outer scores, outer Hessian and the beta-profiled theta Hessian.
Numeric quality measures have no rejection thresholds:

- `inner_stationarity_residual` and `outer_stationarity_residual`: maximum absolute
  inner score scaled by its Hessian diagonal, and outer score scaled by its Cholesky factor.
- `outer_hessian_asymmetry` and, when beta is an inner coordinate, `inner_hessian_asymmetry`:
  relative Hessian skew before symmetrization.
- `factor_residual`, `full_solve_residual`, `transpose_solve_residual`: maximum
  relative residual over fixed sparse-factor and full-Jacobian action probes.
- `optimizer_code`, `convergence_message_count`: recorded native return code and
  count of lme4 convergence messages, excluding singular-fit boundary notices.
  Missing metadata is `NaN`.
- `nonpositive_weight_count`, `nonpositive_covariance_diagonal_count`,
  `working_floor_count`, `working_cap_count`, `working_masked_count`,
  `nonfinite_working_curvature_count`: numbers of affected rows or diagonal coordinates.
  Non-Gaussian fits also report `mean_guarded_count`; Gaussian fits report raw `gaussian_pwrss`.

`weight_safeguards()` copies the active-row mask and cap. `synchronize()` waits
for preparation. `model.design` contains immutable float64 JAX arrays for
`X`, raw case `weights` and total `offset`.
Its `response` record contains arrays for `y`, fixed trials, weight scaling and
likelihood constants, plus a flag indicating whether weights encode trials.
The design also contains int32 JAX `Lind`, sparse designs and labels.
The lme4 adapter fills missing weights with ones and missing offsets with zeros.
Calculation policy is available as `model.settings`.

### Manual numerical records

Manual `FittedDesign` construction supplies a `NormalizedResponse` created by
`nudge.fitted.family.normalize_response(raw, GLMMFamily(family), n_obs=N, weights=weights)`.
Normalize the response with the original raw weights before replacing absent
weights with ones; this preserves whether binomial weights encode trial counts.
The design requires explicit numerical `weights` and `offset` arrays. Fill absent
weights with ones and absent offsets with zeros.
The raw input is a response vector or binomial two-column count array. Decode R
factors at import; plain numeric binomial values must lie in `[0,1]`.

`Lme4FitResult(state=FittedState(beta=..., u=..., theta=...), deviance=..., n_agq=...)`
contains fitted beta/u/theta parameters and optimizer metadata.
`finite_parameters` reports finiteness of beta/u/theta. `has_boundary_warning`
reports lme4's boundary warning independently of convergence and parameter values.
Spherical modes `u` are required, including parameter-only refits; the sparse
factor and its effective curvature are optional.
For an existing model, use `model.at_state(state)` to change parameters.
Parameter accessors return independent writable copies. Manual non-Gaussian
results must supply the actual fitted `n_agq=0` or `1`.

Use `bundle.family.name` for the family string. Set
`CalculationSettings(working_curvature_cap=None)` to disable the curvature cap.
