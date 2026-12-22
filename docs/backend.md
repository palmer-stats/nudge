# Derivative equations and numerical limits

Nudge evaluates local weight, offset and response derivatives for Gaussian identity ML,
binomial logit and Poisson log fits from lme4, without refitting.

## Equations and notation

`H = G_Psi` is the fitted-equation Jacobian and `S = G_alpha` contains input
partials for `alpha = Inputs(weights, offsets, responses)`. The fitted equations
take `(Psi, alpha)`, with `Psi = (beta, u, theta)`. Directions, gradients and
Taylor coefficients follow the same input fields. JAX differentiates the
active fields together. Weight queries reuse the cached outer weight
partials and a specialized inner action.

```text
eta = X beta + Z Lambda(theta) u + offset
Hu  = I + Lambda(theta).T Z.T C_effective Z Lambda(theta)
H state_derivative = -S input_direction
```

Inner equations are negative-log-likelihood scores (Gaussian: half PWRSS).
Outer equations use full-deviance scaling, with a `+log|Hu|` Laplace correction.

| Branch | Inner coordinates | Outer coordinates | Equation rows |
| --- | --- | --- | --- |
| Gaussian ML and GLMM nAGQ=0 | `(beta,u)` | `theta` | `(inner_beta,inner_u,outer_theta)` |
| GLMM nAGQ=1 | `u` | `(beta,theta)` | `(inner_u,outer_beta,outer_theta)` |

With conditional deviance `D`, GLMM outer scores include the response of
inner coordinates to outer coordinates:

```text
nAGQ=0: G_out = D_theta + (log|Hu|)_theta + (log|Hu|)_a a_theta, a=(beta,u)
nAGQ=1: G_out = D_c     + (log|Hu|)_c     + (log|Hu|)_u u_c,     c=(beta,theta)
```

For Gaussian ML, `D = n * (1 + log(2*pi) + log(PWRSS/n))`, where PWRSS
includes the `u.T u` penalty. Gaussian curvature is independent of the
predictor, so there is no inner-response correction to the log determinant.
Zero weighting keeps the fitted row count `n`.

Binary responses have one trial per row and allow case weights. R factors
treat the first level as failure and other levels as success. Count pairs
use fixed trials to scale case weights. For a vector containing an interior
proportion, weights encode fixed trial counts. Only offsets and responses
can vary in that representation.
The live normalized response enters the inner and profiled outer scores
and the Gaussian residual scale. Terms depending only on the data drop
out of the scores. Holding their baseline constants fixed does not give
a derivative of the full likelihood with respect to data. At a fixed
predictor the canonical working curvature is independent of the response.
Zero-trial rows have zero contribution and no defined proportion.
For `p = s/m` the success direction `ds` enters as `dp = ds/m`. Each
response direction in a mixed derivative contributes its own factor of
`1/m`. Direct target dependence uses the same coordinates.

Let `V` denote diagonal row curvature and `W` diagonal raw case weights.
Before safeguards, weighted curvature is `W V`. Row curvature is `1` for
Gaussian models, `mu(1-mu)` for binomial models, or `mu` for Poisson models.
For binomial count pairs, `V` also includes fixed-trial scaling.

`C_effective` is the diagonal matrix after mean guards, predictor limits,
curvature floors/caps and working-residual exclusion. Derivatives hold the
baseline residual mask fixed. Excluded, floored and capped rows have zero
curvature-weight derivatives at their boundaries. See
[CalculationSettings](../nudge/constants.py) for defaults and
[interpretation limits](sensitivity.md#second-order-limitations).

| Mathematical operation | Code entry |
| --- | --- |
| `G(Psi,alpha)` | [`fitted_equations`](../nudge/sensitivity/estimating_equations.py) |
| `H^-1 r`, `H^-T r` | [`solve`, `solve_transpose`](../nudge/sensitivity/linear_solve.py) |
| Selected or directional input partials | [`input_partials`, `linearize_case_weights`, `linearize_inputs`](../nudge/sensitivity/derivatives.py) |
| Input transpose actions `G_alpha.T lambda` | [`transpose_inputs`](../nudge/sensitivity/derivatives.py) |
| Scalar target derivatives and compiled curvature | [`PreparedTarget`](../nudge/sensitivity/target_projection.py) |
| Arbitrary-order implicit recurrence | [`directional_derivatives`](../nudge/sensitivity/implicit_derivatives.py) |

## Preparation and solves

Each fitted baseline owns its compiled response kernels. The snapshot retains
one weak factor callback; mapped right-hand sides are packed into columns for
one sparse solve and restored to their original layout. Implicit derivatives
still use the live precision-matrix action.

Preparation leaves fitted parameters unchanged. Missing factors, changed
effective curvature or a factor-action residual above
`settings.factor_consistency_tolerance` trigger a rebuild at the same
parameters. Hessian skew is measured before symmetrization; the inner and
profiled outer blocks must have finite Cholesky factors. Invalid shapes,
nonfinite blocks and failed factorizations raise errors identifying the
branch and block. A different fitted point requires new preparation.

The reduced outer Hessian is the Schur complement:

```text
H_profile = H_out_out - H_out_in H_in_in^-1 H_in_out
```

This differs from the partial outer/outer block. The complete Jacobian `H`
can be nonsymmetric.

`diagnostics()` reports scaled inner/outer stationarity, Hessian skew,
factor and full/transpose solve residuals, objective, safeguard counts and
covariance-boundary counts. Optimizer codes and convergence-message counts
are also reported; unavailable metadata is `NaN`. Gaussian PWRSS is reported
before its scale floor. For nAGQ=1, `theta_hessian` profiles beta, whereas the
raw theta block holds beta fixed. See the [diagnostic definitions](api.md#numerical-state-and-audits).

These measurements do not reject finite prepared fits or queries. A large
full-solve residual means the solve does not accurately invert the Jacobian
of the evaluated equations. Symmetrization can change an asymmetric system.
Finite output alone does not establish an accurate derivative of the fitted
estimator.

## Directional derivatives

For a scalar target `h`, input sensitivity is
`h_alpha - G_alpha.T H^-T h_Psi`. This includes direct dependence on all three
inputs. For a scalar parameter `a`, Nudge projects the input velocity
`p'(a)` directly using the target adjoint. This avoids forming full gradients
for weights, offsets and responses. For a vector parameter, a reverse product
with `Dp` pulls the total input gradient back to parameter space.

Let `s` and `t` contain state and input velocities along parameter
directions `u` and `v`. Write `a_uv = D²p[u,v]`, zero for additive edits.
Then `H state_mixed = -D²G[s,t] - S a_uv`.
Scalar curvature uses the adjoint equations:

```text
H.T lambda = h_Psi
h_mixed = D²(h - lambda.T G)[s,t] + (h_alpha - S.T lambda).T a_uv
```

The adjoint is held fixed for this second-order contraction. Model-scale
modes are `b = Lambda(theta)u`; their derivatives include mode/covariance
cross terms.

For `alpha(t)=p(a0+t*v)` take its Taylor polynomial through degree `k`
including every active weight, offset and response coefficient. An
additive change has just the degree-one input coefficient. A zero slope
can still have nonzero higher coefficients. Use the same input polynomial
in the fitted equations and output projection. Let `state_<k(t)` be the Taylor
polynomial containing state derivatives of orders below `k`. The kth
state derivative satisfies:

```text
H state_k = -d^k/dt^k G(state_<k(t), alpha(t)) at t=0
```

Returned arrays contain actual derivatives. Taylor predictions divide the
kth derivative by `k!`. There is no order cap; nonfinite residuals or outputs
identify the failing order. A user callback must be traceable and smooth
through the requested order. Active safeguards and boundary coordinates
are subject to the [local interpretation limits](sensitivity.md#second-order-limitations).

## Accuracy checks and cost

Tests compare equations, state Jacobians, input actions and selected/mixed
outputs against independent dense references on all five supported branches.
Separate lme4 stage-two checks compare the native objective, score and Hessian.
Shrinking response refits keep trial counts and the predictor design fixed.
For fractional Poisson or binomial counts, the refitter extends factorials
with `lgamma` to avoid rounding or zero likelihood. The binomial vector
representation uses proportion `p` and effective weight `case_weight * m`.
When the supplied weights already encode the trials, they enter once.
Fractional counts serve as numerical checks of the continuous score.
R can report non-integer successes during initialization. The refitter
keeps those warnings and the optimizer's convergence information.

For binary outcomes with no trial count above one, lme4 can round a positive
case weight of at most 0.5 to zero when evaluating the likelihood. In this
case Nudge uses two identical trials at half weight in the likelihood.
Their combined log likelihood is exactly the weighted Bernoulli log likelihood.
The mode calculation, model frame and trial counts exposed by Nudge retain
their original weights and units. This applies to both fits and refits.
For imported models, Nudge checks the trial counts recorded by lme4 and
warns when the likelihood is susceptible to rounding. It never refits an
imported model automatically.

Extended tests compare every derivative through seven against independent
60-digit equations on additive and nonlinear joint paths across all branches, correlated Gaussian
covariance and a bounded Hu trace. The routine suite includes analytic
recurrence and differentiable-solve checks through seven. Run the selections
separately:

```bash
python -m pytest -m "not slow"
python -m pytest -m slow
```

Orders above seven and large-model seventh-order cost remain unqualified.
High-order tracing and compilation can dominate first use.
