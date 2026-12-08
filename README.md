# BayesFit

[![Tests](https://img.shields.io/badge/tests-447%20passing-brightgreen)]()
[![Julia](https://img.shields.io/badge/julia-%E2%89%A51.10-blue)]()

Bayesian optimization for **expensive, low-dimensional, deterministic** black boxes and for
fitting model output to reference data. It knows nothing about the physics of the problem:
you supply a parameter space, an objective and a budget, and it returns a history, a best
point and diagnostics.

The surrogate is `Surrogates.Kriging` (power-exponential correlation, `theta` fitted by
maximum likelihood); everything else is delegated to `Distributions`, `QuasiMonteCarlo`,
`Optim` and `JLD2`.

> **Documentation map**
>
> | File | Audience |
> | --- | --- |
> | [`AGENTS.md`](AGENTS.md) | entry point for agents working in this repository |
> | [`docs/AGENT_GUIDE.md`](docs/AGENT_GUIDE.md) | full guide: interfaces, four usage patterns, project layout, pre-flight checks, failure modes |
> | `README.md` (this file) | the worked example, installation, API overview |
> | [`examples/heat_capacity/`](examples/heat_capacity/) | the complete case study behind this README |
> | `docs/src/index.md` | API reference built by Documenter |
> | [`CHANGELOG.md`](CHANGELOG.md) | release notes |

## Model

The example used throughout this README is a 4×4 spin-½ XXZ model on a cylinder,

$$H = J \sum_{\langle i,j\rangle} \left( S_i^x S_j^x + S_i^y S_j^y + \Delta S_i^z S_j^z \right) - H_z \sum_i S_i^z ,$$

with `YCSqua(4, 4)` (open along *x*, periodic along *y*): 28 bonds, 2¹⁶ = 65536 states.
The "true" parameters of the simulated experiment are **J = 1.0, Δ = 0.8, Hz = 0.2**; Hz is
held fixed and (J, Δ) are to be recovered. The observable is the **specific heat**, a
derivative of the energy, and one forward evaluation is treated as a two-minute experiment.

## 1: Simulating the experiment

From the exact spectrum $\{\varepsilon_n\}$,

$$E(\beta) = \frac{\sum_n \varepsilon_n e^{-\beta\varepsilon_n}}{\mathcal Z(\beta)},
\qquad
C(\beta) = \beta^2\;\mathrm{Var}_\beta(\varepsilon) = -\beta^2\frac{\partial E}{\partial\beta}.$$

* **57 temperatures**, $\beta \in [0.4, 6]$; the peak is $C \approx 7.57$ per bond at
  $\beta = 1.6$.
* **1 % noise** ($\sigma = 0.0757$) is added to $C$; the exact curve is stored too, so
  "noise" and "model error" can be separated.
* **What theory may see:** the energy at only **14 scatter temperatures** — this is what
  makes the reconstruction non-trivial.
* **ED numerics:** the Hamiltonian is block diagonal in total $S^z$, so it is diagonalized
  sector by sector (largest block $\binom{16}{8} = 12870$). A full spectrum takes ≈ 110 s on
  8 threads and is exact, so the "measurement" carries statistical noise only.

The data live in plain arrays; no part of the library is used here.

```julia
evals = ed_spectrum(LATTICE; J = 1.0, Δ = 0.8, Hz = 0.2)   # ≈ 110 s
E, C  = thermodynamics(evals, BETAS)                        # exact curve
C_DATA = C .+ 0.0757 .* randn(rng, length(C))                # the "measurement"
```

## 2: Numerical algorithm

### 2.1 The forward model

For a candidate $(J, \Delta)$: one ED, keep the energy at the 14 scatter temperatures,
interpolate with a cubic spline, differentiate the spline analytically and evaluate
$C(\beta) = -\beta^2\, \mathrm dE/\mathrm d\beta$ on the 57-point grid. The spline's kinks
are why the surrogate below uses a rough kernel.

```julia
forward = θ -> begin
    E = energy_at(θ; betas = BETAS_SCATTER)      # one ED, ≈ 2 min
    (x = BETAS, C = capacity_from_spline(E, BETAS))
end
```

### 2.2 Search space and loss

The search space is built from the physical bounds; `Hz` is fixed and still occupies a
coordinate in the parameter vector. The loss is a $\chi^2$ in units of the measurement
error, reported as $\log_{10}$ — so a "good" fit sits near 0 and the plateau at the noise
level is visible.

```julia
space = ParameterSpace(parameter(:J, 0.6, 1.4), parameter(:Δ, 0.4, 1.2), parameter(:Hz, 0.2))

responses = [CurveResponse(:C, BETAS, C_DATA; style = :sigma, sigma = fill(σ, length(C_DATA)))]

strategy = OptimizationStrategy(KrigingModel,
    [Phase(ExpectedImprovementPlus(0.5), 4),     # explore
     Phase(ExpectedImprovementPlus(0.1), 2),     # refine
     Phase(ExpectedImprovement(0.0), 2)];        # polish
    initial_design = 6, seed = 1,
    checkpoint = "runs/fit.jld2",
    keep_outputs = true,                         # residuals without a second ED
    surrogate_options = (p = 1.0,))              # roughness of the spline surface
```

### 2.3 Budget, optimization and checkpoints

`fit` runs the standard loop — propose (`ask!`), evaluate, record (`tell!`) — over the
phased budget. Each evaluation is appended to a JLD2 checkpoint that is replaced
atomically, with a stable record id per observation, so an interrupted run can be resumed
with `resume` and injected as `warm_start` without re-evaluating anything.

```julia
res = fit(space, forward, responses; strategy = strategy)

# batch a cluster wave instead of one point at a time
opt = BayesOptimizer(space, ResponseObjective(forward, responses, QuadraticLoss(:log10)),
                     strategy)
run_batched!(opt; batch = 4, evaluator = θs -> my_parallel_eval(θs))

# resume: injected rows count toward the budget
rows = resume("runs/fit.jld2"; names = parameter_names(space))
strategy = OptimizationStrategy(KrigingModel, phases; checkpoint = "runs/fit2.jld2",
                                warm_start = rows)
```

Constraints, when present, are declared on the objective: feasibility predicates filter
candidates for free, validity predicates reject an evaluation after the fact, and expensive
constraints are learnt by constrained EI.

### 2.4 Diagnostics

```julia
best_parameters(res), best_value(res)       # J = 0.9904, Δ = 0.8445
JLD2.save_object("runs/posterior.jld2", posterior_grid(opt; dims = (1, 2), n = 60))
save_result(res, "runs/result.jld2")        # versioned snapshot
write_history(res, "runs/history.csv")
```

## Results

| | value |
| --- | --- |
| **Best fit** | **J = 0.9904, Δ = 0.8445** (truth 1.0 / 0.8) |
| Parameter error | ΔJ = −0.96 %, ΔΔ = +5.6 % |
| log₁₀ loss | 0.0893 (χ²/point = 1.23) |
| Loss at the true parameters | 0.0305 (χ²/point = 1.07) — the noise floor |
| Cost | 14 × 110 s ≈ 26 min |

The fitted χ² is only 15 % above the truth's, so the 5.6 % bias in Δ is consistent with 1 %
noise on a derivative observable.

![specific heat fit](examples/heat_capacity/figures/fig3_fit.png)

The background of the map below is the *surrogate posterior*, not the true loss (a true map
would need 60×60 ED runs); the red star is the best fit, the cyan star the truth, and the
numbers give the evaluation order.

![map and convergence](examples/heat_capacity/figures/fig4_combined.png)

The complete case study — model, data generation, fitting script and artifacts — is in
[`examples/heat_capacity/`](examples/heat_capacity/).

## Installation

```julia
using Pkg
Pkg.develop(path = "/path/to/BayesFit.jl")   # or Pkg.add once registered
using BayesFit
```

Julia ≥ 1.10. Dependencies: `Surrogates`, `Distributions`, `QuasiMonteCarlo`, `Optim`,
`JLD2` (+ the standard library).

## API at a glance

| type / function | role |
| --- | --- |
| `parameter`, `ParameterSpace` | search space; `FreeParameter` / `FixedParameter` |
| `integer_parameter`, `categorical_parameter` | integer and categorical coordinates |
| `derived_parameter` | parameters fixed by a relation, e.g. `Jzz = J1 * δ` (not searched) |
| `to_unit`, `from_unit`, `validate_theta` | physical ↔ unit-cube coordinates, validation |
| `AbstractSurrogateModel`, `KrigingModel`, `fit_surrogate`, `predict` | surrogate model (wraps `Surrogates.Kriging`) |
| `AbstractAcquisition`, `ExpectedImprovement`, `ExpectedImprovementPlus`, `UpperConfidenceBound`, `ProbabilityOfImprovement`, `score` | acquisition functions |
| `AbstractResponse`, `CurveResponse`, `ScalarResponse` | reference data |
| `AbstractLoss`, `QuadraticLoss`, `loss`, `residuals` | how residuals are aggregated |
| `AbstractConstraint`, `FeasibilityConstraint`, `ValidityConstraint`, `ExpensiveConstraint` | constraints (pre-filter / post-check / learnt by constrained EI) |
| `AbstractObjective`, `FunctionObjective`, `ResponseObjective`, `evaluate` | what is minimized |
| `Phase`, `OptimizationStrategy` | budget schedule |
| `BayesOptimizer`, `ask!`, `tell!`, `run!`, `run_batched!` | the optimizer object |
| `OptimizationResult`, `best_parameters`, `best_value`, `history_table`, `write_history` | results |
| `Checkpoint`, `read_checkpoint`, `resume`, `checkpoint_names` | checkpoint files and resuming |
| `posterior_grid`, `save_result`, `load_result` | posterior slices and result persistence |
| `optimize`, `fit` | one-shot entry points |

## Design notes

- **Object oriented.** Configuration is encoded in types, not symbols: acquisitions,
  constraints, responses and losses are concrete types with `score` / `satisfied` /
  `predictions` / `loss` methods. Adding a variant means adding a type and a method.
- **Ask/tell interface.** `ask!` proposes, `tell!` validates and records; `run!` and
  `run_batched!` are the loops over both. This is what makes asynchronous and cluster
  evaluation possible without the library knowing about the scheduler.
- **Dimensionless search.** Everything happens in the unit cube, so kernel length scales
  are independent of physical units; `scale = :log` turns multiplicative parameters into
  additive ones.
- **Explicit costs.** Feasibility constraints are free (candidate filtering), validity
  constraints cost the evaluation they reject, and nothing else is evaluated twice.

## Development

```bash
julia --project=. -e 'using Pkg; Pkg.test()'    # 447 tests
julia --project=docs docs/make.jl               # build the documentation
julia --project=. examples/quickstart.jl        # run the shipped example
```

## License

MIT — see [LICENSE](LICENSE).
