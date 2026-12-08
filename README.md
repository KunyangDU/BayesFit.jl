# BayesFit

[![Tests](https://img.shields.io/badge/tests-447%20passing-brightgreen)]()
[![Julia](https://img.shields.io/badge/julia-%E2%89%A51.9-blue)]()

A small Bayesian-optimization library for **expensive, low-dimensional, deterministic**
black-box problems, written in an object-oriented style. It knows nothing about the
physics of the problem it is applied to: you supply a parameter space, an objective and a
budget strategy, and it returns a history, a best point and diagnostics.

The surrogate model is `Surrogates.Kriging` (power-exponential correlation, `theta` fitted
by maximum likelihood). Everything else is delegated to established packages:
`Distributions` (normal tail), `QuasiMonteCarlo` (Latin-hypercube designs),
`Optim` (Nelder–Mead for hyperparameters and acquisition refinement), `JLD2` (persistence).

## Installation

The package is not registered. From a local checkout:

```julia
using Pkg
Pkg.develop(path="/Users/dukunyang/本地资料/TNAlgo/projects/BayesFit.jl")
using BayesFit
```

> **Documentation map**
>
> | File | Audience |
> | --- | --- |
> | [`AGENTS.md`](AGENTS.md) | entry point for agents working in this repository |
> | [`docs/AGENT_GUIDE.md`](docs/AGENT_GUIDE.md) | full agent guide: interfaces, four usage patterns, project layout, pre-flight checks, failure modes |
> | `README.md` (this file) | installation and API overview |
> | `docs/src/index.md` | API reference built by Documenter |
> | [`CHANGELOG.md`](CHANGELOG.md) | release notes |

## Quick start — a scalar oracle

```julia
using BayesFit

mkpath("runs")                                  # the checkpoint lives there
space = ParameterSpace(
    parameter(:x, 0.0, 1.0),                    # free, linear
    parameter(:y, 1.0e-2, 1.0e2; scale=:log),   # free, log scale
    parameter(:fixed, 0.5),                     # held constant
)

strategy = OptimizationStrategy(
    KrigingModel,                               # surrogate model type
    [Phase(ExpectedImprovementPlus(0.5), 8),    # explore
     Phase(ExpectedImprovementPlus(0.1), 4),    # refine
     Phase(ExpectedImprovement(0.0), 4)];       # polish
    initial_design = 8,
    seed = 1,
    checkpoint = "runs/trial.jld2",
    local_refine = true,            # refine the acquisition locally (d >= 6)
    surrogate_options = (p = 1.0,), # Kriging roughness
)

objective = FunctionObjective(θ -> (θ[1] - 0.3)^2 + (log10(θ[2]))^2)
result = optimize(space, objective, strategy)

best_parameters(result)          # ≈ [0.3, 1.0, 0.5]
best_value(result)               # objective at the best point
history_table(result)            # printed table
write_history(result, "h.csv")   # CSV
```

A runnable version of this tour, including a resume, is [`examples/quickstart.jl`](examples/quickstart.jl)
(`julia --project=. examples/quickstart.jl` from an empty directory).

## Worked example — a specific-heat fit

A 4×4 spin-½ XXZ model (28 bonds, Hz = 0.2, truth J = 1.0, Δ = 0.8) sampled the way an
experiment would: the observable is the **specific heat**, the theory side can only afford
a few dozen ED evaluations, and the data carry 1 % noise.

```
truth ──► ED spectrum ──► C = β²Var(ε) + 1 % noise        (data, 57 temperatures)
  θ   ──► ED (≈110 s) ──► E at 14 scatter T ──► cubic spline ──► C(β)   (forward)
```

14 evaluations (6 LHS + 8 BO, ≈ 26 min):

| | value |
| --- | --- |
| best fit | **J = 0.9904, Δ = 0.8445** (truth 1.0 / 0.8) |
| error | ΔJ = −0.96 %, ΔΔ = +5.6 % |
| log₁₀ loss | 0.0893 — the true parameters give 0.0305 (the noise floor) |

![specific heat fit](examples/heat_capacity/figures/fig3_fit.png)

The fitted χ² is only 15 % above the truth's, so the Δ bias is consistent with 1 % noise on
a derivative observable. The full write-up — Example 1 (ED + simulated measurement) and
Example 2 (parameter recovery), with the scripts, the data and the run artifacts — is in
[`examples/heat_capacity/`](examples/heat_capacity/).

## Evaluating several points at a time

A cluster usually gives you several nodes but one expensive evaluation saturates one of
them, so the useful parallelism is *across points*. Ask for a batch instead of a point:

```julia
points = ask!(opt, 4)                 # 4 distinct, well-separated physical parameter vectors
results = pmap(θ -> evaluate(opt.objective, θ), points)   # in parallel, any order
for (θ, r) in zip(points, results)
    tell!(opt, θ, r)                  # order does not matter
end
```

Batch members are chosen greedily with a constant-liar rule (each selected point is added
to the surrogate with the current best value) and kept `batch_min_distance` apart, so the
batch covers distinct regions instead of four copies of the same maximum. Pending
proposals count toward the budget, and `tell!` matches each result to its waiting
proposal.

To drive the whole campaign in waves, pass a batch evaluator — the library never touches
the scheduler, so the same loop serves `pmap`, `srun`, a job array or a remote queue:

```julia
res = run_batched!(opt; batch = 4,
                   evaluator = θs -> my_parallel_evaluation(θs))   # Vector{Float64}, same order
```

## Quick start — matching model output to reference data

```julia
# a "forward model": physical parameters -> named traces
forward = θ -> (x = [0.1, 0.5, 1.0],
                E = [θ[1] * t + θ[2] for t in (0.1, 0.5, 1.0)])

responses = [
    CurveResponse(:E, [0.1, 0.5, 1.0], [0.11, 0.51, 1.01]),           # a curve
    ScalarResponse(:E0, 0.1),                                         # a scalar
    ScalarResponse(:integral, 1.0;                                   # a derived quantity
                   extract = out -> sum(out.E)),
]

result = fit(space, forward, responses;             # uses QuadraticLoss(:log10)
             loss_function = QuadraticLoss(:log10),          # min_coverage = 1.0 by default
             strategy = strategy)
```

Responses can be mixed freely. Each response is averaged **inside itself** before the
weights are applied, so a 100-point curve does not swamp a scalar of equal weight.

### Response options

| keyword | meaning |
| --- | --- |
| `style = :relative` / `:absolute` / `:sigma` | scale of the residual (per point / by `max|y|` / by an error bar) |
| `sense = :equal` / `:upper` / `:lower` | equality fit, or a one-sided bound penalized only when violated |
| `sigma` | pointwise (or scalar) uncertainty, with `style = :sigma` |
| `covariance` | `n × n` covariance of the reference values → Mahalanobis residuals |
| `extract = out -> ...` | transform the forward output before comparison (units, derived quantities) |

## Longer runs: checkpoints, resuming, time limits

`checkpoint = "run.jld2"` stores one record per evaluation (`iteration`, `phase`, `obs_id`,
`θ`, `value`, `status`, `elapsed`, constraint violations). The file is a JLD2 snapshot that
is replaced atomically on every commit, so a killed job leaves the last committed state
intact. Resume a run without re-evaluating anything:

```julia
rows = resume("run.jld2"; names = parameter_names(space))  # Vector{(θ, value, violations)}
strategy = OptimizationStrategy(KrigingModel, phases;
                                checkpoint = "run2.jld2",   # ← write to a new file
                                warm_start = rows)
```

Injected points count toward the budget, keep their original record id when they are
already in the file (a repeated injection adds nothing), and are used by the surrogate from
the first iteration on. The checkpoint carries a `format_version`; files written with a
different layout are rejected explicitly rather than partially deserialized. Other budget
controls:

```julia
strategy = OptimizationStrategy(KrigingModel, phases;
    max_time = 3600.0,                       # seconds; stop_reason becomes :time
    on_evaluate = (opt, obs) -> @info "eval" obs.iteration obs.value,
    surrogate_options = (p = 1.0,),          # Kriging roughness (default p = 2)
    dedup_tolerance = 1e-6)                  # skip candidates this close to evaluated points
```

## Constraints

Two kinds, with very different costs:

```julia
# decided from θ alone: filters candidates, costs zero evaluations
feasibility = [FeasibilityConstraint(:simplex, θ -> θ[1] + θ[2] - 1.0)]

# decided from the output of an evaluation: the point is rejected and kept out of the
# surrogate, but that evaluation is already spent
validity = [ValidityConstraint(:physical, out -> all(out.E .< 0))]

objective = FunctionObjective(f; feasible = feasibility)
objective = ResponseObjective(forward, responses, QuadraticLoss(:log10);
                              feasible = feasibility, validity = validity)
```

Reparameterize whenever possible (`parameter(:g, 0.1, 0.9)`, `scale = :log`, or a
transformation inside `forward`): rejection sampling degrades when the feasible region is
a tiny fraction of the box, and the library raises an error instead of silently falling
back to random search.

## API at a glance

| type / function | role |
| --- | --- |
| `parameter`, `ParameterSpace` | search space; `FreeParameter` / `FixedParameter` |
| `integer_parameter`, `categorical_parameter` | integer and categorical coordinates |
| `derived_parameter` | parameters fixed by a relation, e.g. `Jzz = J1 * δ` (not searched) |
| `to_unit`, `from_unit` | physical ↔ unit-cube coordinates |
| `AbstractSurrogateModel`, `KrigingModel`, `fit_surrogate`, `predict` | surrogate model (wraps `Surrogates.Kriging`) |
| `AbstractAcquisition`, `ExpectedImprovement`, `ExpectedImprovementPlus`, `UpperConfidenceBound`, `ProbabilityOfImprovement`, `score` | acquisition functions |
| `AbstractResponse`, `CurveResponse`, `ScalarResponse` | reference data |
| `AbstractLoss`, `QuadraticLoss`, `loss`, `residuals` | how residuals are aggregated |
| `AbstractConstraint`, `FeasibilityConstraint`, `ValidityConstraint`, `ExpensiveConstraint` | constraints (pre-filter / post-check / learnt by constrained EI) |
| `AbstractObjective`, `FunctionObjective`, `ResponseObjective`, `evaluate` | what is minimized |
| `Phase`, `OptimizationStrategy` | budget schedule |
| `BayesOptimizer`, `ask!`, `tell!`, `run!` | the optimizer object |
| `OptimizationResult`, `best_parameters`, `best_value`, `history_table`, `write_history` | results |
| `Checkpoint`, `read_checkpoint`, `resume`, `checkpoint_names` | checkpoint files and resuming |
| `posterior_grid`, `save_result`, `load_result` | posterior slices and result persistence (plain objects: `JLD2.save_object`) |
| `optimize`, `fit` | one-shot entry points |

## Design notes

- **Object oriented.** Configuration is encoded in types, not symbols: acquisitions,
  constraints, responses and losses are all concrete types with `score` / `satisfied` /
  `predictions` / `loss` methods. Adding a variant means adding a type and a method, not
  extending a `switch`.
- **Ask/tell interface.** `ask!` proposes, `tell!` records; `run!` is the loop over both.
  This makes it easy to evaluate asynchronously, resume from checkpoints, or drive the
  optimizer from a notebook.
- **Dimensionless search.** Everything happens in the unit cube, so kernel length scales
  are independent of physical units; `scale = :log` turns multiplicative parameters into
  additive ones.
- **Explicit costs.** Feasibility constraints are free (candidate filtering), validity
  constraints cost the evaluation they reject, and nothing else is evaluated twice.
  Failed and invalid points are recorded but kept out of the surrogate.

## Development

```bash
julia --project=. -e 'using Pkg; Pkg.test()'    # 447 tests
julia --project=docs docs/make.jl               # build the documentation
```

## License

MIT — see [LICENSE](LICENSE).
