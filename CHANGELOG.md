# Changelog

## 1.0.0 — 2026-12-08

First stable release.

### What it does

Bayesian optimization for expensive, low-dimensional, deterministic black boxes and for
matching model output against reference data. The package knows nothing about the physics
of the problem, and nothing about the scheduler that runs it.

### Highlights

- **Search space** — free (linear/log), fixed, integer, categorical and derived (tied)
  parameters; `to_unit` / `from_unit` with `validate_theta`.
- **Surrogate** — `KrigingModel`, a wrapper around `Surrogates.Kriging` (power-exponential
  correlation, `theta` fitted by maximum likelihood, `p` selects the roughness).
- **Acquisitions** — EI, EI-plus (exploration-ratio), UCB, PI, with an optional local
  refinement of the pool optimum.
- **Budget** — phases, batched constant-liar proposals (`ask!(opt, n)`), `run_batched!`
  with an evaluator callback, wall-clock limit, repeated evaluations for noisy objectives.
- **Constraints** — feasibility predicates (filtered before evaluation, free), validity
  predicates (checked on the output), and expensive constraints learned by constrained EI,
  optionally read from the forward output.
- **Persistence** — JLD2 checkpoint (atomic whole-file replacement, stable record ids,
  staged retry after a failed write), JLD2 result snapshots with a checked
  `format_version`, CSV exports for history and residuals.
- **Diagnostics** — 2-D posterior slices (`posterior_grid`), residuals in units of the
  measurement error, history tables.

### Interfaces

`fit` / `optimize` for one-shot runs, `BayesOptimizer` with `ask!` / `tell!` for
asynchronous workflows, `run_batched!` for cluster waves. Errors are `ArgumentError` /
`ErrorException` with an explanation; invalid points are recorded with a status rather
than silently dropped.

### Compatibility

- Julia 1.10 or newer; tested on 1.10 and 1.11.
- Dependencies: `Surrogates`, `Distributions`, `QuasiMonteCarlo`, `Optim`, `JLD2`.
- Checkpoint and result files carry a `format_version`. A different version is rejected
  with an explicit error; no cross-version reader is provided. Result files additionally
  embed Julia objects (the parameter space, forward outputs) and are meant to be read in
  the same or a compatible environment.

### Known limitations

- No multi-objective optimization and no multi-fidelity.
- The surrogate is a stationary GP: more than ~15 parameters degrades it.
- Categorical parameters are encoded as an ordered index; with few levels and expensive
  evaluations, one optimization per level is usually better.
