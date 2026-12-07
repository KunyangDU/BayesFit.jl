# AGENTS.md

This repository is `BayesFit.jl`, a Bayesian-optimization library for expensive,
low-dimensional, deterministic black boxes.

**Read [`docs/AGENT_GUIDE.md`](docs/AGENT_GUIDE.md) before using or modifying it.**
That guide covers the interfaces, the four usage patterns, the recommended project
layout, the pre-flight checks and the failure modes.

Quick reference:

```julia
using Pkg; Pkg.develop(path="/path/to/BayesFit.jl"); using BayesFit

# search space
space = ParameterSpace(parameter(:J, 0.6, 1.4), parameter(:Δ, 0.4, 1.2), parameter(:Hz, 0.2))

# fit model output against reference data
responses = [CurveResponse(:E, betas, E_ref), CurveResponse(:F, betas, F_ref)]
strategy  = OptimizationStrategy(KrigingModel,
    [Phase(ExpectedImprovementPlus(0.5), 4), Phase(ExpectedImprovement(0.0), 4)];
    initial_design = 6, seed = 1, checkpoint = "runs/fit.csv")
res = fit(space, θ -> (x = betas, E = forward(θ).E, F = forward(θ).F), responses;
          strategy = strategy)
best_parameters(res)
```

Ground rules for changes:

1. `src/` stays free of physics and of scheduler (SLURM/PBS) knowledge.
2. Every new type follows the existing pattern: an abstract supertype, a concrete
   immutable struct, methods on `score` / `predict` / `predictions` / `loss` /
   `satisfied` / `evaluate`.
3. Every public symbol is exported from `src/BayesFit.jl`, has a docstring, and is
   covered by a test in `test/`.
4. Run `julia --project=. -e 'using Pkg; Pkg.test()'` before any commit.
