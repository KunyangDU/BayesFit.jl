"""
    BayesFit

A small, dependency-light Bayesian optimization library for expensive, noisy-free,
low-dimensional black-box problems, written in an object-oriented style.

The package knows nothing about the physics of the problem it is applied to. A user
supplies

  * a [`ParameterSpace`](@ref) — what to optimize over,
  * an [`AbstractObjective`](@ref) — how to evaluate a point, and
  * an [`OptimizationStrategy`](@ref) — how to spend the evaluation budget.

Two objectives are provided: [`FunctionObjective`](@ref) for a plain scalar oracle, and
[`ResponseObjective`](@ref) for matching model output against reference data
([`CurveResponse`](@ref) / [`ScalarResponse`](@ref)).

# Quick start

```julia
using BayesFit

space = ParameterSpace(parameter(:x, 0.0, 1.0), parameter(:y, 0.0, 1.0))
strategy = OptimizationStrategy(
    KrigingModel,
    [Phase(ExpectedImprovementPlus(0.5), 8),
     Phase(ExpectedImprovementPlus(0.1), 4),
     Phase(ExpectedImprovement(0.0), 4)];
    initial_design = 8)

res = optimize(space, FunctionObjective(u -> (u[1] - 0.3)^2 + (u[2] - 0.7)^2), strategy)
best_parameters(res)   # ≈ [0.3, 0.7]
```
"""
module BayesFit

using LinearAlgebra
using Printf
using JLD2
using Distributions: Normal, cdf, pdf
using Optim
import QuasiMonteCarlo
using Random
using Statistics

import Surrogates

include("parameters.jl")
include("utils.jl")
include("surrogates.jl")
include("acquisitions.jl")
include("responses.jl")
include("losses.jl")
include("constraints.jl")
include("objectives.jl")
include("strategy.jl")
include("optimizer.jl")
include("results.jl")
include("checkpoint.jl")
include("io.jl")

export
    # parameters
    AbstractParameter, FixedParameter, FreeParameter, IntegerParameter,
    CategoricalParameter, DerivedParameter, ParameterSpace, parameter, integer_parameter,
    categorical_parameter, derived_parameter, is_derived,
    is_free, dimension, parameter_names, free_parameters, to_unit, from_unit, bounds,
    validate_theta,
    # surrogates
    AbstractSurrogateModel, KrigingModel, fit_surrogate, predict,
    # acquisitions
    AbstractAcquisition, ExpectedImprovement, ExpectedImprovementPlus,
    UpperConfidenceBound, ProbabilityOfImprovement, PoolContext, score,
    # responses
    AbstractResponse, CurveResponse, ScalarResponse, predictions, residuals,
    # losses
    AbstractLoss, QuadraticLoss, loss,
    # constraints
    AbstractConstraint, FeasibilityConstraint, ValidityConstraint, ExpensiveConstraint,
    violation, satisfied,
    # objectives
    AbstractObjective, EvaluationResult, FunctionObjective, ResponseObjective, evaluate,
    is_feasible,
    # strategy and optimizer
    Phase, OptimizationStrategy, Observation, BayesOptimizer, total_budget,
    ask!, tell!, run!, run_batched!, best, observations, result,
    # results
    OptimizationResult, best_parameters, best_value, history_table, write_history,
    write_residuals,
    # checkpoints
    Checkpoint, checkpoint_names, read_checkpoint, resume, repair_checkpoint!,
    # persistence and diagnostics
    save_result, load_result, posterior_grid, posterior_to_matrix,
    # convenience
    optimize, fit

end # module
