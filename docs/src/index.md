# BayesFit

Bayesian optimization for expensive, low-dimensional, deterministic black boxes.

The package is deliberately agnostic about the application: a *parameter space*, an
*objective* and a *strategy* are the only things it needs. The objective either returns a
scalar ([`FunctionObjective`](@ref)) or compares the output of a forward model against
reference data ([`ResponseObjective`](@ref)).

## Design in one paragraph

Everything happens in the unit cube: [`ParameterSpace`](@ref) maps physical parameters to
`[0, 1]^d` (optionally on a log scale), a surrogate model ([`KrigingModel`](@ref) or
`KrigingModel`) is fitted to the observations, and an acquisition function
([`ExpectedImprovement`](@ref), [`ExpectedImprovementPlus`](@ref),
[`UpperConfidenceBound`](@ref), [`ProbabilityOfImprovement`](@ref)) scores a candidate
pool. The best-scoring feasible candidate is evaluated and the loop repeats. The budget is
split into [`Phase`](@ref) objects so that exploration can be scheduled explicitly.

## Search space

```@docs
BayesFit
AbstractParameter
FixedParameter
FreeParameter
IntegerParameter
CategoricalParameter
DerivedParameter
parameter
integer_parameter
categorical_parameter
derived_parameter
ParameterSpace
to_unit
from_unit
bounds
dimension
validate_theta
is_free
is_derived
parameter_names
free_parameters
```

## Surrogates

```@docs
AbstractSurrogateModel
KrigingModel
fit_surrogate
predict
```

## Acquisition functions

```@docs
AbstractAcquisition
ExpectedImprovement
ExpectedImprovementPlus
UpperConfidenceBound
ProbabilityOfImprovement
PoolContext
score
```

## Reference data and losses

```@docs
AbstractResponse
CurveResponse
ScalarResponse
predictions
AbstractLoss
QuadraticLoss
loss
residuals
```

## Constraints

```@docs
AbstractConstraint
FeasibilityConstraint
ValidityConstraint
ExpensiveConstraint
satisfied
violation
is_feasible
```

## Objectives

```@docs
AbstractObjective
EvaluationResult
FunctionObjective
ResponseObjective
evaluate
```

## Strategy and optimizer

Batch proposals are available through `ask!(opt, n)`; see the `ask!` docstring below.


```@docs
Phase
OptimizationStrategy
total_budget
Observation
BayesOptimizer
best
observations
result
ask!
tell!
run!
run_batched!
optimize
fit
```

## Checkpoints and resuming

```@docs
Checkpoint
checkpoint_names
read_checkpoint
resume
repair_checkpoint!
```

## Posterior slices and JLD2 persistence

```@docs
posterior_grid
posterior_to_matrix
save_result
load_result
```

## Results

```@docs
OptimizationResult
best_parameters
best_value
history_table
write_history
write_residuals
```
