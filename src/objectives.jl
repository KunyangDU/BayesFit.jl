# ────────────────────────────────────────────────────────────────────────────
# Objectives
# ────────────────────────────────────────────────────────────────────────────

"""
    AbstractObjective

Supertype of the things the optimizer minimizes. An objective knows how to

  * [`evaluate`](@ref) a physical parameter vector, and
  * decide feasibility ([`is_feasible`](@ref)) of a parameter vector *before* evaluation.
"""
abstract type AbstractObjective end

"""
    EvaluationResult(value, status, output)

The outcome of one evaluation.

  * `status = :ok`      — a usable scalar value,
  * `status = :invalid` — the run succeeded but failed a [`ValidityConstraint`](@ref);
    the value is the failure value and the point is kept out of the surrogate,
  * `status = :failed`  — the right-hand side threw.
"""
struct EvaluationResult
    value::Float64
    status::Symbol
    output::Any
    constraints::Vector{Float64}    # violations of the expensive constraints (≤ 0 feasible)
end

EvaluationResult(value::Real, status::Symbol, output) =
    EvaluationResult(float(value), status, output, Float64[])

"""
    FunctionObjective(f; failure_value = 1e6, feasible = FeasibilityConstraint[],
                      repeats = 1)

A plain scalar black box: `f(θ) -> Float64`, minimized.

`repeats > 1` evaluates `f` several times at the same point and averages the finite
values, which is the cheap way to average out evaluation noise; the surrogate itself
assumes a nearly noiseless objective.
"""
struct FunctionObjective <: AbstractObjective
    f::Function
    failure_value::Float64
    feasible::Vector{FeasibilityConstraint}
    expensive::Vector{ExpensiveConstraint}
    repeats::Int
end

function FunctionObjective(f::Function; failure_value::Real=1.0e6,
    feasible::AbstractVector{<:FeasibilityConstraint}=FeasibilityConstraint[],
    expensive::AbstractVector{<:ExpensiveConstraint}=ExpensiveConstraint[],
    repeats::Integer=1)
    repeats >= 1 || throw(ArgumentError("FunctionObjective: repeats must be >= 1"))
    return FunctionObjective(f, float(failure_value), collect(AbstractConstraint, feasible),
        collect(AbstractConstraint, expensive), Int(repeats))
end

"""
    ResponseObjective(forward, responses, loss_function;
                      feasible = FeasibilityConstraint[], validity = ValidityConstraint[],
                      interpolation = :exact, failure_value = 1e6)

A model-matching objective.

`forward(θ)` returns a `NamedTuple` or `Dict` with one field per response (optionally an
`:x` grid). The objective compares it to the reference data through `loss_function`.
"""
struct ResponseObjective <: AbstractObjective
    forward::Function
    responses::Vector{AbstractResponse}
    loss_function::AbstractLoss
    feasible::Vector{FeasibilityConstraint}
    validity::Vector{ValidityConstraint}
    interpolation::Symbol
    failure_value::Float64
    expensive::Vector{ExpensiveConstraint}
    repeats::Int
    function ResponseObjective(forward::Function, responses::AbstractVector{<:AbstractResponse},
        loss_function::AbstractLoss; feasible::AbstractVector{<:FeasibilityConstraint}=FeasibilityConstraint[],
        validity::AbstractVector{<:ValidityConstraint}=ValidityConstraint[],
        interpolation::Symbol=:exact, failure_value::Real=1.0e6,
        expensive::AbstractVector{<:ExpensiveConstraint}=ExpensiveConstraint[],
        repeats::Integer=1)
        isempty(responses) && throw(ArgumentError("ResponseObjective needs at least one response"))
        interpolation in (:exact, :forward, :reference) ||
            throw(ArgumentError("interpolation must be :exact, :forward or :reference"))
        repeats >= 1 || throw(ArgumentError("ResponseObjective: repeats must be >= 1"))
        new(forward, collect(AbstractResponse, responses), loss_function,
            collect(AbstractConstraint, feasible), collect(AbstractConstraint, validity),
            interpolation, float(failure_value), collect(AbstractConstraint, expensive),
            Int(repeats))
    end
end

Base.show(io::IO, o::FunctionObjective) = print(io, "FunctionObjective()")
Base.show(io::IO, o::ResponseObjective) =
    print(io, "ResponseObjective(", length(o.responses), " responses, ", o.loss_function, ")")

# ── constraints ────────────────────────────────────────────────────────────
is_feasible(o::AbstractObjective, θ) = is_feasible(o.feasible, θ)

"The expensive constraints of an objective (empty by default)."
expensive_constraints(o::AbstractObjective) = ExpensiveConstraint[]
expensive_constraints(o::FunctionObjective) = o.expensive
expensive_constraints(o::ResponseObjective) = o.expensive

"Violations of all expensive constraints at `θ` (given the forward output, if any)."
function constraint_violations(o::AbstractObjective, θ, output=nothing)
    cs = expensive_constraints(o)
    return [violation(c, θ, output) for c in cs]
end

# ── evaluation ─────────────────────────────────────────────────────────────
"""
    evaluate(objective, θ) -> EvaluationResult

Evaluate the objective at the physical parameter vector `θ`.
"""
function evaluate(o::FunctionObjective, θ::AbstractVector{<:Real})
    values = Float64[]
    for _ in 1:o.repeats
        try
            v = o.f(θ)
            isfinite(v) && push!(values, float(v))
        catch
            return EvaluationResult(o.failure_value, :failed, nothing)
        end
    end
    isempty(values) && return EvaluationResult(o.failure_value, :invalid, nothing)
    return EvaluationResult(mean(values), :ok, nothing, constraint_violations(o, θ))
end

function evaluate(o::ResponseObjective, θ::AbstractVector{<:Real})
    losses = Float64[]
    last_output = nothing
    for _ in 1:o.repeats
        output = try
            o.forward(θ)
        catch
            return EvaluationResult(o.failure_value, :failed, nothing)
        end
        last_output = output
        is_valid(o.validity, output) ||
            return EvaluationResult(o.failure_value, :invalid, output)
        value = try
            model_predictions = [predictions(output, r; interpolation=o.interpolation)
                                 for r in o.responses]
            loss(o.loss_function, o.responses, model_predictions)
        catch
            return EvaluationResult(o.failure_value, :failed, output)
        end
        isfinite(value) || return EvaluationResult(o.failure_value, :invalid, output)
        push!(losses, value)
    end
    isempty(losses) && return EvaluationResult(o.failure_value, :invalid, last_output)
    return EvaluationResult(mean(losses), :ok, last_output,
        constraint_violations(o, θ, last_output))
end
