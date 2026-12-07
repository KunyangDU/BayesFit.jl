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
end

"""
    FunctionObjective(f; failure_value = 1e6, feasible = FeasibilityConstraint[])

A plain scalar black box: `f(θ) -> Float64`, minimized.
"""
struct FunctionObjective <: AbstractObjective
    f::Function
    failure_value::Float64
    feasible::Vector{FeasibilityConstraint}
end

FunctionObjective(f::Function; failure_value::Real=1.0e6,
    feasible::AbstractVector{<:FeasibilityConstraint}=FeasibilityConstraint[]) =
    FunctionObjective(f, float(failure_value), collect(AbstractConstraint, feasible))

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
    function ResponseObjective(forward::Function, responses::AbstractVector{<:AbstractResponse},
        loss_function::AbstractLoss; feasible::AbstractVector{<:FeasibilityConstraint}=FeasibilityConstraint[],
        validity::AbstractVector{<:ValidityConstraint}=ValidityConstraint[],
        interpolation::Symbol=:exact, failure_value::Real=1.0e6)
        isempty(responses) && throw(ArgumentError("ResponseObjective needs at least one response"))
        interpolation in (:exact, :forward, :reference) ||
            throw(ArgumentError("interpolation must be :exact, :forward or :reference"))
        new(forward, collect(AbstractResponse, responses), loss_function,
            collect(AbstractConstraint, feasible), collect(AbstractConstraint, validity),
            interpolation, float(failure_value))
    end
end

Base.show(io::IO, o::FunctionObjective) = print(io, "FunctionObjective()")
Base.show(io::IO, o::ResponseObjective) =
    print(io, "ResponseObjective(", length(o.responses), " responses, ", o.loss_function, ")")

# ── feasibility (before evaluation) ────────────────────────────────────────
is_feasible(o::AbstractObjective, θ) = is_feasible(o.feasible, θ)

# ── evaluation ─────────────────────────────────────────────────────────────
"""
    evaluate(objective, θ) -> EvaluationResult

Evaluate the objective at the physical parameter vector `θ`.
"""
function evaluate(o::FunctionObjective, θ::AbstractVector{<:Real})
    try
        value = o.f(θ)
        if !isfinite(value)
            return EvaluationResult(o.failure_value, :invalid, nothing)
        end
        return EvaluationResult(float(value), :ok, nothing)
    catch
        return EvaluationResult(o.failure_value, :failed, nothing)
    end
end

function evaluate(o::ResponseObjective, θ::AbstractVector{<:Real})
    output = try
        o.forward(θ)
    catch
        return EvaluationResult(o.failure_value, :failed, nothing)
    end
    if !is_valid(o.validity, output)
        return EvaluationResult(o.failure_value, :invalid, output)
    end
    try
        model_predictions = [predictions(output, r; interpolation=o.interpolation)
                             for r in o.responses]
        value = loss(o.loss_function, o.responses, model_predictions)
        isfinite(value) || return EvaluationResult(o.failure_value, :invalid, output)
        return EvaluationResult(float(value), :ok, output)
    catch
        return EvaluationResult(o.failure_value, :failed, output)
    end
end
