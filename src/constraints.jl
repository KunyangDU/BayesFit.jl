# ────────────────────────────────────────────────────────────────────────────
# Constraints
# ────────────────────────────────────────────────────────────────────────────

"""
    AbstractConstraint

Supertype of the two constraint kinds:

  * [`FeasibilityConstraint`](@ref) — decided from the parameter vector alone, before any
    evaluation. Used to filter candidates, which costs **no evaluations**.
  * [`ValidityConstraint`](@ref) — decided from the *output* of an evaluation (a
    convergence flag, a physicality check, ...). Such a point is marked invalid and kept
    out of the surrogate, but the evaluation itself is already spent.
"""
abstract type AbstractConstraint end

"""
    FeasibilityConstraint(name, predicate)

A constraint on the parameter vector. `predicate(θ)` returns `true` when the point is
feasible, or a real number that is `<= 0` when it is feasible.

Only use this for constraints that can be decided **without running the forward model**;
otherwise every check would cost a full evaluation.
"""
struct FeasibilityConstraint <: AbstractConstraint
    name::Symbol
    predicate::Function
end

"""
    ValidityConstraint(name, predicate)

A constraint on the output of an evaluation. `predicate(output)` returns `true` when the
result is usable.

Use this for implicit constraints that are only known after solving (truncation error,
convergence, non-negativity of a computed observable, ...).
"""
struct ValidityConstraint <: AbstractConstraint
    name::Symbol
    predicate::Function
end

Base.show(io::IO, c::FeasibilityConstraint) = print(io, "FeasibilityConstraint(:", c.name, ")")
Base.show(io::IO, c::ValidityConstraint) = print(io, "ValidityConstraint(:", c.name, ")")

"""
    satisfied(constraint, argument) -> Bool

Evaluate a constraint. A numeric return value is interpreted as a violation measure, so
`<= 0` means satisfied.
"""
function satisfied(c::AbstractConstraint, argument)
    value = c.predicate(argument)
    return value isa Bool ? value : (value <= 0)
end

"All feasibility constraints hold for `θ`."
is_feasible(constraints::AbstractVector{<:FeasibilityConstraint}, θ) =
    all(c -> satisfied(c, θ), constraints)

"All validity constraints hold for the evaluation output."
is_valid(constraints::AbstractVector{<:ValidityConstraint}, output) =
    all(c -> satisfied(c, output), constraints)
