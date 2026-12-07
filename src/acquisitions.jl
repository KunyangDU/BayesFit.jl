# ────────────────────────────────────────────────────────────────────────────
# Acquisition functions
# ────────────────────────────────────────────────────────────────────────────

"""
    PoolContext(fmin, sigma_ref, dmin, dmin_ref)

Per-iteration statistics of the candidate pool, used to make exploration terms
dimensionally consistent with the acquisition values:

  * `fmin`      — best objective value observed so far,
  * `sigma_ref` — median predictive standard deviation over the pool,
  * `dmin`      — distance of the scored point to the nearest evaluated point,
  * `dmin_ref`  — median of `dmin` over the pool.
"""
struct PoolContext
    fmin::Float64
    sigma_ref::Float64
    dmin::Float64
    dmin_ref::Float64
end

"""
    AbstractAcquisition

Supertype of acquisition functions. An acquisition is a *minimization* score: larger
values are more promising. All subtypes are used through [`score`](@ref).
"""
abstract type AbstractAcquisition end

"""
    ExpectedImprovement(xi = 0.0)

Expected improvement over the current best value, with an exploration offset `xi`.
"""
struct ExpectedImprovement <: AbstractAcquisition
    xi::Float64
end
ExpectedImprovement() = ExpectedImprovement(0.0)

"""
    ExpectedImprovementPlus(exploration = 0.5)

Expected improvement with an explicit exploration share `exploration ∈ (0, 1]`:

  * the offset is `exploration * sigma_ref` (dimensionally consistent with `EI`), and
  * points whose predictive standard deviation is below `sigma_ref` are additionally
    weighted by their distance to the nearest evaluated point, which counteracts
    over-exploitation without resorting to a hard threshold.
"""
struct ExpectedImprovementPlus <: AbstractAcquisition
    exploration::Float64
    function ExpectedImprovementPlus(exploration::Real=0.5)
        exploration > 0 || throw(ArgumentError("ExpectedImprovementPlus needs exploration > 0"))
        new(float(exploration))
    end
end

"""
    UpperConfidenceBound(kappa = 2.0)

Lower confidence bound on the objective, `μ - kappa σ`, maximizing the score.
Larger `kappa` explores more.
"""
struct UpperConfidenceBound <: AbstractAcquisition
    kappa::Float64
    function UpperConfidenceBound(kappa::Real=2.0)
        kappa > 0 || throw(ArgumentError("UpperConfidenceBound needs kappa > 0"))
        new(float(kappa))
    end
end

"""
    ProbabilityOfImprovement(margin = 0.0)

Probability that the objective improves on the incumbent by more than `margin`.
"""
struct ProbabilityOfImprovement <: AbstractAcquisition
    margin::Float64
end
ProbabilityOfImprovement() = ProbabilityOfImprovement(0.0)

Base.show(io::IO, a::ExpectedImprovement) = print(io, "ExpectedImprovement(", a.xi, ")")
Base.show(io::IO, a::ExpectedImprovementPlus) =
    print(io, "ExpectedImprovementPlus(", a.exploration, ")")
Base.show(io::IO, a::UpperConfidenceBound) = print(io, "UpperConfidenceBound(", a.kappa, ")")
Base.show(io::IO, a::ProbabilityOfImprovement) =
    print(io, "ProbabilityOfImprovement(", a.margin, ")")

"Expected improvement with an explicit offset."
function expected_improvement(μ::Float64, σ::Float64, fmin::Float64, ξ::Float64)
    σ = max(σ, 1.0e-10)
    d = fmin - μ - ξ
    z = d / σ
    return d * normal_cdf(z) + σ * normal_pdf(z)
end

"""
    score(acquisition, μ, σ, ctx::PoolContext) -> Float64

Score a candidate with predictive mean `μ` and standard deviation `σ`. Larger is more
promising; the optimizer picks the maximum.
"""
function score(a::ExpectedImprovement, μ::Float64, σ::Float64, ctx::PoolContext)
    return expected_improvement(μ, σ, ctx.fmin, a.xi)
end

function score(a::ExpectedImprovementPlus, μ::Float64, σ::Float64, ctx::PoolContext)
    ξ = a.exploration * (isfinite(ctx.sigma_ref) ? ctx.sigma_ref : max(1.0e-8, σ) * 0.1)
    value = expected_improvement(μ, σ, ctx.fmin, ξ)
    if isfinite(ctx.sigma_ref) && isfinite(ctx.dmin_ref) && ctx.dmin_ref > 0 && σ < ctx.sigma_ref
        value *= 1 + a.exploration * (1 - σ / ctx.sigma_ref) * ctx.dmin / ctx.dmin_ref
    end
    return value
end

function score(a::UpperConfidenceBound, μ::Float64, σ::Float64, ctx::PoolContext)
    return -(μ - a.kappa * σ)
end

function score(a::ProbabilityOfImprovement, μ::Float64, σ::Float64, ctx::PoolContext)
    σ = max(σ, 1.0e-10)
    return normal_cdf((ctx.fmin - μ - a.margin) / σ)
end
