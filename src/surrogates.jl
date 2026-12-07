# ────────────────────────────────────────────────────────────────────────────
# Surrogate models (Gaussian-process regressors)
# ────────────────────────────────────────────────────────────────────────────

"""
    AbstractSurrogateModel

Supertype of the surrogate models used by [`BayesOptimizer`](@ref).
Concrete models are fitted on the unit cube and expose [`predict`](@ref).
"""
abstract type AbstractSurrogateModel end

"""
    KrigingModel

Wrapper around `Surrogates.Kriging`, which fits the correlation lengths by maximum
likelihood. This is the only surrogate model shipped with the package.

The power-exponential correlation is `k(x, x') = exp(-Σ_l θ_l |x_l - x'_l|^p_l)`,
with `p = 2` (squared exponential, very smooth) as the Surrogates default. Pass
`p = 1.0` (exponential, non-smooth) through `surrogate_options` of the
[`OptimizationStrategy`](@ref) when the objective has kinks, e.g. from a solver's
truncation behaviour.

The fields record the options actually used.
"""
struct KrigingModel <: AbstractSurrogateModel
    model::Any
    mean_y::Float64
    std_y::Float64
    y::Vector{Float64}
    p::Vector{Float64}
    theta::Union{Nothing,Vector{Float64}}
    optimize_theta::Bool
end

# ── fitting ────────────────────────────────────────────────────────────────
"""
    _minimize(f, x0; max_iterations = 400, tolerance = 1e-3) -> (x, f(x))

Derivative-free minimization delegated to `Optim.NelderMead`. The objective must return
finite values; callers use a large penalty instead of `Inf` so that the simplex can
compare points.
"""
function _minimize(f, x0::Vector{Float64}; max_iterations::Int=400, tolerance::Float64=1e-3)
    options = Optim.Options(iterations=max_iterations, f_abstol=tolerance,
        f_reltol=tolerance, x_abstol=tolerance, show_trace=false, store_trace=false,
        show_warnings=false)
    result = Optim.optimize(f, x0, Optim.NelderMead(), options)
    return Optim.minimizer(result), Optim.minimum(result)
end

_shape(v::AbstractVector, d::Int) = d == 1 ? v[1] : v

"""
    fit_surrogate(::Type{<:AbstractSurrogateModel}, X, y; rng) -> AbstractSurrogateModel

Fit a surrogate to the unit-cube design `X` with observations `y`.
"""
function fit_surrogate(::Type{KrigingModel}, X::Vector{Vector{Float64}},
    y::Vector{Float64}; rng::AbstractRNG=Random.MersenneTwister(0),
    p::Union{Real,AbstractVector{<:Real}}=2.0,
    theta::Union{Nothing,Real,AbstractVector{<:Real}}=nothing,
    optimize_theta::Union{Nothing,Bool}=nothing)
    length(X) >= 2 ||
        throw(ArgumentError("fit_surrogate(KrigingModel): at least two observations are required"))
    length(X) == length(y) ||
        throw(ArgumentError("fit_surrogate(KrigingModel): X and y differ in length"))
    d = length(X[1])
    pv = p isa Real ? fill(float(p), d) : collect(Float64, p)
    length(pv) == d || throw(ArgumentError("fit_surrogate(KrigingModel): p must have length $d"))
    all(0 .< pv .<= 2) ||
        throw(ArgumentError("fit_surrogate(KrigingModel): p must lie in (0, 2]"))

    mean_y = mean(y)
    std_y = std(y)
    std_y = std_y < 1.0e-12 ? 1.0 : std_y
    ys = (y .- mean_y) ./ std_y

    if theta === nothing
        optimize_theta === false && throw(ArgumentError(
            "fit_surrogate(KrigingModel): optimize_theta = false requires an explicit theta"))
        model = Surrogates.Kriging(X, ys, zeros(d), ones(d); p=_shape(pv, d))
        return KrigingModel(model, mean_y, std_y, ys, pv, nothing, true)
    end
    tv = theta isa Real ? fill(float(theta), d) : collect(Float64, theta)
    length(tv) == d || throw(ArgumentError("fit_surrogate(KrigingModel): theta must have length $d"))
    ot = optimize_theta === nothing ? false : Bool(optimize_theta)
    model = Surrogates.Kriging(X, ys, zeros(d), ones(d); p=_shape(pv, d),
        theta=_shape(tv, d), optimize_theta=ot)
    return KrigingModel(model, mean_y, std_y, ys, pv, tv, ot)
end

# ── prediction ──────────────────────────────────────────────────────────────
"Predictive mean and standard deviation at a unit-cube point."
function predict(m::KrigingModel, x::Vector{Float64})
    μ = m.model(x)
    σ = try
        Surrogates.std_error_at_point(m.model, x)
    catch
        0.0
    end
    return m.mean_y + m.std_y * μ, m.std_y * max(float(σ), 1.0e-12)
end

Base.show(io::IO, m::KrigingModel) = print(io, "KrigingModel(n=", length(m.y),
    ", p=", length(m.p) == 1 ? m.p[1] : string(m.p),
    ", theta=", m.theta === nothing ? "fitted" : (m.optimize_theta ? "warm-started" : "fixed"),
    ")")
