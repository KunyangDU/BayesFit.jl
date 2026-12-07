# ────────────────────────────────────────────────────────────────────────────
# Surrogate models (Gaussian-process regressors)
# ────────────────────────────────────────────────────────────────────────────

"""
    AbstractSurrogateModel

Supertype of the surrogate models used by [`BayesOptimizer`](@ref).
Concrete models are fitted on the unit cube and expose [`predict`](@ref).
"""
abstract type AbstractSurrogateModel end

# ── built-in Matern-5/2 Gaussian process ────────────────────────────────────
const SQRT5 = sqrt(5.0)

matern52(a::Vector{Float64}, b::Vector{Float64}, ℓ::Vector{Float64}) = begin
    s = 0.0
    @inbounds for k in eachindex(ℓ)
        δ = (a[k] - b[k]) / ℓ[k]
        s += δ * δ
    end
    r = sqrt(s)
    (1.0 + SQRT5 * r + 5.0 * r * r / 3.0) * exp(-SQRT5 * r)
end

function matern52_matrix(X::Vector{Vector{Float64}}, ℓ::Vector{Float64})
    n = length(X)
    d = length(ℓ)
    K = Matrix{Float64}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        s = 0.0
        for k in 1:d
            δ = (X[i][k] - X[j][k]) / ℓ[k]
            s += δ * δ
        end
        r = sqrt(s)
        K[i, j] = (1.0 + SQRT5 * r + 5.0 * r * r / 3.0) * exp(-SQRT5 * r)
    end
    return K
end

"""
    GaussianProcessModel

Zero-mean Matern-5/2 ARD Gaussian process with a constant mean, fitted by maximizing the
log marginal likelihood with a derivative-free pattern search. Requires no external
dependencies.
"""
struct GaussianProcessModel <: AbstractSurrogateModel
    X::Vector{Vector{Float64}}
    y::Vector{Float64}
    mean_y::Float64
    std_y::Float64
    lengthscales::Vector{Float64}
    signal_variance::Float64
    noise_variance::Float64
    chol::LowerTriangular{Float64,Matrix{Float64}}
    alpha::Vector{Float64}
end

"""
    KrigingModel

Wrapper around `Surrogates.Kriging`, which fits the correlation lengths by maximum
likelihood. Preferred when Surrogates.jl is available.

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
function _gp_loglikelihood(h::Vector{Float64}, X::Vector{Vector{Float64}},
    y::Vector{Float64}, d::Int)
    # hyperparameters: d length scales and a *relative* nugget; the signal variance is
    # profiled out analytically (concentrated likelihood, as in DACE), which removes the
    # classical degeneracy where ℓ → ∞ together with σf → ∞ drives the likelihood down
    ℓ = exp.(h[1:d])
    ν = exp(h[d + 1])
    const_penalty = 1.0e12
    all(l -> 1.0e-2 <= l <= 20.0, ℓ) || return const_penalty
    (1.0e-8 <= ν <= 1.0e-1) || return const_penalty
    n = length(y)
    R = matern52_matrix(X, ℓ)
    @inbounds for i in 1:n
        R[i, i] += ν * ν + 1.0e-10
    end
    F = cholesky(Symmetric(R); check=false)
    issuccess(F) || return const_penalty
    L = F.L
    α = L' \ (L \ y)
    ŝ² = dot(y, α) / n
    ŝ² > 1.0e-14 || return const_penalty
    return 0.5 * n * log(ŝ²) + sum(log.(diag(L)))
end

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

"""
    fit_surrogate(::Type{<:AbstractSurrogateModel}, X, y; rng) -> AbstractSurrogateModel

Fit a surrogate to the unit-cube design `X` with observations `y`.
"""
function fit_surrogate(::Type{GaussianProcessModel}, X::Vector{Vector{Float64}},
    y::Vector{Float64}; rng::AbstractRNG=Random.MersenneTwister(0), restarts::Int=4)
    n = length(y)
    d = length(X[1])
    mean_y = mean(y)
    std_y = std(y)
    std_y = std_y < 1.0e-12 ? 1.0 : std_y
    ys = (y .- mean_y) ./ std_y

    best_h = Float64[]
    best_v = Inf
    for r in 0:restarts
        h0 = r == 0 ? vcat(fill(log(0.3), d), log(1.0e-3)) :
             vcat(fill(log(exp(randn(rng) * 0.9) * 0.4), d),
            log(exp(randn(rng) * 1.5) * 1.0e-3))
        h, v = _minimize(h -> _gp_loglikelihood(h, X, ys, d), h0)
        if v < best_v
            best_v = v
            best_h = h
        end
    end

    ℓ = exp.(best_h[1:d])
    ν = exp(best_h[d + 1])
    R = matern52_matrix(X, ℓ)
    @inbounds for i in 1:n
        R[i, i] += ν * ν + 1.0e-10
    end
    F = cholesky(Symmetric(R))
    L = F.L
    α = L' \ (L \ ys)
    σf = sqrt(max(dot(ys, α) / n, 1.0e-12))
    σn = ν * σf
    # store the factor of the *correlation* matrix R and its solution α = R⁻¹ys,
    # so that predict() can compute μ = kᵀα and σ² = σf²(1 - kᵀR⁻¹k)
    return GaussianProcessModel(X, ys, mean_y, std_y, ℓ, σf, σn, L, α)
end

_shape(v::AbstractVector, d::Int) = d == 1 ? v[1] : v

function fit_surrogate(::Type{KrigingModel}, X::Vector{Vector{Float64}},
    y::Vector{Float64}; rng::AbstractRNG=Random.MersenneTwister(0),
    p::Union{Real,AbstractVector{<:Real}}=2.0,
    theta::Union{Nothing,Real,AbstractVector{<:Real}}=nothing,
    optimize_theta::Union{Nothing,Bool}=nothing)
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
function predict(m::GaussianProcessModel, x::Vector{Float64})
    k = [matern52(x, xi, m.lengthscales) for xi in m.X]
    v = m.chol \ k
    μ = dot(k, m.alpha)
    σ2 = m.signal_variance^2 * max(1.0 - dot(v, v), 1.0e-12)
    return m.mean_y + m.std_y * μ, m.std_y * sqrt(σ2)
end

function predict(m::KrigingModel, x::Vector{Float64})
    μ = m.model(x)
    σ = try
        Surrogates.std_error_at_point(m.model, x)
    catch
        0.0
    end
    return m.mean_y + m.std_y * μ, m.std_y * max(float(σ), 1.0e-12)
end

Base.show(io::IO, m::GaussianProcessModel) =
    print(io, "GaussianProcessModel(n=", length(m.y), ", d=", length(m.lengthscales), ")")
Base.show(io::IO, m::KrigingModel) = print(io, "KrigingModel(n=", length(m.y),
    ", p=", length(m.p) == 1 ? m.p[1] : string(m.p),
    ", theta=", m.theta === nothing ? "fitted" : "fixed", ")")
