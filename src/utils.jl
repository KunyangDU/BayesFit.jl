# ────────────────────────────────────────────────────────────────────────────
# Numerical helpers (normal distribution, interpolation, sampling)
# ────────────────────────────────────────────────────────────────────────────

"Standard normal CDF, Abramowitz–Stegun 7.1.26 (|error| < 1.5e-7)."
function normal_cdf(z::Float64)
    x = abs(z) / sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * x)
    a1, a2, a3, a4, a5 = 0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429
    erf_abs = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * exp(-x * x)
    return 0.5 * (1.0 + (z >= 0 ? erf_abs : -erf_abs))
end

"Standard normal PDF."
normal_pdf(z::Float64) = exp(-0.5 * z * z) / sqrt(2π)

"""
    linear_interp(x, y, xq) -> Vector{Float64}

Piecewise-linear interpolation of `(x, y)` at `xq`. Points outside `[x[1], x[end]]`
are returned as `NaN` so that loss functions skip them.
"""
function linear_interp(x::AbstractVector{<:Real}, y::AbstractVector{<:Real},
    xq::AbstractVector{<:Real})
    length(x) == length(y) || throw(DimensionMismatch("linear_interp: x and y differ in length"))
    n = length(x)
    out = fill(NaN, length(xq))
    n < 2 && return out
    x[1] < x[end] || return out
    for (k, q) in enumerate(xq)
        (q < x[1] || q > x[end]) && continue
        i = clamp(searchsortedlast(x, q), 1, n - 1)
        t = (q - x[i]) / (x[i + 1] - x[i])
        out[k] = y[i] + t * (y[i + 1] - y[i])
    end
    return out
end

"""
    latin_hypercube(rng, d, n) -> Vector{Vector{Float64}}

Latin-hypercube design in the unit cube.
"""
function latin_hypercube(rng::AbstractRNG, d::Int, n::Int)
    U = Matrix{Float64}(undef, n, d)
    for k in 1:d
        perm = randperm(rng, n)
        for i in 1:n
            U[i, k] = (perm[i] - 1 + rand(rng)) / n
        end
    end
    return [U[i, :] for i in 1:n]
end

"""
    candidate_pool(rng, d, n, incumbent; local_fraction = 0.85) -> Vector{Vector{Float64}}

`n` candidate points in the unit cube: a `local_fraction` share uniform over the cube and
the rest jittered around `incumbent`.
"""
function candidate_pool(rng::AbstractRNG, d::Int, n::Int, incumbent::Vector{Float64};
    local_fraction::Float64=0.85)
    pool = Vector{Vector{Float64}}(undef, n)
    for j in 1:n
        pool[j] = rand(rng) < local_fraction ? rand(rng, d) :
                  clamp.(incumbent .+ 0.15 .* randn(rng, d), 0.0, 1.0)
    end
    return pool
end
