# ────────────────────────────────────────────────────────────────────────────
# Numerical helpers (normal distribution, interpolation, sampling)
# ────────────────────────────────────────────────────────────────────────────

"Standard normal CDF (delegated to `Distributions`)."
normal_cdf(z::Float64) = cdf(Normal(), z)

"Standard normal PDF (delegated to `Distributions`)."
normal_pdf(z::Float64) = pdf(Normal(), z)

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

Latin-hypercube design in the unit cube (delegated to `QuasiMonteCarlo`).
"""
function latin_hypercube(rng::AbstractRNG, d::Int, n::Int)
    matrix = QuasiMonteCarlo.sample(n, d, QuasiMonteCarlo.LatinHypercubeSample(rng))
    # QuasiMonteCarlo returns a d × n matrix; return n points of length d
    return [collect(matrix[:, j]) for j in 1:n]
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
