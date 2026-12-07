# ────────────────────────────────────────────────────────────────────────────
# Loss functions
# ────────────────────────────────────────────────────────────────────────────

"""
    AbstractLoss

Supertype of the losses that aggregate residuals of several responses into one scalar.
"""
abstract type AbstractLoss end

"""
    QuadraticLoss(design = :log10; floor = 1e-300)

Weighted mean of squared residuals:

```math
L = \\frac{\\sum_i w_i \\frac{1}{N_i}\\sum_j r_{ij}^2}{\\sum_i w_i}
```

Each response is averaged **inside itself first**, so a 100-point curve does not dominate a
scalar response of the same weight. `design = :log10` returns `log10(max(L, floor))`; the
loss floor only matters when the data are exactly reproducible.

`min_coverage` is the fraction of the **finite reference points** that the prediction must
cover. `NaN` in the reference masks a point out; `NaN` in the prediction is missing output.
The default `1.0` means every reference point has to be predicted, so a model that returns
`NaN` on half of the grid cannot look better than one that predicts everything. Lower it
(e.g. `0.5`) when the forward model intentionally covers only part of the grid.
"""
struct QuadraticLoss <: AbstractLoss
    design::Symbol
    floor::Float64
    min_coverage::Float64
    function QuadraticLoss(design::Symbol=:log10; floor::Real=1.0e-300,
        min_coverage::Real=1.0)
        design in (:log10, :native) ||
            throw(ArgumentError("QuadraticLoss: design must be :log10 or :native"))
        0.0 <= min_coverage <= 1.0 ||
            throw(ArgumentError("QuadraticLoss: min_coverage must lie in [0, 1]"))
        new(design, float(floor), float(min_coverage))
    end
end

Base.show(io::IO, l::QuadraticLoss) = print(io, "QuadraticLoss(", l.design, ")")

# ── per-response residuals ─────────────────────────────────────────────────
"""
    residuals(loss, response, prediction) -> Vector{Float64}

Scaled residuals of one response. Inequality responses contribute a residual only when the
bound is violated (`0` otherwise).
"""
function residuals(::AbstractLoss, r::CurveResponse, prediction::AbstractVector{<:Real})
    length(prediction) == length(r.y) || throw(DimensionMismatch(
        "CurveResponse($(r.name)): prediction has $(length(prediction)) points, reference has $(length(r.y))"))

    if r.covariance !== nothing
        # Mahalanobis residuals are not defined pointwise; return the raw differences.
        return [isfinite(r.y[i]) && isfinite(prediction[i]) ? r.y[i] - prediction[i] : NaN
                for i in eachindex(r.y)]
    end

    scale_all = maximum(abs, filter(isfinite, r.y))
    scale_all = scale_all < 1.0e-300 ? 1.0 : scale_all
    out = fill(NaN, length(r.y))
    for i in eachindex(r.y)
        yi = r.y[i]
        pi = prediction[i]
        (isfinite(yi) && isfinite(pi)) || continue
        scale = r.style === :relative ? abs(yi) :
                r.style === :sigma ? r.sigma[i] : scale_all
        abs(scale) < 1.0e-300 && continue
        d = yi - pi
        out[i] = (r.sense === :equal ? d :
                  r.sense === :upper ? max(0.0, -d) :
                  max(0.0, d)) / scale
    end
    return out
end

function residuals(::AbstractLoss, r::ScalarResponse, prediction::AbstractVector{<:Real})
    length(prediction) == 1 || throw(DimensionMismatch("ScalarResponse($(r.name)) expects one prediction"))
    yi = r.y
    pi = prediction[1]
    (isfinite(yi) && isfinite(pi)) || return [NaN]
    scale = r.style === :relative ? abs(yi) :
            r.style === :sigma ? r.sigma : 1.0        # :absolute = natural units
    abs(scale) < 1.0e-300 && return [NaN]
    d = yi - pi
    return [(r.sense === :equal ? d :
             r.sense === :upper ? max(0.0, -d) :
             max(0.0, d)) / scale]
end

# ── aggregation ────────────────────────────────────────────────────────────
"Fraction of the finite reference points that the prediction covers."
function _coverage(r::CurveResponse, prediction::AbstractVector{<:Real})
    n_ref = count(isfinite, r.y)
    n_ref == 0 && return NaN
    return count(i -> isfinite(r.y[i]) && isfinite(prediction[i]), eachindex(r.y)) / n_ref
end

_coverage(r::ScalarResponse, prediction::AbstractVector{<:Real}) =
    (isfinite(r.y) && isfinite(prediction[1])) ? 1.0 : 0.0

"Unweighted mean squared residual of one response (including covariance)."
function _response_loss(l::QuadraticLoss, r::CurveResponse, prediction::AbstractVector{<:Real})
    coverage = _coverage(r, prediction)
    (isnan(coverage) || coverage < l.min_coverage) && return NaN
    if r.covariance !== nothing
        idx = [i for i in eachindex(r.y) if isfinite(r.y[i]) && isfinite(prediction[i])]
        n = length(idx)
        n == 0 && return NaN
        diff = [r.y[i] - prediction[i] for i in idx]
        F = cholesky(Symmetric(r.covariance[idx, idx]); check=false)
        issuccess(F) || throw(ArgumentError("CurveResponse($(r.name)): covariance sub-block is not positive definite"))
        z = F.L \ diff
        return dot(z, z) / n
    end
    res = residuals(QuadraticLoss(:native), r, prediction)
    rss = 0.0
    n = 0
    for x in res
        isfinite(x) || continue
        rss += x * x
        n += 1
    end
    return n == 0 ? NaN : rss / n
end

function _response_loss(l::QuadraticLoss, r::ScalarResponse, prediction::AbstractVector{<:Real})
    _coverage(r, prediction) < l.min_coverage && return NaN
    res = residuals(QuadraticLoss(:native), r, prediction)
    x = res[1]
    return isfinite(x) ? x * x : NaN
end

"""
    loss(loss_function, responses, model_predictions) -> Float64

Aggregate the weighted mean squared residuals of all responses, applying the loss design.
"""
function loss(l::QuadraticLoss, responses::AbstractVector{<:AbstractResponse},
    model_predictions::AbstractVector{<:AbstractVector{<:Real}})
    length(responses) == length(model_predictions) ||
        throw(DimensionMismatch("loss: responses and predictions differ in length"))
    total = 0.0
    weight_sum = 0.0
    for (r, p) in zip(responses, model_predictions)
        part = _response_loss(l, r, p)
        isnan(part) && return NaN          # a response with no usable point
        total += r.weight * part
        weight_sum += r.weight
    end
    value = weight_sum > 0 ? total / weight_sum : total
    return l.design === :log10 ? log10(max(value, l.floor)) : value
end
