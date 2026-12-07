# ────────────────────────────────────────────────────────────────────────────
# Reference data (responses) and how to read a forward model's output
# ────────────────────────────────────────────────────────────────────────────

"""
    AbstractResponse

Supertype of the reference data that a forward model is compared against.
Two kinds are provided: [`CurveResponse`](@ref) for sampled curves and
[`ScalarResponse`](@ref) for single numbers (including derived quantities).
"""
abstract type AbstractResponse end

# ── output access ───────────────────────────────────────────────────────────
_field(out::NamedTuple, name::Symbol) = getproperty(out, name)
_field(out::AbstractDict, name::Symbol) = haskey(out, name) ? out[name] : out[String(name)]
_hasfield(out::NamedTuple, name::Symbol) = haskey(out, name)
_hasfield(out::AbstractDict, name::Symbol) = haskey(out, name) || haskey(out, String(name))

"""
    CurveResponse(name, x, y; weight = 1.0, style = :relative, sense = :equal,
                  sigma = nothing, covariance = nothing, extract = nothing)

A sampled curve to compare with the forward model's output.

  * `style` — how residuals are scaled: `:relative` (divide by `|y|`),
    `:absolute` (divide by `max|y|`) or `:sigma` (divide by pointwise `sigma`).
  * `sense` — `:equal`, `:upper` (the reference is an upper bound) or
    `:lower` (a lower bound). Bounds are penalized only when violated.
  * `covariance` — an `n × n` covariance of the reference values; switches the residual
    to the Mahalanobis form `rᵀ Σ⁻¹ r`.
  * `extract(out) -> (x, y)` — optional transform applied to the forward output before
    comparison (unit conversions, component selection, ...).
"""
struct CurveResponse <: AbstractResponse
    name::Symbol
    x::Vector{Float64}
    y::Vector{Float64}
    weight::Float64
    style::Symbol
    sense::Symbol
    sigma::Union{Nothing,Vector{Float64}}
    covariance::Union{Nothing,Matrix{Float64}}
    extract::Union{Nothing,Function}
    function CurveResponse(name::Symbol, x::AbstractVector{<:Real}, y::AbstractVector{<:Real};
        weight::Real=1.0, style::Symbol=:relative, sense::Symbol=:equal,
        sigma::Union{Nothing,AbstractVector{<:Real}}=nothing,
        covariance::Union{Nothing,AbstractMatrix{<:Real}}=nothing,
        extract::Union{Nothing,Function}=nothing)
        length(x) == length(y) ||
            throw(DimensionMismatch("CurveResponse($name): x and y differ in length"))
        style in (:relative, :absolute, :sigma) ||
            throw(ArgumentError("CurveResponse($name): style must be :relative, :absolute or :sigma"))
        sense in (:equal, :upper, :lower) ||
            throw(ArgumentError("CurveResponse($name): sense must be :equal, :upper or :lower"))
        style === :sigma && sigma === nothing && covariance === nothing &&
            throw(ArgumentError("CurveResponse($name): style = :sigma needs sigma"))
        sigma === nothing || length(sigma) == length(y) ||
            throw(DimensionMismatch("CurveResponse($name): sigma has the wrong length"))
        covariance === nothing || size(covariance) == (length(y), length(y)) ||
            throw(DimensionMismatch("CurveResponse($name): covariance must be $(length(y))×$(length(y))"))
        sigma !== nothing && covariance !== nothing &&
            throw(ArgumentError("CurveResponse($name): give either sigma or covariance, not both"))
        new(Symbol(name), Float64.(x), Float64.(y), float(weight), style, sense,
            sigma === nothing ? nothing : Float64.(sigma),
            covariance === nothing ? nothing : Float64.(covariance), extract)
    end
end

"""
    ScalarResponse(name, y; weight = 1.0, style = :relative, sense = :equal,
                   sigma = nothing, extract = nothing)

A single reference number. With `extract(out) -> Float64` it can be any derived quantity
of the forward output (an integral, a peak position, a ratio, ...).
"""
struct ScalarResponse <: AbstractResponse
    name::Symbol
    y::Float64
    weight::Float64
    style::Symbol
    sense::Symbol
    sigma::Union{Nothing,Float64}
    extract::Union{Nothing,Function}
    function ScalarResponse(name::Symbol, y::Real; weight::Real=1.0,
        style::Symbol=:relative, sense::Symbol=:equal,
        sigma::Union{Nothing,Real}=nothing, extract::Union{Nothing,Function}=nothing)
        style in (:relative, :absolute, :sigma) ||
            throw(ArgumentError("ScalarResponse($name): style must be :relative, :absolute or :sigma"))
        sense in (:equal, :upper, :lower) ||
            throw(ArgumentError("ScalarResponse($name): sense must be :equal, :upper or :lower"))
        style === :sigma && sigma === nothing &&
            throw(ArgumentError("ScalarResponse($name): style = :sigma needs sigma"))
        new(Symbol(name), float(y), float(weight), style, sense,
            sigma === nothing ? nothing : float(sigma), extract)
    end
end

Base.show(io::IO, r::CurveResponse) =
    print(io, "CurveResponse(:", r.name, ", n=", length(r.y), ", ", r.style, ", ", r.sense, ")")
Base.show(io::IO, r::ScalarResponse) =
    print(io, "ScalarResponse(:", r.name, ", ", r.y, ", ", r.style, ", ", r.sense, ")")

# ── extracting the model prediction for a response ──────────────────────────
"_extract_trace(out, r::CurveResponse) -> (x, y) of the model prediction"
function _extract_trace(out, r::CurveResponse)
    if r.extract !== nothing
        xy = r.extract(out)
        return collect(Float64, xy[1]), collect(Float64, xy[2])
    end
    _hasfield(out, r.name) ||
        throw(ArgumentError("forward output has no field $(r.name)"))
    y = collect(Float64, _field(out, r.name))
    if _hasfield(out, :x)
        x = collect(Float64, _field(out, :x))
        length(x) == length(y) || throw(DimensionMismatch(
            "CurveResponse($(r.name)): forward x and y differ in length"))
        return x, y
    end
    return nothing, y
end

"""
    predictions(out, response; interpolation = :exact) -> Vector{Float64}

Read the model prediction for `response` out of a forward-model output `out`
(a `NamedTuple` or `Dict`, optionally carrying an `:x` grid).

`interpolation` controls grid handling: `:exact` requires identical grids, `:forward`
interpolates the model onto the reference grid, `:reference` leaves the model grid
untouched (the caller must align).
"""
function predictions(out, r::CurveResponse; interpolation::Symbol=:exact)
    x_out, y_out = _extract_trace(out, r)
    if x_out === nothing
        length(y_out) == length(r.y) || throw(DimensionMismatch(
            "CurveResponse($(r.name)): forward has $(length(y_out)) points, reference has $(length(r.y)), no x grid given"))
        return y_out
    end
    interpolation in (:exact, :forward, :reference) ||
        throw(ArgumentError("interpolation must be :exact, :forward or :reference"))
    interpolation === :reference && return y_out
    if interpolation === :exact
        length(x_out) == length(r.x) && isapprox(x_out, r.x) || throw(DimensionMismatch(
            "CurveResponse($(r.name)): grids differ; use interpolation = :forward"))
        return y_out
    end
    return linear_interp(x_out, y_out, r.x)
end

function predictions(out, r::ScalarResponse; interpolation::Symbol=:exact)
    value = r.extract !== nothing ? r.extract(out) : _field(out, r.name)
    return [float(value)]
end
