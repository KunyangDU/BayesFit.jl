# ────────────────────────────────────────────────────────────────────────────
# Parameters and the search space
# ────────────────────────────────────────────────────────────────────────────

"""
    AbstractParameter

Supertype of the parameters that make up a [`ParameterSpace`](@ref).
"""
abstract type AbstractParameter end

"""
    FixedParameter(name, value)

A parameter held at a constant `value`.
"""
struct FixedParameter <: AbstractParameter
    name::Symbol
    value::Float64
end

"""
    FreeParameter(name, lower, upper; scale = :linear)

A parameter optimized inside `[lower, upper]`.

`scale = :log` searches in `log`-coordinates, which is useful for positive quantities
that span orders of magnitude. It requires `lower > 0`.
"""
struct FreeParameter <: AbstractParameter
    name::Symbol
    lower::Float64
    upper::Float64
    scale::Symbol
    function FreeParameter(name::Symbol, lower::Real, upper::Real; scale::Symbol=:linear)
        lo = float(lower)
        hi = float(upper)
        hi > lo || throw(ArgumentError("FreeParameter($name): upper must be > lower"))
        scale in (:linear, :log) ||
            throw(ArgumentError("FreeParameter($name): scale must be :linear or :log"))
        scale === :log && lo <= 0 &&
            throw(ArgumentError("FreeParameter($name): scale = :log requires lower > 0"))
        new(Symbol(name), lo, hi, scale)
    end
end

"""
    parameter(name, value) -> FixedParameter
    parameter(name, lower, upper; scale = :linear) -> FreeParameter

Convenience constructors for the two parameter types.
"""
parameter(name::Symbol, value::Real) = FixedParameter(Symbol(name), float(value))
parameter(name::Symbol, lower::Real, upper::Real; scale::Symbol=:linear) =
    FreeParameter(Symbol(name), lower, upper; scale=scale)

is_free(::FixedParameter) = false
is_free(::FreeParameter) = true

"""
    ParameterSpace(ps::AbstractParameter...)

The set of parameters to optimize. At least one parameter must be free.
"""
struct ParameterSpace
    parameters::Vector{AbstractParameter}
    free_indices::Vector{Int}
    function ParameterSpace(ps::AbstractVector{<:AbstractParameter})
        idx = findall(is_free, ps)
        isempty(idx) && throw(ArgumentError("ParameterSpace needs at least one free parameter"))
        new(collect(AbstractParameter, ps), idx)
    end
end
ParameterSpace(ps::AbstractParameter...) = ParameterSpace(collect(AbstractParameter, ps))

Base.length(space::ParameterSpace) = length(space.parameters)
Base.getindex(space::ParameterSpace, i::Integer) = space.parameters[i]
Base.iterate(space::ParameterSpace, state...) = iterate(space.parameters, state...)
Base.eltype(::Type{ParameterSpace}) = AbstractParameter

function Base.show(io::IO, space::ParameterSpace)
    parts = String[]
    for p in space.parameters
        if p isa FreeParameter
            push!(parts, string(p.name, " ∈ [", p.lower, ", ", p.upper,
                p.scale === :log ? "] (log)" : "]"))
        else
            push!(parts, string(p.name, " = ", p.value))
        end
    end
    print(io, "ParameterSpace(", join(parts, ", "), ")")
end

"Dimension of the optimization problem (number of free parameters)."
dimension(space::ParameterSpace) = length(space.free_indices)

"Names of all parameters, in declaration order."
parameter_names(space::ParameterSpace) = [p.name for p in space.parameters]

"The free parameters."
free_parameters(space::ParameterSpace) = [space.parameters[i] for i in space.free_indices]

"Lower/upper bounds of the free parameters."
function bounds(space::ParameterSpace)
    fps = free_parameters(space)
    return ([p.lower for p in fps], [p.upper for p in fps])
end

# ── coordinate transforms ───────────────────────────────────────────────────
"The unit-cube coordinate of a free parameter value."
function to_unit(p::FreeParameter, θ::Real)
    t = p.scale === :log ? (log(θ) - log(p.lower)) / (log(p.upper) - log(p.lower)) :
        (θ - p.lower) / (p.upper - p.lower)
    return clamp(t, 0.0, 1.0)
end

"The physical value of a free parameter from a unit-cube coordinate."
function from_unit(p::FreeParameter, u::Real)
    t = clamp(u, 0.0, 1.0)
    return p.scale === :log ? exp(log(p.lower) + t * (log(p.upper) - log(p.lower))) :
        p.lower + t * (p.upper - p.lower)
end

"""
    to_unit(space, θ) -> Vector{Float64}

Map a full physical parameter vector to the unit cube over the free parameters.
"""
to_unit(space::ParameterSpace, θ::AbstractVector{<:Real}) =
    [to_unit(space.parameters[i], θ[i]) for i in space.free_indices]

"""
    from_unit(space, u) -> Vector{Float64}

Map a unit-cube vector back to a full physical parameter vector (fixed entries filled in).
"""
function from_unit(space::ParameterSpace, u::AbstractVector{<:Real})
    θ = [isfree_fixed_value(p) for p in space.parameters]
    for (k, i) in enumerate(space.free_indices)
        θ[i] = from_unit(space.parameters[i], u[k])
    end
    return θ
end

isfree_fixed_value(p::FixedParameter) = p.value
isfree_fixed_value(::FreeParameter) = NaN
