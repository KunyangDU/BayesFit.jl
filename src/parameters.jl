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
    IntegerParameter(name, lower, upper)

An integer parameter searched over `lower:upper`. It occupies one coordinate of the unit
cube, and is rounded on the way back, so the search is continuous but the evaluated point
is always an integer.
"""
struct IntegerParameter <: AbstractParameter
    name::Symbol
    lower::Int
    upper::Int
    function IntegerParameter(name::Symbol, lower::Integer, upper::Integer)
        upper > lower || throw(ArgumentError("IntegerParameter($name): upper must be > lower"))
        new(Symbol(name), Int(lower), Int(upper))
    end
end

"""
    CategoricalParameter(name, levels)

A categorical parameter with `length(levels)` unordered options. It occupies one
coordinate of the unit cube and is reported in `θ` as a **1-based index**
(`θ[i] ∈ 1:length(levels)`); the forward model looks the value up in `levels`.

The surrogate sees the levels as an ordered, equally spaced axis, which is a modelling
choice rather than a statement about the problem: with few levels and expensive
evaluations it is usually better to run one optimization per level (or per combination)
and compare the results.
"""
struct CategoricalParameter <: AbstractParameter
    name::Symbol
    levels::Vector{Any}
    function CategoricalParameter(name::Symbol, levels::AbstractVector)
        length(levels) >= 2 ||
            throw(ArgumentError("CategoricalParameter($name): need at least two levels"))
        new(Symbol(name), collect(levels))
    end
end

"""
    DerivedParameter(name, f)

A parameter that is **not searched**: after the free and fixed coordinates are known,
`θ[i] = f(θ)` is computed and stored in the parameter vector. Use it for relations that
the physics fixes, such as `Jzz = J1 * δz` or `Γ = K * tanh(t)`.

Derived parameters are evaluated in declaration order, so a derived parameter may depend on
an earlier derived one. They appear in `θ`, in `parameter_names` and in the checkpoint, but
they do not take a coordinate in the unit cube.
"""
struct DerivedParameter <: AbstractParameter
    name::Symbol
    f::Function
end

"""
    parameter(name, value) -> FixedParameter
    parameter(name, lower, upper; scale = :linear) -> FreeParameter
    integer_parameter(name, lower, upper) -> IntegerParameter
    categorical_parameter(name, levels) -> CategoricalParameter

Convenience constructors for the parameter types.
"""
parameter(name::Symbol, value::Real) = FixedParameter(Symbol(name), float(value))
parameter(name::Symbol, lower::Real, upper::Real; scale::Symbol=:linear) =
    FreeParameter(Symbol(name), lower, upper; scale=scale)
"""
    integer_parameter(name, lower, upper) -> IntegerParameter

Convenience constructor for [`IntegerParameter`](@ref).
"""
integer_parameter(name::Symbol, lower::Integer, upper::Integer) =
    IntegerParameter(Symbol(name), lower, upper)

"""
    categorical_parameter(name, levels) -> CategoricalParameter

Convenience constructor for [`CategoricalParameter`](@ref).
"""
categorical_parameter(name::Symbol, levels::AbstractVector) =
    CategoricalParameter(Symbol(name), levels)

"""
    derived_parameter(name, f) -> DerivedParameter

Convenience constructor for [`DerivedParameter`](@ref).
"""
derived_parameter(name::Symbol, f::Function) = DerivedParameter(Symbol(name), f)

"""
    is_free(p) -> Bool

Whether the parameter takes a coordinate in the unit cube (free, integer or categorical).
"""
is_free(::FixedParameter) = false
is_free(::FreeParameter) = true
is_free(::IntegerParameter) = true
is_free(::CategoricalParameter) = true
is_free(::DerivedParameter) = false

"""
    is_derived(p) -> Bool

Whether the parameter is computed from the others instead of being searched.
"""
is_derived(p::AbstractParameter) = p isa DerivedParameter
is_derived(::DerivedParameter) = true

"""
    ParameterSpace(ps::AbstractParameter...)

The set of parameters to optimize. At least one parameter must be free.
"""
struct ParameterSpace
    parameters::Vector{AbstractParameter}
    free_indices::Vector{Int}
    derived_indices::Vector{Int}
    function ParameterSpace(ps::AbstractVector{<:AbstractParameter})
        idx = findall(is_free, ps)
        isempty(idx) && throw(ArgumentError("ParameterSpace needs at least one free parameter"))
        names = [p.name for p in ps]
        allunique(names) || throw(ArgumentError("ParameterSpace: parameter names must be unique"))
        new(collect(AbstractParameter, ps), idx, findall(is_derived, ps))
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
        elseif p isa IntegerParameter
            push!(parts, string(p.name, " ∈ ", p.lower, ":", p.upper, " (int)"))
        elseif p isa CategoricalParameter
            push!(parts, string(p.name, " ∈ {", join(p.levels, ", "), "}"))
        elseif p isa DerivedParameter
            push!(parts, string(p.name, " = f(θ) (derived)"))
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

"Lower/upper bounds of the free parameters (categorical ones report `1 … length(levels)`)."
function bounds(space::ParameterSpace)
    fps = free_parameters(space)
    lower = [p isa FreeParameter ? p.lower : p isa IntegerParameter ? p.lower : 1.0 for p in fps]
    upper = [p isa FreeParameter ? p.upper : p isa IntegerParameter ? p.upper : length(p.levels) for p in fps]
    return (Float64.(lower), Float64.(upper))
end

# ── coordinate transforms ───────────────────────────────────────────────────
"The unit-cube coordinate of an integer parameter value."
to_unit(p::IntegerParameter, θ::Real) =
    clamp((θ - p.lower) / (p.upper - p.lower), 0.0, 1.0)

"The unit-cube coordinate of a categorical parameter value (its 1-based index)."
function to_unit(p::CategoricalParameter, θ::Real)
    length(p.levels) == 1 && return 0.5
    return clamp((θ - 1) / (length(p.levels) - 1), 0.0, 1.0)
end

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

from_unit(p::IntegerParameter, u::Real) =
    float(clamp(round(Int, p.lower + clamp(u, 0.0, 1.0) * (p.upper - p.lower)), p.lower, p.upper))

"1-based level index for a categorical parameter."
from_unit(p::CategoricalParameter, u::Real) =
    float(clamp(round(Int, 1 + clamp(u, 0.0, 1.0) * (length(p.levels) - 1)), 1, length(p.levels)))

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
    # derived coordinates: evaluated in declaration order, may use earlier derived values
    for i in space.derived_indices
        p = space.parameters[i]
        value = p.f(θ)
        isfinite(value) || throw(ArgumentError(
            "DerivedParameter($(p.name)) produced a non-finite value; " *
            "check the declaration order of derived parameters"))
        θ[i] = float(value)
    end
    return θ
end

isfree_fixed_value(p::FixedParameter) = p.value
isfree_fixed_value(::AbstractParameter) = NaN      # free / integer / categorical

"""
    validate_theta(space, θ) -> θ

Check that `θ` is a complete, finite, in-bounds parameter vector for `space`: free
coordinates inside their bounds (discrete ones on an allowed value), fixed coordinates
equal to their value, derived coordinates consistent with the free ones. Throws
`ArgumentError` otherwise. Used before a point is recorded, so a caller cannot smuggle an
impossible parameter vector into the observations.
"""
function validate_theta(space::ParameterSpace, θ::AbstractVector)
    length(θ) == length(space.parameters) || throw(ArgumentError(
        "BayesFit: expected $(length(space.parameters)) parameters, got $(length(θ))"))
    all(isfinite, θ) ||
        throw(ArgumentError("BayesFit: the parameter vector contains non-finite values"))
    for i in space.free_indices
        p = space.parameters[i]
        v = θ[i]
        if p isa FreeParameter
            # tolerance proportional to the interval, so a narrow range is not widened by
            # a fixed absolute slack; a log coordinate must be strictly positive
            slack = 1.0e-9 * (p.upper - p.lower)
            (p.lower - slack <= v <= p.upper + slack) || throw(ArgumentError(
                "BayesFit: $(p.name) = $v is outside [$(p.lower), $(p.upper)]"))
            (p.scale !== :log || v > 0) || throw(ArgumentError(
                "BayesFit: log-scaled $(p.name) must be positive, got $v"))
        elseif p isa IntegerParameter
            (p.lower <= v <= p.upper && v == round(v)) ||
                throw(ArgumentError("BayesFit: $(p.name) = $v is not an integer in " *
                                    "$(p.lower):$(p.upper)"))
        elseif p isa CategoricalParameter
            (1 <= v <= length(p.levels) && v == round(v)) ||
                throw(ArgumentError("BayesFit: $(p.name) = $v is not a level index in " *
                                    "1:$(length(p.levels))"))
        end
    end
    for i in eachindex(θ)
        p = space.parameters[i]
        if p isa FixedParameter
            tolerance = 1.0e-9 * max(abs(p.value), 1.0e-300)
            abs(θ[i] - p.value) <= tolerance || throw(ArgumentError(
                "BayesFit: fixed $(p.name) must be $(p.value), got $(θ[i])"))
        end
    end
    isempty(space.derived_indices) && return θ
    expected = from_unit(space, to_unit(space, θ))
    for i in space.derived_indices
        tolerance = 1.0e-6 * max(abs(expected[i]), 1.0e-300)
        abs(θ[i] - expected[i]) <= tolerance || throw(ArgumentError(
            "BayesFit: derived $(space.parameters[i].name) should be $(expected[i]), " *
            "got $(θ[i])"))
    end
    return θ
end
