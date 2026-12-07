# ────────────────────────────────────────────────────────────────────────────
# Checkpoints: writing, reading and resuming
# ────────────────────────────────────────────────────────────────────────────

"""
    Checkpoint

The parsed content of a checkpoint CSV file written by [`BayesOptimizer`](@ref).
Columns: `iteration, phase, <parameter names...>, value, status, elapsed`.
"""
struct Checkpoint
    names::Vector{String}
    iteration::Vector{Int}
    phase::Vector{Int}
    theta::Vector{Vector{Float64}}
    value::Vector{Float64}
    status::Vector{String}
end

Base.length(c::Checkpoint) = length(c.value)
Base.show(io::IO, c::Checkpoint) =
    print(io, "Checkpoint(", length(c), " rows, ", join(c.names, ", "), ")")

"Parameter names recorded in a checkpoint file header."
function checkpoint_names(path::AbstractString)
    isfile(path) || throw(ArgumentError("BayesFit: checkpoint file $path does not exist"))
    lines = readlines(path)
    isempty(lines) && throw(ArgumentError("BayesFit: checkpoint file $path is empty"))
    header = split(lines[1], ',')
    length(header) >= 6 ||
        throw(ArgumentError("BayesFit: malformed checkpoint header in $path"))
    return String.(strip.(header[3:(end - 3)]))
end

"""
    read_checkpoint(path) -> Checkpoint

Parse a checkpoint file. Blank lines and rows with an unparsable value are skipped.
"""
function read_checkpoint(path::AbstractString)
    isfile(path) || throw(ArgumentError("BayesFit: checkpoint file $path does not exist"))
    lines = readlines(path)
    isempty(lines) && throw(ArgumentError("BayesFit: checkpoint file $path is empty"))
    header = split(lines[1], ',')
    length(header) >= 6 ||
        throw(ArgumentError("BayesFit: malformed checkpoint header in $path"))
    names = String.(strip.(header[3:(end - 3)]))

    iteration = Int[]
    phase = Int[]
    theta = Vector{Float64}[]
    value = Float64[]
    status = String[]
    for line in lines[2:end]
        isempty(strip(line)) && continue
        parts = split(line, ',')
        length(parts) == length(header) ||
            throw(ArgumentError("BayesFit: malformed checkpoint row in $path: $(strip(line))"))
        θ = tryparse.(Float64, strip.(parts[3:(end - 3)]))
        v = tryparse(Float64, strip(parts[end - 2]))
        (any(isnothing, θ) || v === nothing) && continue
        push!(iteration, something(tryparse(Int, strip(parts[1])), 0))
        push!(phase, something(tryparse(Int, strip(parts[2])), 0))
        push!(theta, Vector{Float64}(θ))
        push!(value, v)
        push!(status, String(strip(parts[end - 1])))
    end
    return Checkpoint(names, iteration, phase, theta, value, status)
end

"""
    resume(path; names = nothing, statuses = ("ok", "warm")) -> Vector{Tuple{Vector{Float64}, Float64}}

Read a checkpoint and return the `(θ, value)` pairs suitable for the `warm_start`
keyword of [`OptimizationStrategy`](@ref), so that a run continues from where it
stopped without re-evaluating anything.

Only successful rows are returned by default (`ok` from the optimization loop, `warm`
from injected warm-start points). If `names` is given, the checkpoint columns are
checked against it, which catches the usual mistake of resuming into a different search
space.
"""
function resume(path::AbstractString; names::Union{Nothing,Vector{Symbol}}=nothing,
    statuses::Tuple{Vararg{String}}=("ok", "warm"))
    checkpoint = read_checkpoint(path)
    if names !== nothing
        expected = String.(string.(names))
        checkpoint.names == expected || throw(ArgumentError(
            "BayesFit: checkpoint columns $(checkpoint.names) do not match the search space $(expected)"))
    end
    rows = Tuple{Vector{Float64},Float64}[]
    for i in eachindex(checkpoint.value)
        checkpoint.status[i] in statuses || continue
        push!(rows, (checkpoint.theta[i], checkpoint.value[i]))
    end
    return rows
end

# ── internal writer ────────────────────────────────────────────────────────
_checkpoint_header(space::ParameterSpace) =
    join(vcat("iteration", "phase", string.(parameter_names(space)), "value", "status",
        "elapsed"), ",")

function _write_checkpoint_line!(path::AbstractString, iteration::Int, phase::Int,
    θ::Vector{Float64}, value::Float64, status::AbstractString, elapsed::Float64)
    open(path, "a") do io
        print(io, iteration, ",", phase, ",")
        for v in θ
            @printf(io, "%.10g,", v)
        end
        @printf(io, "%.10g,%s,%.3f\n", value, status, elapsed)
    end
    return nothing
end
