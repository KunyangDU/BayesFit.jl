# ────────────────────────────────────────────────────────────────────────────
# Checkpoints: writing, reading and resuming
# ────────────────────────────────────────────────────────────────────────────

"""
    Checkpoint

The parsed content of a checkpoint CSV file written by [`BayesOptimizer`](@ref).
Columns: `iteration, phase, <parameter names...>, value, status, elapsed[, constraints]`.

`constraints` holds the violations of the expensive constraints (`;`-separated). Files
written before this column existed still parse; their rows report an empty vector, which
means "unknown", not "feasible".
"""
struct Checkpoint
    names::Vector{String}
    iteration::Vector{Int}
    phase::Vector{Int}
    theta::Vector{Vector{Float64}}
    value::Vector{Float64}
    status::Vector{String}
    constraints::Vector{Vector{Float64}}
end

"Column layout of a checkpoint header: (first parameter index, has a constraints column)."
function _layout(header::Vector{<:AbstractString})
    length(header) >= 6 || throw(ArgumentError("BayesFit: malformed checkpoint header"))
    has_constraints = strip(header[end]) == "constraints"
    return (has_constraints, has_constraints ? length(header) - 4 : length(header) - 3)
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
    _, last_param = _layout(header)
    return String.(strip.(header[3:last_param]))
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
    has_constraints, last_param = _layout(header)
    names = String.(strip.(header[3:last_param]))

    iteration = Int[]
    phase = Int[]
    theta = Vector{Float64}[]
    value = Float64[]
    status = String[]
    constraints = Vector{Float64}[]
    n = length(header)
    for line in lines[2:end]
        isempty(strip(line)) && continue
        parts = split(line, ',')
        length(parts) == n ||
            throw(ArgumentError("BayesFit: malformed checkpoint row in $path: $(strip(line))"))
        θ = tryparse.(Float64, strip.(parts[3:last_param]))
        v = tryparse(Float64, strip(parts[n - (has_constraints ? 3 : 2)]))
        (any(isnothing, θ) || v === nothing) && continue
        push!(iteration, something(tryparse(Int, strip(parts[1])), 0))
        push!(phase, something(tryparse(Int, strip(parts[2])), 0))
        push!(theta, Vector{Float64}(θ))
        push!(value, v)
        push!(status, String(strip(parts[n - (has_constraints ? 2 : 1)])))
        violations = Float64[]
        if has_constraints
            raw = strip(parts[n])
            isempty(raw) || append!(violations,
                something.(tryparse.(Float64, strip.(split(raw, ';'))), NaN))
        end
        push!(constraints, violations)
    end
    return Checkpoint(names, iteration, phase, theta, value, status, constraints)
end

"""
    resume(path; names = nothing, statuses = ("ok", "warm"), with_constraints = true)

Read a checkpoint and return the `(θ, value)` pairs suitable for the `warm_start`
keyword of [`OptimizationStrategy`](@ref), so that a run continues from where it
stopped without re-evaluating anything.

Only successful rows are returned by default (`ok` from the optimization loop, `warm`
from injected warm-start points). If `names` is given, the checkpoint columns are
checked against it, which catches the usual mistake of resuming into a different search
space.

Each row is `(θ, value, constraint_violations)` by default; an empty violation vector means
the file predates constraint recording, i.e. **unknown**, and such points are not treated as
feasible by `best`. Pass `with_constraints = false` for the legacy `(θ, value)` form.

```julia
rows = resume(path; names = parameter_names(space), with_constraints = true)
strategy = OptimizationStrategy(...; warm_start = rows)
```
"""
function resume(path::AbstractString; names::Union{Nothing,Vector{Symbol}}=nothing,
    statuses::Tuple{Vararg{String}}=("ok", "warm"), with_constraints::Bool=true)
    checkpoint = read_checkpoint(path)
    if names !== nothing
        expected = String.(string.(names))
        checkpoint.names == expected || throw(ArgumentError(
            "BayesFit: checkpoint columns $(checkpoint.names) do not match the search space $(expected)"))
    end
    # a point may have several rows (a repeated delivery, a correction, or an earlier
    # success that was later marked invalid). The iteration number identifies the
    # observation and is reused by corrections, so keep only the latest row per iteration,
    # then filter by status: a stale success cannot be resurrected by a resume.
    latest = Dict{Int,Int}()
    for i in eachindex(checkpoint.value)
        latest[checkpoint.iteration[i]] = i
    end
    rows = Tuple[]
    for i in sort(collect(values(latest)))
        checkpoint.status[i] in statuses || continue
        push!(rows, with_constraints ?
              (checkpoint.theta[i], checkpoint.value[i], checkpoint.constraints[i]) :
              (checkpoint.theta[i], checkpoint.value[i]))
    end
    return rows
end

"""
    _migrate_checkpoint!(path)

Rewrite a checkpoint written before the `constraints` column in the current format, so
that appending new rows cannot mix column layouts. Existing rows get an empty (unknown)
constraint field.
"""
function _migrate_checkpoint!(path::AbstractString)
    isfile(path) || return nothing
    lines = readlines(path)
    isempty(lines) && return nothing
    header = split(lines[1], ',')
    _layout(header)[1] && return nothing
    body = [line for line in lines[2:end] if !isempty(strip(line))]
    # write a sibling file and rename it over the original: an interrupted migration
    # leaves the checkpoint untouched
    tmp = tempname(dirname(abspath(path)); cleanup=false)
    open(tmp, "w") do io
        println(io, join(vcat(String.(header), "constraints"), ","))
        for line in body
            println(io, line, ",")
        end
    end
    # Base.Filesystem.rename is the OS rename: it replaces the target atomically on POSIX.
    # If it fails, leave the original untouched and report the problem instead of falling
    # back to a delete-then-copy that could lose the checkpoint.
    try
        Base.Filesystem.rename(tmp, path)
    catch err
        rm(tmp; force=true)
        throw(ErrorException("BayesFit: could not replace $path with the migrated " *
                             "checkpoint ($err); the original file is unchanged"))
    end
    return nothing
end

# ── internal writer ────────────────────────────────────────────────────────
_checkpoint_header(space::ParameterSpace) =
    join(vcat("iteration", "phase", string.(parameter_names(space)), "value", "status",
        "elapsed", "constraints"), ",")

"Format one checkpoint row (no trailing newline). Numbers round-trip a Float64."
function _checkpoint_row(iteration::Integer, phase::Integer, θ::AbstractVector,
    value::Real, status::AbstractString, elapsed::Real,
    constraints::AbstractVector{<:Real})
    io = IOBuffer()
    print(io, iteration, ",", phase, ",")
    for v in θ
        @printf(io, "%.17g,", v)
    end
    @printf(io, "%.17g,%s,%.3f,", value, status, elapsed)
    print(io, join((@sprintf("%.17g", c) for c in constraints), ";"))
    return String(take!(io))
end

"""
    _commit_checkpoint!(opt, rows)

Write `rows` to the optimizer's checkpoint as one atomic replacement: the whole file
(header, existing rows, new rows) goes to a sibling temporary file which is then renamed
over the checkpoint. A failed write leaves the previous file untouched, and a crash during
the rename leaves either the old or the new file, never a half-written one.
"""
function _commit_checkpoint!(opt::BayesOptimizer, rows::Vector{String})
    path = opt.strategy.checkpoint
    path === nothing && return nothing
    lines = isfile(path) ? readlines(path) : String[]
    header = isempty(lines) ? _checkpoint_header(opt.space) : lines[1]
    io = IOBuffer()
    println(io, header)
    for line in lines[2:end]
        println(io, line)
    end
    for row in rows
        println(io, row)
    end
    tmp = tempname(dirname(abspath(path)); cleanup=false)
    write(tmp, take!(io))
    try
        Base.Filesystem.rename(tmp, path)
    catch err
        rm(tmp; force=true)
        throw(ErrorException("BayesFit: could not commit the checkpoint $path ($err); " *
                             "the previous file is unchanged"))
    end
    return nothing
end
