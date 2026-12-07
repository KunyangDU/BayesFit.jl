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
    obs_id::Vector{Int}          # stable record id (third-generation files only)
    has_ids::Bool                # false for files written before the id column
end

"""
    _layout(header) -> (has_constraints, has_ids, last_parameter_column)

Recognise the three checkpoint generations: parameters/status/elapsed only, with a
`constraints` column, and with a trailing `obs_id` column (the stable record id).
"""
function _layout(header::Vector{<:AbstractString})
    length(header) >= 6 || throw(ArgumentError("BayesFit: malformed checkpoint header"))
    has_ids = strip(header[end]) == "obs_id"
    has_constraints = strip(header[end - (has_ids ? 1 : 0)]) == "constraints"
    extras = (has_ids ? 1 : 0) + (has_constraints ? 1 : 0)
    return (has_constraints, has_ids, length(header) - 3 - extras)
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
    _, _, last_param = _layout(header)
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
    has_constraints, has_ids, last_param = _layout(header)
    names = String.(strip.(header[3:last_param]))

    iteration = Int[]
    phase = Int[]
    theta = Vector{Float64}[]
    value = Float64[]
    status = String[]
    constraints = Vector{Float64}[]
    ids = Int[]
    n = length(header)
    n_c = has_constraints ? 1 : 0
    n_i = has_ids ? 1 : 0
    value_col = n - (2 + n_c + n_i)               # 2 = status, elapsed
    status_col = value_col + 1
    constraints_col = has_constraints ? value_col + 3 : 0
    for line in lines[2:end]
        isempty(strip(line)) && continue
        parts = split(line, ',')
        length(parts) == n ||
            throw(ArgumentError("BayesFit: malformed checkpoint row in $path: $(strip(line))"))
        θ = tryparse.(Float64, strip.(parts[3:last_param]))
        v = tryparse(Float64, strip(parts[value_col]))
        (any(isnothing, θ) || v === nothing) && continue
        push!(iteration, something(tryparse(Int, strip(parts[1])), 0))
        push!(phase, something(tryparse(Int, strip(parts[2])), 0))
        push!(theta, Vector{Float64}(θ))
        push!(value, v)
        push!(status, String(strip(parts[status_col])))
        violations = Float64[]
        if has_constraints
            raw = strip(parts[constraints_col])
            isempty(raw) || append!(violations,
                something.(tryparse.(Float64, strip.(split(raw, ';'))), NaN))
        end
        push!(constraints, violations)
        push!(ids, has_ids ? something(tryparse(Int, strip(parts[n])), iteration[end]) :
                            iteration[end])
    end
    if has_ids
        # a file migrated by an older version can carry one id for several different
        # points; merging them on resume would silently drop observations
        seen = Dict{Int,Tuple}()
        first_row = Dict{Int,Int}()
        for i in eachindex(ids)
            key = Tuple(theta[i])
            id = ids[i]
            if haskey(seen, id) && seen[id] != key
                throw(ArgumentError(
                    "BayesFit: checkpoint $path uses obs_id $id for two different points " *
                    "(rows $(first_row[id]) and $(i + 1)); run repair_checkpoint!(path) " *
                    "to reassign the ids"))
            end
            seen[id] = key
            get!(first_row, id, i + 1)
        end
    end
    return Checkpoint(names, iteration, phase, theta, value, status, constraints, ids, has_ids)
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
    # success that was later marked invalid). New files carry a stable record id and are
    # grouped by it; old files have no id (an iteration number may have been reused by a
    # later session), so they are grouped by the exact physical point.
    latest = Dict{Any,Int}()
    for i in eachindex(checkpoint.value)
        key = checkpoint.has_ids ? checkpoint.obs_id[i] : Tuple(checkpoint.theta[i])
        latest[key] = i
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
    repair_checkpoint!(path) -> path

Reassign the stable record ids of a checkpoint whose `obs_id` column maps one id to
several different physical points (files written by v0.10.x). Rows that describe the same
point share an id, so a later correction still wins on resume; the parameters, values and
statuses are left untouched. The file is replaced atomically.
"""
function repair_checkpoint!(path::AbstractString)
    isfile(path) || throw(ArgumentError("BayesFit: checkpoint $path does not exist"))
    lines = readlines(path)
    isempty(lines) && throw(ArgumentError("BayesFit: checkpoint $path is empty"))
    header = split(lines[1], ',')
    has_constraints, has_ids, last_param = _layout(header)
    has_ids || return path                      # nothing to repair

    ids = Dict{Tuple,Int}()
    next_id = 1
    body = String[]
    for line in lines[2:end]
        isempty(strip(line)) && continue
        parts = split(line, ',')
        θ = tryparse.(Float64, strip.(parts[3:last_param]))
        key = any(isnothing, θ) ? (:unparsable, length(body) + 1) : Tuple(θ)
        id = get!(ids, key) do
            v = next_id
            next_id += 1
            v
        end
        push!(body, string(join(parts[1:(end - 1)], ","), ",", id))
    end
    tmp = tempname(dirname(abspath(path)); cleanup=false)
    open(tmp, "w") do io
        println(io, join(String.(header), ","))
        for line in body
            println(io, line)
        end
    end
    try
        Base.Filesystem.rename(tmp, path)
    catch err
        rm(tmp; force=true)
        throw(ErrorException("BayesFit: could not rewrite $path ($err); the original file " *
                             "is unchanged"))
    end
    return path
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
    has_constraints, has_ids, last_param = _layout(header)
    (has_constraints && has_ids) && return nothing      # already current

    # assign a stable id per *exact physical point*: two rows that describe the same point
    # are corrections and share an id, while rows that only reused an iteration number
    # (possible in old files, e.g. after a restart on the same path) stay distinct
    ids = Dict{Tuple,Int}()
    next_id = 1
    body = String[]
    for line in lines[2:end]
        isempty(strip(line)) && continue
        parts = split(line, ',')
        θ = tryparse.(Float64, strip.(parts[3:last_param]))
        key = any(isnothing, θ) ? (:unparsable, length(body) + 1) : Tuple(θ)
        id = get!(ids, key) do
            v = next_id
            next_id += 1
            v
        end
        extra = String[]
        has_constraints || push!(extra, "")
        push!(extra, string(id))
        push!(body, string(line, ",", join(extra, ",")))
    end

    header2 = join(vcat(String.(header),
        has_constraints ? ["obs_id"] : ["constraints", "obs_id"]), ",")
    tmp = tempname(dirname(abspath(path)); cleanup=false)
    open(tmp, "w") do io
        println(io, header2)
        for line in body
            println(io, line)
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
        "elapsed", "constraints", "obs_id"), ",")

"Format one checkpoint row (no trailing newline). Numbers round-trip a Float64."
function _checkpoint_row(iteration::Integer, phase::Integer, θ::AbstractVector,
    value::Real, status::AbstractString, elapsed::Real,
    constraints::AbstractVector{<:Real}, obs_id::Integer=iteration)
    io = IOBuffer()
    print(io, iteration, ",", phase, ",")
    for v in θ
        @printf(io, "%.17g,", v)
    end
    @printf(io, "%.17g,%s,%.3f,", value, status, elapsed)
    print(io, join((@sprintf("%.17g", c) for c in constraints), ";"), ",", obs_id)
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
