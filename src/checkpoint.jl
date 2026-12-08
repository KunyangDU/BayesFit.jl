# ────────────────────────────────────────────────────────────────────────────
# Checkpoints: a JLD2 snapshot of the evaluation records, rewritten atomically
# ────────────────────────────────────────────────────────────────────────────

"The layout version of the checkpoint payload (bump when the record layout changes)."
const CHECKPOINT_FORMAT_VERSION = 1

"""
    Checkpoint

The parsed content of a checkpoint written by [`BayesOptimizer`](@ref).

Each record is one evaluation: `iteration` (ordinal, shown to the user), `obs_id` (stable
identity; a correction reuses the id of the observation it updates), the parameters, the
objective value, the status, the wall-clock offset, and the violations of the expensive
constraints.
"""
struct Checkpoint
    names::Vector{String}
    iteration::Vector{Int}
    phase::Vector{Int}
    theta::Vector{Vector{Float64}}
    value::Vector{Float64}
    status::Vector{String}
    constraints::Vector{Vector{Float64}}
    obs_id::Vector{Int}
end

Base.length(c::Checkpoint) = length(c.value)
Base.show(io::IO, c::Checkpoint) =
    print(io, "Checkpoint(", length(c), " rows, ", join(c.names, ", "), ")")

"""
    _load_single_object(path)

Read the single object stored by `JLD2.save_object`. Uses `IOStream` instead of `JLD2`'s
default memory map, which warns on filesystems that cannot map a file (and on files that
were just renamed into place).
"""
function _load_single_object(path::AbstractString)
    return JLD2.jldopen(path, "r"; iotype = IOStream) do file
        all_keys = keys(file)
        length(all_keys) == 1 || throw(ArgumentError(
            "BayesFit: $path must contain exactly one stored object"))
        file[all_keys[1]]
    end
end

"Read the payload of a checkpoint file, or explain why it cannot be used."
function _load_checkpoint_payload(path::AbstractString)
    isfile(path) || throw(ArgumentError("BayesFit: checkpoint file $path does not exist"))
    payload = try
        _load_single_object(path)
    catch err
        throw(ArgumentError("BayesFit: $path is not a readable checkpoint ($err)"))
    end
    (payload isa NamedTuple && haskey(payload, :format_version) &&
     haskey(payload, :names) && haskey(payload, :records)) || throw(ArgumentError(
        "BayesFit: $path does not look like a BayesFit checkpoint"))
    payload.format_version == CHECKPOINT_FORMAT_VERSION || throw(ArgumentError(
        "BayesFit: $path has checkpoint format $(payload.format_version), this version " *
        "writes format $CHECKPOINT_FORMAT_VERSION; re-run the optimization or read the " *
        "history with the version that wrote it"))
    return payload
end

"Parameter names recorded in a checkpoint file."
checkpoint_names(path::AbstractString) = String.(_load_checkpoint_payload(path).names)

"""
    read_checkpoint(path) -> Checkpoint

Parse a checkpoint file. Records are returned in the order they were written.
"""
function read_checkpoint(path::AbstractString)
    payload = _load_checkpoint_payload(path)
    records = payload.records
    return Checkpoint(String.(payload.names),
        Int[r.iteration for r in records],
        Int[r.phase for r in records],
        Vector{Float64}[collect(Float64, r.theta) for r in records],
        Float64[r.value for r in records],
        String[r.status for r in records],
        Vector{Float64}[collect(Float64, r.constraints) for r in records],
        Int[r.obs_id for r in records])
end

"""
    resume(path; names = nothing, statuses = ("ok", "warm"), with_constraints = true)

Read a checkpoint and return the `(θ, value)` or `(θ, value, constraint_violations)` rows
suitable for the `warm_start` keyword of [`OptimizationStrategy`](@ref), so that a run
continues from where it stopped without re-evaluating anything.

A record may have several entries (a repeated delivery, a correction, or an earlier
success that was later marked invalid). Entries are grouped by their stable `obs_id` and
the **last** one wins, so a correction replaces the original value and a later `:invalid`
mark hides the point. `statuses` then selects which final states count as history.
"""
function resume(path::AbstractString; names::Union{Nothing,Vector{Symbol}}=nothing,
    statuses::Tuple{Vararg{String}}=("ok", "warm"), with_constraints::Bool=true)
    checkpoint = read_checkpoint(path)
    if names !== nothing
        expected = String.(string.(names))
        checkpoint.names == expected || throw(ArgumentError(
            "BayesFit: checkpoint columns $(checkpoint.names) do not match the search space $(expected)"))
    end
    latest = Dict{Int,Int}()
    for i in eachindex(checkpoint.value)
        latest[checkpoint.obs_id[i]] = i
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

# ── internal writer ────────────────────────────────────────────────────────
"One checkpoint record from an observation."
_checkpoint_record(o::Observation, elapsed::Real) =
    (iteration = o.iteration, phase = o.phase, obs_id = o.obs_id, theta = o.theta,
        value = o.value, status = String(o.status), elapsed = float(elapsed),
        constraints = o.constraints)

"""
    _commit_checkpoint!(opt, records)

Append `records` to the optimizer's checkpoint. The whole payload (existing records plus
the new ones) is written to a sibling file and renamed over the checkpoint, so a failed or
interrupted write leaves the previous file intact.
"""
function _commit_checkpoint!(opt::BayesOptimizer, records::Vector)
    path = opt.strategy.checkpoint
    path === nothing && return nothing
    existing = isfile(path) ? _load_checkpoint_payload(path).records : Any[]
    payload = (format_version = CHECKPOINT_FORMAT_VERSION,
        names = String.(string.(parameter_names(opt.space))),
        records = Any[existing..., records...])
    tmp = tempname(dirname(abspath(path)); cleanup=false)
    JLD2.save_object(tmp, payload)
    try
        Base.Filesystem.rename(tmp, path)
    catch err
        rm(tmp; force=true)
        throw(ErrorException("BayesFit: could not commit the checkpoint $path ($err); " *
                             "the previous file is unchanged"))
    end
    return nothing
end
