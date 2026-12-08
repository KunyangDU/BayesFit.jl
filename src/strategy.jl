# ────────────────────────────────────────────────────────────────────────────
# Budget phases and the optimization strategy
# ────────────────────────────────────────────────────────────────────────────

"""
    Phase(acquisition, budget)

One stage of the budget: `budget` evaluations governed by `acquisition`.
Splitting the budget into phases is the portable way to move from exploration to
refinement without changing the model.
"""
struct Phase
    acquisition::AbstractAcquisition
    budget::Int
    function Phase(acquisition::AbstractAcquisition, budget::Integer)
        budget >= 0 || throw(ArgumentError("Phase: budget must be >= 0"))
        new(acquisition, Int(budget))
    end
end

Base.show(io::IO, p::Phase) = print(io, "Phase(", p.acquisition, ", ", p.budget, ")")

"""
    OptimizationStrategy(surrogate, phases; initial_design = 8, seed = 1,
                         pool_size = 4096, checkpoint = nothing, verbose = true)

How to spend the evaluation budget.

  * `surrogate` — the surrogate model type, e.g. [`KrigingModel`](@ref) or
    [`KrigingModel`](@ref).
  * `phases` — the acquisition schedule (see [`Phase`](@ref)).
  * `initial_design` — number of space-filling points evaluated before the first phase.
  * `pool_size` — number of candidate points scored per iteration.
  * `checkpoint` — optional JLD2 path; the file is replaced atomically after every evaluation.
  * `warm_start` — `(θ, value)` or `(θ, value, constraint_violations)` tuples injected as known observations (see
    [`resume`](@ref)); they count toward the budget.
  * `surrogate_options` — keyword arguments for the surrogate, e.g. `(p = 1.0,)` for
    [`KrigingModel`](@ref).
  * `dedup_tolerance` / `batch_min_distance` — spacing (unit cube) enforced against
    already evaluated points / against the other members of a batch.
  * `max_time` — soft wall-clock limit in seconds; sets `stop_reason = :time`.
  * `on_evaluate` — callback `f(optimizer, observation)` invoked after every evaluation.
  * `keep_outputs` — store the forward-model output of every evaluation in the
    observations (used by [`residuals`](@ref)).
"""
struct OptimizationStrategy{S<:AbstractSurrogateModel}
    surrogate::Type{S}
    phases::Vector{Phase}
    initial_design::Int
    seed::Int
    pool_size::Int
    checkpoint::Union{Nothing,String}
    verbose::Bool
    keep_outputs::Bool
    warm_start::Vector{Tuple}
    surrogate_options::NamedTuple
    dedup_tolerance::Float64
    batch_min_distance::Float64
    max_time::Union{Nothing,Float64}
    on_evaluate::Union{Nothing,Function}
    local_refine::Bool
    local_starts::Int
    function OptimizationStrategy(surrogate::Type{S}, phases::AbstractVector{Phase};
        initial_design::Integer=8, seed::Integer=1, pool_size::Integer=4096,
        checkpoint::Union{Nothing,AbstractString}=nothing, verbose::Bool=true,
        keep_outputs::Bool=false,
        warm_start::AbstractVector=Tuple[],
        surrogate_options::NamedTuple=NamedTuple(),
        dedup_tolerance::Real=1.0e-8,
        batch_min_distance::Real=0.05,
        max_time::Union{Nothing,Real}=nothing,
        on_evaluate::Union{Nothing,Function}=nothing,
        local_refine::Bool=false,
        local_starts::Integer=8) where {S<:AbstractSurrogateModel}
        isempty(phases) && throw(ArgumentError("OptimizationStrategy needs at least one phase"))
        initial_design >= 1 || throw(ArgumentError("initial_design must be >= 1"))
        warm = Tuple[]
        for t in warm_start
            (t isa Tuple && (length(t) == 2 || length(t) == 3) &&
             t[1] isa AbstractVector && t[2] isa Real) ||
                throw(ArgumentError("warm_start entries must be (θ, value) or " *
                                    "(θ, value, constraint_violations) tuples"))
            push!(warm, length(t) == 2 ? (float.(t[1]), float(t[2])) :
                        (float.(t[1]), float(t[2]), collect(Float64, t[3])))
        end
        dedup_tolerance >= 0 || throw(ArgumentError("dedup_tolerance must be >= 0"))
        max_time === nothing || max_time > 0 || throw(ArgumentError("max_time must be > 0"))
        new{S}(surrogate, collect(phases), Int(initial_design), Int(seed), Int(pool_size),
            checkpoint === nothing ? nothing : String(checkpoint), verbose, keep_outputs, warm,
            surrogate_options, float(dedup_tolerance), float(batch_min_distance),
            max_time === nothing ? nothing : float(max_time), on_evaluate,
            local_refine, Int(local_starts))
    end
end

"""
    total_budget(s::OptimizationStrategy) -> Int

`initial_design` plus the budgets of all phases.
"""
total_budget(s::OptimizationStrategy) = s.initial_design + sum(p.budget for p in s.phases)

Base.show(io::IO, s::OptimizationStrategy) =
    print(io, "OptimizationStrategy(", s.surrogate, ", ", length(s.phases),
        " phases, budget ", total_budget(s), ")")
