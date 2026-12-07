# ────────────────────────────────────────────────────────────────────────────
# Optimization strategy and the Bayesian optimizer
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
    [`GaussianProcessModel`](@ref).
  * `phases` — the acquisition schedule (see [`Phase`](@ref)).
  * `initial_design` — number of space-filling points evaluated before the first phase.
  * `pool_size` — number of candidate points scored per iteration.
  * `checkpoint` — optional CSV path; one line is appended after every evaluation.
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
    warm_start::Vector{Tuple{Vector{Float64},Float64}}
    surrogate_options::NamedTuple
    dedup_tolerance::Float64
    max_time::Union{Nothing,Float64}
    on_evaluate::Union{Nothing,Function}
    function OptimizationStrategy(surrogate::Type{S}, phases::AbstractVector{Phase};
        initial_design::Integer=8, seed::Integer=1, pool_size::Integer=4096,
        checkpoint::Union{Nothing,AbstractString}=nothing, verbose::Bool=true,
        keep_outputs::Bool=false,
        warm_start::AbstractVector=Tuple{Vector{Float64},Float64}[],
        surrogate_options::NamedTuple=NamedTuple(),
        dedup_tolerance::Real=1.0e-8,
        max_time::Union{Nothing,Real}=nothing,
        on_evaluate::Union{Nothing,Function}=nothing) where {S<:AbstractSurrogateModel}
        isempty(phases) && throw(ArgumentError("OptimizationStrategy needs at least one phase"))
        initial_design >= 1 || throw(ArgumentError("initial_design must be >= 1"))
        warm = Tuple{Vector{Float64},Float64}[]
        for t in warm_start
            (t isa Tuple && length(t) == 2 && t[1] isa AbstractVector && t[2] isa Real) ||
                throw(ArgumentError("warm_start entries must be (θ::AbstractVector, value::Real) tuples"))
            push!(warm, (float.(t[1]), float(t[2])))
        end
        dedup_tolerance >= 0 || throw(ArgumentError("dedup_tolerance must be >= 0"))
        max_time === nothing || max_time > 0 || throw(ArgumentError("max_time must be > 0"))
        new{S}(surrogate, collect(phases), Int(initial_design), Int(seed), Int(pool_size),
            checkpoint === nothing ? nothing : String(checkpoint), verbose, keep_outputs, warm,
            surrogate_options, float(dedup_tolerance),
            max_time === nothing ? nothing : float(max_time), on_evaluate)
    end
end

total_budget(s::OptimizationStrategy) = s.initial_design + sum(p.budget for p in s.phases)

Base.show(io::IO, s::OptimizationStrategy) =
    print(io, "OptimizationStrategy(", s.surrogate, ", ", length(s.phases),
        " phases, budget ", total_budget(s), ")")

"""
    Observation

One evaluated point: iteration index, phase (0 for the initial design), unit-cube and
physical coordinates, objective value, status and wall-clock time.
"""
struct Observation
    iteration::Int
    phase::Int
    u::Vector{Float64}
    theta::Vector{Float64}
    value::Float64
    status::Symbol
    seconds::Float64
    output::Any
end

Base.show(io::IO, o::Observation) =
    print(io, "Observation(#", o.iteration, ", ", o.status, ", value=", o.value, ")")

# ────────────────────────────────────────────────────────────────────────────
"""
    BayesOptimizer(space, objective, strategy; rng = nothing)

The optimizer object. It owns the state (observations, surrogate inputs, counters) and is
driven either incrementally through [`ask!`](@ref)/[`tell!`](@ref) or in one go through
[`run!`](@ref).
"""
mutable struct BayesOptimizer{S<:AbstractSurrogateModel}
    space::ParameterSpace
    objective::AbstractObjective
    strategy::OptimizationStrategy{S}
    rng::Random.AbstractRNG
    observations::Vector{Observation}
    cache::Dict{Tuple,Float64}
    nrejected::Int
    design_pool::Vector{Vector{Float64}}
    design_attempts::Int
    pending_u::Union{Nothing,Vector{Float64}}
    started_at::Float64
    stop_reason::Symbol
end

function BayesOptimizer(space::ParameterSpace, objective::AbstractObjective,
    strategy::OptimizationStrategy{S}; rng::Union{Nothing,Random.AbstractRNG}=nothing) where {S}
    rng === nothing && (rng = Random.MersenneTwister(strategy.seed))

    path = strategy.checkpoint
    if path !== nothing && !isfile(path)
        open(path, "w") do io
            println(io, _checkpoint_header(space))
        end
    end

    opt = BayesOptimizer{S}(space, objective, strategy, rng, Observation[],
        Dict{Tuple,Float64}(), 0, Vector{Vector{Float64}}(), 0, nothing, time(), :budget)

    # injected history: reuse known evaluations, and record them so that a later
    # resume from the same checkpoint file does not lose them
    for (θ, value) in strategy.warm_start
        observation = Observation(length(opt.observations) + 1, 0,
            to_unit(space, θ), θ, value, :ok, 0.0, nothing)
        push!(opt.observations, observation)
        path === nothing && continue
        _write_checkpoint_line!(path, observation.iteration, 0, observation.theta,
            observation.value, "warm", 0.0)
    end
    return opt
end

Base.show(io::IO, opt::BayesOptimizer) = print(io, "BayesOptimizer(", opt.strategy,
    ", ", length(opt.observations), "/", total_budget(opt.strategy), " evaluations)")

observations(opt::BayesOptimizer) = opt.observations

"The best successful observation so far (or `nothing`)."
function best(opt::BayesOptimizer)
    best_obs = nothing
    for o in opt.observations
        o.status === :ok || continue
        if best_obs === nothing || o.value < best_obs.value
            best_obs = o
        end
    end
    return best_obs
end

"The phase index the next evaluation belongs to (0 during the initial design)."
function current_phase(opt::BayesOptimizer)
    n = length(opt.observations)
    n < opt.strategy.initial_design && return 0
    position = n - opt.strategy.initial_design + 1
    cumulative = 0
    for (k, phase) in enumerate(opt.strategy.phases)
        cumulative += phase.budget
        position <= cumulative && return k
    end
    return length(opt.strategy.phases)
end

# ── initial design ─────────────────────────────────────────────────────────
function _next_design_point!(opt::BayesOptimizer)
    d = dimension(opt.space)
    while true
        if isempty(opt.design_pool)
            remaining = max(opt.strategy.initial_design - length(opt.observations), 1)
            opt.design_pool = latin_hypercube(opt.rng, d, remaining)
        end
        u = pop!(opt.design_pool)
        θ = from_unit(opt.space, u)
        is_feasible(opt.objective, θ) && return u, θ
        opt.nrejected += 1
        opt.design_attempts += 1
        opt.design_attempts > 100_000 &&
            error("BayesFit: the feasible region is too small for rejection sampling; " *
                  "reparameterize the constraint instead of filtering it")
    end
end

# ── model-based proposal ───────────────────────────────────────────────────
"""
    _dedup(pool, evaluated, tolerance)

Drop candidates closer than `tolerance` (Euclidean, unit cube) to an already evaluated
point. Falls back to the full pool if that would leave fewer than 8 candidates, so a
tight tolerance can never starve the search.
"""
function _dedup(pool::Vector{Vector{Float64}}, evaluated::Vector{Vector{Float64}},
    tolerance::Float64)
    (tolerance <= 0 || isempty(evaluated)) && return pool
    filtered = [u for u in pool if minimum(sqrt(sum(abs2, u .- x)) for x in evaluated) > tolerance]
    return length(filtered) >= 8 ? filtered : pool
end

function _model_proposal!(opt::BayesOptimizer, phase::Phase)
    X = [o.u for o in opt.observations if o.status === :ok]
    y = [o.value for o in opt.observations if o.status === :ok]
    isempty(X) && return _next_design_point!(opt)

    surrogate = fit_surrogate(opt.strategy.surrogate, X, y; rng=opt.rng,
        opt.strategy.surrogate_options...)
    fmin = minimum(y)
    incumbent = X[argmin(y)]

    feasible_pool = Vector{Vector{Float64}}()
    attempts = 0
    while length(feasible_pool) < 32 && attempts < 20
        pool = candidate_pool(opt.rng, dimension(opt.space), opt.strategy.pool_size, incumbent)
        for u in pool
            if is_feasible(opt.objective, from_unit(opt.space, u))
                push!(feasible_pool, u)
            else
                opt.nrejected += 1
            end
        end
        attempts += 1
    end
    isempty(feasible_pool) &&
        error("BayesFit: no feasible candidate found; the feasible region is too small, " *
              "reparameterize the constraint instead of filtering it")

    feasible_pool = _dedup(feasible_pool, X, opt.strategy.dedup_tolerance)

    predicted = [predict(surrogate, u) for u in feasible_pool]
    sigmas = [p[2] for p in predicted]
    dmin = [minimum(sqrt(sum(abs2, u .- x)) for x in X) for u in feasible_pool]
    sigma_ref = median(sigmas)
    dmin_ref = median(dmin)

    best_score = -Inf
    best_u = feasible_pool[1]
    for (j, u) in enumerate(feasible_pool)
        μ, σ = predicted[j]
        ctx = PoolContext(fmin, length(feasible_pool) == 1 ? σ : sigma_ref, dmin[j],
            length(feasible_pool) == 1 ? dmin[j] : dmin_ref)
        s = score(phase.acquisition, μ, σ, ctx)
        if s > best_score
            best_score = s
            best_u = u
        end
    end
    return best_u, from_unit(opt.space, best_u)
end

"""
    ask!(optimizer) -> Vector{Float64}

Propose the next physical parameter vector to evaluate.
"""
function ask!(opt::BayesOptimizer)
    length(opt.observations) >= total_budget(opt.strategy) &&
        error("BayesFit: budget exhausted")
    phase_index = current_phase(opt)
    u, θ = phase_index == 0 ? _next_design_point!(opt) :
           _model_proposal!(opt, opt.strategy.phases[phase_index])
    opt.pending_u = u
    return θ
end

"""
    tell!(optimizer, θ, result::EvaluationResult)

Record the outcome of evaluating `θ`.
"""
function tell!(opt::BayesOptimizer, θ::AbstractVector{<:Real}, result::EvaluationResult)
    u = opt.pending_u === nothing ? to_unit(opt.space, θ) : opt.pending_u
    elapsed = time() - opt.started_at
    observation = Observation(length(opt.observations) + 1, current_phase(opt), copy(u),
        float.(θ), result.value, result.status, 0.0,
        opt.strategy.keep_outputs ? result.output : nothing)
    push!(opt.observations, observation)
    result.status === :ok && (opt.cache[Tuple(round.(Int, u .* 1.0e6))] = result.value)
    opt.pending_u = nothing

    if opt.strategy.checkpoint !== nothing
        _write_checkpoint_line!(opt.strategy.checkpoint, observation.iteration,
            observation.phase, observation.theta, observation.value, string(observation.status),
            elapsed)
    end
    if opt.strategy.verbose
        @printf("  [%3d] phase %d  value = %.6g  %s\n", observation.iteration,
            observation.phase, observation.value, observation.status)
        flush(stdout)
    end
    return observation
end

"""
    run!(optimizer) -> OptimizationResult

Drive the optimizer until the budget is exhausted and return the result.
"""
function run!(opt::BayesOptimizer)
    opt.started_at = time()
    opt.stop_reason = :budget
    total = total_budget(opt.strategy)
    while length(opt.observations) < total
        θ = ask!(opt)
        observation = tell!(opt, θ, evaluate(opt.objective, θ))
        opt.strategy.on_evaluate === nothing ||
            opt.strategy.on_evaluate(opt, observation)
        if opt.strategy.max_time !== nothing && time() - opt.started_at >= opt.strategy.max_time
            opt.stop_reason = :time
            break
        end
    end
    return result(opt)
end

"""
    optimize(space, objective, strategy) -> OptimizationResult

Convenience constructor: build a [`BayesOptimizer`](@ref) and [`run!`](@ref) it.
"""
function optimize(space::ParameterSpace, objective::AbstractObjective,
    strategy::OptimizationStrategy; rng::Union{Nothing,Random.AbstractRNG}=nothing)
    opt = BayesOptimizer(space, objective, strategy; rng=rng)
    return run!(opt)
end

"""
    fit(space, forward, responses; loss_function = QuadraticLoss(:log10), kwargs...)

Convenience constructor for a model-matching problem: build a [`ResponseObjective`](@ref)
from a forward model and reference responses, then optimize it.

Keyword arguments are forwarded to [`ResponseObjective`](@ref) (`feasible`, `validity`,
`interpolation`, `failure_value`); `strategy` selects the budget schedule.
"""
function fit(space::ParameterSpace, forward::Function,
    responses::AbstractVector{<:AbstractResponse};
    loss_function::AbstractLoss=QuadraticLoss(:log10),
    strategy::OptimizationStrategy=OptimizationStrategy(KrigingModel,
        [Phase(ExpectedImprovementPlus(0.5), 4), Phase(ExpectedImprovementPlus(0.1), 4),
            Phase(ExpectedImprovement(0.0), 4)];
        initial_design=8),
    kwargs...)
    objective = ResponseObjective(forward, responses, loss_function; kwargs...)
    return optimize(space, objective, strategy)
end
