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
  * `warm_start` — `(θ, value)` pairs injected as known observations (see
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
    warm_start::Vector{Tuple{Vector{Float64},Float64}}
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
        warm_start::AbstractVector=Tuple{Vector{Float64},Float64}[],
        surrogate_options::NamedTuple=NamedTuple(),
        dedup_tolerance::Real=1.0e-8,
        batch_min_distance::Real=0.05,
        max_time::Union{Nothing,Real}=nothing,
        on_evaluate::Union{Nothing,Function}=nothing,
        local_refine::Bool=false,
        local_starts::Integer=8) where {S<:AbstractSurrogateModel}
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
            surrogate_options, float(dedup_tolerance), float(batch_min_distance),
            max_time === nothing ? nothing : float(max_time), on_evaluate,
            local_refine, Int(local_starts))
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
    constraints::Vector{Float64}     # expensive-constraint violations (empty if unused)
end

"Backwards-compatible constructor without the constraint vector."
Observation(iteration::Int, phase::Int, u::Vector{Float64}, theta::Vector{Float64},
    value::Float64, status::Symbol, seconds::Float64, output) =
    Observation(iteration, phase, u, theta, value, status, seconds, output, Float64[])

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
    pending::Vector{Vector{Float64}}      # proposed but not yet evaluated (unit cube)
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
        Dict{Tuple,Float64}(), 0, Vector{Vector{Float64}}(), 0,
        Vector{Vector{Float64}}(), time(), :budget)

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

"The best successful observation so far (or `nothing`).

When expensive constraints are in use, observations that violate them are not candidates
(unless nothing feasible has been seen yet)."
function best(opt::BayesOptimizer)
    successful = [o for o in opt.observations if o.status === :ok]
    isempty(successful) && return nothing
    feasible = [o for o in successful
                if isempty(o.constraints) || all(o.constraints .<= 0)]
    pool = isempty(feasible) ? successful : feasible
    return pool[argmin([o.value for o in pool])]
end

"Phase index for the `position`-th proposal (1-based overall)."
function _phase_index(opt::BayesOptimizer, position::Int)
    position <= opt.strategy.initial_design && return 0
    within = position - opt.strategy.initial_design        # 1-based inside the phases
    cumulative = 0
    for (k, phase) in enumerate(opt.strategy.phases)
        cumulative += phase.budget
        within <= cumulative && return k
    end
    return length(opt.strategy.phases)
end

"The phase index the next evaluation belongs to (0 during the initial design)."
current_phase(opt::BayesOptimizer) = _phase_index(opt, length(opt.observations) + 1)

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

"Successful observations as (X, y) in the unit cube."
function _training_data(opt::BayesOptimizer)
    X = Vector{Vector{Float64}}()
    y = Float64[]
    for o in opt.observations
        o.status === :ok || continue
        push!(X, o.u); push!(y, o.value)
    end
    return X, y
end

"""
    _propose_one!(opt, acquisition, X, y, proposed) -> u

One model-based proposal. `X, y` is the surrogate training set (which may already contain
the virtual values of points proposed earlier in the same batch); `proposed` are those
batch points.
"""
function _propose_one!(opt::BayesOptimizer, acquisition::AbstractAcquisition,
    X::Vector{Vector{Float64}}, y::Vector{Float64}, proposed::Vector{Vector{Float64}})
    surrogate = fit_surrogate(opt.strategy.surrogate, X, y; rng=opt.rng,
        opt.strategy.surrogate_options...)
    fmin = minimum(y)
    incumbent = X[argmin(y)]
    evaluated = [o.u for o in opt.observations if o.status === :ok]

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

    feasible_pool = _dedup(feasible_pool, evaluated, opt.strategy.dedup_tolerance)
    feasible_pool = _dedup(feasible_pool, proposed, opt.strategy.batch_min_distance)

    predicted = [predict(surrogate, u) for u in feasible_pool]
    sigmas = [p[2] for p in predicted]
    dmin = [minimum(sqrt(sum(abs2, u .- x)) for x in evaluated) for u in feasible_pool]
    sigma_ref = median(sigmas)
    dmin_ref = median(dmin)

    constraint_models = _constraint_surrogates(opt)
    # with expensive constraints the incumbent must be a *feasible* observation,
    # otherwise EI keeps chasing an infeasible point that the constraints forbid
    fmin_eff = fmin
    if constraint_models !== nothing
        feasible_values = [o.value for o in opt.observations
                           if o.status === :ok && !isempty(o.constraints) &&
                              all(o.constraints .<= 0)]
        isempty(feasible_values) || (fmin_eff = minimum(feasible_values))
    end
    scores = Vector{Float64}(undef, length(feasible_pool))
    for (j, u) in enumerate(feasible_pool)
        μ, σ = predicted[j]
        ctx = PoolContext(fmin_eff, length(feasible_pool) == 1 ? σ : sigma_ref, dmin[j],
            length(feasible_pool) == 1 ? dmin[j] : dmin_ref)
        scores[j] = score(acquisition, μ, σ, ctx) *
                    _feasibility_probability(constraint_models, u)
    end
    if constraint_models !== nothing && maximum(scores) <= 0.0
        # everything looks infeasible: fall back to the unconstrained ranking
        for (j, u) in enumerate(feasible_pool)
            μ, σ = predicted[j]
            ctx = PoolContext(fmin, length(feasible_pool) == 1 ? σ : sigma_ref, dmin[j],
                length(feasible_pool) == 1 ? dmin[j] : dmin_ref)
            scores[j] = score(acquisition, μ, σ, ctx)
        end
    end
    order = sortperm(scores; rev=true)
    best_u = feasible_pool[order[1]]
    opt.strategy.local_refine || return best_u

    # local refinement of the acquisition around the best pool candidates: maximize it
    # by minimizing the negative, with a finite penalty where _acquisition_at refuses
    # to propose a point (-Inf)
    best_value = scores[order[1]]
    n_starts = min(opt.strategy.local_starts, length(order))
    for k in 1:n_starts
        u0 = feasible_pool[order[k]]
        neg = x -> begin
            v = _acquisition_at(opt, surrogate, acquisition, x, evaluated, proposed,
                fmin, sigma_ref, dmin_ref, constraint_models)
            return isfinite(v) ? -v : 1.0e12
        end
        u, v = _minimize(neg, copy(u0); tolerance=1.0e-4, max_iterations=200)
        if -v > best_value && all(isfinite, u)
            best_value = -v
            best_u = clamp.(u, 0.0, 1.0)
        end
    end
    return best_u
end

"""
    _constraint_surrogates(opt)

Fit one surrogate per expensive constraint on the observations that carry constraint
values. Returns `nothing` when constraints are unused or too few values are available.
"""
function _constraint_surrogates(opt::BayesOptimizer)
    cs = expensive_constraints(opt.objective)
    isempty(cs) && return nothing
    usable = [o for o in opt.observations
              if o.status === :ok && length(o.constraints) == length(cs)]
    length(usable) >= 3 || return nothing
    X = [o.u for o in usable]
    models = Any[]
    for k in eachindex(cs)
        yc = [o.constraints[k] for o in usable]
        (maximum(yc) - minimum(yc)) < 1.0e-12 && (yc = yc .+ 1.0e-9 .* (1:length(yc)))
        push!(models, fit_surrogate(opt.strategy.surrogate, X, yc; rng=opt.rng,
            opt.strategy.surrogate_options...))
    end
    return models
end

"Posterior probability that all expensive constraints hold at `u`."
function _feasibility_probability(models, u::Vector{Float64})
    models === nothing && return 1.0
    p = 1.0
    for m in models
        μ, σ = predict(m, u)
        p *= normal_cdf(-μ / max(σ, 1.0e-12))
    end
    return clamp(p, 0.0, 1.0)
end

"""
    _acquisition_at(opt, surrogate, acquisition, u, evaluated, proposed, fmin, σref, dref)

Acquisition value at an arbitrary unit-cube point, respecting feasibility and both
spacing rules. Returns `-Inf` for points that must not be proposed.
"""
function _acquisition_at(opt::BayesOptimizer, surrogate, acquisition::AbstractAcquisition,
    u::Vector{Float64}, evaluated::Vector{Vector{Float64}},
    proposed::Vector{Vector{Float64}}, fmin::Float64, σref::Float64, dref::Float64,
    constraint_models=nothing)
    uc = clamp.(u, 0.0, 1.0)
    is_feasible(opt.objective, from_unit(opt.space, uc)) || return -Inf
    tol = opt.strategy.dedup_tolerance
    if tol > 0 && any(x -> sqrt(sum(abs2, uc .- x)) <= tol, evaluated)
        return -Inf
    end
    if any(x -> sqrt(sum(abs2, uc .- x)) <= opt.strategy.batch_min_distance, proposed)
        return -Inf
    end
    μ, σ = predict(surrogate, uc)
    dmin = isempty(evaluated) ? 1.0 :
           minimum(sqrt(sum(abs2, uc .- x)) for x in evaluated)
    return score(acquisition, μ, σ, PoolContext(fmin, σref, dmin, dref)) *
           _feasibility_probability(constraint_models, uc)
end

"""
    _propose_batch!(opt, n) -> Vector{Vector{Float64}}

Propose `n` distinct unit-cube points. Points belonging to the initial-design stage come
from a Latin-hypercube design; later ones greedily maximize the phase acquisition, each
batch member being added to the surrogate with a virtual value (constant liar) and kept
`batch_min_distance` away from the other batch members.
"""
function _propose_batch!(opt::BayesOptimizer, n::Int)
    us = Vector{Vector{Float64}}()
    base = length(opt.observations) + length(opt.pending)
    for k in 1:n
        position = base + k
        if _phase_index(opt, position) == 0
            u, _ = _next_design_point!(opt)
            push!(us, u)
            continue
        end
        X, y = _training_data(opt)
        if isempty(X)
            u, _ = _next_design_point!(opt)
            push!(us, u)
            continue
        end
        acquisition = opt.strategy.phases[_phase_index(opt, position)].acquisition
        Xfit = vcat(X, us)
        yfit = vcat(y, fill(minimum(y), length(us)))      # constant liar
        push!(us, _propose_one!(opt, acquisition, Xfit, yfit, us))
    end
    return us
end

function _ask!(opt::BayesOptimizer, n::Int)
    us = _propose_batch!(opt, n)
    append!(opt.pending, us)
    return [from_unit(opt.space, u) for u in us]
end

"""
    ask!(optimizer) -> Vector{Float64}
    ask!(optimizer, n) -> Vector{Vector{Float64}}

Propose the next physical parameter vector, or `n` of them.

Batch proposals are generated with a constant-liar rule (each new point is added to the
surrogate with the current best value before the next one is scored) and are kept at least
`batch_min_distance` apart in the unit cube, so that a batch explores distinct regions.
Evaluate them in any order and report back with [`tell!`](@ref); [`tell!`](@ref) matches
each result to the waiting proposal.
"""
function ask!(opt::BayesOptimizer)
    return ask!(opt, 1)[1]
end

function ask!(opt::BayesOptimizer, n::Integer)
    n > 0 || throw(ArgumentError("ask!: n must be positive"))
    remaining = total_budget(opt.strategy) - length(opt.observations) - length(opt.pending)
    remaining <= 0 && error("BayesFit: budget exhausted (counting pending proposals)")
    return _ask!(opt, min(Int(n), remaining))
end

"""
    tell!(optimizer, θ, result::EvaluationResult)

Record the outcome of evaluating `θ`.
"""
function tell!(opt::BayesOptimizer, θ::AbstractVector{<:Real}, result::EvaluationResult)
    uθ = to_unit(opt.space, θ)
    if isempty(opt.pending)
        u = uθ
    else
        distances = [sqrt(sum(abs2, p .- uθ)) for p in opt.pending]
        i = argmin(distances)
        u = opt.pending[i]
        deleteat!(opt.pending, i)
    end
    elapsed = time() - opt.started_at
    observation = Observation(length(opt.observations) + 1, current_phase(opt), copy(u),
        float.(θ), result.value, result.status, 0.0,
        opt.strategy.keep_outputs ? result.output : nothing,
        collect(Float64, result.constraints))
    push!(opt.observations, observation)
    result.status === :ok && (opt.cache[Tuple(round.(Int, u .* 1.0e6))] = result.value)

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
    tell!(optimizer, θ, value::Real; status = :ok)

Convenience wrapper for remote/asynchronous workflows where the value comes back as a
plain number (e.g. from a cluster worker) instead of an [`EvaluationResult`](@ref).
"""
tell!(opt::BayesOptimizer, θ::AbstractVector{<:Real}, value::Real;
    status::Symbol=isfinite(value) ? :ok : :invalid,
    constraints::AbstractVector{<:Real}=Float64[]) =
    tell!(opt, θ, EvaluationResult(float(value), status, nothing, collect(Float64, constraints)))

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
    run_batched!(optimizer; batch = 4, evaluator, on_wave = nothing) -> OptimizationResult

Drive the optimizer in batches, for a site where several evaluations can run at the same
time (a cluster allocation, a job array, a pool of workers).

`evaluator(θs::Vector{Vector{Float64}}) -> Vector{Float64}` must evaluate the batch and
return one number per point, in the same order. How that happens — `pmap`, `srun`, a
handful of subprocesses, a job-array submission plus a poll — is entirely up to the
caller, which keeps the scheduler out of the library.

`on_wave(optimizer, wave, θs, values)` is an optional callback after each batch.
Failed evaluations should come back as `NaN` (recorded as invalid) or throw from inside
the evaluator if the whole batch failed.
"""
function run_batched!(opt::BayesOptimizer; batch::Integer=4, evaluator::Function,
    on_wave::Union{Nothing,Function}=nothing)
    batch > 0 || throw(ArgumentError("run_batched!: batch must be positive"))
    opt.started_at = time()
    opt.stop_reason = :budget
    total = total_budget(opt.strategy)
    wave = 0
    while length(opt.observations) + length(opt.pending) < total
        pts = ask!(opt, min(batch, total - length(opt.observations) - length(opt.pending)))
        isempty(pts) && break
        wave += 1
        values = evaluator(pts)
        length(values) == length(pts) || throw(DimensionMismatch(
            "run_batched!: evaluator returned $(length(values)) values for $(length(pts)) points"))
        for (θ, v) in zip(pts, values)
            if v isa Tuple
                tell!(opt, θ, float(v[1]); constraints=collect(Float64, v[2]))
            else
                tell!(opt, θ, float(v))
            end
        end
        on_wave === nothing || on_wave(opt, wave, pts, values)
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
