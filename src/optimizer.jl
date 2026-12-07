# ────────────────────────────────────────────────────────────────────────────
# Optimizer: state, ask/tell, batched driver, convenience entry points
# ────────────────────────────────────────────────────────────────────────────

"""
    Observation

One evaluated point: iteration index, phase (0 for the initial design), unit-cube and
physical coordinates, objective value, status, kept forward output and the violations of
expensive constraints.
"""
struct Observation
    iteration::Int
    phase::Int
    u::Vector{Float64}
    theta::Vector{Float64}
    value::Float64
    status::Symbol
    output::Any
    constraints::Vector{Float64}     # expensive-constraint violations (empty if unused)
end

"Convenience constructor without the constraint vector."
Observation(iteration::Int, phase::Int, u::Vector{Float64}, theta::Vector{Float64},
    value::Float64, status::Symbol, output) =
    Observation(iteration, phase, u, theta, value, status, output, Float64[])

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
        0, Vector{Vector{Float64}}(), 0, Vector{Vector{Float64}}(), time(), :budget)

    # injected history: reuse known evaluations, and record them so that a later
    # resume from the same checkpoint file does not lose them
    for entry in strategy.warm_start
        θ, value = entry[1], entry[2]
        violations = length(entry) == 3 ? collect(Float64, entry[3]) : Float64[]
        observation = Observation(length(opt.observations) + 1, 0,
            to_unit(space, θ), θ, value, :ok, nothing, violations)
        push!(opt.observations, observation)
        path === nothing && continue
        _write_checkpoint_line!(path, observation.iteration, 0, observation.theta,
            observation.value, "warm", 0.0, observation.constraints)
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
    # an empty constraint vector means "unknown" (e.g. resumed from an old checkpoint):
    # such points are not treated as feasible when a known-feasible point exists
    known_feasible = [o for o in successful
                      if !isempty(o.constraints) && all(o.constraints .<= 0)]
    pool = isempty(known_feasible) ? successful : known_feasible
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
            # a one-point Latin hypercube is always the centre of the cube, so refilling
            # with a single point would propose the same fallback point over and over
            remaining = max(opt.strategy.initial_design - length(opt.observations), 2)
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
    _score_pool(predicted, dmin, acquisition, fmin, sigma_ref, dmin_ref, weights) -> Vector

Acquisition value for every pool candidate, times its feasibility weight.
"""
function _score_pool(predicted::Vector{Tuple{Float64,Float64}}, dmin::Vector{Float64},
    acquisition::AbstractAcquisition, fmin::Float64, sigma_ref::Float64,
    dmin_ref::Float64, weights::Vector{Float64})
    scores = Vector{Float64}(undef, length(predicted))
    for j in eachindex(predicted)
        μ, σ = predicted[j]
        scores[j] = score(acquisition, μ, σ, PoolContext(fmin, sigma_ref, dmin[j], dmin_ref)) *
                    weights[j]
    end
    return scores
end

"""
    _propose_one!(opt, acquisition, X, y, proposed) -> u

One model-based proposal. `X, y` is the surrogate training set (which may already contain
the virtual values of points proposed earlier in the same batch); `proposed` are those
batch points.
"""
function _propose_one!(opt::BayesOptimizer, acquisition::AbstractAcquisition,
    X::Vector{Vector{Float64}}, y::Vector{Float64}, proposed::Vector{Vector{Float64}},
    constraint_models=nothing)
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

    # integer/categorical coordinates decode many unit-cube points to the same θ:
    # skip candidates whose decoded parameters are already evaluated or proposed
    known = Set(Tuple(round.(o.theta; digits=9)) for o in opt.observations)
    for u in proposed
        push!(known, Tuple(round.(from_unit(opt.space, u); digits=9)))
    end
    filter!(u -> !(Tuple(round.(from_unit(opt.space, u); digits=9)) in known), feasible_pool)
    isempty(feasible_pool) && return nothing

    predicted = [predict(surrogate, u) for u in feasible_pool]
    dmin = [minimum(sqrt(sum(abs2, u .- x)) for x in evaluated) for u in feasible_pool]
    # reference scales for the exploration-ratio acquisition: a single candidate makes
    # the pool median degenerate, so fall back to that candidate's own value
    sigma_ref = length(predicted) == 1 ? predicted[1][2] : median(p[2] for p in predicted)
    dmin_ref = length(dmin) == 1 ? dmin[1] : median(dmin)

    # with expensive constraints the incumbent must be a *feasible* observation,
    # otherwise EI keeps chasing an infeasible point that the constraints forbid
    fmin_eff = fmin
    if constraint_models !== nothing
        feasible_values = [o.value for o in opt.observations
                           if o.status === :ok && !isempty(o.constraints) &&
                              all(o.constraints .<= 0)]
        isempty(feasible_values) || (fmin_eff = minimum(feasible_values))
    end
    weights = [_feasibility_probability(constraint_models, u) for u in feasible_pool]
    scores = _score_pool(predicted, dmin, acquisition, fmin_eff, sigma_ref, dmin_ref,
        weights)
    if constraint_models !== nothing && maximum(scores) <= 0.0
        # everything looks infeasible: fall back to the unconstrained ranking
        scores = _score_pool(predicted, dmin, acquisition, fmin, sigma_ref, dmin_ref,
            ones(length(feasible_pool)))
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
    _design_point_unique!(opt, seen) -> Union{Nothing, Vector{Float64}}

Next initial-design point whose decoded parameters are not in `seen`; `nothing` when the
space is exhausted (relevant for discrete spaces, where many unit-cube points decode onto
the same θ).
"""
function _design_point_unique!(opt::BayesOptimizer, seen::Set; attempts::Int=10_000)
    for _ in 1:attempts
        u, θ = _next_design_point!(opt)
        Tuple(round.(θ; digits=9)) in seen && continue
        return u
    end
    return nothing
end

"""
    _unique_random_point!(opt, seen) -> Union{Nothing, Vector{Float64}}

Uniformly random unit-cube point whose decoded parameters are feasible and not in
`seen`. Used when the design phase is over but too few successful evaluations exist to
fit a surrogate (a Latin hypercube of one point would always be the cube centre).
"""
function _unique_random_point!(opt::BayesOptimizer, seen::Set; attempts::Int=10_000)
    d = dimension(opt.space)
    for _ in 1:attempts
        u = rand(opt.rng, d)
        θ = from_unit(opt.space, u)
        if !is_feasible(opt.objective, θ)
            opt.nrejected += 1
            continue
        end
        Tuple(round.(θ; digits=9)) in seen && continue
        return u
    end
    return nothing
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
    # the constraint surrogates only see real evaluations, which do not change inside a
    # batch, so fit them once instead of once per proposal
    constraint_models = _constraint_surrogates(opt)
    seen = Set(Tuple(round.(o.theta; digits=9)) for o in opt.observations)
    for k in 1:n
        position = base + k
        if _phase_index(opt, position) == 0
            u = _design_point_unique!(opt, seen)
            u === nothing && break
            push!(us, u)
            push!(seen, Tuple(round.(from_unit(opt.space, u); digits=9)))
            continue
        end
        X, y = _training_data(opt)
        if length(y) < 2                      # a surrogate needs at least two points
            u = _unique_random_point!(opt, seen)
            u === nothing && break
            push!(us, u)
            push!(seen, Tuple(round.(from_unit(opt.space, u); digits=9)))
            continue
        end
        acquisition = opt.strategy.phases[_phase_index(opt, position)].acquisition
        Xfit = vcat(X, us)
        yfit = vcat(y, fill(minimum(y), length(us)))      # constant liar
        u = _propose_one!(opt, acquisition, Xfit, yfit, us, constraint_models)
        u === nothing && break                # search space exhausted
        push!(us, u)
    end
    return us
end

function _ask!(opt::BayesOptimizer, n::Int)
    us = _propose_batch!(opt, n)
    isempty(us) && return Vector{Vector{Float64}}[]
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
    points = ask!(opt, 1)
    isempty(points) && error("BayesFit: no candidate point left; the discrete search " *
                             "space is exhausted (every point has been evaluated)")
    return points[1]
end

"""
    ask!(optimizer, n) -> Vector{Vector{Float64}}

Propose up to `n` points. Fewer are returned when the remaining budget or the discrete
search space runs out; an empty vector means nothing is left to propose.
"""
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
        # an asynchronous worker may return a point that was never proposed (or return
        # out of order): only consume a pending proposal when the *decoded* parameters
        # match. Comparing unit-cube coordinates would fail for integer/categorical
        # coordinates, whose decode rounds several unit values onto the same θ.
        decoded = [from_unit(opt.space, p) for p in opt.pending]
        distances = [sqrt(sum(abs2, q .- θ)) for q in decoded]
        i = argmin(distances)
        if distances[i] <= 1.0e-9 * max(1.0, maximum(abs, θ))
            u = opt.pending[i]
            deleteat!(opt.pending, i)
        else
            u = uθ
        end
    end
    elapsed = time() - opt.started_at
    observation = Observation(length(opt.observations) + 1, current_phase(opt), copy(u),
        float.(θ), result.value, result.status,
        opt.strategy.keep_outputs ? result.output : nothing,
        collect(Float64, result.constraints))
    push!(opt.observations, observation)

    if opt.strategy.checkpoint !== nothing
        _write_checkpoint_line!(opt.strategy.checkpoint, observation.iteration,
            observation.phase, observation.theta, observation.value, string(observation.status),
            elapsed, observation.constraints)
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
        points = ask!(opt, 1)
        if isempty(points)
            opt.stop_reason = :exhausted
            break
        end
        θ = points[1]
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
        if isempty(pts)
            opt.stop_reason = :exhausted
            break
        end
        wave += 1
        values = try
            evaluator(pts)
        catch
            # the batch never produced results: release the proposals so the budget is
            # not silently consumed by points that will never be told
            for p in pts
                i = findfirst(==(p), opt.pending)
                i === nothing || deleteat!(opt.pending, i)
            end
            rethrow()
        end
        length(values) == length(pts) || throw(DimensionMismatch(
            "run_batched!: evaluator returned $(length(values)) values for $(length(pts)) points"))
        for v in values
            v isa EvaluationResult || v isa Tuple || v isa Real ||
                throw(ArgumentError("run_batched!: evaluator must return Real, (value, constraints) tuples or EvaluationResult, got $(typeof(v))"))
        end
        for (θ, v) in zip(pts, values)
            observation = if v isa EvaluationResult
                tell!(opt, θ, v)
            elseif v isa Tuple
                tell!(opt, θ, float(v[1]); constraints=collect(Float64, v[2]))
            else
                tell!(opt, θ, float(v))
            end
            opt.strategy.on_evaluate === nothing ||
                opt.strategy.on_evaluate(opt, observation)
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
