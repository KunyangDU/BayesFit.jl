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
    obs_id::Int                    # stable record id (may differ from iteration)
    u::Vector{Float64}
    theta::Vector{Float64}
    value::Float64
    status::Symbol
    output::Any
    constraints::Vector{Float64}     # expensive-constraint violations (empty if unused)
end

"Convenience constructor without the constraint vector."
Observation(iteration::Int, phase::Int, obs_id::Int, u::Vector{Float64},
    theta::Vector{Float64}, value::Float64, status::Symbol, output) =
    Observation(iteration, phase, obs_id, u, theta, value, status, output, Float64[])

Base.show(io::IO, o::Observation) =
    print(io, "Observation(#", o.iteration, ", id=", o.obs_id, ", ", o.status,
        ", value=", o.value, ")")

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
    # proposed but not yet evaluated: (unit-cube point, physical parameters handed to the
    # caller, phase that was used to choose it); the vectors are independent copies
    pending::Vector{Tuple{Vector{Float64},Vector{Float64},Int}}
    next_iteration::Int
    next_id::Int
    # evaluated-but-not-yet-committed wave: a failed write keeps it (with its proposals,
    # points and raw values) so a retry re-writes the checkpoint without re-evaluating and
    # still fires the notifications
    uncommitted::Any
    wave::Int
    started_at::Float64
    stop_reason::Symbol
end

function BayesOptimizer(space::ParameterSpace, objective::AbstractObjective,
    strategy::OptimizationStrategy{S}; rng::Union{Nothing,Random.AbstractRNG}=nothing) where {S}
    rng === nothing && (rng = Random.MersenneTwister(strategy.seed))

    # validate and merge the injected history *first*: a rejected entry must not leave a
    # migrated or partially appended checkpoint behind
    n_constraints = length(expensive_constraints(objective))
    history = Dict{Any,Tuple{Vector{Float64},Float64,Vector{Float64}}}()
    order = Any[]
    for entry in strategy.warm_start
        θ, value = entry[1], entry[2]
        validate_theta(space, θ)
        isfinite(value) || throw(ArgumentError(
            "BayesFit: warm_start value for $(θ) is not finite"))
        raw = length(entry) == 3 ? collect(Float64, entry[3]) : Float64[]
        violations = (length(raw) == n_constraints && all(isfinite, raw)) ? raw : Float64[]
        key = _search_key(space, to_unit(space, θ))
        key in order || push!(order, key)
        history[key] = (θ, value, violations)      # a repeated point keeps the latest row
    end

    path = strategy.checkpoint
    next_iteration = 1
    next_id = 1
    identity = Dict{Tuple,NTuple{4,Int}}()          # θ → (obs_id, iteration, phase, row)
    recorded = Dict{Tuple,Any}()                    # θ → the record already on file
    if path !== nothing && isfile(path)
        cp = read_checkpoint(path)
        existing = checkpoint_names(path)
        expected = String.(string.(parameter_names(space)))
        existing == expected || throw(ArgumentError(
            "BayesFit: checkpoint $path has columns $existing but the search space " *
            "has $expected; use a different file for this optimization"))
        isempty(cp.iteration) || begin
            next_iteration = maximum(cp.iteration) + 1
            next_id = maximum(cp.obs_id) + 1
            latest = Dict{Int,Int}()
            for i in eachindex(cp.value)
                latest[cp.obs_id[i]] = i            # last row of each record wins
            end
            for i in sort(collect(values(latest)))
                θ = Tuple(cp.theta[i])
                identity[θ] = (cp.obs_id[i], cp.iteration[i], cp.phase[i], i)
                recorded[θ] = (value = cp.value[i], constraints = cp.constraints[i],
                    success = cp.status[i] in ("ok", "warm"))
            end
        end
    end

    opt = BayesOptimizer{S}(space, objective, strategy, rng, Observation[],
        0, Vector{Vector{Float64}}(), 0,
        Tuple{Vector{Float64},Vector{Float64},Int}[], next_iteration, next_id, nothing, 0,
        time(), :budget)

    # injected history: a point already present in the checkpoint keeps its identity (id,
    # iteration and phase) so that a later invalidation of the same physical point lands on
    # the existing record instead of creating a second one
    if !isempty(order)
        observations = Observation[]
        rows = Any[]
        for key in order
            θ, value, violations = history[key]
            u = to_unit(space, θ)
            known = get(identity, Tuple(θ), nothing)
            if known === nothing
                id, iteration, phase = opt.next_id, opt.next_iteration, 0
                opt.next_id += 1
                opt.next_iteration += 1
            else
                id, iteration, phase = known[1], known[2], known[3]
            end
            observation = Observation(iteration, phase, id, u, θ, value, :ok, nothing,
                violations)
            push!(observations, observation)
            # only write when the point is new, or when the injected history differs from
            # what is already on record (value *or* constraint values); an identical
            # re-injection adds nothing
            needs_row = known === nothing ||
                        !(recorded[Tuple(θ)].value == value &&
                          recorded[Tuple(θ)].constraints == violations &&
                          recorded[Tuple(θ)].success)
            needs_row && push!(rows, (iteration = iteration, phase = phase, obs_id = id,
                theta = θ, value = value, status = "warm", elapsed = 0.0,
                constraints = violations))
        end
        isempty(rows) || _commit_checkpoint!(opt, rows)
        append!(opt.observations, observations)
    elseif path !== nothing
        _commit_checkpoint!(opt, Any[])          # create the file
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
    constraint_models=nothing, seen::Set=Set{Any}())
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

    # skip candidates that are already evaluated, already pending, or proposed earlier in
    # this batch (discrete coordinates decode many unit-cube points onto the same θ)
    filter!(u -> !(_search_key(opt.space, u) in seen), feasible_pool)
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
                fmin, sigma_ref, dmin_ref, constraint_models, seen)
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
    constraint_models=nothing, seen::Set=Set{Any}())
    uc = clamp.(u, 0.0, 1.0)
    is_feasible(opt.objective, from_unit(opt.space, uc)) || return -Inf
    tol = opt.strategy.dedup_tolerance
    if tol > 0 && any(x -> sqrt(sum(abs2, uc .- x)) <= tol, evaluated)
        return -Inf
    end
    if any(x -> sqrt(sum(abs2, uc .- x)) <= opt.strategy.batch_min_distance, proposed)
        return -Inf
    end
    _search_key(opt.space, uc) in seen && return -Inf
    μ, σ = predict(surrogate, uc)
    dmin = isempty(evaluated) ? 1.0 :
           minimum(sqrt(sum(abs2, uc .- x)) for x in evaluated)
    return score(acquisition, μ, σ, PoolContext(fmin, σref, dmin, dref)) *
           _feasibility_probability(constraint_models, uc)
end

"""
    _search_key(space, u) -> Tuple

Identity of a proposal in the **searched** coordinates: continuous parameters are keyed by
their unit-cube coordinate, integer/categorical ones by their decoded value. Using this
instead of rounding physical coordinates keeps a narrow range such as `[1e-12, 2e-12]`
from collapsing while still deduplicating discrete choices.
"""
function _search_key(space::ParameterSpace, u::Vector{Float64})
    # the decoded physical value, exactly: two unit-cube points that decode to the same
    # Float64 are the same point (an interval as narrow as [1.0, nextfloat(1.0)] has only
    # two of them), while a narrow range keeps its distinct values
    parts = Vector{Float64}(undef, length(space.free_indices))
    for (k, i) in enumerate(space.free_indices)
        parts[k] = from_unit(space.parameters[i], u[k])
    end
    return Tuple(parts)
end

"""
    _matches_proposal(space, u, θ) -> Bool

Whether the returned parameters `θ` are the ones encoded by the unit-cube proposal `u`.
Continuous coordinates are compared in normalized units (so a range such as
`[1e-12, 2e-12]` is not collapsed by a scale floor of 1), integer/categorical ones by
their decoded value, and fixed/derived ones must equal the proposal's value — a caller
that changed a fixed parameter did not evaluate the proposal.
"""
function _matches_proposal(space::ParameterSpace, u::Vector{Float64}, θ::AbstractVector)
    length(θ) == length(space.parameters) || return false
    for (k, i) in enumerate(space.free_indices)
        p = space.parameters[i]
        if p isa FreeParameter
            abs(to_unit(p, θ[i]) - u[k]) <= 1.0e-9 || return false
        else
            θ[i] == from_unit(p, u[k]) || return false
        end
    end
    expected = from_unit(space, u)
    for i in eachindex(expected)
        i in space.free_indices && continue
        scale = max(1.0, abs(expected[i]))
        abs(θ[i] - expected[i]) / scale <= 1.0e-9 || return false
    end
    return true
end

"""
    _design_point_unique!(opt, seen) -> Union{Nothing, Vector{Float64}}

Next initial-design point whose decoded parameters are not in `seen`; `nothing` when the
space is exhausted (relevant for discrete spaces, where many unit-cube points decode onto
the same θ).
"""
function _design_point_unique!(opt::BayesOptimizer, seen::Set; attempts::Int=10_000)
    for _ in 1:attempts
        u, _ = _next_design_point!(opt)
        _search_key(opt.space, u) in seen && continue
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
        _search_key(opt.space, u) in seen && continue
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
    proposals = Tuple{Vector{Float64},Int}[]
    base = length(opt.observations) + length(opt.pending)
    # the constraint surrogates only see real evaluations, which do not change inside a
    # batch, so fit them once instead of once per proposal
    constraint_models = _constraint_surrogates(opt)
    seen = Set(_search_key(opt.space, o.u) for o in opt.observations)
    for (u, _, _) in opt.pending              # cross-batch duplicates are possible when
        push!(seen, _search_key(opt.space, u)) # ask! is called more than once per batch
    end
    for k in 1:n
        position = base + k
        if _phase_index(opt, position) == 0
            u = _design_point_unique!(opt, seen)
            u === nothing && break
            push!(proposals, (u, 0))          # initial design
            push!(seen, _search_key(opt.space, u))
            continue
        end
        X, y = _training_data(opt)
        phase = _phase_index(opt, position)
        if length(y) < 2                      # a surrogate needs at least two points
            u = _unique_random_point!(opt, seen)
            u === nothing && break
            push!(proposals, (u, phase))
            push!(seen, _search_key(opt.space, u))
            continue
        end
        us = [p[1] for p in proposals]
        acquisition = opt.strategy.phases[phase].acquisition
        Xfit = vcat(X, us)
        yfit = vcat(y, fill(minimum(y), length(us)))      # constant liar
        u = _propose_one!(opt, acquisition, Xfit, yfit, us, constraint_models, seen)
        u === nothing && break                # search space exhausted
        push!(proposals, (u, phase))
        push!(seen, _search_key(opt.space, u))   # no repeats inside this batch
    end
    return proposals
end

function _ask!(opt::BayesOptimizer, n::Int)
    proposals = _propose_batch!(opt, n)
    isempty(proposals) && return Vector{Vector{Float64}}[]
    thetas = Vector{Vector{Float64}}(undef, length(proposals))
    for (i, (u, phase)) in enumerate(proposals)
        θ = from_unit(opt.space, u)
        thetas[i] = θ
        # store copies: the caller may keep or modify the vectors it receives
        push!(opt.pending, (copy(u), copy(θ), phase))
    end
    return thetas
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
    _validate_result(opt, result) -> EvaluationResult

Normalise one evaluation result: reject an undefined status, downgrade a successful
status without a finite value to `:invalid`, and treat a constraint vector that does not
cover every expensive constraint (or contains non-finite entries) as unknown.
"""
function _validate_result(opt::BayesOptimizer, result::EvaluationResult)
    status = result.status
    status in (:ok, :invalid, :failed) ||
        throw(ArgumentError("BayesFit: unknown evaluation status $(status)"))
    if status === :ok && !isfinite(result.value)
        status = :invalid
    end
    n_constraints = length(expensive_constraints(opt.objective))
    violations = (length(result.constraints) == n_constraints &&
                  all(isfinite, result.constraints)) ?
                 collect(Float64, result.constraints) : Float64[]
    return EvaluationResult(result.value, status, result.output, violations)
end

"""
    _flush_uncommitted!(opt)

Commit and apply any observations that were evaluated but could not be written in a
previous call (a checkpoint write failure keeps them staged together with their
proposals). No evaluator call is repeated.
"""
function _flush_uncommitted!(opt::BayesOptimizer, on_wave::Union{Nothing,Function}=nothing)
    staged = opt.uncommitted
    staged === nothing && return nothing
    prepared = staged.prepared
    _commit_checkpoint!(opt, [_checkpoint_record(o, elapsed) for (o, _, _, elapsed) in prepared])
    for (observation, matched, existing, _) in prepared
        _apply_observation!(opt, observation, matched, existing)
    end
    opt.uncommitted = nothing
    # notifications run after the commit, exactly as for a freshly evaluated wave
    for (observation, _, _, _) in prepared
        opt.strategy.on_evaluate === nothing ||
            opt.strategy.on_evaluate(opt, observation)
    end
    on_wave === nothing || on_wave(opt, staged.wave, staged.pts, staged.values)
    return nothing
end

"""
    _prepare_observation(opt, θ, result) -> (observation, matched, existing, elapsed)

Validate the parameters and the result, match the point against the pending proposals and
the existing observations, and build the observation without changing any state. Matching
first compares the physical parameters exactly (a verbatim round trip of an issued
proposal), then falls back to the per-coordinate rule of `_matches_proposal`.
"""
function _prepare_observation(opt::BayesOptimizer, θ::AbstractVector{<:Real},
    result::EvaluationResult)
    validate_theta(opt.space, θ)
    result = _validate_result(opt, result)
    uθ = to_unit(opt.space, θ)
    index = findfirst(p -> p[2] == θ, opt.pending)
    if index === nothing
        index = findfirst(p -> _matches_proposal(opt.space, p[1], θ), opt.pending)
    end
    matched = index === nothing ? nothing : opt.pending[index]
    u = matched === nothing ? uθ : matched[1]
    # a tolerance match means "this is the proposal, serialized and parsed back": record
    # the parameters that were issued, so the checkpoint never holds two coordinates for
    # one record
    θ_recorded = matched === nothing ? float.(θ) : copy(matched[2])
    key = _search_key(opt.space, u)
    existing = findfirst(o -> _search_key(opt.space, o.u) == key, opt.observations)
    # the phase that chose the point: the proposal's, or the original observation's when
    # this is a correction, or the current phase for a point imported from outside
    phase = matched !== nothing ? matched[3] :
            existing !== nothing ? opt.observations[existing].phase : current_phase(opt)
    iteration, obs_id = if existing === nothing
        # allocate now: a wave prepares several observations before any is applied, and
        # they all need distinct record ids (the checkpoint groups corrections by id)
        iter = opt.next_iteration
        id = opt.next_id
        opt.next_iteration += 1
        opt.next_id += 1
        (iter, id)
    else
        (opt.observations[existing].iteration, opt.observations[existing].obs_id)
    end
    observation = Observation(iteration, phase, obs_id, copy(u), θ_recorded,
        result.value, result.status,
        opt.strategy.keep_outputs ? result.output : nothing, result.constraints)
    return observation, matched, existing, time() - opt.started_at
end

"Apply a prepared observation: consume its proposal and update the record."
function _apply_observation!(opt::BayesOptimizer, observation::Observation, matched, existing)
    if matched !== nothing
        i = findfirst(==(matched), opt.pending)
        i === nothing || deleteat!(opt.pending, i)
    end
    if existing === nothing
        push!(opt.observations, observation)
    else
        opt.observations[existing] = observation
    end
    return observation
end

"""
    tell!(optimizer, θ, result::EvaluationResult)

Record the outcome of evaluating `θ`. The parameters and the result are validated first,
then the checkpoint is committed, and only then are the observations and the pending queue
updated — a failed write leaves the optimizer exactly as it was.
"""
function tell!(opt::BayesOptimizer, θ::AbstractVector{<:Real}, result::EvaluationResult)
    _flush_uncommitted!(opt)
    observation, matched, existing, elapsed = _prepare_observation(opt, θ, result)
    # commit to the checkpoint first: if the write fails nothing in memory or in the queue
    # has changed, so the same evaluation can simply be told again
    _commit_checkpoint!(opt, [_checkpoint_record(observation, elapsed)])
    _apply_observation!(opt, observation, matched, existing)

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

function _batch_result(v)
    if v isa EvaluationResult
        return v
    elseif v isa Real
        value = float(v)
        return EvaluationResult(value, isfinite(value) ? :ok : :invalid, nothing)
    elseif v isa Tuple
        ok = length(v) == 2 && v[1] isa Real && v[2] isa AbstractVector &&
             all(x -> x isa Real, v[2])
        ok || throw(ArgumentError("run_batched!: a tuple element must be " *
                                  "(value::Real, constraints::Vector{<:Real})"))
        value = float(v[1])
        return EvaluationResult(value, isfinite(value) ? :ok : :invalid, nothing,
            collect(Float64, v[2]))
    end
    throw(ArgumentError("run_batched!: evaluator must return Real, (value, constraints) " *
                        "tuples or EvaluationResult values, got $(typeof(v))"))
end

"""
    run_batched!(optimizer; batch = 4, evaluator, on_wave = nothing)

Evaluate one wave of provisions at a time. `evaluator(points)` must return one value per
point, in the same order; a value may be a `Real` (NaN means "invalid"), a
`(value, constraint_violations)` tuple or an [`EvaluationResult`](@ref). How the batch is
evaluated — `pmap`, `srun`, a job array — is up to the caller, which keeps the scheduler
out of the library.

`on_wave(optimizer, wave, points, values)` receives the **raw values** returned by the
evaluator, after the wave has been recorded.

If the evaluator throws or returns something malformed, the proposals of that wave are
released and the error is rethrown, so the budget is not consumed by points that will
never be evaluated and a later retry still has the full budget.
"""
function run_batched!(opt::BayesOptimizer; batch::Integer=4, evaluator::Function,
    on_wave::Union{Nothing,Function}=nothing)
    batch > 0 || throw(ArgumentError("run_batched!: batch must be positive"))
    _flush_uncommitted!(opt, on_wave)
    opt.started_at = time()
    opt.stop_reason = :budget
    total = total_budget(opt.strategy)
    while length(opt.observations) + length(opt.pending) < total
        before = length(opt.pending)
        pts = ask!(opt, min(batch, total - length(opt.observations) - length(opt.pending)))
        if isempty(pts)
            opt.stop_reason = :exhausted
            break
        end
        opt.wave += 1
        wave = opt.wave
        local values, prepared         # declared here: try blocks have their own scope
        try
            values = evaluator(pts)
            length(values) == length(pts) || throw(DimensionMismatch(
                "run_batched!: evaluator returned $(length(values)) values for $(length(pts)) points"))
            prepared = [_prepare_observation(opt, θ, _batch_result(v))
                        for (θ, v) in zip(pts, values)]
        catch
            resize!(opt.pending, before)      # validation failed: release this wave
            rethrow()
        end
        # stage the wave, commit the checkpoint once, then apply; a write failure keeps
        # the staged results and their proposals so the retry does not re-evaluate
        opt.uncommitted = (prepared = prepared, wave = wave, pts = pts, values = values)
        _flush_uncommitted!(opt, on_wave)     # commits, applies and notifies once
        recorded = [p[1] for p in prepared]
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
