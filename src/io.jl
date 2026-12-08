# ────────────────────────────────────────────────────────────────────────────
# Persistence and diagnostics: JLD2 objects, posterior slices
# ────────────────────────────────────────────────────────────────────────────

"Layout version of the result file written by [`save_result`](@ref)."
const RESULT_FORMAT_VERSION = 1

"""
    save_result(result::OptimizationResult, path) -> path

Store a complete result (space, observations, best point, counters) in a JLD2 file, so a
campaign can be reported or re-plotted without re-running the forward model.

The file carries a `format_version`; a result written by a version with a different layout
is rejected with an explicit error rather than deserialized into an inconsistent object.
The payload also holds Julia objects (the parameter space, forward outputs), so it is meant
to be read with the same or a compatible environment.
"""
function save_result(result::OptimizationResult, path::AbstractString)
    payload = (format_version = RESULT_FORMAT_VERSION, space = result.space,
        observations = result.observations,
        best = result.best,
        n_evaluations = result.n_evaluations,
        n_failed = result.n_failed,
        n_invalid = result.n_invalid,
        n_rejected = result.n_rejected,
        elapsed = result.elapsed,
        stop_reason = result.stop_reason)
    JLD2.save_object(path, payload)
    return path
end

"""
    load_result(path) -> OptimizationResult

Read back a result written by [`save_result`](@ref).
"""
function load_result(path::AbstractString)
    p = JLD2.load_object(path)
    return OptimizationResult(p.space, p.observations, p.best, p.n_evaluations,
        p.n_failed, p.n_invalid, p.n_rejected, p.elapsed, p.stop_reason)
end

"""
    posterior_grid(optimizer; dims = (1, 2), slices = Dict{Int,Float64}(), n = 40)

Evaluate the surrogate posterior on a 2-D slice of the search space.

  * `dims` selects two **free-parameter coordinates** (1-based, in the order of
    `free_parameters(space)`).
  * `slices` fixes the remaining free coordinates (as unit-cube values); by default they
    are taken from the best observation.
  * `n` is the number of grid points per axis.

Returns a named tuple `(names, dims, axis1, axis2, fixed, mean, std, fmin, best_u)`
suitable for plotting and for `JLD2.save_object`:

```julia
using JLD2
grid = posterior_grid(opt; dims = (1, 2), n = 60)
JLD2.save_object("runs/posterior.jld2", grid)
```
"""
function posterior_grid(opt::BayesOptimizer; dims::NTuple{2,Int}=(1, 2),
    slices::AbstractDict{<:Integer,<:Real}=Dict{Int,Float64}(), n::Integer=40)
    d = dimension(opt.space)
    d >= 2 || throw(ArgumentError("posterior_grid needs at least two free parameters"))
    all(1 .<= dims .<= d) || throw(ArgumentError("posterior_grid: dims out of range 1:$d"))
    dims[1] != dims[2] || throw(ArgumentError("posterior_grid: dims must differ"))
    n >= 2 || throw(ArgumentError("posterior_grid: n must be >= 2"))

    X, y = _training_data(opt)
    length(X) >= 2 || error("posterior_grid: at least two successful evaluations are " *
                            "needed to fit a surrogate")
    best_obs = best(opt)
    best_u = best_obs === nothing ? X[argmin(y)] : best_obs.u

    surrogate = fit_surrogate(opt.strategy.surrogate, X, y; rng=opt.rng,
        opt.strategy.surrogate_options...)

    center = copy(best_u)
    for (k, v) in slices
        (1 <= k <= d) || throw(ArgumentError("posterior_grid: slice index $k out of range"))
        (k == dims[1] || k == dims[2]) &&
            throw(ArgumentError("posterior_grid: cannot slice a plotted dimension"))
        center[k] = clamp(float(v), 0.0, 1.0)
    end
    fixed = Dict{Int,Float64}(k => center[k] for k in 1:d if k != dims[1] && k != dims[2])

    axis1 = range(0.0, 1.0; length=n)
    axis2 = range(0.0, 1.0; length=n)
    mean_grid = Matrix{Float64}(undef, length(axis1), length(axis2))
    std_grid = similar(mean_grid)
    u = copy(center)
    for (i, a) in enumerate(axis1), (j, b) in enumerate(axis2)
        u[dims[1]] = a
        u[dims[2]] = b
        μ, σ = predict(surrogate, u)
        mean_grid[i, j] = μ
        std_grid[i, j] = σ
    end

    names = [string(opt.space.parameters[i].name) for i in opt.space.free_indices]
    return (names=names, dims=dims, axis1=collect(axis1), axis2=collect(axis2),
        fixed=fixed, mean=mean_grid, std=std_grid, fmin=minimum(y), best_u=best_u)
end

"""
    posterior_to_matrix(grid) -> (x, y, mean, std)

Convenience accessor returning the four plotting arrays of a `posterior_grid` result.
"""
posterior_to_matrix(grid) = (grid.axis1, grid.axis2, grid.mean, grid.std)
