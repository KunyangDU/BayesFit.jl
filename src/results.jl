# ────────────────────────────────────────────────────────────────────────────
# Results
# ────────────────────────────────────────────────────────────────────────────

"""
    OptimizationResult

The outcome of a run: the parameter space, the full observation history, the best
observation and evaluation counters.

Accessors: [`best_parameters`](@ref), [`best_value`](@ref), [`history_table`](@ref),
[`write_history`](@ref).
"""
struct OptimizationResult
    space::ParameterSpace
    observations::Vector{Observation}
    best::Union{Nothing,Observation}
    n_evaluations::Int
    n_failed::Int
    n_invalid::Int
    n_rejected::Int
    elapsed::Float64
    stop_reason::Symbol        # :budget（用完预算）或 :time（触及 max_time）
end

Base.show(io::IO, r::OptimizationResult) = begin
    print(io, "OptimizationResult(", length(r.observations), " observations, ")
    if r.best === nothing
        print(io, "no successful evaluation)")
    else
        print(io, "best = ", r.best.value, " at ", parameter_names(r.space), " = ",
            round.(r.best.theta, digits=6), ")")
    end
end

"""
    result(optimizer::BayesOptimizer) -> OptimizationResult

Snapshot the current state of the optimizer.
"""
function result(opt::BayesOptimizer)
    n_ok = count(o -> o.status === :ok, opt.observations)
    n_invalid = count(o -> o.status === :invalid, opt.observations)
    n_failed = count(o -> o.status === :failed, opt.observations)
    best_obs = best(opt)
    return OptimizationResult(opt.space, copy(opt.observations), best_obs,
        n_ok + n_invalid + n_failed, n_failed, n_invalid, opt.nrejected,
        time() - opt.started_at, opt.stop_reason)
end

"The observation history of a result."
observations(r::OptimizationResult) = r.observations

"The physical parameters of the best successful evaluation."
function best_parameters(r::OptimizationResult)
    r.best === nothing && error("BayesFit: no successful evaluation in this result")
    return r.best.theta
end

"The objective value of the best successful evaluation."
function best_value(r::OptimizationResult)
    r.best === nothing && error("BayesFit: no successful evaluation in this result")
    return r.best.value
end

"""
    history_table(r::OptimizationResult; io = stdout)

Print the observation history as a table.
"""
function history_table(r::OptimizationResult; io::IO=stdout)
    names = parameter_names(r.space)
    header = join(vcat("#", "phase", string.(names), "value", "status"), "  ")
    println(io, header)
    for o in r.observations
        values = join([@sprintf("%.6g", o.theta[i]) for i in eachindex(names)], "  ")
        @printf(io, "%-4d %-5d %s  %-12.6g %s\n", o.iteration, o.phase, values, o.value, o.status)
    end
    return nothing
end

"""
    write_history(r::OptimizationResult, path) -> path

Write the observation history to a CSV file.
"""
function write_history(r::OptimizationResult, path::AbstractString)
    open(path, "w") do io
        header = join(vcat("iteration", "phase", string.(parameter_names(r.space)), "value",
            "status"), ",")
        println(io, header)
        for o in r.observations
            @printf(io, "%d,%d,", o.iteration, o.phase)
            for v in o.theta
                @printf(io, "%.10g,", v)
            end
            @printf(io, "%.10g,%s\n", o.value, o.status)
        end
    end
    return path
end

"""
    residuals(r::OptimizationResult, objective::ResponseObjective)

Per-point residuals of the best point, as a vector of named tuples
`(response, x, reference, prediction, residual)`.

Requires `keep_outputs = true` in the strategy (otherwise the forward model is run once
more here).
"""
function residuals(r::OptimizationResult, objective::ResponseObjective)
    r.best === nothing && error("BayesFit: no successful evaluation in this result")
    output = r.best.output
    if output === nothing
        output = objective.forward(r.best.theta)
    end
    rows = NamedTuple[]
    for response in objective.responses
        prediction = predictions(output, response; interpolation=objective.interpolation)
        res = residuals(objective.loss_function, response, prediction)
        if response isa CurveResponse
            for i in eachindex(response.y)
                push!(rows, (response=response.name, x=response.x[i], reference=response.y[i],
                    prediction=prediction[i], residual=res[i]))
            end
        else
            push!(rows, (response=response.name, x=NaN, reference=response.y,
                prediction=prediction[1], residual=res[1]))
        end
    end
    return rows
end

"Write [`residuals`](@ref) to a CSV file."
function write_residuals(path::AbstractString, rows::AbstractVector{<:NamedTuple})
    open(path, "w") do io
        println(io, "response,x,reference,prediction,residual")
        for row in rows
            @printf(io, "%s,%.10g,%.10g,%.10g,%.6e\n", row.response, row.x, row.reference,
                row.prediction, row.residual)
        end
    end
    return path
end
