# A minimal, runnable tour: search space, phases, checkpoint, resuming.
#
#   julia --project=. examples/quickstart.jl
#
# Everything here is synthetic, so it needs no forward model. Replace `objective(θ)` with
# your own expensive evaluation — the rest stays the same.

using BayesFit

mkpath("runs")

space = ParameterSpace(
    parameter(:x, 0.0, 1.0),                    # free, linear
    parameter(:y, 1.0e-2, 1.0e2; scale=:log),   # free, log scale
    parameter(:fixed, 0.5),                     # held constant
)

f(θ) = (θ[1] - 0.3)^2 + (log10(θ[2]))^2
objective = FunctionObjective(f)

strategy = OptimizationStrategy(
    KrigingModel,
    [Phase(ExpectedImprovementPlus(0.5), 8),    # explore
     Phase(ExpectedImprovementPlus(0.1), 4),    # refine
     Phase(ExpectedImprovement(0.0), 4)];       # polish
    initial_design = 8,
    seed = 1,
    checkpoint = "runs/trial.jld2",
    surrogate_options = (p = 1.0,),             # Kriging roughness
)

result = optimize(space, objective, strategy)
@show best_parameters(result) best_value(result)
write_history(result, "runs/history.csv")

# Resume: the injected rows count toward the budget, so ask for a larger budget to
# actually evaluate something new.
rows = resume("runs/trial.jld2"; names = parameter_names(space))
strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 4)];
    initial_design = length(rows), seed = 2,       # the injected rows count toward it
    checkpoint = "runs/resumed.jld2", warm_start = rows)
again = optimize(space, objective, strategy)
@show length(observations(again)) best_value(again)

save_result(again, "runs/result.jld2")
@show best_value(load_result("runs/result.jld2"))
