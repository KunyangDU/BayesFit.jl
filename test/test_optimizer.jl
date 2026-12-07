@testset "optimizer" begin
    quadratic(θ) = (θ[1] - 0.3)^2 + (θ[2] - 0.7)^2
    space = ParameterSpace(parameter(:x, 0.0, 1.0), parameter(:y, 0.0, 1.0))

    @testset "budget and bookkeeping" begin
        strategy = OptimizationStrategy(GaussianProcessModel,
            [Phase(ExpectedImprovementPlus(0.3), 4), Phase(ExpectedImprovement(0.0), 4)];
            initial_design=6, seed=7, verbose=false)
        @test total_budget(strategy) == 14
        res = optimize(space, FunctionObjective(quadratic), strategy)
        @test length(observations(res)) == 14
        @test res.n_evaluations == 14
        @test res.n_failed == 0
        @test res.n_invalid == 0
        @test all(o -> o.status === :ok, observations(res))
        @test best_value(res) < 1.0e-2
        @test best_parameters(res) ≈ [0.3, 0.7] atol = 0.05
        @test sprint(show, res) isa String
    end

    @testset "surrogates" begin
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovementPlus(0.3), 8)];
            initial_design=6, seed=11, verbose=false)
        res = optimize(space, FunctionObjective(quadratic), strategy)
        @test best_value(res) < 1.0e-2
        @test best_parameters(res) ≈ [0.3, 0.7] atol = 0.05
    end

    @testset "fixed and log parameters" begin
        space2 = ParameterSpace(parameter(:a, 0.5),                    # fixed
            parameter(:b, 1.0e-2, 1.0e2; scale=:log))                  # log
        strategy = OptimizationStrategy(GaussianProcessModel,
            [Phase(ExpectedImprovementPlus(0.3), 10)]; initial_design=6, seed=3, verbose=false)
        res = optimize(space2, FunctionObjective(θ -> (log10(θ[2]) - 0.0)^2 + (θ[1] - 0.5)^2),
            strategy)
        @test best_parameters(res)[1] == 0.5
        @test best_parameters(res)[2] ≈ 1.0 atol = 0.15
    end

    @testset "failures are contained" begin
        failing(θ) = θ[1] > 0.8 ? error("boom") : quadratic(θ)
        strategy = OptimizationStrategy(GaussianProcessModel,
            [Phase(ExpectedImprovementPlus(0.3), 8)]; initial_design=6, seed=5, verbose=false)
        res = optimize(space, FunctionObjective(failing), strategy)
        @test res.n_failed >= 1
        @test res.best !== nothing
        @test res.best.status === :ok
        @test best_value(res) < 1.0e-2
    end

    @testset "ask!/tell! protocol" begin
        strategy = OptimizationStrategy(GaussianProcessModel,
            [Phase(ExpectedImprovementPlus(0.3), 3)]; initial_design=3, seed=2, verbose=false)
        opt = BayesOptimizer(space, FunctionObjective(quadratic), strategy)
        θ = ask!(opt)
        @test length(θ) == 2
        @test isempty(observations(opt))
        tell!(opt, θ, evaluate(opt.objective, θ))
        @test length(observations(opt)) == 1
        res = run!(opt)
        @test length(observations(res)) == 6
        @test_throws Exception ask!(opt)   # budget exhausted
    end

    @testset "warm start" begin
        strategy = OptimizationStrategy(GaussianProcessModel,
            [Phase(ExpectedImprovementPlus(0.3), 4)]; initial_design=6, seed=6, verbose=false,
            warm_start=[([0.3, 0.7], quadratic([0.3, 0.7]))])
        res = optimize(space, FunctionObjective(quadratic), strategy)
        @test length(observations(res)) == 10
        @test res.best.value <= 1.0e-12          # the injected optimum is kept
        @test best_parameters(res) ≈ [0.3, 0.7]
    end

    @testset "checkpoint and history files" begin
        dir = mktempdir()
        path = joinpath(dir, "history.csv")
        strategy = OptimizationStrategy(GaussianProcessModel,
            [Phase(ExpectedImprovementPlus(0.3), 4)]; initial_design=4, seed=9,
            verbose=false, checkpoint=path)
        res = optimize(space, FunctionObjective(quadratic), strategy)
        lines = readlines(path)
        @test length(lines) == 1 + 8          # header + evaluations
        out = joinpath(dir, "table.csv")
        write_history(res, out)
        @test length(readlines(out)) == 1 + 8
        @test occursin("value", readlines(out)[1])
    end

    @testset "keep_outputs" begin
        forward(θ) = (x=[0.0, 1.0], C=[θ[1], 2θ[1]])
        responses = [CurveResponse(:C, [0.0, 1.0], [0.4, 0.8]; style=:absolute)]
        strategy = OptimizationStrategy(GaussianProcessModel,
            [Phase(ExpectedImprovementPlus(0.3), 4)]; initial_design=4, seed=4,
            verbose=false, keep_outputs=true)
        res = fit(space, forward, responses; strategy=strategy)
        rows = residuals(res, ResponseObjective(forward, responses, QuadraticLoss(:native)))
        @test all(row -> isfinite(row.prediction), rows)
        @test length(rows) == 2
        @test occursin("response", readlines(write_residuals(joinpath(mktempdir(), "r.csv"), rows))[1])
    end
end
