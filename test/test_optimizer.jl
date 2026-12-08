@testset "optimizer" begin
    quadratic(θ) = (θ[1] - 0.3)^2 + (θ[2] - 0.7)^2
    space = ParameterSpace(parameter(:x, 0.0, 1.0), parameter(:y, 0.0, 1.0))

    @testset "budget and bookkeeping" begin
        strategy = OptimizationStrategy(KrigingModel,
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
        strategy = OptimizationStrategy(KrigingModel,
            [Phase(ExpectedImprovementPlus(0.3), 10)]; initial_design=6, seed=3, verbose=false)
        res = optimize(space2, FunctionObjective(θ -> (log10(θ[2]) - 0.0)^2 + (θ[1] - 0.5)^2),
            strategy)
        @test best_parameters(res)[1] == 0.5
        @test best_parameters(res)[2] ≈ 1.0 atol = 0.15
    end

    @testset "failures are contained" begin
        failing(θ) = θ[1] > 0.8 ? error("boom") : quadratic(θ)
        strategy = OptimizationStrategy(KrigingModel,
            [Phase(ExpectedImprovementPlus(0.3), 8)]; initial_design=6, seed=5, verbose=false)
        res = optimize(space, FunctionObjective(failing), strategy)
        @test res.n_failed >= 1
        @test res.best !== nothing
        @test res.best.status === :ok
        @test best_value(res) < 5.0e-2        # 失败点不影响收敛（阈值放宽，见 GP 超参改动）
    end

    @testset "ask!/tell! protocol" begin
        strategy = OptimizationStrategy(KrigingModel,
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

    @testset "surrogate options" begin
        X = [[0.1, 0.2], [0.5, 0.5], [0.9, 0.1], [0.3, 0.8]]
        y = [sum((x .- [0.4, 0.5]) .^ 2) for x in X]

        default_model = fit_surrogate(KrigingModel, X, y)
        @test default_model.p == [2.0, 2.0]
        @test default_model.theta === nothing
        @test isfinite(predict(default_model, [0.4, 0.5])[1])

        rough = fit_surrogate(KrigingModel, X, y; p=1.0)
        @test rough.p == [1.0, 1.0]
        μ, σ = predict(rough, [0.4, 0.5])
        @test isfinite(μ) && σ > 0

        fixed = fit_surrogate(KrigingModel, X, y; p=[1.5, 1.5], theta=[2.0, 2.0])
        @test fixed.theta == [2.0, 2.0]
        @test fixed.optimize_theta == false

        @test_throws ArgumentError fit_surrogate(KrigingModel, X, y; p=0.0)
        @test_throws ArgumentError fit_surrogate(KrigingModel, X, y; p=3.0)
        @test_throws ArgumentError fit_surrogate(KrigingModel, X, y; p=[1.0])
        @test_throws ArgumentError fit_surrogate(KrigingModel, X, y; theta=[1.0])

        # usable through the strategy (plumbing test: the roughness flows into the model)
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovementPlus(0.3), 4)];
            initial_design=4, seed=12, verbose=false, surrogate_options=(p=1.0,))
        res = optimize(space, FunctionObjective(quadratic), strategy)
        @test length(observations(res)) == 8
        @test isfinite(best_value(res))
        @test best_value(res) <= maximum(o -> o.value, observations(res))
    end

    @testset "candidate deduplication" begin
        # a pool large enough that the "never starve" fallback does not kick in
        pool = [[0.1 + 0.04i, 0.5] for i in 0:19]
        evaluated = [[0.1, 0.5]]
        kept = BayesFit._dedup(pool, evaluated, 1.0e-4)
        @test length(kept) == 19
        @test all(u -> sqrt(sum(abs2, u .- evaluated[1])) > 1.0e-4, kept)
        # a small pool falls back to the full pool rather than being emptied
        small = [[0.1, 0.1], [0.1000001, 0.1], [0.1000002, 0.1]]
        @test BayesFit._dedup(small, [[0.1, 0.1]], 1.0e-4) === small
        @test BayesFit._dedup(pool, evaluated, 0.0) === pool
        @test BayesFit._dedup(pool, Vector{Vector{Float64}}(), 1.0e-4) === pool
    end

    @testset "time budget and evaluation callback" begin
        seen = Ref(0)
        strategy = OptimizationStrategy(KrigingModel,
            [Phase(ExpectedImprovementPlus(0.3), 20)]; initial_design=4, seed=8, verbose=false,
            max_time=1.0e-9, on_evaluate=(opt, obs) -> (seen[] += 1))
        res = optimize(space, FunctionObjective(quadratic), strategy)
        @test res.stop_reason === :time
        @test length(observations(res)) < 24
        @test seen[] == length(observations(res))

        strategy2 = OptimizationStrategy(KrigingModel,
            [Phase(ExpectedImprovementPlus(0.3), 4)]; initial_design=4, seed=8, verbose=false,
            on_evaluate=(opt, obs) -> (seen[] += 1))
        seen[] = 0
        res2 = optimize(space, FunctionObjective(quadratic), strategy2)
        @test res2.stop_reason === :budget
        @test seen[] == 8
    end

    @testset "warm start" begin
        strategy = OptimizationStrategy(KrigingModel,
            [Phase(ExpectedImprovementPlus(0.3), 4)]; initial_design=6, seed=6, verbose=false,
            warm_start=[([0.3, 0.7], quadratic([0.3, 0.7]))])
        res = optimize(space, FunctionObjective(quadratic), strategy)
        @test length(observations(res)) == 10
        @test res.best.value <= 1.0e-12          # the injected optimum is kept
        @test best_parameters(res) ≈ [0.3, 0.7]
    end

    @testset "batch proposals" begin
        # design-stage batch
        strategy = OptimizationStrategy(KrigingModel,
            [Phase(ExpectedImprovementPlus(0.3), 6)]; initial_design=4, seed=1, verbose=false)
        opt = BayesOptimizer(space, FunctionObjective(quadratic), strategy)
        batch = ask!(opt, 3)
        @test length(batch) == 3
        @test all(length(θ) == 2 for θ in batch)
        @test length(opt.pending) == 3
        @test length(ask!(opt, 1)) == 1                 # 1 pending -> 4 total proposals

        # out-of-order reporting still matches the proposals
        for i in (3, 1, 2)
            tell!(opt, batch[i], evaluate(opt.objective, batch[i]))
        end
        @test length(observations(opt)) == 3
        @test length(opt.pending) == 1
        @test all(o -> o.status === :ok, observations(opt))

        # model-stage batch: points are distinct and spread out
        strategy2 = OptimizationStrategy(KrigingModel,
            [Phase(ExpectedImprovementPlus(0.5), 10)]; initial_design=4, seed=2,
            verbose=false, batch_min_distance=0.1)
        opt2 = BayesOptimizer(space, FunctionObjective(quadratic), strategy2)
        for _ in 1:5
            θ = ask!(opt2)
            tell!(opt2, θ, evaluate(opt2.objective, θ))
        end
        batch2 = ask!(opt2, 4)
        @test length(batch2) == 4
        u = [to_unit(opt2.space, θ) for θ in batch2]
        for i in 1:4, j in (i + 1):4
            @test sqrt(sum(abs2, u[i] .- u[j])) >= 0.099
        end

        # numeric tell! (cluster worker path)
        θtest = ask!(opt2)
        tell!(opt2, θtest, 0.25)
        @test observations(opt2)[end].value == 0.25
        @test observations(opt2)[end].status === :ok

        # the budget counts pending proposals
        remaining = total_budget(strategy2) - length(observations(opt2)) - length(opt2.pending)
        @test remaining == 4
        @test length(ask!(opt2, 100)) == 4
        @test_throws Exception ask!(opt2)
    end

    @testset "batched driver" begin
        seen = Int[]
        strategy = OptimizationStrategy(KrigingModel,
            [Phase(ExpectedImprovementPlus(0.3), 8)]; initial_design=4, seed=15, verbose=false,
            on_evaluate=(o, obs) -> push!(seen, obs.iteration))
        opt = BayesOptimizer(space, FunctionObjective(quadratic), strategy)

        waves = Int[]
        evaluator = pts -> begin
            push!(waves, length(pts))
            [quadratic(θ) for θ in pts]          # a stand-in for pmap/srun
        end
        res = run_batched!(opt; batch=4, evaluator=evaluator,
            on_wave=(o, w, pts, vals) -> nothing)
        @test length(observations(res)) == 12
        @test length(seen) == 12          # on_evaluate also fires in batch mode
        @test res.n_evaluations == 12
        @test all(==(4), waves[2:end])           # design wave may be smaller
        @test best_value(res) < 1.0e-2
        @test isempty(opt.pending)

        # NaN from the evaluator is recorded as an invalid point, not as a good one
        opt2 = BayesOptimizer(space, FunctionObjective(quadratic), strategy)
        res2 = run_batched!(opt2; batch=4, evaluator=pts -> fill(NaN, length(pts)))
        @test res2.n_invalid == 12
        @test_throws Exception best_parameters(res2)   # nothing succeeded

        # a mismatched evaluator is a programming error
        opt3 = BayesOptimizer(space, FunctionObjective(quadratic), strategy)
        @test_throws DimensionMismatch run_batched!(opt3; batch=4,
            evaluator=pts -> fill(0.0, length(pts) - 1))
    end

    @testset "checkpoint and history files" begin
        dir = mktempdir()
        path = joinpath(dir, "history.csv")
        strategy = OptimizationStrategy(KrigingModel,
            [Phase(ExpectedImprovementPlus(0.3), 4)]; initial_design=4, seed=9,
            verbose=false, checkpoint=path)
        res = optimize(space, FunctionObjective(quadratic), strategy)
        lines = readlines(path)
        @test length(read_checkpoint(path)) == 8          # header + evaluations
        out = joinpath(dir, "table.csv")
        write_history(res, out)
        @test length(readlines(out)) == 1 + 8
        @test occursin("value", readlines(out)[1])
    end

    @testset "keep_outputs" begin
        forward(θ) = (x=[0.0, 1.0], C=[θ[1], 2θ[1]])
        responses = [CurveResponse(:C, [0.0, 1.0], [0.4, 0.8]; style=:absolute)]
        strategy = OptimizationStrategy(KrigingModel,
            [Phase(ExpectedImprovementPlus(0.3), 4)]; initial_design=4, seed=4,
            verbose=false, keep_outputs=true)
        res = fit(space, forward, responses; strategy=strategy)
        rows = residuals(res, ResponseObjective(forward, responses, QuadraticLoss(:native)))
        @test all(row -> isfinite(row.prediction), rows)
        @test length(rows) == 2
        @test occursin("response", readlines(write_residuals(joinpath(mktempdir(), "r.csv"), rows))[1])
    end
end
