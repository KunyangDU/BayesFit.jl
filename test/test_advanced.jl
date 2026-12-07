@testset "advanced features" begin
    quadratic(θ) = (θ[1] - 0.3)^2 + (θ[2] - 0.7)^2

    # ── P1-1 integer and categorical parameters ───────────────────────────
    @testset "integer and categorical parameters" begin
        space = ParameterSpace(parameter(:x, 0.0, 1.0),
            integer_parameter(:n, 1, 5),
            categorical_parameter(:mode, ["a", "b", "c"]))
        @test dimension(space) == 3
        @test parameter_names(space) == [:x, :n, :mode]
        @test bounds(space) == ([0.0, 1.0, 1.0], [1.0, 5.0, 3.0])

        u = to_unit(space, [0.5, 3.0, 2.0])
        @test from_unit(space, u) == [0.5, 3.0, 2.0]
        @test from_unit(space, [0.0, 0.0, 0.0])[2:3] == [1.0, 1.0]
        @test from_unit(space, [1.0, 1.0, 1.0])[2:3] == [5.0, 3.0]
        @test from_unit(space, [0.5, 0.40, 0.40])[2] == 3.0     # rounded
        @test_throws ArgumentError integer_parameter(:bad, 5, 5)
        @test_throws ArgumentError categorical_parameter(:bad, ["only"])

        # an integer objective converges on an integer
        res = optimize(space, FunctionObjective(θ -> (θ[2] - 4)^2 + (θ[1] - 0.2)^2),
            OptimizationStrategy(GaussianProcessModel,
                [Phase(ExpectedImprovementPlus(0.5), 8)]; initial_design=6, seed=3,
                verbose=false))
        @test best_parameters(res)[2] == 4.0
        @test isinteger(best_parameters(res)[3])
    end

    # ── P1-2 derived (tied) parameters ────────────────────────────────────
    @testset "derived parameters in a fit" begin
        # Jzz = J1 * δ is not searched; the optimum is J1 = 1.0, δ = 0.9
        space = ParameterSpace(parameter(:J1, 0.6, 1.4), parameter(:δ, 0.5, 1.2),
            derived_parameter(:Jzz, θ -> θ[1] * θ[2]))
        objective = FunctionObjective(θ -> (θ[3] - 0.9)^2 + (θ[1] - 1.0)^2)
        strategy = OptimizationStrategy(GaussianProcessModel,
            [Phase(ExpectedImprovementPlus(0.4), 6), Phase(ExpectedImprovement(0.0), 6)];
            initial_design=8, seed=11, verbose=false, checkpoint=joinpath(mktempdir(), "d.csv"))
        res = optimize(space, objective, strategy)
        @test length(best_parameters(res)) == 3
        @test best_parameters(res)[1] ≈ 1.0 atol = 0.05
        @test best_parameters(res)[2] ≈ 0.9 atol = 0.08
        @test best_parameters(res)[3] ≈ best_parameters(res)[1] * best_parameters(res)[2]
        @test best_value(res) < 1.0e-2

        # checkpoint column names include the derived parameter, and resume round-trips
        path = strategy.checkpoint
        @test checkpoint_names(path) == ["J1", "δ", "Jzz"]
        rows = resume(path; names=parameter_names(space))
        @test length(rows) == length(observations(res))
    end

    # ── P1-5 repeated evaluations ─────────────────────────────────────────
    @testset "repeated evaluations" begin
        calls = Ref(0)
        objective = FunctionObjective(θ -> (calls[] += 1; 1.0); repeats=3)
        @test evaluate(objective, [0.5]).value == 1.0
        @test calls[] == 3

        i = Ref(0)
        noisy(θ) = (i[] += 1; [1.0, 2.0, 3.0][mod1(i[], 3)])
        @test evaluate(FunctionObjective(noisy; repeats=3), [0.5]).value ≈ 2.0
        @test evaluate(FunctionObjective(noisy; repeats=2), [0.5]).value ≈ 1.5

        @test_throws ArgumentError FunctionObjective(noisy; repeats=0)

        fwd_calls = Ref(0)
        forward(θ) = (fwd_calls[] += 1; (x = [1.0, 2.0], C = [θ[1], θ[1]]))
        responses = [CurveResponse(:C, [1.0, 2.0], [0.5, 0.5]; style=:absolute)]
        obj = ResponseObjective(forward, responses, QuadraticLoss(:native); repeats=4)
        fwd_calls[] = 0
        @test evaluate(obj, [0.5]).status === :ok
        @test fwd_calls[] == 4
    end

    # ── P1-3 acquisition local refinement ─────────────────────────────────
    @testset "acquisition local refinement" begin
        space = ParameterSpace(parameter(:x, 0.0, 1.0), parameter(:y, 0.0, 1.0))
        strategy = OptimizationStrategy(GaussianProcessModel,
            [Phase(ExpectedImprovementPlus(0.4), 8)]; initial_design=6, seed=7,
            verbose=false, local_refine=true, local_starts=6)
        res = optimize(space, FunctionObjective(quadratic), strategy)
        @test best_value(res) < 1.0e-2
        @test best_parameters(res) ≈ [0.3, 0.7] atol = 0.05

        # infeasible candidates score -Inf
        constraint = FeasibilityConstraint(:simplex, θ -> θ[1] + θ[2] - 1.0)
        obj = FunctionObjective(quadratic; feasible=[constraint])
        opt = BayesOptimizer(space, obj, strategy)
        X = [[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]]
        surrogate = fit_surrogate(GaussianProcessModel, X, [1.0, 2.0, 3.0])
        empty_pts = Vector{Vector{Float64}}()
        @test BayesFit._acquisition_at(opt, surrogate, ExpectedImprovement(),
            [0.9, 0.9], X, empty_pts, 1.0, 1.0, 1.0) == -Inf
        @test isfinite(BayesFit._acquisition_at(opt, surrogate, ExpectedImprovement(),
            [0.2, 0.3], X, empty_pts, 1.0, 1.0, 1.0))
    end

    # ── P1-4 posterior grid and JLD2 persistence ──────────────────────────
    @testset "posterior grid and JLD2" begin
        space = ParameterSpace(parameter(:x, 0.0, 1.0), parameter(:y, 0.0, 1.0))
        strategy = OptimizationStrategy(GaussianProcessModel,
            [Phase(ExpectedImprovementPlus(0.4), 6)]; initial_design=6, seed=5,
            verbose=false)
        res = optimize(space, FunctionObjective(quadratic), strategy)

        dir = mktempdir()
        path = joinpath(dir, "result.jld2")
        save_result(res, path)
        restored = load_result(path)
        @test restored.best.value ≈ res.best.value
        @test restored.n_evaluations == res.n_evaluations
        @test restored.stop_reason === res.stop_reason
        @test length(observations(restored)) == length(observations(res))
        @test best_parameters(restored) ≈ best_parameters(res)

        opt = BayesOptimizer(space, FunctionObjective(quadratic), strategy)
        for o in res.observations
            tell!(opt, o.theta, o.value)
        end
        grid = posterior_grid(opt; n=12)
        @test size(grid.mean) == (12, 12)
        @test size(grid.std) == (12, 12)
        @test grid.names == ["x", "y"]
        @test all(grid.std .>= 0)
        @test minimum(grid.mean) >= grid.fmin - 1.0e-6      # GP 均值不应低于最优观测
        @test minimum(grid.mean) < 1.0

        gpath = joinpath(dir, "grid.jld2")
        save_object(gpath, grid)
        @test load_object(gpath).mean == grid.mean

        @test_throws ArgumentError posterior_grid(opt; dims=(1, 1))
        @test_throws ArgumentError posterior_grid(opt; dims=(1, 3))
    end

    # ── P1-6 expensive constraints (constrained EI) ───────────────────────
    @testset "expensive constraints" begin
        space = ParameterSpace(parameter(:x, 0.0, 1.0))
        # unconstrained optimum at x = 0.9, feasible region x <= 0.6
        constraint = ExpensiveConstraint(:xmax, θ -> θ[1] - 0.6)
        objective = FunctionObjective(θ -> (θ[1] - 0.9)^2; expensive=[constraint])
        strategy = OptimizationStrategy(GaussianProcessModel,
            [Phase(ExpectedImprovementPlus(0.4), 10),
             Phase(ExpectedImprovement(0.0), 6)]; initial_design=6, seed=4, verbose=false)
        res = optimize(space, objective, strategy)
        @test res.best !== nothing
        @test best_parameters(res)[1] <= 0.6 + 1.0e-6
        @test !isempty(observations(res)[1].constraints)

        # constraint values survive tell! and drive the feasibility model
        opt = BayesOptimizer(space, objective, strategy)
        for o in res.observations
            tell!(opt, o.theta, o.value; constraints=o.constraints)
        end
        models = BayesFit._constraint_surrogates(opt)
        @test models !== nothing
        feasible_prob = BayesFit._feasibility_probability(models, [0.2])
        infeasible_prob = BayesFit._feasibility_probability(models, [0.95])
        @test feasible_prob > infeasible_prob
    end
end
