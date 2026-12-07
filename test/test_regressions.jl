@testset "regressions from the 2026-12-07 review" begin
    quadratic(θ) = (θ[1] - 0.3)^2 + (θ[2] - 0.7)^2
    space2 = ParameterSpace(parameter(:x, 0.0, 1.0), parameter(:y, 0.0, 1.0))

    # ── P1: a prediction with no usable point is an invalid evaluation ────
    @testset "missing predictions" begin
        curve = CurveResponse(:c, [1.0, 2.0], [1.0, 2.0])
        @test isnan(loss(QuadraticLoss(), [curve], [[NaN, NaN]]))
        objective = ResponseObjective(θ -> (x = [1.0, 2.0], c = [NaN, NaN]), [curve],
            QuadraticLoss())
        result = evaluate(objective, [0.5])
        @test result.status === :invalid
        @test result.value == objective.failure_value

        # partial coverage still gives a finite loss
        @test isfinite(loss(QuadraticLoss(), [curve], [[1.0, NaN]]))

        # a zero scalar target is usable with :absolute (natural units)
        zero = ScalarResponse(:y, 0.0; style=:absolute)
        @test loss(QuadraticLoss(:native), [zero], [[1.0]]) == 1.0
        @test loss(QuadraticLoss(:native), [zero], [[0.0]]) == 0.0
        # ... but :relative on a zero target is undefined, not silently perfect
        @test isnan(loss(QuadraticLoss(), [ScalarResponse(:y, 0.0; style=:relative)], [[1.0]]))
    end

    # ── P1: an asynchronous result must not consume the wrong proposal ────
    @testset "async tell! matching" begin
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 2)];
            initial_design=2, seed=3, verbose=false)
        opt = BayesOptimizer(space2, FunctionObjective(quadratic), strategy)
        proposal = ask!(opt)
        @test length(opt.pending) == 1

        other = [0.11, 0.77]
        tell!(opt, other, 1.0)
        @test length(opt.pending) == 1                  # untouched
        @test observations(opt)[1].theta ≈ other        # recorded as it was
        @test observations(opt)[1].u ≈ to_unit(space2, other)

        tell!(opt, proposal, 0.5)                       # the real result
        @test isempty(opt.pending)
        @test length(observations(opt)) == 2
    end

    # ── P1: discrete spaces must not repeat points or overrun the budget ──
    @testset "discrete space exhaustion" begin
        discrete = ParameterSpace(integer_parameter(:n, 1, 3))
        strategy = OptimizationStrategy(KrigingModel,
            [Phase(ExpectedImprovement(0.0), 3)]; initial_design=3, seed=1, verbose=false)
        res = optimize(discrete, FunctionObjective(θ -> (θ[1] - 2)^2), strategy)
        @test sort([o.theta[1] for o in observations(res)]) == [1.0, 2.0, 3.0]
        @test res.stop_reason === :exhausted
        @test best_parameters(res) == [2.0]
    end

    # ── P1: the batch driver accepts EvaluationResult and recovers ────────
    @testset "batch results and evaluator failures" begin
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 4)];
            initial_design=2, seed=5, verbose=false)

        opt = BayesOptimizer(space2, FunctionObjective(quadratic), strategy)
        res = run_batched!(opt; batch=2, evaluator=pts ->
            [EvaluationResult(quadratic(θ), :ok, nothing) for θ in pts])
        @test res.n_evaluations == 6
        @test all(o -> o.status === :ok, observations(res))

        opt2 = BayesOptimizer(space2, FunctionObjective(quadratic), strategy)
        @test_throws ErrorException run_batched!(opt2; batch=3,
            evaluator=pts -> error("scheduler died"))
        @test isempty(opt2.pending)                     # budget released
        @test isempty(observations(opt2))
        res2 = run_batched!(opt2; batch=2, evaluator=pts -> [quadratic(θ) for θ in pts])
        @test length(observations(res2)) == 6

        # a malformed element is a programming error, caught before any tell!
        opt3 = BayesOptimizer(space2, FunctionObjective(quadratic), strategy)
        @test_throws ArgumentError run_batched!(opt3; batch=2,
            evaluator=pts -> Any["oops" for _ in pts])
    end

    # ── P1: checkpoints keep expensive-constraint values ─────────────────
    @testset "checkpoint keeps constraints" begin
        dir = mktempdir()
        path = joinpath(dir, "cp.csv")
        space1 = ParameterSpace(parameter(:x, 0.0, 1.0))
        constraint = ExpensiveConstraint(:xmax, θ -> θ[1] - 0.6)
        objective = FunctionObjective(θ -> θ[1]; expensive=[constraint])
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 2)];
            initial_design=1, seed=3, verbose=false, checkpoint=path)
        res = optimize(space1, objective, strategy)

        rows = resume(path; names=parameter_names(space1), with_constraints=true)
        @test length(rows) == length(observations(res))
        @test all(length(r) == 3 && length(r[3]) == 1 for r in rows)
        @test sort([r[1][1] for r in rows]) ≈ sort([o.theta[1] for o in observations(res)])
        @test all(length(r) == 2 for r in resume(path; names=parameter_names(space1)))

        # a checkpoint written before the column existed still parses and reports "unknown"
        old = joinpath(dir, "old.csv")
        open(old, "w") do io
            println(io, "iteration,phase,x,value,status,elapsed")
            println(io, "1,0,0.5,0.2,ok,1.0")
        end
        @test checkpoint_names(old) == ["x"]
        @test read_checkpoint(old).constraints == [Float64[]]
        @test resume(old; with_constraints=true)[1][3] == Float64[]
    end

    # ── expensive constraints can be read off the forward output ─────────
    @testset "constraints from the forward output" begin
        space1 = ParameterSpace(parameter(:x, 0.0, 1.0))
        responses = [CurveResponse(:c, [1.0, 2.0], [1.0, 2.0])]
        forward = θ -> (x = [1.0, 2.0], c = [θ[1], θ[1]], trunc = θ[1] - 0.5)
        constraint = ExpensiveConstraint(:trunc, out -> out.trunc; from_output=true)
        objective = ResponseObjective(forward, responses, QuadraticLoss();
            expensive=[constraint])
        result = evaluate(objective, [0.9])
        @test result.status === :ok
        @test result.constraints == [0.4]
    end

    # ── P1: unknown constraint values are not "feasible" ─────────────────
    @testset "unknown constraints are not feasible" begin
        space1 = ParameterSpace(parameter(:x, 0.0, 1.0))
        constraint = ExpensiveConstraint(:xmax, θ -> θ[1] - 0.6)
        objective = FunctionObjective(θ -> θ[1]; expensive=[constraint])
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 1)];
            initial_design=1, seed=2, verbose=false,
            warm_start=[([0.2], 0.1)])                  # unknown constraint values
        opt = BayesOptimizer(space1, objective, strategy)
        tell!(opt, [0.4], 0.4; constraints=[-0.2])      # known feasible, worse value
        @test best(opt).theta[1] == 0.4
    end
end
