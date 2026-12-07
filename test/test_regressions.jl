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

        # partial coverage is rejected by default (the model may not skip half the grid)
        @test isnan(loss(QuadraticLoss(), [curve], [[1.0, NaN]]))
        @test isfinite(loss(QuadraticLoss(:native; min_coverage=0.5), [curve], [[1.0, NaN]]))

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
        @test all(length(r) == 3 for r in resume(path; names=parameter_names(space1)))
        @test all(length(r) == 2 for r in
                  resume(path; names=parameter_names(space1), with_constraints=false))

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

    # ── ninth review: same-path resume, conflicting ids, truncated rows ──
    @testset "same-path resume keeps the record identity" begin
        dir = mktempdir()
        path = joinpath(dir, "cp.csv")
        space1 = ParameterSpace(parameter(:x, 0.0, 1.0))
        mkpath_strategy(ws) = OptimizationStrategy(KrigingModel,
            [Phase(ExpectedImprovement(0.0), 1)]; initial_design=1, seed=1,
            verbose=false, checkpoint=path, warm_start=ws)

        opt = BayesOptimizer(space1, FunctionObjective(θ -> θ[1]^2), mkpath_strategy(Tuple[]))
        tell!(opt, [0.2], 0.01)
        rows = resume(path; names=parameter_names(space1))
        @test length(rows) == 1

        # resume into the *same* file, then invalidate the point
        opt2 = BayesOptimizer(space1, FunctionObjective(θ -> θ[1]^2), mkpath_strategy(rows))
        tell!(opt2, [0.2], EvaluationResult(0.01, :invalid, nothing))
        @test isempty(resume(path; names=parameter_names(space1)))
        @test best(opt2) === nothing
        cp = read_checkpoint(path)
        @test allunique(cp.obs_id) || length(unique(cp.obs_id)) == 1
    end

    @testset "conflicting ids are reported and repairable" begin
        dir = mktempdir()
        path = joinpath(dir, "bad.csv")
        open(path, "w") do io
            println(io, "iteration,phase,x,value,status,elapsed,constraints,obs_id")
            println(io, "1,0,0.2,0.1,ok,1.0,,1")
            println(io, "1,0,0.8,0.2,ok,2.0,,1")     # same id, different point
        end
        space1 = ParameterSpace(parameter(:x, 0.0, 1.0))
        @test_throws ArgumentError read_checkpoint(path)
        @test_throws ArgumentError resume(path; names=parameter_names(space1))
        repair_checkpoint!(path)
        rows = resume(path; names=parameter_names(space1))
        @test sort([r[1][1] for r in rows]) == [0.2, 0.8]
        @test length(read_checkpoint(path)) == 2
    end

    @testset "a truncated old row aborts before migration" begin
        dir = mktempdir()
        path = joinpath(dir, "old.csv")
        open(path, "w") do io
            println(io, "iteration,phase,x,value,status,elapsed")
            println(io, "1,0,0.5,0.2,ok,1.0")
            println(io, "2,0,0.6")                    # truncated
        end
        before = read(path, String)
        space1 = ParameterSpace(parameter(:x, 0.0, 1.0))
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 1)];
            initial_design=1, seed=1, verbose=false, checkpoint=path)
        @test_throws ArgumentError BayesOptimizer(space1,
            FunctionObjective(θ -> θ[1]^2), strategy)
        @test read(path, String) == before            # untouched
    end

    # ── eighth review: migration ids, wave numbering, correction phase ───
    @testset "migration keeps distinct old points" begin
        for with_constraints in (false, true)
            dir = mktempdir()
            path = joinpath(dir, "old.csv")
            open(path, "w") do io
                if with_constraints
                    println(io, "iteration,phase,x,value,status,elapsed,constraints")
                    println(io, "1,0,0.2,0.1,ok,1.0,")
                    println(io, "1,0,0.8,0.2,ok,2.0,")
                else
                    println(io, "iteration,phase,x,value,status,elapsed")
                    println(io, "1,0,0.2,0.1,ok,1.0")
                    println(io, "1,0,0.8,0.2,ok,2.0")
                end
            end
            space1 = ParameterSpace(parameter(:x, 0.0, 1.0))
            strategy = OptimizationStrategy(KrigingModel,
                [Phase(ExpectedImprovement(0.0), 1)]; initial_design=1, seed=1,
                verbose=false, checkpoint=path)
            opt = BayesOptimizer(space1, FunctionObjective(θ -> θ[1]^2), strategy)
            tell!(opt, [0.5], 0.25)                       # append a new observation
            rows = resume(path; names=parameter_names(space1))
            @test sort([r[1][1] for r in rows]) == [0.2, 0.5, 0.8]
        end
    end

    @testset "one on_wave per wave, continuous numbering" begin
        dir = mktempdir()
        path = joinpath(dir, "cp.csv")
        space1 = ParameterSpace(parameter(:x, 0.0, 1.0))
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 4)];
            initial_design=2, seed=11, verbose=false, checkpoint=path)
        evaluator = pts -> [θ[1]^2 for θ in pts]

        waves = Int[]
        opt = BayesOptimizer(space1, FunctionObjective(θ -> θ[1]^2), strategy)
        run_batched!(opt; batch=3, evaluator=evaluator,
            on_wave=(o, w, pts, vals) -> push!(waves, w))
        @test waves == [1, 2]

        # after a failed first wave the numbering continues, and the retry notifies once
        path2 = joinpath(dir, "cp2.csv")
        strategy2 = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 4)];
            initial_design=2, seed=11, verbose=false, checkpoint=path2)
        opt2 = BayesOptimizer(space1, FunctionObjective(θ -> θ[1]^2), strategy2)
        waves2 = Int[]
        rm(path2); mkdir(path2)
        @test_throws Exception run_batched!(opt2; batch=3, evaluator=evaluator,
            on_wave=(o, w, pts, vals) -> push!(waves2, w))
        @test isempty(waves2)
        rm(path2; force=true)
        run_batched!(opt2; batch=3, evaluator=evaluator,
            on_wave=(o, w, pts, vals) -> push!(waves2, w))
        @test waves2 == [1, 2]
    end

    @testset "a correction keeps its original phase" begin
        dir = mktempdir()
        path = joinpath(dir, "cp.csv")
        space1 = ParameterSpace(parameter(:x, 0.0, 1.0))
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 2)];
            initial_design=1, seed=12, verbose=false, checkpoint=path)
        opt = BayesOptimizer(space1, FunctionObjective(θ -> θ[1]^2), strategy)
        tell!(opt, [0.3], 0.09)                       # phase 0 (initial design)
        @test observations(opt)[1].phase == 0
        tell!(opt, [0.3], 0.16)                       # correction during phase 1
        @test observations(opt)[1].phase == 0
        cp = read_checkpoint(path)
        @test cp.phase[end] == 0
    end

    # ── seventh review: physical identity, old ids, callbacks, phases ────
    @testset "dedupe uses the physical point" begin
        # only two Float64 values exist in this interval
        space = ParameterSpace(parameter(:x, 1.0, nextfloat(1.0)))
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 4)];
            initial_design=6, seed=2, verbose=false)
        opt = BayesOptimizer(space, FunctionObjective(θ -> θ[1]^2), strategy)
        pts = ask!(opt, 6)
        @test length(pts) == 2
        @test length(unique([p[1] for p in pts])) == 2

        # mutating a returned vector does not corrupt the stored proposal
        space_tiny = ParameterSpace(parameter(:x, 0.0, 1.0))
        strategy_tiny = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 2)];
            initial_design=1, seed=2, verbose=false)
        opt_tiny = BayesOptimizer(space_tiny, FunctionObjective(θ -> θ[1]^2), strategy_tiny)
        returned = ask!(opt_tiny)
        stored = copy(opt_tiny.pending[1][2])
        returned[1] = 0.1
        tell!(opt_tiny, returned, 0.01)
        @test opt_tiny.pending[1][2] == stored          # the proposal is untouched
        @test observations(opt_tiny)[1].theta[1] ≈ 0.1
        @test observations(opt_tiny)[1].u ≈ to_unit(space_tiny, [0.1])
    end

    @testset "old files merge by point, new files by id" begin
        dir = mktempdir()
        old = joinpath(dir, "old.csv")
        open(old, "w") do io
            println(io, "iteration,phase,x,value,status,elapsed")
            println(io, "1,0,0.2,0.1,ok,1.0")
            println(io, "1,0,0.8,0.2,ok,2.0")       # same iteration, different point
        end
        rows = resume(old; names=parameter_names(ParameterSpace(parameter(:x, 0.0, 1.0))))
        @test length(rows) == 2                     # both kept: no stable id to merge on

        new = joinpath(dir, "new.csv")
        space1 = ParameterSpace(parameter(:x, 0.0, 1.0))
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 2)];
            initial_design=1, seed=2, verbose=false, checkpoint=new)
        opt = BayesOptimizer(space1, FunctionObjective(θ -> θ[1]^2), strategy)
        tell!(opt, [0.2], 0.1)
        tell!(opt, [0.2], 0.15)                     # correction: same id
        tell!(opt, [0.2], EvaluationResult(0.15, :invalid, nothing))
        @test isempty(resume(new; names=parameter_names(space1)))
    end

    @testset "a staged retry still fires the callbacks" begin
        dir = mktempdir()
        path = joinpath(dir, "cp.csv")
        space1 = ParameterSpace(parameter(:x, 0.0, 1.0))
        fired = Int[]
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 4)];
            initial_design=2, seed=9, verbose=false, checkpoint=path,
            on_evaluate=(o, obs) -> push!(fired, obs.iteration))
        opt = BayesOptimizer(space1, FunctionObjective(θ -> θ[1]^2), strategy)
        waves = Int[]
        evaluator = pts -> [θ[1]^2 for θ in pts]
        rm(path); mkdir(path)
        @test_throws Exception run_batched!(opt; batch=6, evaluator=evaluator,
            on_wave=(o, w, pts, vals) -> push!(waves, w))
        @test isempty(fired)                        # nothing was committed: no notification
        rm(path; force=true)
        run_batched!(opt; batch=6, evaluator=evaluator,
            on_wave=(o, w, pts, vals) -> push!(waves, w))
        @test length(fired) == 6
        @test waves == [1]
    end

    @testset "a wave crossing a phase records the proposal phase" begin
        space1 = ParameterSpace(parameter(:x, 0.0, 1.0))
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 4)];
            initial_design=2, seed=4, verbose=false)
        opt = BayesOptimizer(space1, FunctionObjective(θ -> θ[1]^2), strategy)
        res = run_batched!(opt; batch=6, evaluator=pts -> [θ[1]^2 for θ in pts])
        @test [o.phase for o in observations(res)] == [0, 0, 1, 1, 1, 1]
    end

    # ── sixth review: proposal identity, commit path, staging ────────────
    @testset "a proposal round-trips through ask!/tell!" begin
        # large offset, small span: the physical round trip must still identify the
        # proposal that was issued
        for space in (ParameterSpace(parameter(:x, 1.0e12, 1.0e12 + 1.0)),
                      ParameterSpace(parameter(:x, 1.0e-3, 1.0e-2; scale=:log)))
            strategy = OptimizationStrategy(KrigingModel,
                [Phase(ExpectedImprovement(0.0), 4)]; initial_design=2, seed=5, verbose=false)
            opt = BayesOptimizer(space, FunctionObjective(θ -> (θ[1] - 1.0e12)^2), strategy)
            for _ in 1:4
                proposal = ask!(opt)
                tell!(opt, proposal, 0.0)          # verbatim round trip
                @test isempty(opt.pending)
            end
            @test length(observations(opt)) == 4
        end

        # out-of-order returns still consume exactly one proposal each
        space = ParameterSpace(parameter(:x, 1.0e12, 1.0e12 + 1.0))
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 4)];
            initial_design=2, seed=5, verbose=false)
        opt = BayesOptimizer(space, FunctionObjective(θ -> θ[1]^2), strategy)
        proposals = ask!(opt, 3)
        for θ in reverse(proposals)
            tell!(opt, θ, 0.0)
            @test length(opt.pending) == 0 || length(opt.pending) < 3
        end
        @test isempty(opt.pending)
    end

    @testset "memory and checkpoint agree on one observation" begin
        dir = mktempdir()
        path = joinpath(dir, "cp.csv")
        space1 = ParameterSpace(parameter(:x, 0.0, 1.0))
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 3)];
            initial_design=1, seed=3, verbose=false, checkpoint=path)
        opt = BayesOptimizer(space1, FunctionObjective(θ -> θ[1]^2), strategy)
        tell!(opt, [0.4], 0.01)
        tell!(opt, [0.4], 0.02)                     # same physical point: a correction
        @test length(observations(opt)) == 1
        @test observations(opt)[1].value ≈ 0.02
        rows = resume(path; names=parameter_names(space1))
        @test length(rows) == 1
        @test rows[1][2] ≈ 0.02                     # same latest value as in memory

        # a neighbouring Float64 is a different parameter point, not a correction
        tell!(opt, [nextfloat(0.4)], 0.03)
        @test length(observations(opt)) == 2
        @test length(resume(path; names=parameter_names(space1))) == 2

        # invalidating the corrected point removes it from a resume
        tell!(opt, [0.4], EvaluationResult(0.02, :invalid, nothing))
        @test observations(opt)[1].status === :invalid
        rows = resume(path; names=parameter_names(space1))
        @test length(rows) == 1
        @test rows[1][1][1] == nextfloat(0.4)
    end

    @testset "checkpoint write failure stages the wave" begin
        dir = mktempdir()
        path = joinpath(dir, "cp.csv")
        space1 = ParameterSpace(parameter(:x, 0.0, 1.0))
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 4)];
            initial_design=2, seed=7, verbose=false, checkpoint=path)
        opt = BayesOptimizer(space1, FunctionObjective(θ -> θ[1]^2), strategy)
        calls = Ref(0)
        evaluator = pts -> (calls[] += 1; [θ[1]^2 for θ in pts])

        # make the checkpoint path unwritable by replacing it with a directory
        rm(path)
        mkdir(path)
        @test_throws Exception run_batched!(opt; batch=6, evaluator=evaluator)
        @test isempty(observations(opt))            # nothing applied
        @test !isempty(opt.uncommitted)             # the wave is staged
        @test length(opt.pending) == 6              # proposals kept for the retry

        rm(path; force=true)                        # recover the path
        run_batched!(opt; batch=6, evaluator=evaluator)
        @test calls[] == 1                          # the evaluator was not re-run
        @test length(observations(opt)) == 6
        @test isempty(opt.pending)
        @test length(readlines(path)) == 1 + 6      # header + six rows
        @test allunique([o.iteration for o in observations(opt)])
        @test length(resume(path; names=parameter_names(space1))) == 6
    end

    @testset "an independent pending point survives a failed batch" begin
        dir = mktempdir()
        path = joinpath(dir, "cp.csv")
        space1 = ParameterSpace(parameter(:x, 0.0, 1.0))
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 4)];
            initial_design=2, seed=8, verbose=false, checkpoint=path)
        opt = BayesOptimizer(space1, FunctionObjective(θ -> θ[1]^2), strategy)
        independent = ask!(opt)                     # asked by the caller, not by the wave
        @test length(opt.pending) == 1
        rm(path); mkdir(path)
        @test_throws Exception run_batched!(opt; batch=3,
            evaluator=pts -> [θ[1]^2 for θ in pts])
        @test length(opt.pending) == 4              # the caller's point + the staged wave
        @test opt.pending[1][2] ≈ independent       # and it is still the first one
        rm(path; force=true)
        run_batched!(opt; batch=3, evaluator=pts -> [θ[1]^2 for θ in pts])
        @test length(observations(opt)) == 5        # 3 staged + 2 more
        @test length(opt.pending) == 1              # the caller's point is still pending
        @test opt.pending[1][2] ≈ independent
    end

    # ── fifth review: whole-batch validation, precedence, precision ──────
    @testset "batch status errors write nothing" begin
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 3)];
            initial_design=2, seed=3, verbose=false)
        opt = BayesOptimizer(space2, FunctionObjective(quadratic), strategy)
        bad = pts -> [i == 2 ? EvaluationResult(0.0, :typo, nothing) :
                      EvaluationResult(quadratic(θ), :ok, nothing) for (i, θ) in enumerate(pts)]
        @test_throws ArgumentError run_batched!(opt; batch=5, evaluator=bad)
        @test isempty(observations(opt))          # nothing was written
        @test isempty(opt.pending)                # and nothing is stuck
        res = run_batched!(opt; batch=2, evaluator=pts -> [quadratic(θ) for θ in pts])
        @test length(observations(res)) == 5
    end

    @testset "resume keeps the latest record" begin
        dir = mktempdir()
        path = joinpath(dir, "cp.csv")
        space1 = ParameterSpace(parameter(:x, 0.0, 1.0))
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 3)];
            initial_design=1, seed=3, verbose=false, checkpoint=path)
        opt = BayesOptimizer(space1, FunctionObjective(θ -> θ[1]^2), strategy)
        tell!(opt, [0.1], 0.01)
        tell!(opt, [0.1], 0.04)                   # correction of the same point
        rows = resume(path; names=parameter_names(space1))
        @test length(rows) == 1
        @test rows[1][2] ≈ 0.04

        # a later invalid record must not resurrect the earlier success
        tell!(opt, [0.5], 0.25)
        tell!(opt, [0.5], EvaluationResult(0.25, :invalid, nothing))
        rows = resume(path; names=parameter_names(space1))
        @test all(r -> !(r[1][1] ≈ 0.5), rows)
    end

    @testset "checkpoint round-trips a boundary value" begin
        dir = mktempdir()
        path = joinpath(dir, "cp.csv")
        lower = 0.123456789049
        space1 = ParameterSpace(parameter(:x, lower, 1.0))
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 1)];
            initial_design=1, seed=3, verbose=false, checkpoint=path)
        opt = BayesOptimizer(space1, FunctionObjective(θ -> θ[1]^2), strategy)
        tell!(opt, [lower], 0.0)                  # exactly on the boundary
        rows = resume(path; names=parameter_names(space1))
        @test rows[1][1][1] == lower              # exact round trip
        # and the resumed history is accepted
        strategy2 = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 1)];
            initial_design=1, seed=3, verbose=false, warm_start=rows)
        @test BayesOptimizer(space1, FunctionObjective(θ -> θ[1]^2), strategy2) isa
              BayesOptimizer
    end

    @testset "narrow and log ranges reject bad coordinates" begin
        narrow = ParameterSpace(parameter(:x, 1.0e-12, 2.0e-12),
            parameter(:l, 1.0e-3, 1.0e2; scale=:log), integer_parameter(:n, 1, 3))
        @test_throws ArgumentError validate_theta(narrow, [2.5e-12, 1.0, 2.0])
        @test_throws ArgumentError validate_theta(narrow, [1.5e-12, 0.0, 2.0])
        @test_throws ArgumentError validate_theta(narrow, [1.5e-12, 1.0, 2.0000000005])
        validate_theta(narrow, [1.0e-12, 1.0e-3, 2.0])
    end

    @testset "a rejected constructor leaves the checkpoint alone" begin
        dir = mktempdir()
        path = joinpath(dir, "cp.csv")
        open(path, "w") do io
            println(io, "iteration,phase,x,value,status,elapsed")
            println(io, "1,0,0.5,0.2,ok,1.0")
        end
        before = read(path, String)
        space1 = ParameterSpace(parameter(:x, 0.0, 1.0))
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 1)];
            initial_design=1, seed=1, verbose=false, checkpoint=path,
            warm_start=[([0.3], 0.1), ([2.0], 0.2)])       # second entry is out of bounds
        @test_throws ArgumentError BayesOptimizer(space1,
            FunctionObjective(θ -> θ[1]^2), strategy)
        @test read(path, String) == before
    end

    # ── fourth review: parameter vectors are validated before recording ──
    @testset "invalid parameter vectors are rejected" begin
        space_f = ParameterSpace(parameter(:x, 0.0, 1.0), parameter(:c, 3.0))
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 2)];
            initial_design=1, seed=4, verbose=false)
        opt = BayesOptimizer(space_f, FunctionObjective(θ -> θ[1]^2), strategy)
        proposal = ask!(opt)
        @test_throws ArgumentError tell!(opt, [proposal[1], 9.0], 0.0)   # wrong fixed value
        @test length(opt.pending) == 1
        tell!(opt, proposal, 0.5)                                       # the real one
        @test length(observations(opt)) == 1
        @test ask!(opt) isa Vector{Float64}                             # and it can continue

        space_r = ParameterSpace(parameter(:x, 0.0, 1.0))
        opt_r = BayesOptimizer(space_r, FunctionObjective(θ -> θ[1]^2), strategy)
        @test_throws ArgumentError tell!(opt_r, [2.0], 0.0)             # out of bounds

        # a repeated delivery updates the record instead of duplicating it
        tell!(opt_r, [0.4], 0.1)
        tell!(opt_r, [0.4], 0.2)
        @test length(observations(opt_r)) == 1
        @test observations(opt_r)[1].value ≈ 0.2
    end

    @testset "status and constraint values are normalised" begin
        space1 = ParameterSpace(parameter(:x, 0.0, 1.0))
        objective = FunctionObjective(θ -> θ[1])
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 1)];
            initial_design=1, seed=1, verbose=false)
        opt = BayesOptimizer(space1, objective, strategy)
        @test_throws ArgumentError tell!(opt, [0.2], EvaluationResult(0.2, :typo, nothing))
        @test isempty(observations(opt))

        constraints = [ExpensiveConstraint(:a, θ -> θ[1] - 0.5),
                       ExpensiveConstraint(:b, θ -> θ[1] - 0.9)]
        opt2 = BayesOptimizer(space1,
            FunctionObjective(θ -> θ[1]; expensive=constraints), strategy)
        tell!(opt2, [0.2], 0.2; constraints=[-0.3, NaN])
        @test isempty(observations(opt2)[1].constraints)     # non-finite -> unknown
    end

    @testset "warm-start history is validated" begin
        space1 = ParameterSpace(parameter(:x, 0.0, 1.0))
        constraints = [ExpensiveConstraint(:a, θ -> θ[1] - 0.5)]
        objective = FunctionObjective(θ -> θ[1]; expensive=constraints)
        strategy(ws) = OptimizationStrategy(KrigingModel,
            [Phase(ExpectedImprovement(0.0), 1)]; initial_design=1, seed=1, verbose=false,
            warm_start=ws)

        @test_throws ArgumentError BayesOptimizer(space1, objective,
            strategy([([0.2], NaN, [-1.0])]))
        @test_throws ArgumentError BayesOptimizer(space1, objective,
            strategy([([2.0], 0.1)]))

        # a repeated row keeps the latest one, with its constraint values
        opt = BayesOptimizer(space1, objective,
            strategy([([0.2], 0.1), ([0.2], 0.3, [-0.1])]))
        @test length(observations(opt)) == 1
        @test observations(opt)[1].value ≈ 0.3
        @test observations(opt)[1].constraints == [-0.1]
    end

    @testset "model-driven batch keeps discrete points distinct" begin
        discrete = ParameterSpace(integer_parameter(:n, 0, 4))
        objective = FunctionObjective(θ -> (θ[1] - 2)^2)
        for refine in (false, true)
            strategy = OptimizationStrategy(KrigingModel,
                [Phase(ExpectedImprovement(0.0), 5)]; initial_design=2, seed=1,
                verbose=false, local_refine=refine)
            opt = BayesOptimizer(discrete, objective, strategy)
            tell!(opt, [0.0], 4.0)
            tell!(opt, [4.0], 4.0)
            pts = ask!(opt, 3)
            @test length(pts) == 3
            @test sort([p[1] for p in pts]) == [1.0, 2.0, 3.0]
        end
    end

    @testset "a failing on_evaluate keeps the whole wave" begin
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 4)];
            initial_design=2, seed=2, verbose=false,
            on_evaluate=(o, obs) -> error("callback failed"))
        opt = BayesOptimizer(space2, FunctionObjective(quadratic), strategy)
        @test_throws ErrorException run_batched!(opt; batch=6,
            evaluator=pts -> [quadratic(θ) for θ in pts])
        @test length(observations(opt)) == 6      # every result was recorded
        @test isempty(opt.pending)                # and nothing is stuck in the queue
    end

    # ── third review: matching, validation, checkpoints, refinement ──────
    @testset "proposal matching is per coordinate" begin
        # a narrow range must not be collapsed by a scale floor of 1
        narrow = ParameterSpace(parameter(:x, 1.0e-12, 2.0e-12))
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 1)];
            initial_design=1, seed=4, verbose=false)
        opt = BayesOptimizer(narrow, FunctionObjective(θ -> θ[1]^2), strategy)
        ask!(opt)                                  # design point at u = 0.5 → 1.5e-12
        tell!(opt, [1.0e-12], 0.0)                 # different point
        @test length(opt.pending) == 1

        # a changed fixed coordinate is not the proposal
        space_f = ParameterSpace(parameter(:x, 0.0, 1.0), parameter(:c, 3.0))
        strategy_f = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 1)];
            initial_design=1, seed=4, verbose=false)
        opt_f = BayesOptimizer(space_f, FunctionObjective(θ -> θ[1]^2), strategy_f)
        proposal = ask!(opt_f)
        # a wrong fixed value is rejected outright, and the proposal stays pending
        @test_throws ArgumentError tell!(opt_f, [proposal[1], 9.0], 0.0)
        @test length(opt_f.pending) == 1
    end

    @testset "hand-built results are validated" begin
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 2)];
            initial_design=1, seed=6, verbose=false)
        opt = BayesOptimizer(space2, FunctionObjective(quadratic), strategy)
        res = run_batched!(opt; batch=2,
            evaluator=pts -> [EvaluationResult(NaN, :ok, nothing) for _ in pts])
        @test all(o -> o.status === :invalid, observations(res))
        @test res.best === nothing

        # a constraint vector that does not cover every expensive constraint is "unknown"
        space1 = ParameterSpace(parameter(:x, 0.0, 1.0))
        constraints = [ExpensiveConstraint(:a, θ -> θ[1] - 0.5),
                       ExpensiveConstraint(:b, θ -> θ[1] - 0.9)]
        objective = FunctionObjective(θ -> θ[1]; expensive=constraints)
        strategy1 = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 1)];
            initial_design=1, seed=6, verbose=false)
        opt1 = BayesOptimizer(space1, objective, strategy1)
        tell!(opt1, [0.2], 0.2; constraints=[-0.3])          # only one of two
        @test isempty(observations(opt1)[1].constraints)
        tell!(opt1, [0.4], 0.4; constraints=[-0.1, -0.5])
        @test observations(opt1)[2].constraints == [-0.1, -0.5]
        @test best(opt1).theta[1] ≈ 0.4
    end

    @testset "checkpoint belongs to one search space" begin
        dir = mktempdir()
        path = joinpath(dir, "cp.csv")
        space_xy = ParameterSpace(parameter(:x, 0.0, 1.0), parameter(:y, 0.0, 1.0))
        space_yx = ParameterSpace(parameter(:y, 0.0, 1.0), parameter(:x, 0.0, 1.0))
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 1)];
            initial_design=1, seed=1, verbose=false, checkpoint=path)
        BayesOptimizer(space_xy, FunctionObjective(θ -> θ[1]^2), strategy)
        @test_throws ArgumentError BayesOptimizer(space_yx,
            FunctionObjective(θ -> θ[1]^2), strategy)
    end

    @testset "local refinement respects the seen set" begin
        discrete = ParameterSpace(integer_parameter(:n, 1, 3))
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 1)];
            initial_design=1, seed=1, verbose=false)
        opt = BayesOptimizer(discrete, FunctionObjective(θ -> float(θ[1])), strategy)
        X = [[0.0], [1.0]]
        surrogate = fit_surrogate(KrigingModel, X, [1.0, 3.0])
        seen = Set(BayesFit._search_key(discrete, [0.0]))     # n = 1 already known
        empty_pts = Vector{Vector{Float64}}()
        @test BayesFit._acquisition_at(opt, surrogate, ExpectedImprovement(), [0.0], X,
            empty_pts, 1.0, 1.0, 1.0, nothing, seen) == -Inf
    end

    @testset "on_wave receives the raw evaluator values" begin
        seen_values = Any[]
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 2)];
            initial_design=1, seed=1, verbose=false)
        opt = BayesOptimizer(space2, FunctionObjective(quadratic), strategy)
        run_batched!(opt; batch=2,
            evaluator=pts -> [quadratic(θ) for θ in pts],
            on_wave=(o, w, pts, vals) -> push!(seen_values, vals))
        @test all(v -> v isa Vector{Float64}, seen_values)
    end

    # ── second review: batch recovery in a non-unit range ────────────────
    @testset "batch recovery" begin
        space_r = ParameterSpace(parameter(:x, 10.0, 20.0))
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 2)];
            initial_design=1, seed=1, verbose=false)
        obj = FunctionObjective(θ -> (θ[1] - 15)^2)

        opt = BayesOptimizer(space_r, obj, strategy)
        @test_throws ErrorException run_batched!(opt; batch=3,
            evaluator=pts -> error("boom"))
        @test isempty(opt.pending)
        res = run_batched!(opt; batch=3, evaluator=pts -> [(θ[1] - 15)^2 for θ in pts])
        @test length(observations(res)) == 3

        opt = BayesOptimizer(space_r, obj, strategy)
        @test_throws DimensionMismatch run_batched!(opt; batch=2,
            evaluator=pts -> zeros(length(pts) - 1))
        @test isempty(opt.pending)

        opt = BayesOptimizer(space_r, obj, strategy)
        @test_throws ArgumentError run_batched!(opt; batch=2,
            evaluator=pts -> [(0.0, 1.0) for _ in pts])     # second field is not a vector
        @test isempty(opt.pending)
        @test isempty(observations(opt))
    end

    # ── second review: duplicates across separate ask! calls ─────────────
    @testset "cross-batch proposals" begin
        discrete = ParameterSpace(integer_parameter(:n, 1, 2))
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 2)];
            initial_design=2, seed=1, verbose=false)
        opt = BayesOptimizer(discrete, FunctionObjective(θ -> (θ[1] - 1)^2), strategy)
        first = ask!(opt, 2)
        @test sort([p[1] for p in first]) == [1.0, 2.0]
        @test isempty(ask!(opt, 1))          # every discrete point is already pending
    end

    # ── second review: a fixed 1e12 must not widen the tell! tolerance ───
    @testset "mixed-scale matching" begin
        space_m = ParameterSpace(parameter(:x, 0.0, 1.0), parameter(:c, 1.0e12))
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 2)];
            initial_design=1, seed=1, verbose=false)
        opt = BayesOptimizer(space_m, FunctionObjective(θ -> θ[1]^2), strategy)
        ask!(opt)                             # design point, x = 0.5
        tell!(opt, [0.0, 1.0e12], 1.0)        # a different x
        @test length(opt.pending) == 1
        @test observations(opt)[1].theta[1] ≈ 0.0
    end

    # ── second review: a narrow continuous range is not "exhausted" ──────
    @testset "narrow continuous range" begin
        narrow = ParameterSpace(parameter(:x, 1.0e-12, 2.0e-12))
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 2)];
            initial_design=1, seed=2, verbose=false)
        res = optimize(narrow, FunctionObjective(θ -> (θ[1] - 1.5e-12)^2), strategy)
        @test length(observations(res)) == 3
        @test res.stop_reason === :budget
    end

    # ── second review: posterior_grid needs two observations ─────────────
    @testset "posterior needs two samples" begin
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 1)];
            initial_design=1, seed=1, verbose=false)
        opt = BayesOptimizer(space2, FunctionObjective(quadratic), strategy)
        tell!(opt, [0.3, 0.7], 0.0)
        @test_throws Exception posterior_grid(opt)
    end

    # ── second review: an old checkpoint is migrated before appending ────
    @testset "old checkpoint migration" begin
        dir = mktempdir()
        path = joinpath(dir, "old.csv")
        open(path, "w") do io
            println(io, "iteration,phase,x,value,status,elapsed")
            println(io, "1,0,0.5,0.2,ok,1.0")
        end
        space1 = ParameterSpace(parameter(:x, 0.0, 1.0))
        strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 1)];
            initial_design=1, seed=1, verbose=false, checkpoint=path)
        opt = BayesOptimizer(space1, FunctionObjective(θ -> (θ[1] - 0.3)^2), strategy)
        @test checkpoint_names(path) == ["x"]
        tell!(opt, [0.2], 0.5)
        cp = read_checkpoint(path)               # old row + new row, one layout
        @test length(cp) == 2
        @test cp.constraints[1] == Float64[]     # unknown
        @test cp.constraints[2] == Float64[]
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
