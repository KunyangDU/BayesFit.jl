@testset "checkpoints" begin
    quadratic(θ) = (θ[1] - 0.3)^2 + (θ[2] - 0.7)^2
    space = ParameterSpace(parameter(:x, 0.0, 1.0), parameter(:y, 0.0, 1.0))

    @testset "write and read" begin
        dir = mktempdir()
        path = joinpath(dir, "run.csv")
        strategy = OptimizationStrategy(GaussianProcessModel,
            [Phase(ExpectedImprovementPlus(0.3), 4)]; initial_design=4, seed=9,
            verbose=false, checkpoint=path)
        res = optimize(space, FunctionObjective(quadratic), strategy)

        @test checkpoint_names(path) == ["x", "y"]
        cp = read_checkpoint(path)
        @test length(cp) == 8
        @test cp.names == ["x", "y"]
        @test length(cp.theta[1]) == 2
        @test all(cp.status .== "ok")
        @test length(readlines(path)) == 1 + 8

        rows = resume(path; names=parameter_names(space))
        @test length(rows) == 8
        @test rows[1][1] ≈ cp.theta[1]
        @test rows[1][2] ≈ cp.value[1]
        @test_throws ArgumentError resume(path; names=[:a, :b])

        @test occursin("Checkpoint(8 rows", sprint(show, cp))
    end

    @testset "warm-start rows are written and read back" begin
        dir = mktempdir()
        path1 = joinpath(dir, "run1.csv")
        path2 = joinpath(dir, "run2.csv")
        mkstrategy(path, warm, budget) = OptimizationStrategy(GaussianProcessModel,
            [Phase(ExpectedImprovementPlus(0.3), budget)]; initial_design=3, seed=4,
            verbose=false, checkpoint=path, warm_start=warm)

        res1 = optimize(space, FunctionObjective(quadratic),
            mkstrategy(path1, Tuple{Vector{Float64},Float64}[], 2))
        @test res1.n_evaluations == 5          # 3 design + 2 phase

        resumed = resume(path1; names=parameter_names(space))
        @test length(resumed) == 5

        # the budget counts the injected points: 5 warm + 2 new = 7 total
        res2 = optimize(space, FunctionObjective(quadratic),
            mkstrategy(path2, resumed, 4))
        @test res2.n_evaluations == 7
        # checkpoint 的数值按 10 位有效数字写入，续跑后会有 ~1e-10 的舍入差
        @test res2.best.value <= res1.best.value + 1.0e-9

        cp2 = read_checkpoint(path2)
        @test length(cp2) == 7
        @test count(==("warm"), cp2.status) == 5
        @test count(==("ok"), cp2.status) == 2
        @test length(readlines(path2)) == 1 + 7
    end

    @testset "malformed files" begin
        dir = mktempdir()
        @test_throws ArgumentError read_checkpoint(joinpath(dir, "missing.csv"))
        empty = joinpath(dir, "empty.csv")
        write(empty, "")
        @test_throws ArgumentError read_checkpoint(empty)
        bad = joinpath(dir, "bad.csv")
        write(bad, "iteration,phase\n1,0\n")
        @test_throws ArgumentError read_checkpoint(bad)
    end
end
