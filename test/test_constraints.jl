@testset "constraints" begin
    quadratic(θ) = (θ[1] - 0.7)^2 + (θ[2] - 0.7)^2
    space = ParameterSpace(parameter(:x, 0.0, 1.0), parameter(:y, 0.0, 1.0))

    @testset "constraint predicates" begin
        c = FeasibilityConstraint(:simplex, θ -> θ[1] + θ[2] - 1.0)
        @test satisfied(c, [0.2, 0.2])
        @test !satisfied(c, [0.8, 0.8])
        cb = FeasibilityConstraint(:positive, θ -> θ[1] > 0)
        @test satisfied(cb, [0.1, 0.0])
        v = ValidityConstraint(:finite, out -> all(isfinite, out.E))
        @test satisfied(v, (E=[1.0, 2.0],))
        @test !satisfied(v, (E=[1.0, NaN],))
    end

    @testset "feasibility filtering costs no evaluations" begin
        constraint = FeasibilityConstraint(:simplex, θ -> θ[1] + θ[2] - 1.0)
        strategy = OptimizationStrategy(GaussianProcessModel,
            [Phase(ExpectedImprovementPlus(0.3), 8)]; initial_design=5, seed=21, verbose=false)
        res = optimize(space,
            FunctionObjective(quadratic; feasible=[constraint]), strategy)

        @test length(observations(res)) == 13
        @test all(o -> o.theta[1] + o.theta[2] <= 1.0 + 1e-9, observations(res))
        @test res.n_rejected > 0
        # constrained optimum of this problem is the point on the line closest to (0.7, 0.7)
        @test best_parameters(res)[1] + best_parameters(res)[2] <= 1.0 + 1e-9
        @test best_parameters(res) ≈ [0.5, 0.5] atol = 0.08
    end

    @testset "validity constraints exclude points from the surrogate" begin
        # the forward output is non-physical for θ[1] < 0.5
        forward(θ) = (x=[1.0, 2.0], C=[2θ[1] - 1.0, 4θ[1] - 2.0])
        responses = [CurveResponse(:C, [1.0, 2.0], [0.4, 0.8]; style=:absolute)]
        objective = ResponseObjective(forward, responses, QuadraticLoss(:native);
            validity=[ValidityConstraint(:positive, out -> all(out.C .> 0))])
        strategy = OptimizationStrategy(GaussianProcessModel,
            [Phase(ExpectedImprovementPlus(0.3), 8)]; initial_design=6, seed=8, verbose=false)
        res = optimize(space, objective, strategy)
        @test res.n_invalid > 0                       # some evaluations were rejected
        @test count(o -> o.status === :invalid, observations(res)) == res.n_invalid
        # a successful point must satisfy the constraint
        @test best_parameters(res)[1] > 0.5
        @test best_parameters(res)[1] ≈ 0.7 atol = 0.1
    end

    @testset "fit with constraints" begin
        forward(θ) = (x=[1.0, 2.0], C=[θ[1] + 0.0, θ[1] + 0.0])
        responses = [CurveResponse(:C, [1.0, 2.0], [0.4, 0.4]; style=:absolute)]
        constraint = FeasibilityConstraint(:below_half, θ -> θ[1] - 0.5)
        strategy = OptimizationStrategy(KrigingModel,
            [Phase(ExpectedImprovementPlus(0.3), 6)]; initial_design=5, seed=13, verbose=false)
        res = fit(space, forward, responses; strategy=strategy)
        @test res.best !== nothing
    end
end
