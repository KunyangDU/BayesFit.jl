@testset "acquisitions" begin
    ctx = PoolContext(0.0, 1.0, 0.5, 1.0)     # fmin = 0, sigma_ref = 1, dmin = 0.5, dmin_ref = 1

    @testset "normal distribution helpers" begin
        @test BayesFit.normal_cdf(0.0) ≈ 0.5 atol = 1e-6
        @test BayesFit.normal_cdf(1.959964) ≈ 0.975 atol = 1e-6
        @test BayesFit.normal_cdf(-1.959964) ≈ 0.025 atol = 1e-6
        @test BayesFit.normal_pdf(0.0) ≈ 1 / sqrt(2π)
    end

    @testset "expected improvement" begin
        # EI = sigma * phi(z) when the incumbent is at the mean (d = 0, z = 0)
        @test score(ExpectedImprovement(0.0), 0.0, 1.0, ctx) ≈ 1 / sqrt(2π) atol = 1e-6
        # EI is non-negative everywhere
        for μ in (-2.0, 0.0, 3.0), σ in (0.01, 1.0, 10.0)
            @test score(ExpectedImprovement(0.0), μ, σ, ctx) >= 0.0
        end
        # improving means score higher than worsening
        @test score(ExpectedImprovement(0.0), -1.0, 0.5, ctx) >
              score(ExpectedImprovement(0.0), +1.0, 0.5, ctx)
        # a larger offset xi suppresses the score
        @test score(ExpectedImprovement(0.0), 0.0, 1.0, ctx) >
              score(ExpectedImprovement(1.0), 0.0, 1.0, ctx)
    end

    @testset "expected improvement plus" begin
        @test_throws ArgumentError ExpectedImprovementPlus(0.0)
        # with vanishing exploration the plus variant reduces to plain EI
        @test score(ExpectedImprovementPlus(1.0e-9), 0.0, 0.5, ctx) ≈
              score(ExpectedImprovement(0.0), 0.0, 0.5, ctx) rtol = 1e-6
        # and it never goes negative
        @test score(ExpectedImprovementPlus(0.9), 0.0, 0.2, ctx) >= 0.0
    end

    @testset "confidence bounds and probability" begin
        @test_throws ArgumentError UpperConfidenceBound(0.0)
        @test score(UpperConfidenceBound(2.0), 1.0, 0.5, ctx) ≈ -(1.0 - 1.0)
        @test score(UpperConfidenceBound(2.0), 0.0, 1.0, ctx) ≈ 2.0
        p = score(ProbabilityOfImprovement(0.0), 1.0, 0.5, ctx)
        @test 0.0 <= p <= 1.0
        @test p ≈ BayesFit.normal_cdf(-2.0) atol = 1e-6
    end

    @testset "show methods" begin
        @test occursin("ExpectedImprovement", sprint(show, ExpectedImprovement(0.1)))
        @test occursin("UpperConfidenceBound", sprint(show, UpperConfidenceBound(3.0)))
    end
end
