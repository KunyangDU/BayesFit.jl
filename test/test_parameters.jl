@testset "parameters" begin
    @testset "construction" begin
        fixed = parameter(:a, 1.5)
        @test fixed isa FixedParameter
        @test fixed.value == 1.5
        @test !is_free(fixed)

        free = parameter(:b, 0.0, 2.0)
        @test free isa FreeParameter
        @test is_free(free)
        @test free.lower == 0.0
        @test free.upper == 2.0
        @test free.scale === :linear

        logfree = parameter(:c, 1.0e-3, 1.0e2; scale=:log)
        @test logfree.scale === :log

        @test_throws ArgumentError parameter(:bad, 1.0, 1.0)
        @test_throws ArgumentError parameter(:bad, 2.0, 1.0)
        @test_throws ArgumentError parameter(:bad, -1.0, 1.0; scale=:log)
        @test_throws ArgumentError parameter(:bad, 0.0, 1.0; scale=:sqrt)
        @test_throws ArgumentError ParameterSpace(parameter(:only_fixed, 1.0))
    end

    @testset "space" begin
        space = ParameterSpace(parameter(:a, 0.0, 1.0),
            parameter(:b, 2.0, 8.0; scale=:log),
            parameter(:c, 0.5))
        @test length(space) == 3
        @test dimension(space) == 2
        @test parameter_names(space) == [:a, :b, :c]
        @test free_parameters(space) == [space[1], space[2]]
        @test bounds(space) == ([0.0, 2.0], [1.0, 8.0])

        θ = from_unit(space, [0.25, 0.5])
        @test θ[1] ≈ 0.25
        @test θ[2] ≈ 4.0          # log scale, geometric midpoint
        @test θ[3] == 0.5         # fixed value preserved

        @test to_unit(space, [0.25, 4.0, 0.5]) ≈ [0.25, 0.5]

        # round trip for a log-scaled parameter
        θ2 = [0.7, exp(1.0), 0.5]
        @test from_unit(space, to_unit(space, θ2)) ≈ θ2

        # clamping
        @test from_unit(space, [-1.0, 2.0])[1] == 0.0
    end

    @testset "iteration protocol" begin
        space = ParameterSpace(parameter(:a, 0.0, 1.0))
        @test collect(space) == [space[1]]
    end
end
