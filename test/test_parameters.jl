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

    @testset "derived parameters" begin
        space = ParameterSpace(parameter(:J1, 0.6, 1.4), parameter(:δ, 0.5, 1.2),
            derived_parameter(:Jzz, θ -> θ[1] * θ[2]),
            derived_parameter(:Δ, θ -> θ[3] / θ[1]),      # depends on an earlier derived
            parameter(:Hz, 0.2))
        @test dimension(space) == 2                     # derived do not count
        @test parameter_names(space) == [:J1, :δ, :Jzz, :Δ, :Hz]
        @test bounds(space) == ([0.6, 0.5], [1.4, 1.2])
        @test length(free_parameters(space)) == 2

        θ = from_unit(space, [0.5, 0.5])
        @test θ[3] ≈ θ[1] * θ[2]
        @test θ[4] ≈ θ[3] / θ[1]
        @test to_unit(space, θ) ≈ [0.5, 0.5]
        @test θ[5] == 0.2

        @test_throws ArgumentError from_unit(ParameterSpace(parameter(:a, 0.0, 1.0),
            derived_parameter(:bad, θ -> NaN)), [0.5])
        @test_throws ArgumentError ParameterSpace(parameter(:a, 0.0, 1.0),
            derived_parameter(:a, θ -> 1.0))
    end

    @testset "iteration protocol" begin
        space = ParameterSpace(parameter(:a, 0.0, 1.0))
        @test collect(space) == [space[1]]
    end
end
