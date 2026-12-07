@testset "responses" begin
    x = [0.1, 0.2, 0.5]
    y = [1.0, 2.0, 3.0]

    @testset "construction" begin
        r = CurveResponse(:E, x, y)
        @test r.name === :E
        @test r.weight == 1.0
        @test r.style === :relative
        @test r.sense === :equal
        @test r.sigma === nothing
        @test_throws DimensionMismatch CurveResponse(:E, x, y[1:2])
        @test_throws ArgumentError CurveResponse(:E, x, y; style=:nonsense)
        @test_throws ArgumentError CurveResponse(:E, x, y; sense=:nonsense)
        @test_throws ArgumentError CurveResponse(:E, x, y; style=:sigma)
        @test_throws DimensionMismatch CurveResponse(:E, x, y; sigma=[1.0, 2.0])
        @test_throws DimensionMismatch CurveResponse(:E, x, y; covariance=zeros(2, 2))
        @test_throws ArgumentError CurveResponse(:E, x, y; sigma=ones(3), covariance=ones(3, 3))

        s = ScalarResponse(:E0, -1.5; weight=2.0)
        @test s.y == -1.5
        @test s.weight == 2.0
        @test_throws ArgumentError ScalarResponse(:E0, 1.0; style=:sigma)
    end

    @testset "predictions from named tuples" begin
        out = (x=x, E=y)
        @test predictions(out, CurveResponse(:E, x, y)) == y
        @test predictions(out, CurveResponse(:E, x, y); interpolation=:forward) == y
        @test predictions(out, ScalarResponse(:E0, 0.0; extract=o -> sum(o.E))) == [6.0]

        # no x grid in the output: exact length match required
        @test predictions((E=y,), CurveResponse(:E, collect(1.0:3), y)) == y
        @test_throws DimensionMismatch predictions((E=y,), CurveResponse(:E, [1.0, 2.0], y[1:2]))
    end

    @testset "predictions from dicts" begin
        out = Dict("x" => x, "E" => y)
        @test predictions(out, CurveResponse(:E, x, y)) == y
        out2 = Dict(:x => x, :E => y)
        @test predictions(out2, CurveResponse(:E, x, y)) == y
    end

    @testset "interpolation" begin
        out = (x=[0.0, 1.0], E=[0.0, 2.0])
        r = CurveResponse(:E, [0.25, 0.5], [0.5, 1.0])
        @test predictions(out, r; interpolation=:forward) ≈ [0.5, 1.0]
        # outside the forward range -> NaN
        r2 = CurveResponse(:E, [2.0], [4.0])
        @test isnan(predictions(out, r2; interpolation=:forward)[1])
        @test_throws DimensionMismatch predictions(out, r; interpolation=:exact)
    end

    @testset "extract" begin
        out = (x=x, E=y)
        r = CurveResponse(:scaled, x, 2y; extract=o -> (o.x, 2 .* o.E))
        @test predictions(out, r) == 2y
        s = ScalarResponse(:integral, 6.0; extract=o -> sum(o.E))
        @test predictions(out, s) == [6.0]
    end
end
