@testset "losses" begin
    @testset "relative and absolute" begin
        y = [1.0, 2.0, 4.0]
        r_rel = CurveResponse(:c, 1.0:3.0, y; style=:relative)
        r_abs = CurveResponse(:c, 1.0:3.0, y; style=:absolute)
        pred = y .* 1.1

        res = residuals(QuadraticLoss(), r_rel, pred)
        @test res ≈ fill(-0.1, 3) atol = 1e-12
        @test loss(QuadraticLoss(:native), [r_rel], [pred]) ≈ 0.01

        res_abs = residuals(QuadraticLoss(), r_abs, pred)
        @test all(isfinite, res_abs)
        @test loss(QuadraticLoss(:native), [r_abs], [pred]) ≈
              sum(((y .- pred) ./ 4.0) .^ 2) / 3
    end

    @testset "log10 design" begin
        y = [1.0, 2.0]
        r = CurveResponse(:c, [1.0, 2.0], y; style=:absolute)
        native = loss(QuadraticLoss(:native), [r], [y .* 1.1])
        logged = loss(QuadraticLoss(:log10), [r], [y .* 1.1])
        @test logged ≈ log10(native)
    end

    @testset "inequality responses" begin
        y = [1.0, 2.0]
        x = [1.0, 2.0]
        upper = CurveResponse(:c, x, y; style=:absolute, sense=:upper)
        lower = CurveResponse(:c, x, y; style=:absolute, sense=:lower)

        # below the upper bound: satisfied -> zero residual
        @test all(==(0.0), residuals(QuadraticLoss(), upper, [0.5, 1.0]))
        # above it: penalized
        @test !all(==(0.0), residuals(QuadraticLoss(), upper, [1.5, 2.5]))
        # lower bound mirror image
        @test all(==(0.0), residuals(QuadraticLoss(), lower, [1.5, 2.5]))
        @test !all(==(0.0), residuals(QuadraticLoss(), lower, [0.5, 1.0]))
    end

    @testset "sigma weighting" begin
        y = [1.0, 2.0]
        sigma = [0.1, 0.2]
        r = CurveResponse(:c, [1.0, 2.0], y; style=:sigma, sigma=sigma)
        pred = y .+ sigma
        @test residuals(QuadraticLoss(), r, pred) ≈ [-1.0, -1.0]
        @test loss(QuadraticLoss(:native), [r], [pred]) ≈ 1.0
    end

    @testset "covariance" begin
        y = [1.0, 2.0]
        pred = [1.1, 1.9]
        Σ = [1.0 0.6; 0.6 1.0]
        r = CurveResponse(:c, [1.0, 2.0], y; style=:absolute, covariance=Σ)
        diff = y .- pred
        expected = (diff' * (Σ \ diff)) / 2
        @test loss(QuadraticLoss(:native), [r], [pred]) ≈ expected atol = 1e-12

        # NaN reference points drop the corresponding covariance rows/columns
        y2 = [1.0, NaN]
        r2 = CurveResponse(:c, [1.0, 2.0], y2; style=:absolute, covariance=Σ)
        @test loss(QuadraticLoss(:native), [r2], [pred]) ≈ diff[1]^2 atol = 1e-12
    end

    @testset "per-response normalization" begin
        # a 100-point curve must not swamp a scalar response of equal weight
        ycurve = fill(1.0, 100)
        curve = CurveResponse(:curve, collect(1.0:100), ycurve; style=:relative)
        scalar = ScalarResponse(:scalar, 1.0; style=:relative)
        pred_curve = fill(1.1, 100)
        pred_scalar = [2.0]
        L = loss(QuadraticLoss(:native), [curve, scalar], [pred_curve, pred_scalar])
        @test L ≈ (0.1^2 + 1.0^2) / 2
    end

    @testset "NaN handling" begin
        r = CurveResponse(:c, [1.0, 2.0, 3.0], [1.0, NaN, 3.0]; style=:relative)
        res = residuals(QuadraticLoss(), r, [2.0, 2.0, 2.0])
        @test isnan(res[2])
        @test res[1] ≈ -1.0
    end
end
