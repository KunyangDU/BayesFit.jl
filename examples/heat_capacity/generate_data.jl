# 生成"实验"比热数据：ED 精确 E(β) → C = β²Var(ε) → 加噪声
#
#   julia --project=bayes -t 8 bayes/experiments/heat_capacity/generate_data.jl
#
# 输出 data.jld2：稠密 β 网格上的 C_data（带噪声）、C_exact（无噪声）、
# 以及拟合侧使用的散点 β 网格。

using JLD2, Random, Printf

include(joinpath(@__DIR__, "model.jl"))

const TRUTH = (J = 1.0, Δ = 0.8, Hz = 0.2)

# 稠密网格（"实验"测到的温度点）与散点网格（"ED 能算"的温度点）
const BETAS_DENSE = collect(0.4:0.1:6.0)
const BETAS_SCATTER = [0.4, 0.7, 1.0, 1.3, 1.6, 1.9, 2.2, 2.6, 3.0, 3.5, 4.0, 4.7, 5.3, 6.0]

const NOISE_FRACTION = 0.01      # 噪声 = 峰值比热的 1%

function main()
    @printf("ED: 4×4 XXZ, J=%.2f Δ=%.2f Hz=%.2f, %d 个温度点...\n",
        TRUTH.J, TRUTH.Δ, TRUTH.Hz, length(BETAS_DENSE))
    t0 = time()
    evals = ed_spectrum(LATTICE; J=TRUTH.J, Δ=TRUTH.Δ, Hz=TRUTH.Hz)
    @printf("  谱算完: %d 个本征值, %.1f s（基态 %.6f）\n",
        length(evals), time() - t0, evals[1])

    E, C = thermodynamics(evals, BETAS_DENSE)
    σ = NOISE_FRACTION * maximum(C)
    rng = MersenneTwister(20261207)
    C_data = C .+ σ .* randn(rng, length(C))

    peak = argmax(C)
    @printf("  比热峰值 C=%.4f 于 β=%.2f (T=%.3f)；噪声 σ=%.4f (%.1f%%)\n",
        C[peak], BETAS_DENSE[peak], 1 / BETAS_DENSE[peak], σ, 100 * NOISE_FRACTION)

    path = joinpath(@__DIR__, "data.jld2")
    jldsave(path; betas_dense = BETAS_DENSE, betas_scatter = BETAS_SCATTER,
        C_data = C_data, C_exact = C, E_exact = E, sigma = σ,
        truth = TRUTH, noise_fraction = NOISE_FRACTION, n_bonds = length(neighbor(LATTICE)))
    @printf("  写入 %s\n", path)
end

main()
