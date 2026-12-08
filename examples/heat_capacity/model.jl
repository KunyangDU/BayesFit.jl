# 物理层：4×4 XXZ 模型的精确对角化、热力学量与"稀疏 E → 样条 → 比热"
#
# 数据侧（generate_data.jl）：用 ED 谱算**连续**的 E(β)，再用精确关系
#     C(β) = β² Var_β(ε) = -β² dE/dβ
# 得到比热，加噪声当作实验测量。
#
# 拟合侧（fit.jl）：模拟"ED 很贵"的实验条件 —— 只在少量散点温度上算 E，
# 三次样条插值后对 β 求导，得到光滑的 C(β) 去和实验比热对比。

using FiniteLattices
using LinearAlgebra
using Dierckx, Printf

const LATTICE = YCSqua(4, 4)

# ── 分扇区 ED（Sz 守恒）────────────────────────────────────────────────────
function ed_spectrum(Latt::AbstractLattice; J::Real=1.0, Δ::Real=1.0, Hz::Real=0.0)
    N = size(Latt)
    bonds = NTuple{2,Int}.(neighbor(Latt))
    blocks = Vector{Vector{Float64}}(undef, N + 1)
    order = sortperm([binomial(N, k) for k in 0:N]; rev=true)
    Threads.@threads :dynamic for t in order
        k = t - 1
        states = Int[s for s in 0:(2^N - 1) if count_ones(s) == k]
        n = length(states)
        if n == 0
            blocks[t] = Float64[]
            continue
        end
        index = Dict{Int,Int}(s => a for (a, s) in enumerate(states))
        H = zeros(Float64, n, n)
        @inbounds for a in 1:n
            s = states[a]
            diagonal = -Hz * (count_ones(s) - N / 2)
            for (i, j) in bonds
                bi = (s >> (i - 1)) & 1
                bj = (s >> (j - 1)) & 1
                if bi == bj
                    diagonal += J * Δ * 0.25
                else
                    diagonal -= J * Δ * 0.25
                    H[a, index[s ⊻ ((1 << (i - 1)) | (1 << (j - 1)))]] += J / 2
                end
            end
            H[a, a] += diagonal
        end
        blocks[t] = eigvals(Symmetric(H))
    end
    return sort(vcat(blocks...))
end

"配分函数权重（减去基态能量，避免下溢）"
function _weights(evals::Vector{Float64}, β::Real)
    E0 = evals[1]
    return exp.(-β .* (evals .- E0)), E0
end

"精确 E(β)（连续）；C(β) = β² Var(ε)"
function thermodynamics(evals::Vector{Float64}, betas::Vector{Float64})
    E = similar(betas)
    C = similar(betas)
    for (i, β) in enumerate(betas)
        w, _ = _weights(evals, β)
        Z = sum(w)
        e1 = dot(w, evals) / Z
        e2 = dot(w, evals .^ 2) / Z
        E[i] = e1
        C[i] = β^2 * (e2 - e1^2)
    end
    return E, C
end

"只给散点温度上的 E：三次样条 → 对 β 求导 → 光滑比热"
function spline_capacity(evals::Vector{Float64}, betas_scatter::Vector{Float64},
    betas_dense::Vector{Float64})
    E_scatter = similar(betas_scatter)
    for (i, β) in enumerate(betas_scatter)
        w, _ = _weights(evals, β)
        E_scatter[i] = dot(w, evals) / sum(w)
    end
    spline = Spline1D(betas_scatter, E_scatter; k=3)       # 三次样条
    dE = derivative(spline, betas_dense)                    # 样条解析导数
    return -betas_dense .^ 2 .* dE                         # C = -β² dE/dβ
end

"昂贵正演：一次 ED（~2 分钟）→ 散点 E → 样条 → 光滑 C"
function forward_capacity(θ::AbstractVector{<:Real};
    betas_scatter::Vector{Float64}, betas_dense::Vector{Float64})
    evals = ed_spectrum(LATTICE; J=θ[1], Δ=θ[2], Hz=θ[3])
    return spline_capacity(evals, betas_scatter, betas_dense)
end
