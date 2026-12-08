# 真值点的损失（下界参考）：判断优化器是否找到了真最优、以及损失地板在哪
#
#   julia --project=bayes -t 4 bayes/experiments/heat_capacity/truth_loss.jl
#
# 写 runs/heat_capacity/truth_loss.txt（analyze.jl 会画成参考线）。

using JLD2, Printf

include(joinpath(@__DIR__, "model.jl"))

const RUN = joinpath(@__DIR__, "runs", "heat_capacity")

function main()
    data = jldopen(joinpath(@__DIR__, "data.jld2"), "r") do f
        (betas_dense = f["betas_dense"], betas_scatter = f["betas_scatter"],
            C_data = f["C_data"], sigma = f["sigma"], truth = f["truth"])
    end
    θ = [data.truth.J, data.truth.Δ, data.truth.Hz]
    @printf("真值点 ED: J=%.2f Δ=%.2f Hz=%.2f ...\n", θ...)
    t0 = time()
    C = forward_capacity(θ; betas_scatter=data.betas_scatter, betas_dense=data.betas_dense)
    seconds = time() - t0
    r = (data.C_data .- C) ./ data.sigma
    loss = log10(sum(abs2, r) / length(r))
    @printf("  代价 %.1f s；真值点 log10L = %.5f（χ²/点 = %.3f）\n", seconds, loss,
        sum(abs2, r) / length(r))
    mkpath(RUN)
    open(joinpath(RUN, "truth_loss.txt"), "w") do io
        println(io, loss)
    end
end

main()
