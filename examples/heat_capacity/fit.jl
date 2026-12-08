# 主拟合脚本：用"稀疏 E → 样条 → 比热"的昂贵正演拟合带噪比热数据
#
#   julia --project=bayes -t 8 bayes/experiments/heat_capacity/fit.jl
#
# 环境变量：BUDGET（默认 14，含初始设计）、SEED、RUN_DIR

using BayesFit
using JLD2, Printf

include(joinpath(@__DIR__, "model.jl"))

const DATA = jldopen(joinpath(@__DIR__, "data.jld2"), "r") do f
    (betas_dense = f["betas_dense"], betas_scatter = f["betas_scatter"],
        C_data = f["C_data"], C_exact = f["C_exact"], sigma = f["sigma"],
        truth = f["truth"])
end

const BUDGET = parse(Int, get(ENV, "BUDGET", "14"))
const SEED = parse(Int, get(ENV, "SEED", "20261207"))
const RUN = get(ENV, "RUN_DIR", joinpath(@__DIR__, "runs", "heat_capacity"))

# ── 配置 ──────────────────────────────────────────────────────────────────
const PARAMETER_NAMES = (:J, :Δ, :Hz)

build_space() = ParameterSpace(parameter(:J, 0.6, 1.4), parameter(:Δ, 0.4, 1.2),
    parameter(:Hz, 0.2))

function build_objective()
    forward = θ -> begin
        C = forward_capacity(θ; betas_scatter=DATA.betas_scatter,
            betas_dense=DATA.betas_dense)
        (x = DATA.betas_dense, C = C)
    end
    responses = [CurveResponse(:C, DATA.betas_dense, DATA.C_data;
        style=:sigma, sigma=fill(DATA.sigma, length(DATA.C_data)))]
    return ResponseObjective(forward, responses, QuadraticLoss(:log10);
        interpolation=:exact, repeats=1)
end

function build_strategy(; checkpoint)
    design = 6
    rest = BUDGET - design
    phases = [Phase(ExpectedImprovementPlus(0.5), round(Int, 0.5 * rest)),
              Phase(ExpectedImprovementPlus(0.1), round(Int, 0.3 * rest)),
              Phase(ExpectedImprovement(0.0), rest - round(Int, 0.5 * rest) - round(Int, 0.3 * rest))]
    filter!(p -> p.budget > 0, phases)
    return OptimizationStrategy(KrigingModel, phases;
        initial_design=design, seed=SEED, checkpoint=checkpoint,
        verbose=true, keep_outputs=true, max_time=3600.0,
        surrogate_options=(p=1.0,))
end

function main()
    mkpath(RUN)
    space = build_space()
    @assert Tuple(parameter_names(space)) == PARAMETER_NAMES

    objective = build_objective()
    strategy = build_strategy(checkpoint=joinpath(RUN, "checkpoint.jld2"))
    opt = BayesOptimizer(space, objective, strategy)

    @printf("实验: %d 个温度点, 噪声 σ=%.4f; 每次评估 = 一次 4×4 ED (~2 min)\n",
        length(DATA.betas_dense), DATA.sigma)
    @printf("预算 %d 次（初始设计 %d + 采集 %d），每次评估 ≈ 2 min\n",
        total_budget(strategy), strategy.initial_design, total_budget(strategy) - strategy.initial_design)

    res = run!(opt)

    # ── 结果与后验 ───────────────────────────────────────────────────────
    save_result(res, joinpath(RUN, "result.jld2"))
    JLD2.save_object(joinpath(RUN, "posterior.jld2"), posterior_grid(opt; dims=(1, 2), n=60))
    write_history(res, joinpath(RUN, "history.csv"))

    best_obs = res.best
    if best_obs === nothing
        @warn "没有任何成功评估"
        return
    end
    @printf("\n最优: J=%.5f Δ=%.5f Hz=%.3f  log10L=%.5f  (%d 次评估)\n",
        best_obs.theta..., best_obs.value, res.n_evaluations)
    @printf("真值: J=%.2f Δ=%.2f → 参数误差 ΔJ=%+.2f%%  ΔΔ=%+.2f%%\n",
        DATA.truth.J, DATA.truth.Δ,
        100 * (best_obs.theta[1] / DATA.truth.J - 1),
        100 * (best_obs.theta[2] / DATA.truth.Δ - 1))
    @printf("结果写入 %s\n", RUN)
end

main()
