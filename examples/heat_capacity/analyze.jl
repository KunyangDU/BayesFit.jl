# 分析：后验地图上的优化过程、收敛曲线、最优拟合与残差
#
#   julia --project=bayes bayes/experiments/heat_capacity/analyze.jl
#
# 读 runs/heat_capacity/{result.jld2,posterior.jld2} 与 data.jld2，
# 图写到 analysis/heat_capacity/。

using BayesFit
using JLD2, CairoMakie, Printf, Statistics

include(joinpath(@__DIR__, "model.jl"))     # 回退时需要 forward_capacity 重算最优曲线

const HERE = @__DIR__
const RUN = joinpath(HERE, "runs", "heat_capacity")
const OUT = joinpath(HERE, "figures")          # 图直接落在示例目录里
mkpath(OUT)

const DATA = jldopen(joinpath(HERE, "data.jld2"), "r") do f
    (betas = f["betas_dense"], betas_scatter = f["betas_scatter"], C_data = f["C_data"],
        C_exact = f["C_exact"], sigma = f["sigma"], truth = f["truth"])
end

const SPACE = ParameterSpace(parameter(:J, 0.6, 1.4), parameter(:Δ, 0.4, 1.2),
    parameter(:Hz, 0.2))

# 观测与最优：优先读 result.jld2（含正演输出）；结果里的结构体与库版本绑定，读不出来时
# 回退到 checkpoint.jld2 —— 断点是续跑与分析的真相源，代价是要重算一次最优点的比热。
function load_observations()
    path = joinpath(RUN, "result.jld2")
    if isfile(path)
        try
            res = load_result(path)
            obs = [(iteration = o.iteration, phase = o.phase, theta = o.theta,
                    value = o.value, status = o.status) for o in observations(res)]
            return obs, res.best
        catch err
            @warn "result.jld2 无法读取（库版本变化），改用 checkpoint.jld2" exception = err
        end
    end
    cp = read_checkpoint(joinpath(RUN, "checkpoint.jld2"))
    keep = [i for i in eachindex(cp.value) if cp.status[i] == "ok"]
    obs = [(iteration = cp.iteration[i], phase = cp.phase[i], theta = cp.theta[i],
            value = cp.value[i], status = Symbol(cp.status[i])) for i in keep]
    best = obs[argmin([o.value for o in obs])]
    return obs, best
end

const OBS, BEST = load_observations()
const BEST_CURVE = BEST isa NamedTuple && haskey(BEST, :output) && BEST.output !== nothing ?
                   BEST.output.C :
                   forward_capacity(BEST.theta; betas_scatter = DATA.betas_scatter,
                       betas_dense = DATA.betas)

"后验切片：优先读文件，没有就从 result 重建（只拟合 GP，不需要再跑 ED）"
function posterior_slice()
    path = joinpath(RUN, "posterior.jld2")
    isfile(path) && return JLD2.load_object(path)
    strategy = OptimizationStrategy(KrigingModel, [Phase(ExpectedImprovement(0.0), 1)];
        initial_design=1, seed=1, verbose=false)
    opt = BayesOptimizer(SPACE, FunctionObjective(θ -> NaN), strategy)
    for o in observations(RES)
        o.status === :ok && tell!(opt, o.theta, o.value)
    end
    grid = posterior_grid(opt; dims=(1, 2), n=60)
    JLD2.save_object(path, grid)
    return grid
end

const GRID = posterior_slice()

"把单位立方坐标轴换成物理参数值（自由参数序号 k）"
function physical_axis(k::Int)
    center = zeros(dimension(SPACE))
    for (i, v) in GRID.fixed
        center[i] = v
    end
    values = Float64[]
    for u in (k == 1 ? GRID.axis1 : GRID.axis2)
        point = copy(center)
        point[k] = u
        push!(values, from_unit(SPACE, point)[SPACE.free_indices[k]])
    end
    return values
end

const JS = physical_axis(1)
const DELTAS = physical_axis(2)
# 统一字号：图要能直接放进幻灯片/论文，字号偏大一些
const FS = 20                     # 轴标签
const TF = 22                     # 标题
const TK = 18                     # 刻度 / 图例

const PTS_J = [o.theta[1] for o in OBS]
const PTS_D = [o.theta[2] for o in OBS]

# ── 图 1：后验损失地图 + 优化轨迹 ─────────────────────────────────────────
function fig_map()
    fig = Figure(size=(980, 900), fonts=(; regular="Helvetica"))
    ax = Axis(fig[1, 1]; xlabel="J", ylabel="Δ", aspect=DataAspect(),
        title="Surrogate posterior: log₁₀ loss over the (J, Δ) slice (Hz = 0.2)",
        xlabelsize=FS, ylabelsize=FS, xticklabelsize=TK, yticklabelsize=TK, titlesize=TF)

    hm = heatmap!(ax, JS, DELTAS, GRID.mean; colormap=:viridis)
    Colorbar(fig[1, 2], hm; label="posterior mean of log₁₀L", labelsize=FS,
        ticklabelsize=TK)

    lines!(ax, PTS_J, PTS_D; color=(:white, 0.45), linewidth=1.2, linestyle=:dash)
    # 编号写在圆点内；两位数用更大的圆点，免得挤在一起看不清
    for o in OBS
        o.iteration == BEST.iteration && continue    # the red star marks this one
        label = string(o.iteration)
        size_ = length(label) == 1 ? 16 : 20
        scatter!(ax, [o.theta[1]], [o.theta[2]]; color=:white, marker=:circle,
            markersize=size_, strokecolor=:black, strokewidth=1.2)
        text!(ax, o.theta[1], o.theta[2]; text=label, fontsize=12, color=:black,
            align=(:center, :center))
    end
    scatter!(ax, [DATA.truth.J], [DATA.truth.Δ]; color=:cyan, marker=:star5,
        markersize=30, strokecolor=:black, strokewidth=1)
    scatter!(ax, [BEST.theta[1]], [BEST.theta[2]]; color=:red, marker=:star5,
        markersize=30, strokecolor=:black, strokewidth=1)

    legend_elems = [MarkerElement(marker=:star5, color=:cyan, markersize=24),
        MarkerElement(marker=:star5, color=:red, markersize=24),
        MarkerElement(marker=:circle, color=:white, markersize=18)]
    axislegend(ax, legend_elems, ["truth (J=1.0, Δ=0.8)", "best fit", "evaluated (numbered)"];
        position=:rt, backgroundcolor=(:white, 0.85), labelsize=TK)

    save(joinpath(OUT, "fig1_map.png"), fig)
    @printf("  fig1_map.png\n")
end


# ── 图 4：地图 + 收敛，上下拼成一个正方形 ────────────────────────────────
function fig_combined()
    fig = Figure(size=(1150, 1150), rowgap=10)

    # 上：后验损失地图
    ax = Axis(fig[1, 1]; xlabel="J", ylabel="Δ", aspect=DataAspect(),
        title="Surrogate posterior: log₁₀ loss over the (J, Δ) slice (Hz = 0.2)",
        xlabelsize=FS, ylabelsize=FS, xticklabelsize=TK, yticklabelsize=TK, titlesize=TF)
    hm = heatmap!(ax, JS, DELTAS, GRID.mean; colormap=:viridis)
    Colorbar(fig[1, 2], hm; label="posterior mean of log₁₀L", labelsize=FS,
        ticklabelsize=TK)
    lines!(ax, PTS_J, PTS_D; color=(:white, 0.45), linewidth=1.2, linestyle=:dash)
    for o in OBS
        o.iteration == BEST.iteration && continue
        label = string(o.iteration)
        size_ = length(label) == 1 ? 16 : 20
        scatter!(ax, [o.theta[1]], [o.theta[2]]; color=:white, marker=:circle,
            markersize=size_, strokecolor=:black, strokewidth=1.2)
        text!(ax, o.theta[1], o.theta[2]; text=label, fontsize=12, color=:black,
            align=(:center, :center))
    end
    scatter!(ax, [DATA.truth.J], [DATA.truth.Δ]; color=:cyan, marker=:star5,
        markersize=30, strokecolor=:black, strokewidth=1)
    scatter!(ax, [BEST.theta[1]], [BEST.theta[2]]; color=:red, marker=:star5,
        markersize=30, strokecolor=:black, strokewidth=1)
    legend_elems = [MarkerElement(marker=:star5, color=:cyan, markersize=24),
        MarkerElement(marker=:star5, color=:red, markersize=24),
        MarkerElement(marker=:circle, color=:white, markersize=18)]
    axislegend(ax, legend_elems, ["truth (J=1.0, Δ=0.8)", "best fit", "evaluated (numbered)"];
        position=:rt, backgroundcolor=(:white, 0.85), labelsize=TK)

    # 下：收敛
    iters = [o.iteration for o in OBS]
    vals = [o.value for o in OBS]
    best_so_far = accumulate(min, vals)
    ax2 = Axis(fig[2, 1:2]; xlabel="evaluation", ylabel="log₁₀ loss",
        title="Optimization progress", xlabelsize=FS, ylabelsize=FS,
        xticklabelsize=TK, yticklabelsize=TK, titlesize=TF)
    scatter!(ax2, iters, vals; color=:gray45, markersize=10, label="evaluated")
    lines!(ax2, iters, best_so_far; color=:red, linewidth=2.5, label="best so far")
    truth_path = joinpath(RUN, "truth_loss.txt")
    truth_loss = isfile(truth_path) ? parse(Float64, read(truth_path, String)) : nothing
    truth_loss === nothing || hlines!(ax2, [truth_loss]; color=:cyan, linewidth=1.8,
        linestyle=:dash, label="loss at the true parameters")
    vlines!(ax2, [6.5]; color=:gray70, linestyle=:dash, linewidth=1)
    text!(ax2, 6.7, maximum(vals); text="initial design → BO", fontsize=14,
        color=:gray40, align=(:left, :top))
    axislegend(ax2; position=:rt, labelsize=TK)

    # 行高在网格建立之后再设置：上 58%、下 42%
    rowsize!(fig.layout, 1, Relative(0.58))   # 数字是像素，比例要用 Relative
    rowsize!(fig.layout, 2, Relative(0.42))
    # 地图是正方形容器，色条紧贴它：把第一列收窄，避免中间出现大片空白
    colsize!(fig.layout, 1, Relative(0.74))
    colsize!(fig.layout, 2, Relative(0.08))
    save(joinpath(OUT, "fig4_combined.png"), fig)
    @printf("  fig4_combined.png\n")
end

# ── 图 2：收敛曲线 ────────────────────────────────────────────────────────
function fig_convergence()
    iters = [o.iteration for o in OBS]
    vals = [o.value for o in OBS]
    best_so_far = accumulate(min, vals)

    fig = Figure(size=(900, 780))
    ax = Axis(fig[1, 1]; xlabel="evaluation", ylabel="log₁₀ loss",
        title="Optimization progress", xlabelsize=FS, ylabelsize=FS,
        xticklabelsize=TK, yticklabelsize=TK, titlesize=TF)
    scatter!(ax, iters, vals; color=:gray45, marker=:circle, markersize=9,
        label="evaluated")
    lines!(ax, iters, best_so_far; color=:red, linewidth=2, label="best so far")
    truth_path = joinpath(RUN, "truth_loss.txt")
    truth_loss = isfile(truth_path) ? parse(Float64, read(truth_path, String)) : nothing
    truth_loss === nothing || hlines!(ax, [truth_loss]; color=:cyan, linewidth=1.5,
        linestyle=:dash, label="loss at the true parameters")
    vlines!(ax, [6.5]; color=:gray70, linestyle=:dash, linewidth=1)
    text!(ax, 6.7, maximum(vals); text="initial design → BO", fontsize=15,
        color=:gray40, align=(:left, :top))
    axislegend(ax; position=:rt, labelsize=TK)
    save(joinpath(OUT, "fig2_convergence.png"), fig)
    @printf("  fig2_convergence.png\n")
end

# ── 图 3：最优拟合 vs "实验"比热 + 残差 ──────────────────────────────────
function fig_fit()
    C_model = BEST_CURVE
    Ts = 1 ./ DATA.betas
    order = sortperm(Ts)
    σ = DATA.sigma

    fig = Figure(size=(1150, 1150), rowgap=6)   # 两面板拼成一个正方形，间距收紧
    ax1 = Axis(fig[1, 1]; xlabel="T", ylabel="C (per bond)",
        title=@sprintf("Best fit  J=%.4f, Δ=%.4f  (truth 1.0 / 0.8),  log₁₀L=%.3f",
            BEST.theta[1], BEST.theta[2], BEST.value),
        xlabelsize=FS, ylabelsize=FS, xticklabelsize=TK, yticklabelsize=TK, titlesize=TF)
    errorbars!(ax1, Ts[order], DATA.C_data[order], fill(σ, length(Ts));
        color=:gray60, whiskerwidth=8, linewidth=1.5)
    scatter!(ax1, Ts[order], DATA.C_data[order]; color=:gray40, markersize=8,
        label="experiment (1% noise)")
    lines!(ax1, Ts[order], DATA.C_exact[order]; color=:cyan, linewidth=3,
        linestyle=:dash, label="exact (ED)")
    lines!(ax1, Ts[order], C_model[order]; color=:red, linewidth=3,
        label="fit (spline from 14 E-points)")
    axislegend(ax1; position=:rt, labelsize=TK)

    ax2 = Axis(fig[2, 1]; xlabel="T", ylabel="(data − model) / σ",
        title="Residuals in units of the measurement error",
        xlabelsize=FS, ylabelsize=FS, xticklabelsize=TK, yticklabelsize=TK, titlesize=TF)
    hlines!(ax2, [0.0]; color=:gray50, linewidth=1)
    scatter!(ax2, Ts[order], ((DATA.C_data .- C_model) ./ σ)[order]; color=:purple,
        markersize=9)
    linkxaxes!(ax1, ax2)

    save(joinpath(OUT, "fig3_fit.png"), fig)
    @printf("  fig3_fit.png\n")
end

function main()
    @printf("分析 %d 次评估，最优 log₁₀L=%.4f (J=%.4f, Δ=%.4f)\n",
        length(OBS), BEST.value, BEST.theta[1], BEST.theta[2])
    fig_map()
    fig_convergence()
    fig_fit()
    fig_combined()

    # 数值摘要
    χ2 = mean(((DATA.C_data .- BEST_CURVE) ./ DATA.sigma) .^ 2)
    @printf("残差 χ²/点 = %.3f（噪声本身贡献 ≈ 1）\n", χ2)
    open(joinpath(OUT, "summary.txt"), "w") do io
        @printf(io, "evaluations: %d\n", length(OBS))
        @printf(io, "best: J=%.6f Delta=%.6f Hz=%.3f\n", BEST.theta...)
        @printf(io, "truth: J=%.4f Delta=%.4f Hz=%.4f\n", DATA.truth.J, DATA.truth.Δ, DATA.truth.Hz)
        @printf(io, "log10 loss: %.6f\n", BEST.value)
        @printf(io, "relative parameter errors: dJ=%+.2f%% dDelta=%+.2f%%\n",
            100 * (BEST.theta[1] / DATA.truth.J - 1),
            100 * (BEST.theta[2] / DATA.truth.Δ - 1))
        @printf(io, "chi2 per point: %.3f\n", χ2)
        for o in OBS
            @printf(io, "  [%2d] J=%.5f Delta=%.5f value=%.5f %s\n",
                o.iteration, o.theta[1], o.theta[2], o.value, o.status)
        end
    end
end

main()
