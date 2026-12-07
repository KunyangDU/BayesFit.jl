# BayesFit.jl — 使用说明（面向 agent）

本文件写给"要调用这个库去完成一次拟合"的 agent。目标是：读完能立刻动手，
并且知道哪些做法会静默出错。

- 库代码：`src/`（14 个文件，无物理、无调度器依赖）
- 测试：`test/`（273 个断言）
- 典型用例：昂贵（分钟~小时/次）、低维（2–6 维）、无梯度、基本确定性的黑箱优化

---

## 0. 先判断该不该用

| 你的问题 | 是否适用 |
| --- | --- |
| 每次评估 10 s 以上，只能跑几十~几百次 | ✅ 适用 |
| 2–8 个连续参数，有物理边界 | ✅ 适用 |
| 目标无梯度、可能有求解器噪声 | ✅ 适用（配 `validity`） |
| 参数 > 15 维 | ⚠️ 不理想（GP 退化，考虑分批/降维） |
| 单次评估 < 1 s，可以跑上万次 | ❌ 用网格/随机搜索 |
| 目标不可导但可以拿梯度（AD） | ❌ 用局部优化 |
| 需要多目标 Pareto | ❌ 未实现 |
| 需要多保真 | ❌ 未实现（用两阶段 + `warm_start` 近似） |

---

## 1. 原理（够用即可）

贝叶斯优化 = **用便宜的概率模型替代昂贵函数，按"信息价值"选下一个点**。

1. 把物理参数映射到单位立方 `u ∈ [0,1]^d`（`ParameterSpace`）；单位立方让核函数长度
   尺度与物理量纲无关。
2. 在单位立方上用已观测点拟合**高斯过程** `(μ(u), σ(u))`（`KrigingModel`，内含
   `Surrogates.Kriging`）。
3. 在候选池（默认 4096 点）上算**采集函数**（EI / EI-plus / UCB / PI），取最大者；
   采集函数用 `σ` 平衡"开发（μ 低）"和"探索（σ 大）"。
4. 评估该点（一次昂贵正演），记入历史，回到 2。
5. 预算按 `Phase` 分段：先探索（EI-plus 大探索比例），后收敛（EI-plus 小比例），
   最后纯 EI。批量模式用 **constant liar**：选中的点以虚拟值加入模型再选下一个。

失败与约束的处理是两套独立机制，**不要混用**：

- `FeasibilityConstraint`：只看 `θ`，评估前过滤候选，**不花评估**；
- `ValidityConstraint`：看评估**输出**（截断误差、收敛标志），不合格的点标 `:invalid`
  且不进 GP，但那次评估已经花掉。

---

## 2. `src/` 结构

| 文件 | 内容 | 什么时候需要改 |
| --- | --- | --- |
| `BayesFit.jl` | 模块入口、`include`、`export` | 加新文件/导出 |
| `parameters.jl` | `FreeParameter` / `FixedParameter` / `IntegerParameter` / `CategoricalParameter` / `DerivedParameter`、`ParameterSpace`、`to_unit/from_unit` | 加新的参数形态（如 one-hot 类别） |
| `utils.jl` | 正态分布与 LHS（委托 `Distributions` / `QuasiMonteCarlo`）、线性插值、候选池 | 加采样策略 |
| `surrogates.jl` | `AbstractSurrogateModel`、`KrigingModel`（封装 `Surrogates.Kriging`）、`fit_surrogate`、`predict`、`_minimize`（`Optim.NelderMead` 封装） | 加代理模型 |
| `acquisitions.jl` | `PoolContext`、EI / EI-plus / UCB / PI、`score` | 加采集函数 |
| `responses.jl` | `CurveResponse` / `ScalarResponse`、`predictions` | 加数据类型（如二维 map） |
| `losses.jl` | `QuadraticLoss`、`loss`、`residuals` | 加损失（χ²、Huber…） |
| `constraints.jl` | `FeasibilityConstraint` / `ValidityConstraint` / `ExpensiveConstraint`（cEI）、`satisfied` | 加约束类型 |
| `objectives.jl` | `FunctionObjective` / `ResponseObjective`、`evaluate` | 加目标种类 |
| `strategy.jl` | `Phase`、`OptimizationStrategy`、`total_budget` | 加策略选项 |
| `optimizer.jl` | `Observation`、`BayesOptimizer`、`ask!/tell!/run!/run_batched!`、`optimize`、`fit` | 加调度逻辑 |
| `results.jl` | `OptimizationResult`、访问器、CSV 输出、`residuals` | 加报告 |
| `checkpoint.jl` | `Checkpoint`、`read_checkpoint`、`resume` | 改文件格式 |
| `io.jl` | `posterior_grid`、`save_result/load_result`（JLD2；存对象直接用 `JLD2.save_object`） | 改持久化格式 |

依赖方向：`parameters → utils → surrogates/acquisitions/responses/losses/constraints →
objectives → strategy → optimizer → results/checkpoint/io`。**物理代码永远不进这里。**

**什么委托、什么自研**（改代码前先看这张表，别重复实现已有的东西）：

| 能力 | 实现 | 理由 |
| --- | --- | --- |
| 正态分布 CDF/PDF | `Distributions` | 无理由自研 |
| Latin-hypercube 设计 | `QuasiMonteCarlo` | 同上（已是 Surrogates 的依赖） |
| 无约束最小化（采集函数精修） | `Optim.NelderMead` | 同上 |
| 结果与后验持久化 | `JLD2` | 标准格式，用户已指定 |
| 代理模型 | `Surrogates.Kriging`（唯一） | 已覆盖 `p` 调节的光滑度范围；自己的 GP 是重复实现，已删除 |
| EI / EI-plus / UCB / PI | 自研（`score`） | 需要 `PoolContext` 与 plus 的探索语义，Surrogates 的采集函数绑定其自身 API |
| 批量选点（constant liar） | 自研 | 要叠可行性过滤、`batch_min_distance`、可插拔采集函数 |
| 检查点 CSV / resume | 自研 | 要人可读、跨版本续跑；`CSV.jl` 不在依赖树 |
| 线性插值 | 自研 | 依赖树里没有 `Interpolations`/`DataInterpolations`，且需要"范围外返回 NaN" |
| 候选池、去重 | 自研 | 各 10 行，语义（局部抖动、批内间距）与通用采样器不同 |

---

## 3. 接口速查

### 3.1 参数空间

```julia
parameter(:J, 0.6, 1.4)                  # 自由参数
parameter(:D, 32, 256; scale=:log)       # 对数坐标（要求 lower > 0）
parameter(:Hz, 0.2)                      # 固定参数：lower == upper

integer_parameter(:D, 32, 128)            # 整型参数（from_unit 四舍五入）
derived_parameter(:Jzz, θ -> θ[1] * θ[2]) # 绑定/派生：不搜索，由其它参数算出来
categorical_parameter(:mode, ["ED","XTRG"])  # 类别参数（θ 里存 1-based 索引）

space = ParameterSpace(parameter(:J, 0.6, 1.4), parameter(:Δ, 0.4, 1.2), parameter(:Hz, 0.2))
dimension(space)          # 2（自由参数个数）
parameter_names(space)    # [:J, :Δ, :Hz]
bounds(space)             # ([0.6, 0.4], [1.4, 1.2])
to_unit(space, θ) / from_unit(space, u)   # 物理 ↔ 单位立方（固定量自动填充）
```

**要点**：传给目标和正演的 `θ` 是**完整向量（含固定参数）**，顺序 = 声明顺序。

**派生参数（ties）**不占搜索坐标：`from_unit` 先填自由/固定坐标，再按声明顺序算
`θ[i] = f(θ)`，所以可以写 `Jzz = J1·δ`、`Γ = K·tanh(t)` 这类关系，而不用在 `forward` 里
手工推导。后声明的派生参数可以引用先声明的；产出非有限值会立刻报错（通常是声明顺序错了）。
`parameter_names`/checkpoint 里包含派生列，`to_unit` 会忽略它们。

整型/类别参数各占 **1 个坐标**：`from_unit` 对整型四舍五入、对类别取最近索引（1-based），
所以 `forward` 里要自己查表：`mode = levels[round(Int, θ[3])]`。类别被当成等距有序轴，这是
建模选择；类别少且评估贵时，更稳的做法是**按类别各跑一次 BO**。

### 3.2 响应（目标数据）

```julia
CurveResponse(name::Symbol, x, y; weight=1.0, style=:relative, sense=:equal,
              sigma=nothing, covariance=nothing, extract=nothing)
ScalarResponse(name::Symbol, y; weight=1.0, style=:relative, sense=:equal,
               sigma=nothing, extract=nothing)
```

| 关键字 | 取值 | 含义 |
| --- | --- | --- |
| `style` | `:relative` / `:absolute` / `:sigma` | 除以 `|y|` / `max|y|` / 逐点误差棒 |
| `sense` | `:equal` / `:upper` / `:lower` | 等式拟合 / 上界 / 下界（越界才罚） |
| `sigma` / `covariance` | 向量 / n×n 矩阵 | 误差棒 / 相关误差（Mahalanobis），二者互斥 |
| `extract` | 函数 | 先变换再比较：曲线 `out -> (x, y)`，标量 `out -> Float64` |

派生量（积分、峰位、比值）不需要预处理，用 `extract` 现算：

```julia
ScalarResponse(:intC, 3.2; extract = o -> sum(diff(o.x) .* (o.C[1:end-1] .+ o.C[2:end])) / 2)
```

### 3.3 损失

```julia
QuadraticLoss(:log10; floor = 1e-300, min_coverage = 1.0)
# 第一个位置参数：:log10 / :native
# min_coverage：预测必须覆盖的"有限参考点"比例；默认 1.0 = 缺一个就判 :invalid
loss(l, responses, predictions)                  # 一般不用手调
residuals(l, response, prediction)               # 逐点残差（诊断用）
```

总损失 = `Σ wᵢ·(1/Nᵢ)Σ rᵢⱼ² / Σ wᵢ`，**每条目标先内部平均**，所以 100 点曲线不会
淹没 1 个标量。

参考值里的 `NaN` 是"缺测掩码"（不计入覆盖率），预测里的 `NaN` 是"模型没给值"。
默认 `min_coverage = 1.0`：有限参考点必须全部被预测到，否则该次评估判 `:invalid` ——
这样"只预测一半"不会比"完整预测但略有误差"得分更高。正演故意只覆盖部分网格时，
显式降低 `min_coverage`（例如 0.5）。

### 3.4 约束（三种，成本依次递增）

| 类型 | 何时判断 | 代价 | 行为 |
| --- | --- | --- | --- |
| `FeasibilityConstraint(:name, θ -> Bool/≤0)` | 评估**前**，只看 θ | **0** | 过滤候选，不可行点永远不会被评估 |
| `ValidityConstraint(:name, out -> Bool/≤0)` | 评估**后**，看输出 | 那次评估（无法避免） | 标 `:invalid`，不进 GP |
| `ExpensiveConstraint(:name, θ -> 违反量)` | 评估时一起算 | 那次评估（无法避免） | 学出可行边界，采集函数乘 `P(feasible)` |

```julia
# 能从正演输出直接读出的约束（截断误差、收敛标志）不要重算一遍：
ExpensiveConstraint(:trunc, out -> out.trunc; from_output = true)

feasible  = [FeasibilityConstraint(:simplex, θ -> θ[1] + θ[2] - 1.0)]
validity  = [ValidityConstraint(:converged, out -> out.trunc < 1e-3)]
expensive = [ExpensiveConstraint(:xmax, θ -> θ[1] - 0.6)]      # 要跑一次才知道
```

`ExpensiveConstraint` 的违反量随评估返回（`EvaluationResult` / `tell!` 的 `constraints`；
`run_batched!` 的 evaluator 可返回 `(value, constraints)` 元组）。优化器为每个约束拟合一个
"违反量 GP"，把采集函数乘上可行概率 `Φ(-μ_g/σ_g)`，并用**可行观测**的最优值作 EI 的
incumbent（否则 EI 会一直追不可行区的更优点）。没有约束值时该约束自动失效；
`best`/`best_parameters` 在有昂贵约束时只挑可行点（全不可行才回退；约束值未知的观测不算可行）。
`warm_start` 走同一套校验：非有限目标值、越界参数直接报错；重复行会被丢弃。
检查点数值按 `%.17g` 写入，`Float64` 可精确往返（边界点也能恢复）；同一参数点的多行记录
在 `resume` 时**只保留最后一行**（更正与"后来被判无效"都能正确恢复）。检查点会把约束值写进
`constraints` 列，`resume` **默认**返回 `(θ, value, violations)`，
旧文件没有该列时约束值视为"未知"（`with_constraints=false` 可退回旧的两元组）。
以旧格式文件作 `checkpoint` 续跑时，打开时会先就地迁移到新格式，不会新旧列混写。

### 3.5 目标

```julia
FunctionObjective(f; failure_value=1e6, feasible=[], expensive=[], repeats=1)
ResponseObjective(forward, responses, loss_function;
                  feasible=[], validity=[], interpolation=:exact,
                  failure_value=1e6, expensive=[], repeats=1)
```

`interpolation`：`:exact`（网格必须一致）、`:forward`（正演插到参考网格）、
`:reference`（不动，调用方对齐）。

`repeats=k`：同一点评估 k 次取均值（对付随机噪声；GP 本身假设近无噪）。

### 3.6 策略与优化器

```julia
Phase(acquisition, budget)
OptimizationStrategy(surrogate, phases;
    initial_design=8, seed=1, pool_size=4096, checkpoint=nothing,
    verbose=true, keep_outputs=false, warm_start=[],
    surrogate_options=NamedTuple(), dedup_tolerance=1e-8, batch_min_distance=0.05,
    max_time=nothing, on_evaluate=nothing,
    local_refine=false, local_starts=8)

BayesOptimizer(space, objective, strategy)
ask!(opt)            -> Vector{Float64}          # 单点（耗尽时抛错）
ask!(opt, n)         -> Vector{Vector{Float64}}  # 批量；可能少于 n，空 = 空间耗尽
tell!(opt, θ, result::EvaluationResult)          # 或 tell!(opt, θ, value::Real)
run!(opt)            -> OptimizationResult       # 顺序跑完
run_batched!(opt; batch=4, evaluator, on_wave)   -> OptimizationResult
# evaluator 返回 Real / (value, constraints) / EvaluationResult 均可；
# evaluator 抛错时待评估队列会被释放，预算不会卡住
```

采集函数（位置参数，均有默认值）：`ExpectedImprovement()`（可传 `xi`）、
`ExpectedImprovementPlus()`（可传探索比例）、`UpperConfidenceBound()`（可传 κ）、
`ProbabilityOfImprovement()`（可传阈值）。

`local_refine=true` + `local_starts=k`：在候选池 top-k 附近对采集函数做局部模式搜索。
维度 6+ 建议开（随机撒点覆盖不住）；2–3 维几乎无差别。

**提案与回传的匹配**：待评估队列同时保存"代理用的单位坐标 `u`"、"发出去的物理 θ"和"选点
时用的阶段"（三者都是副本，调用方改了返回向量也不影响）。
`tell!` 先按**物理 θ 精确相等**匹配（原样回传必定命中，即使 `[1e12, 1e12+1]` 这种大偏置
小跨度），再退回逐坐标判定：连续参数比较归一化坐标，整数/类别比较解码值，固定/派生值
必须与提案一致。匹配不上时按实际 θ 记录，不动待评估队列。整数/类别参数在解码后去重
（候选池和局部精修共用规则）。

**写入顺序**：`tell!` 是"校验 → 提交检查点 → 更新内存/队列"。检查点以整个文件原子替换
的方式提交（临时文件 + rename），写失败时内存、队列、旧文件都不变；批量驱动会把整批
结果**暂存**在优化器里，提交失败后重试只重写检查点，**不会重新评估**，并补发
`on_evaluate`/`on_wave`（每个波次只通知一次，编号跨调用连续）。观测身份用 `obs_id`
（= 分配时的编号）：同一观测的更正沿用原编号与**原阶段**，`resume` 对新格式按 `obs_id`
取最后一行；**旧格式没有编号，按精确物理点恢复**，迁移时也按精确物理点重新分配 `obs_id`
——旧文件里复用了同一迭代编号的不同点不会被合并。

**回传校验**：`tell!` 先调用 `validate_theta(space, θ)` —— 维度、有限性、边界（容差与区间
成比例，窄区间不会被放大）、对数参数必须为正、整数/类别必须严格取整、固定值、派生一致性，
任何一项不符都**抛错且不写观测**（提案保持待评估）。随后规范化
`EvaluationResult`：`:ok` 但数值非有限 → 记为 `:invalid`；未定义状态 → 抛错；约束向量长度
不符或含 `NaN` → 记为"未知"（空向量），不会被当成可行。重复回传同一点会**覆盖**原记录，
不会产生重复训练坐标。

### 3.7 便捷入口

```julia
optimize(space, objective, strategy; rng=nothing) -> OptimizationResult
fit(space, forward, responses;
    loss_function=QuadraticLoss(:log10),
    strategy=<默认 3 阶段 4/4/4，initial_design=8>,
    feasible=[], validity=[], expensive=[], interpolation=:exact,
    failure_value=1e6, repeats=1)
```

### 3.8 结果、后验与持久化

```julia
res = fit(...)
best_parameters(res) / best_value(res) / observations(res)
res.stop_reason        # :budget / :time / :exhausted（离散空间被评估完）
# run_batched! 的 on_wave(opt, wave, pts, values) 收到 evaluator 的**原始返回值**
res.n_evaluations / res.n_failed / res.n_invalid / res.n_rejected
history_table(res)     # 打印
write_history(res, "h.csv")
rows = residuals(res, ResponseObjective(forward, responses, loss))
write_residuals("r.csv", rows)          # 需要 strategy.keep_outputs=true，否则会再跑一次正演

# 后验地形（2D 切片）+ JLD2
grid = posterior_grid(opt; dims=(1,2), n=50)     # (names, axis1, axis2, mean, std, fmin, best_u)
JLD2.save_object("runs/posterior.jld2", grid)      # 存对象直接用 JLD2
save_result(res, "runs/result.jld2")            # 整个结果（含 observations）
load_result("runs/result.jld2")

# 断点（为什么是 CSV 不是 JLD2：逐行 append 让被杀的作业留下完整前缀；不依赖 Julia 类型
# 定义，加字段不会让旧文件读不出来；可以 tail/grep/进 pandas。整对象结果才用 JLD2）
cp = read_checkpoint("checkpoint.csv")
# 列: iteration,phase,<params>,value,status,elapsed,constraints,obs_id
#   obs_id 是稳定记录编号（更正的观测沿用原编号）；旧文件没有这一列
rows = resume("checkpoint.csv"; names=parameter_names(space))   # Vector{(θ, value, violations)}
rows = resume("checkpoint.csv"; with_constraints=true)  # 3 元组，续跑保留昂贵约束值
strategy = OptimizationStrategy(...; warm_start=rows, checkpoint="new.csv")
```

---

## 4. 四种使用模板

### A. 标量黑箱

```julia
using BayesFit
space = ParameterSpace(parameter(:x, 0.0, 1.0), parameter(:y, 0.0, 1.0))
strategy = OptimizationStrategy(KrigingModel,
    [Phase(ExpectedImprovementPlus(0.5), 8), Phase(ExpectedImprovement(0.0), 6)];
    initial_design=6, seed=1, checkpoint="runs/a.csv")
res = optimize(space, FunctionObjective(θ -> (θ[1]-0.3)^2 + (θ[2]-0.7)^2), strategy)
best_parameters(res)
```

### B. 模型-数据拟合（最常用）

```julia
space = ParameterSpace(parameter(:J, 0.6, 1.4), parameter(:Δ, 0.4, 1.2), parameter(:Hz, 0.2))

responses = [CurveResponse(:E, betas, E_ref), CurveResponse(:F, betas, F_ref)]

forward = θ -> begin                          # 返回命名曲线，T 可选
    r = my_solver(θ; betas = betas)
    (x = betas, E = r.E, F = r.F)
end

strategy = OptimizationStrategy(KrigingModel,
    [Phase(ExpectedImprovementPlus(0.5), 4),
     Phase(ExpectedImprovementPlus(0.1), 4),
     Phase(ExpectedImprovement(0.0), 4)];
    initial_design=6, seed=1, checkpoint="runs/fit.csv", max_time=20*3600)

res = fit(space, forward, responses; strategy=strategy)
best_parameters(res), best_value(res)
```

### C. 批量 / 集群（一次评估占满一个节点）

```julia
opt = BayesOptimizer(space, objective, strategy)
res = run_batched!(opt; batch = 4,
    evaluator = θs -> my_parallel_eval(θs),      # Vector{Float64}，同序；失败给 NaN
    on_wave = (o, w, pts, vals) -> @info "wave" w best(o))
```

`evaluator` 是唯一扩展点：`pmap`、`srun`、`sbatch --wait`、远程 RPC 都可以。库不知道
调度器的存在。

### D. 手动 ask/tell（异步、需要自己管队列）

```julia
opt = BayesOptimizer(space, objective, strategy)
while length(observations(opt)) < total_budget(strategy)
    pts = ask!(opt, 2)                     # 提议 2 个
    vals = evaluate_elsewhere(pts)         # 任意顺序、任意延迟
    for (θ, v) in zip(pts, vals)
        tell!(opt, θ, v)                   # NaN → :invalid
    end
end
```

---

## 5. 推荐项目结构

```
myproject/
├── Project.toml        # 环境：BayesFit + 物理依赖（Pkg.develop 库路径）
├── forward.jl          # 物理：正演 + 数据读取 + 单点损失（worker 也用它）
├── fit.jl              # 主拟合脚本：参数空间/响应/策略/约束 + 调 fit
├── submit.sh           # 提交（本地/集群）
└── analyze.jl          # 分析：读 runs/*.csv 出图、写结论
```

**契约**：`θ` 的布局由正演声明，主脚本断言一致，防止参数错位。

```julia
# forward.jl
const PARAMETER_NAMES = (:J, :Δ, :Hz)
function forward(θ)
    length(θ) == 3 || throw(ArgumentError("forward 期望 $PARAMETER_NAMES"))
    J, Δ, Hz = θ
    ...
end

# fit.jl
include("forward.jl")
space = ParameterSpace(parameter(:J, 0.6, 1.4), parameter(:Δ, 0.4, 1.2), parameter(:Hz, 0.2))
@assert Tuple(parameter_names(space)) == PARAMETER_NAMES
```

分文件的判据：**正演会不会被主脚本以外的东西调用**（集群 worker、画图、交叉验证）。
会 → 独立文件；不会 → 并进主脚本。

---

## 6. 动手前的检查清单（5 分钟，省几小时）

1. **网格与单位一致**：`forward(θ_true).x ≈ 数据网格`；注意温度/β 的约定（我们踩过
   benchmark 的 β 标签是物理 β 一半的坑）。
2. **真值点损失**：在已知最优点算一次损失，应显著低于随机点。若两者同量级 →
   数据/正演不匹配，别继续烧评估。
3. **确定性**：同一 `θ` 跑两次结果一致（否则 GP 会被噪声带偏，要用 `validity`/重复评估）。
4. **单点耗时 + 线程扩展**：1/8/16/32 线程各测一次，决定每节点能并发几个点。
5. **可行域**：有 `FeasibilityConstraint` 时先确认 `ask!` 能采到可行点，否则重参数化。

---

## 7. 常见错误与诊断

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| 损失恒为 0 / 参数不动 | 目标 `y=0` + `style=:relative`（尺度为 0 被跳过） | 改 `:absolute` 或给 `sigma` |
| `grids differ` 报错 | 正演网格 ≠ 参考网格 | `interpolation=:forward` |
| `no feasible candidate found` | 可行域太窄 | **重参数化**（如 `Γ = K·tanh(t)`），不要靠过滤 |
| `budget exhausted (counting pending proposals)` | 预算 = 总次数，pending 也占坑 | 先 `tell!` 再 `ask!` |
| 批量模式里不可行点被当好点 | `validity` 只在 `evaluate()` 路径生效 | **evaluator 里返回 `NaN`** |
| 损失突然到 -300 | `log10` 地板（数据可精确复现） | 用 `:native`，或加噪声 |
| 优化器一直探索不收敛 | `ExpectedImprovementPlus` 的 `exploration` 太大 | 降到 0.1，或加一个纯 `ExpectedImprovement` 阶段 |
| 拟合面有折角/不光滑 | Kriging 默认 `p=2`（无限光滑） | `surrogate_options=(p=1.0,)` |
| 结果随 `seed` 差很多 | 预算太小 / 目标多峰 | 加大 `initial_design`，或跑 2–3 个种子取最优 |
| 维度 8+ 后明显退化 | 候选池随机撒点在高维无效 | `local_refine=true`；减少维度或分批 |
| cEI 仍往不可行区跑 | 早期没有可行点，或约束值没返回 | 检查 `observations[i].constraints` 非空；给更多初始点 |
| 预测整体为 NaN 却是"最优" | 全缺失预测判 `:invalid`；旧版会返回 -300 | 升级后自动消失 |
| 部分缺失的预测仍被选为最优 | 默认要求 100% 覆盖，部分缺失也判 `:invalid` | 若正演只覆盖部分网格，设 `min_coverage=0.5` |
| 整数/类别空间很快停下 | 所有离散点都评估过了 | `res.stop_reason == :exhausted`；这是预期行为 |

---

## 8. 扩展点（加新东西的正确位置）

```julia
# 新采集函数
struct MyAcquisition <: BayesFit.AbstractAcquisition; α::Float64; end
BayesFit.score(a::MyAcquisition, μ, σ, ctx::PoolContext) = ...

# 新代理模型
struct MySurrogate <: BayesFit.AbstractSurrogateModel; ...; end
BayesFit.fit_surrogate(::Type{MySurrogate}, X, y; rng, kwargs...) = ...
BayesFit.predict(m::MySurrogate, x) = (μ, σ)

# 新损失
struct HuberLoss <: BayesFit.AbstractLoss; δ::Float64; end
BayesFit.loss(l::HuberLoss, responses, predictions) = ...

# 新约束（一般不需要：谓词已经够用）
```

---

## 9. 不要做的事

1. **不要把物理写进库**：`src/` 里不出现任何 Hamiltonian、单位换算、文件格式。
2. **不要绕过 `tell!` 改 `observations`**：记账、checkpoint、缓存都在 `tell!` 里。
3. **不要把 GP 的 `σ` 当参数误差棒**：它只表示"这一带采样密不密"。
4. **不要在批量模式下依赖 `ResponseObjective.validity`**：走 `evaluate()` 才生效。
5. **不要用惩罚项代替硬约束**：可行域小时惩罚面是平的（GP 学不到方向），用重参数化或过滤。
6. **不要指望批量越大越好**：`batch > 8` 时 BO 接近随机搜索；1 小时/次的评估用 `batch=4` 比较稳。
