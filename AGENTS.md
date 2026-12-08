# AGENTS.md —— BayesFit.jl 协作说明

`BayesFit.jl` 是一个**与物理无关、与调度器无关**的贝叶斯优化库，面向"单次评估很贵、
维度不高（2–8）、无梯度、基本确定性"的黑箱问题和"模型输出 → 参考数据"的拟合问题。

本文是 agent 的入口；细节读下面三处，**不要只凭本文动手**：

| 文档 | 内容 | 什么时候读 |
| --- | --- | --- |
| [`docs/AGENT_GUIDE.md`](docs/AGENT_GUIDE.md) | 接口全表、四种使用模板、推荐项目结构、失败模式 | **动手前必读** |
| [`README.md`](README.md) | 安装、快速开始、API 一览 | 第一次接触 |
| `docs/src/index.md` + docstring | 每个符号的权威说明 | 查签名/语义 |
| `test/` | 448 个断言，是最准的行为规范 | 想知道边界条件 |

> 语言约定：本文与 `docs/AGENT_GUIDE.md` 用中文（工作流文档）；`README.md`、docstring
> 与 API 文档用英文（对外发布）。

## 30 秒上手

```julia
using Pkg; Pkg.develop(path="/path/to/BayesFit.jl"); using BayesFit
mkpath("runs")

space = ParameterSpace(parameter(:J, 0.6, 1.4), parameter(:Δ, 0.4, 1.2), parameter(:Hz, 0.2))
strategy = OptimizationStrategy(KrigingModel,
    [Phase(ExpectedImprovementPlus(0.5), 4), Phase(ExpectedImprovement(0.0), 4)];
    initial_design = 6, seed = 1, checkpoint = "runs/fit.jld2")

function forward(θ)                        # 命名曲线：θ → (x, E, F)
    r = solver(θ)                          # 你的正演，只需调用一次
    (x = betas, E = r.E, F = r.F)
end
responses = [CurveResponse(:E, betas, E_ref), CurveResponse(:F, betas, F_ref)]
res = fit(space, forward, responses; strategy = strategy)
best_parameters(res), best_value(res)
```

## 能力清单（都在库里，不用自己实现）

- 参数：自由 / 固定 / 整数 / 类别 / **派生（ties，如 `Jzz = J1·δ`）**，线性或对数坐标
- 代理模型：`KrigingModel`（封装 `Surrogates.Kriging`，`p` 调光滑度）
- 采集函数：EI、EI-plus（探索比例）、UCB、PI；候选池 + 可选**局部精修**
- 预算：多阶段 `Phase`、批量 `ask!(opt, n)`（constant liar）、`run_batched!`
- 断点：JLD2 checkpoint（原子替换）、`resume`、`warm_start`
- 约束：可行性过滤（0 成本）/ 输出有效性 / **昂贵约束的 cEI**
- 数据：曲线、标量、派生量（`extract`）、权重、`rel/abs/sigma/协方差`、单边界
- 噪声：`repeats` 重复平均
- 持久化：`save_result`/`load_result`、`posterior_grid`（2D 后验切片）、JLD2

依赖只有 `Surrogates / Distributions / QuasiMonteCarlo / Optim / JLD2` + 标准库；
自研部分仅限于 EPL 语义（采集函数、批量选点、检查点、损失装配），不要往里加新轮子。

## 推荐项目结构（详见 guide §5）

```
myproject/
├── Project.toml   # 环境：BayesFit + 物理依赖
├── forward.jl     # 物理：θ → 曲线（含数据读取与单点损失；集群 worker 共用）
├── fit.jl         # 主拟合脚本：参数空间/响应/策略/约束 + 调 fit
├── submit.sh      # 本地或集群提交
└── analyze.jl     # 读 runs/ 出图、写结论
```

**θ 契约**：`θ` 的布局由 `forward.jl` 用 `const PARAMETER_NAMES` 声明，`fit.jl` 里
`@assert Tuple(parameter_names(space)) == PARAMETER_NAMES`。分文件的判据：正演会不会被
主脚本以外的东西调用（集群 worker、画图、交叉验证）。

## 修改本库的规则

1. `src/` 不出现物理（Hamiltonian、单位换算、文件格式）和调度器（SLURM/PBS）知识。
2. 新类型照既有模式：抽象超类型 + 不可变具体 struct + `score` / `predict` /
   `predictions` / `loss` / `satisfied` / `evaluate` 上的方法；**不要**用符号开关。
3. 每个公开符号：在 `src/BayesFit.jl` 导出、有 docstring、在 `test/` 有断言、在
   `docs/src/index.md` 的 `@docs` 里出现。
4. 改完跑 `julia --project=. -e 'using Pkg; Pkg.test()'`（当前 448 个断言），并更新
   `docs/AGENT_GUIDE.md` 里受影响的章节（尤其是失败模式表）。
   新增/删除测试后，用 `UPDATE_TEST_COUNT=1 julia --project=. test/runtests.jl`
   同步 `TEST_COUNT`、README 徽章与两处文档里的断言数（末尾有一个守护测试会检查它们一致）。
5. 版本号：破坏性变更走 major，新增能力走 minor，修 bug 走 patch；变更写进 `CHANGELOG.md`。

## 三条最容易犯的错

1. **数据/正演的网格与单位不一致**（我们踩过 β 标签是物理 β 一半的坑）→ 先在真值点算一次损失。
2. **`y = 0` 的目标配 `style=:relative`** → 尺度为 0 被跳过，损失恒 0、参数不动。
3. **批量模式里依赖 `ResponseObjective.validity`** → 它只在 `evaluate()` 路径生效，
   外部 evaluator 必须自己把不可行点返回 `NaN`。
