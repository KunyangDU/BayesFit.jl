# Worked example — recovering exchange parameters from a noisy specific-heat curve

A 4×4 spin-½ XXZ model on a cylinder, sampled the way an experiment would sample it:
the observable is the **specific heat** (a derivative), the "theory" side can only afford
**a few dozen ED evaluations**, and the data carry **1 % measurement noise**.

The point of the example is the wiring, not the physics: a cheap surrogate, an expensive
forward model, a derived observable, and a fit that has to be honest about its noise floor.

```
        truth (J=1.0, Δ=0.8)                      fit
              │                                    │
              ▼                                    ▼
   ED spectrum → E(β) dense              θ → ED (≈2 min) → E(β) at 14 scatter T
              │                                    │
     C = β² Var(ε)  (+1 % noise)        cubic spline through E → dE/dβ → C(β)
              │                                    │
              └──────────► χ²(θ) = Σ (C_data − C_model)²/σ² ◄──┘
                                   ▲
                                   │  Bayesian optimization (14 evaluations)
```

## Setup

| Piece | Choice |
| --- | --- |
| Model | 4×4 XXZ, `YCSqua(4,4)` (28 bonds), Hz = 0.2, truth J = 1.0, Δ = 0.8 |
| Data | 57 temperatures, β ∈ [0.4, 6]; C = β²Var(ε) from the exact spectrum, 1 % peak noise (σ = 0.0757) |
| Forward | one full ED → E at **14** temperatures → cubic spline → analytic derivative → C(β) |
| Cost | ≈ 110 s per evaluation on 8 threads (`ed_spectrum`) |
| Search | J ∈ [0.6, 1.4], Δ ∈ [0.4, 1.2], Hz fixed; 6 LHS + 8 BO evaluations |
| Loss | `QuadraticLoss(:log10)` over `CurveResponse(:C, …, style=:sigma)`, i.e. residuals in units of σ |
| Surrogate | `KrigingModel` with `p = 1.0` (the loss surface has kinks from the spline) |

## Result

| | value |
| --- | --- |
| **Best fit** | **J = 0.9904, Δ = 0.8445** |
| Parameter error | ΔJ = −0.96 %, ΔΔ = **+5.6 %** |
| log₁₀ loss | 0.0893 (χ²/point = 1.23) |
| Loss at the true parameters | 0.0305 (χ²/point = 1.07) — the noise floor |
| Cost | 14 × 110 s ≈ 26 min |

The fitted χ² is only 15 % above the truth's, so **the 5.6 % bias in Δ is consistent with
1 % noise on a derivative observable**: the specific-heat curve constrains J sharply and Δ
only to a few per cent. The surrogate map shows this directly — a narrow valley in J and a
much wider one in Δ.

## Figures

**Fit to the "experimental" curve** — the peak region is reproduced almost perfectly; the
residual structure at low and high T is the Δ bias plus the spline's edge error.

![specific heat fit](figures/fig3_fit.png)

**Where the optimizer went** (top) and **how the loss fell** (bottom). The background is the
*surrogate posterior*, not the true loss — a true map would need 60×60 ED runs (≈ 100 h).

![map and convergence](figures/fig4_combined.png)

Individual panels: [`figures/fig1_map.png`](figures/fig1_map.png),
[`figures/fig2_convergence.png`](figures/fig2_convergence.png),
[`figures/fig3_fit.png`](figures/fig3_fit.png),
[`figures/fig4_combined.png`](figures/fig4_combined.png).

## Reproducing

```bash
cd examples/heat_capacity
julia --project=. -e 'using Pkg; Pkg.develop(path = "../.."); Pkg.instantiate()'

julia --project=. -t 8 generate_data.jl   # one ED at the truth + noise   (~2 min)
julia --project=. -t 8 fit.jl             # 14 evaluations                (~26 min)
julia --project=. analyze.jl              # figures                       (~20 s)
```

The directory ships with `data.jld2` and the artifacts of the run above
(`runs/heat_capacity/`), so `analyze.jl` works without re-running anything.

| File | Role |
| --- | --- |
| `model.jl` | ED spectrum, thermodynamics, the spline forward |
| `generate_data.jl` | builds the noisy "experimental" curve |
| `fit.jl` | parameter space, responses, phases, checkpoint — the fitting script |
| `truth_loss.jl` | evaluates the loss at the true parameters (the floor) |
| `analyze.jl` | figures and `summary.txt` |
| `data.jld2` | the generated data |
| `runs/heat_capacity/` | checkpoint, result snapshot, posterior grid, history |

## What this example exercises in the library

- `ResponseObjective` with a derived observable (`CurveResponse` + `:sigma` weighting);
- a two-dimensional `ParameterSpace` with one fixed parameter;
- phased budget (explore → refine → polish) around a 2-minute evaluation;
- JLD2 checkpoint and result snapshot, `posterior_grid` for the map;
- `truth_loss.txt` as an external reference line — the library has no notion of "truth",
  the analysis script supplies it.
