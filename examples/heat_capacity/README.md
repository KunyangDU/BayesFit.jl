# Example\: Fitting a simulated specific-heat measurement
We offer here an end-to-end example of parameter recovery: a 4×4 spin-½ XXZ model is
"measured" (the specific heat is computed exactly and corrupted with 1 % noise), and the
exchange parameters are then recovered with only **14 evaluations** of a forward model in
which one evaluation is treated as a two-minute experiment. \
Please run **generate_data.jl** first, then **fit.jl**, then **analyze.jl**.

## Model ##
$$
H = J \sum_{\langle i,j\rangle} \left( S_i^x S_j^x + S_i^y S_j^y + \Delta S_i^z S_j^z \right) - H_z \sum_i S_i^z
$$

The two exchange constants can also be written separately, as in most model files:
$J_{xy} = J$ multiplies the transverse part and $J_z = J\,\Delta$ the longitudinal one.

The lattice is `YCSqua(4, 4)`: a 4×4 cylinder with open boundaries along $x$ and periodic
along $y$, i.e. **28 bonds** and a Hilbert space of $2^{16} = 65536$ states. The "true"
parameters of the simulated experiment are $J = 1.0$, $\Delta = 0.8$ and $H_z = 0.2$;
$H_z$ is held fixed in the fit, while $J$ and $\Delta$ are free.

## 1\: Simulating the experiment ##
The measured quantity is the **specific heat**, i.e. a derivative of the energy. From the
exact spectrum $\{\varepsilon_n\}$,

$$
E(\beta) = \frac{\sum_n \varepsilon_n e^{-\beta \varepsilon_n}}{\mathcal{Z}(\beta)},
\qquad
C(\beta) = \beta^2 \operatorname{Var}_\beta(\varepsilon) = -\beta^2 \frac{\partial E}{\partial \beta}.
$$

* **Temperatures.** The measurement is reported on **57 points**, $\beta \in [0.4, 6]$
  ($T \in [0.17, 2.5]$). The peak is $C \approx 7.57$ per bond at $\beta = 1.6$.
* **Noise.** Gaussian noise with $\sigma = 1\%$ of the peak value ($\sigma = 0.0757$) is
  added to $C$; the exact curve is stored as well, so "noise" and "model error" can be
  separated later.
* **What theory is allowed to see.** The fit may compute the energy at only **14 scatter
  temperatures** $\beta \in \{0.4, 0.7, 1.0, \dots, 6.0\}$ — this is the protocol that makes
  the reconstruction non-trivial.
* **Numerical method (ED).** The Hamiltonian is block diagonal in the total $S^z$, so it is
  diagonalized **sector by sector** in the number of up spins $k = 0 \dots 16$: dense blocks
  of size $\binom{16}{k}$ (the largest is $\binom{16}{8} = 12870$), processed in parallel
  with `Threads.@threads`, then concatenated and sorted. A full spectrum takes about
  **110 s on 8 threads** and is exact to machine precision, so the measurement carries
  statistical noise only.
* **Output.** `data.jld2` stores `betas_dense`, `betas_scatter`, `E_exact`, `C_exact`,
  `C_data`, `sigma` and `truth`.

## 2\: Numerical algorithm ##
The task is $\min_{J,\Delta} \chi^2$, where every evaluation is one ED.

* **Forward model.** For a candidate $(J,\Delta)$: one ED, keep the energy at the 14
  scatter temperatures, interpolate it with a **cubic spline** (`Dierckx.Spline1D`),
  differentiate the spline analytically and form
  $C(\beta) = -\beta^2 \,\mathrm{d}E/\mathrm{d}\beta$ on the 57-point grid. This mimics an
  experiment that measures $E$ at a few temperatures and differentiates it.
* **Loss.** $\chi^2(\theta) = \frac{1}{N}\sum_i [(C_{\rm data}(\beta_i) -
  C(\beta_i;\theta))/\sigma]^2$, reported as $\log_{10}$, i.e. residuals in units of the
  measurement error (`CurveResponse(:C, …; style = :sigma)`). A prediction that misses part
  of the grid is rejected rather than partially scored.
* **Optimizer.** Bayesian optimization with a stationary surrogate
  (`KrigingModel`, power-exponential correlation, roughness $p = 1$ because the spline
  leaves kinks) and a phased budget: 6 Latin-hypercube design points, then
  EI-plus (exploration 0.5), EI-plus (0.1) and finally plain EI — **14 evaluations** in
  total units of ~2 min each.
* **Diagnostics and persistence.** Each evaluation is appended to a JLD2 checkpoint
  (atomic replacement, stable record ids), the result is stored as a versioned JLD2
  snapshot, and a 2-D posterior slice over $(J,\Delta)$ is kept for the map. The loss at
  the true parameters is evaluated separately to know the noise floor.

## Results ##
| | value |
| --- | --- |
| **Best fit** | **$J = 0.9904$, $\Delta = 0.8445$** (truth 1.0 / 0.8) |
| Parameter error | $\Delta J = -0.96\,\%$, $\Delta\Delta = +5.6\,\%$ |
| $\log_{10}$ loss | $0.0893$ ($\chi^2/\text{point} = 1.23$) |
| Loss at the true parameters | $0.0305$ ($\chi^2/\text{point} = 1.07$) — the noise floor |
| Cost | 14 × 110 s ≈ 26 min |

The fitted $\chi^2$ is only 15 % above the truth's, so the 5.6 % bias in $\Delta$ is
consistent with 1 % noise on a derivative observable: the curve constrains $J$ sharply and
$\Delta$ only to a few per cent.

## Figures ##

**Fit to the simulated measurement** — the peak region is reproduced almost perfectly; the
residual structure at low and high $T$ is the $\Delta$ bias plus the spline's edge error.

![specific heat fit](figures/fig3_fit.png)

**Surrogate posterior over $(J, \Delta)$ (top) and the loss history (bottom).** The
background is the *surrogate posterior*, not the true loss: a true map would need 60×60 ED
runs (≈ 100 h). The true parameters (cyan star) and the best fit (red star) are marked; the
last eight evaluations cluster in the valley.

![map and convergence](figures/fig4_combined.png)

Individual panels: [`figures/fig1_map.png`](figures/fig1_map.png),
[`figures/fig2_convergence.png`](figures/fig2_convergence.png).

## Script and parameter settings ##

### generate_data.jl ###
* Set the "true" parameters of the simulated experiment.
```julia
const TRUTH = (J = 1.0, Δ = 0.8, Hz = 0.2)
```
* Set the dense grid on which the measurement is reported and the sparse grid at which
  theory may compute the energy.
```julia
const BETAS_DENSE   = collect(0.4:0.1:6.0)
const BETAS_SCATTER = [0.4, 0.7, 1.0, 1.3, 1.6, 1.9, 2.2, 2.6, 3.0, 3.5, 4.0, 4.7, 5.3, 6.0]
```
* Set the noise level as a fraction of the peak specific heat, then diagonalize and write.
```julia
const NOISE_FRACTION = 0.01
evals = ed_spectrum(LATTICE; J = TRUTH.J, Δ = TRUTH.Δ, Hz = TRUTH.Hz)
E, C = thermodynamics(evals, BETAS_DENSE)
```

### fit.jl ###
* Set the search space; $H_z$ is fixed.
```julia
space = ParameterSpace(parameter(:J, 0.6, 1.4), parameter(:Δ, 0.4, 1.2), parameter(:Hz, 0.2))
```
* Compare the 57-point curve with the measurement, weighted by $\sigma$.
```julia
responses = [CurveResponse(:C, DATA.betas_dense, DATA.C_data;
                          style = :sigma, sigma = fill(DATA.sigma, length(DATA.C_data)))]
```
* Spend the budget: 6 design points plus 4 / 2 / 2 BO evaluations.
```julia
phases = [Phase(ExpectedImprovementPlus(0.5), 4),
          Phase(ExpectedImprovementPlus(0.1), 2),
          Phase(ExpectedImprovement(0.0), 2)]
```
* Keep the forward output (so the residuals need no second ED) and use a rough kernel.
```julia
keep_outputs = true, surrogate_options = (p = 1.0,)
```
* Run, then store the result and the posterior slice.
```julia
res = run!(opt)
save_result(res, joinpath(RUN, "result.jld2"))
JLD2.save_object(joinpath(RUN, "posterior.jld2"), posterior_grid(opt; dims = (1, 2), n = 60))
```

### truth_loss.jl ###
* Evaluate the loss at the true parameters (the noise floor); it is written to
  `runs/heat_capacity/truth_loss.txt` and drawn in the convergence figure.

### analyze.jl ###
* Draw the posterior map, the convergence history and the fit; write `summary.txt`.
* If `result.jld2` cannot be read (a different library version), the observations are
  rebuilt from `checkpoint.jld2` and the best curve is recomputed with one ED.

### model.jl ###
* `ed_spectrum(Latt; J, Δ, Hz)` — sector-resolved ED, returns the sorted spectrum.
* `thermodynamics(evals, betas)` — $E(\beta)$ and $C(\beta) = \beta^2\operatorname{Var}(\varepsilon)$.
* `spline_capacity(evals, betas_scatter, betas_dense)` — the forward model of section 2.

## Reproducing ##
```bash
cd examples/heat_capacity
julia --project=. -e 'using Pkg; Pkg.develop(path = "../.."); Pkg.instantiate()'

julia --project=. -t 8 generate_data.jl   # simulation   (~2 min)
julia --project=. -t 8 fit.jl             # fitting      (~26 min)
julia --project=. analyze.jl              # figures      (~20 s)
```

The directory ships with `data.jld2` and the artifacts of the run above
(`runs/heat_capacity/`), so `analyze.jl` works without re-running anything.
