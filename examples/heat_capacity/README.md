# Example\: Specific heat of a 4×4 XXZ model
We offer here two examples that chain together: **Example 1** turns an exact
diagonalization (ED) into a simulated specific-heat measurement, and **Example 2** recovers
the exchange parameters from that measurement with only a handful of ED evaluations. \
Please run **generate_data.jl** first, then **fit.jl**, then **analyze.jl**.

# Example 1\: ED — simulate the experiment

## Hamiltonian ##
$$H = J \sum_{\langle i,j\rangle} \left( S_i^x S_j^x + S_i^y S_j^y + \Delta S_i^z S_j^z \right) - H_z \sum_i S_i^z$$

with $J = 1.0$, $\Delta = 0.8$, $H_z = 0.2$. The lattice is `YCSqua(4, 4)`: a 4×4
cylinder with open boundaries along $x$ and periodic along $y$, i.e. **28 bonds** and a
Hilbert space of $2^{16} = 65536$ states.

## Simulated experimental data ##
The "experiment" is a specific-heat curve. From the exact spectrum $\{\varepsilon_n\}$ the
energy and the specific heat at inverse temperature $\beta$ are

$$E(\beta) = \frac{\sum_n \varepsilon_n e^{-\beta \varepsilon_n}}{\mathcal{Z}(\beta)},
\qquad
C(\beta) = \beta^2 \operatorname{Var}_\beta(\varepsilon) = -\beta^2 \frac{\partial E}{\partial \beta}.$$

We evaluate both on **57 temperatures**, $\beta \in [0.4, 6]$ (i.e. $T \in [0.17, 2.5]$),
and add Gaussian noise with $\sigma = 1\%$ of the peak value, $\sigma = 0.0757$. The peak
itself is $C \approx 7.57$ per bond at $\beta = 1.6$ ($T \approx 0.63$). The exact curve and
the noisy one are stored together, so later comparisons can separate "noise" from "model
error".

## Numerical method ##
ED is done **sector by sector** in the total $S^z$: the Hamiltonian is block diagonal in
the number of up spins $k = 0 \dots 16$, so only dense blocks of size
$\binom{16}{k}$ are diagonalized (the largest is $\binom{16}{8} = 12870$). The blocks are
processed in parallel with `Threads.@threads` and the spectra are concatenated and sorted.
A full spectrum takes about **110 s on 8 threads** and is exact to machine precision, so
the "measurement" has statistical noise only.

## Results ##
* Inverse temperature ```data["betas_dense"]```
* Exact per-site energy $E(\beta)$ ```data["E_exact"]```
* Exact per-site specific heat $C(\beta)$ ```data["C_exact"]```
* Simulated measurement $C_{\rm data}(\beta) = C(\beta) + \mathcal{N}(0, \sigma^2)$ ```data["C_data"]```
* Noise level $\sigma$ ```data["sigma"]```
* Parameters used for the "experiment" ```data["truth"]```
* The 14 temperatures at which the model is allowed to compute $E$ ```data["betas_scatter"]```

## Script and parameter settings ##

### generate_data.jl ###
* Set the "true" parameters of the simulated experiment.
```julia
const TRUTH = (J = 1.0, Δ = 0.8, Hz = 0.2)
```
* Set the dense temperature grid on which the measurement is reported.
```julia
const BETAS_DENSE = collect(0.4:0.1:6.0)
```
* Set the sparse grid at which the *theory* side is later allowed to compute $E$ (used by
  Example 2; kept here so that data generation defines the whole protocol).
```julia
const BETAS_SCATTER = [0.4, 0.7, 1.0, 1.3, 1.6, 1.9, 2.2, 2.6, 3.0, 3.5, 4.0, 4.7, 5.3, 6.0]
```
* Set the noise level as a fraction of the peak specific heat.
```julia
const NOISE_FRACTION = 0.01
```
* Diagonalize and write the data.
```julia
evals = ed_spectrum(LATTICE; J=TRUTH.J, Δ=TRUTH.Δ, Hz=TRUTH.Hz)
E, C = thermodynamics(evals, BETAS_DENSE)
```

### model.jl ###
* `ed_spectrum(Latt; J, Δ, Hz)` — sector-resolved ED, returns the sorted spectrum.
* `thermodynamics(evals, betas)` — $E(\beta)$ and $C(\beta) = \beta^2\operatorname{Var}(\varepsilon)$.
* `spline_capacity(evals, betas_scatter, betas_dense)` — the *expensive* forward model used
  by Example 2: energy at a few temperatures, cubic spline, analytic derivative.

# Example 2\: Bayesian optimization — recover $J$ and $\Delta$

## Hamiltonian ##
Same model as Example 1. The two free parameters are $J$ and $\Delta$; $H_z = 0.2$ is held
fixed. The "theory" side may only call `ed_spectrum` **14 times**, and each call is treated
as a two-minute experiment.

## Simulated data ##
The measurement is $C_{\rm data}(\beta)$ from Example 1: 57 temperatures with 1 % noise.
The target is not the energy but its derivative, so the fit is sensitive to the shape of
the curve rather than to a constant offset.

## Numerical method ##
* **Forward model.** For a candidate $(J, \Delta)$: one ED, keep $E$ at the 14 scatter
  temperatures, interpolate with a **cubic spline** (`Dierckx.Spline1D`), differentiate the
  spline analytically and form $C(\beta) = -\beta^2 \,\mathrm{d}E/\mathrm{d}\beta$ on the
  57-point grid. This mimics an experiment that measures $E$ at a few temperatures.
* **Loss.** $\chi^2(\theta) = \frac{1}{N}\sum_i \left[(C_{\rm data}(\beta_i) -
  C(\beta_i;\theta))/\sigma\right]^2$, reported as $\log_{10}$, i.e. residuals in units of
  the measurement error (`CurveResponse(:C, …; style = :sigma)`).
* **Optimizer.** `KrigingModel` (power-exponential correlation, roughness $p = 1$ because
  the spline leaves kinks) with a phased budget: 6 Latin-hypercube points, then
  EI-plus (exploration 0.5), EI-plus (0.1) and finally plain EI, 14 evaluations in total.
  The checkpoint is a JLD2 snapshot, so the run can be resumed.

## Results ##
| | value |
| --- | --- |
| **Best fit** | **$J = 0.9904$, $\Delta = 0.8445$** |
| Parameter error | $\Delta J = -0.96\,\%$, $\Delta\Delta = +5.6\,\%$ |
| $\log_{10}$ loss | $0.0893$ ($\chi^2/\text{point} = 1.23$) |
| Loss at the true parameters | $0.0305$ ($\chi^2/\text{point} = 1.07$) — the noise floor |
| Cost | 14 × 110 s ≈ 26 min |

The fitted $\chi^2$ is only 15 % above the truth's, so the 5.6 % bias in $\Delta$ is
consistent with 1 % noise on a derivative observable: the curve constrains $J$ sharply and
$\Delta$ only to a few per cent. Repeating the run with another seed moves the optimum
inside that band.

## Script and parameter settings ##

### fit.jl ###
* Set the search space; $H_z$ is fixed.
```julia
space = ParameterSpace(parameter(:J, 0.6, 1.4), parameter(:Δ, 0.4, 1.2), parameter(:Hz, 0.2))
```
* Compare the 57-point specific-heat curve with the measured one, weighted by $\sigma$.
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
* Keep the forward output so the residuals do not need a second ED.
```julia
keep_outputs = true, surrogate_options = (p = 1.0,)
```
* Run and store the result, the 2-D posterior slice and the history.
```julia
res = run!(opt)
save_result(res, joinpath(RUN, "result.jld2"))
JLD2.save_object(joinpath(RUN, "posterior.jld2"), posterior_grid(opt; dims = (1, 2), n = 60))
```

### truth_loss.jl ###
* Evaluate the loss at the true parameters to know the noise floor. It is written to
  `runs/heat_capacity/truth_loss.txt` and drawn in the convergence figure.

### analyze.jl ###
* Draw the posterior map, the convergence history and the fit; write `summary.txt`.
* If `result.jld2` cannot be read (a different library version), the observations are
  rebuilt from `checkpoint.jld2` and the best curve is recomputed with one ED.

## Figures ##

**Fit to the simulated measurement** — the peak region is reproduced almost perfectly; the
residual structure at low and high $T$ is the $\Delta$ bias plus the spline's edge error.

![specific heat fit](figures/fig3_fit.png)

**Surrogate posterior over $(J, \Delta)$ (top) and the loss history (bottom).** The
background is the *surrogate posterior*, not the true loss: a true map would need 60×60 ED
runs (≈ 100 h). The true parameters (cyan star) and the best fit (red star) are marked;
the last eight evaluations cluster in the valley.

![map and convergence](figures/fig4_combined.png)

Individual panels: [`figures/fig1_map.png`](figures/fig1_map.png),
[`figures/fig2_convergence.png`](figures/fig2_convergence.png).

## Reproducing ##
```bash
cd examples/heat_capacity
julia --project=. -e 'using Pkg; Pkg.develop(path = "../.."); Pkg.instantiate()'

julia --project=. -t 8 generate_data.jl   # Example 1   (~2 min)
julia --project=. -t 8 fit.jl             # Example 2   (~26 min)
julia --project=. analyze.jl              # figures     (~20 s)
```

The directory ships with `data.jld2` and the artifacts of the run above
(`runs/heat_capacity/`), so `analyze.jl` works without re-running anything.
