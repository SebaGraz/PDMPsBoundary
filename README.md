# PDMPsBoundary

Julia implementation of *Piecewise deterministic Monte Carlo with boundary conditions*
by J. Bierkens, S. Grazzi, G. Roberts and M. Schauer (arXiv:2303.08023).

This directory is a standalone repository containing all the code needed to reproduce
the numerical experiments. The Julia package is named `PDMPBoundaries` and is loaded
with `using PDMPBoundaries`. Run the commands below from this directory.

## Layout

| Folder | Content |
|---|---|
| `src/` | Julia package `PDMPBoundaries` with the samplers. |
| `scripts/` | One script per figure of the paper. |
| `test/` | Tests comparing each sampler with an independent computation. |
| `Project.toml` | Package metadata and dependencies. |
| `Manifest.toml` | Exact dependency versions used for the experiments. |
| `output/` | Generated figures, tables and animations. Created by the scripts and ignored by Git. |

## Simulations

The code was written and tested with Julia 1.12.3; `Manifest.toml` records the exact package versions
(with another Julia version, run `Pkg.resolve()` before instantiating). Install the dependencies once
with

```
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

and run the scripts from the root of the repository:

| Figure | Script | Output in `output/` | Run time |
|---|---|---|---|
| 1 (illustrative example) | `julia scripts/fig1_showcase.jl` | `output1.png` | 10 s |
| 2, 3 (SIR model with notifications) | `julia scripts/fig2_fig3_sinr.jl` | `epidemic_simulation.png`, `some_traces.png`, `histograms.png` | 15 s |
| 4, 8 (teleportation rules) | `julia scripts/fig4_fig8_teleportation_rules.jl` | `succ_teleport.png`, `unsucc_teleport2.png`, `teleport_v1.png`, `teleport_v2.png`, `teleport_v3.png` | 10 s |
| 5, 6 (hard spheres) | `julia scripts/fig5_fig6_hard_spheres.jl` | `initial_configuration.png`, `bps_traces.png` (and the single panels `bps_1.png`, `bps_2.png`, `bps_2_jumps.png`) | 15 s |
| 7, Table 1 (hard spheres: comparison of three samplers) | `julia --threads=auto scripts/fig7_hard_spheres_benchmark.jl` | `hard_spheres_acf.png`, `hard_spheres_ess.tex` | 7 min on 8 cores |
| 9, Table 2 (speed-up function, Appendix D) | `julia scripts/fig9_speedup.jl` | `speedup.png`, `speedup_table.tex` | 80 s |
| animations of the hard spheres | `julia scripts/hard_spheres_animation.jl [tmax]` | `hard-sphere-standard-bps.mp4`, `hard-sphere-bps-teleport.mp4` | 30 s |

Figure 6 is `bps_traces.png`, with three panels: the standard BPS, the BPS with teleportation
(T-BPS) and the T-BPS with a speed-up function (T-BPS-SU). Lines are interrupted at teleportations,
where the trajectory is discontinuous. The script also writes the individual panels.
The `.tex` outputs contain table rows ready to copy into the manuscript. Existing local outputs
are retained, but a fresh clone generates them by running the corresponding scripts.

The script of Figure 7 and Table 1 is the only long one: it simulates about 7·10⁹ events (45 minutes
on one core). `julia --threads=auto scripts/fig7_hard_spheres_benchmark.jl 0.02` runs it at 2% of its
length, in less than a minute, and writes rough estimates to files with the suffix `_quick`. The
estimates do not depend on the number of threads.

All random numbers come from `StableRNGs` and only uniform variates are drawn from it, so the
simulated trajectories do not depend on the Julia version. The seeds and all parameters are at the
top of each script.

### What the scripts simulate

* **Illustrative example** (Section 1.2). Zig-Zag sampler in dimension `d = 80` on `[0,1]^d` with
  potential `Ψ(x) = x'Γx/2 − Σ_{j even} log(x_j) + log(2) Σ_j 1(x_j > 1/2)` and a Dirac mass at `1/4`
  in every coordinate, where `Γ = SS'`, `S = 1.3 I + 0.5 C`, and the entries of `C` are zero with
  probability 0.9 and standard normal otherwise. Every coordinate sticks at `1/4` for an `Exp(1)`
  time, is reflected with probability `1/2` when hitting `1/2` from below, and is reflected at 0 and 1;
  the even coordinates are repelled from 0.
* **SIR model with notifications** (Section 3.1). `d = 50`, `d(i,j) = 0.4·1(|i−j| ≤ 5)`, baselines
  `0.9 Unif(0,1) + 0.7`, delay between infection and notification `Exp(0.3)`, `T = 5`, final clock 500,
  as in the paper. Two parameters are not reported in the paper and are set as in the code from which
  the sampler was recovered: the reduction of the infectivity after notification, `γ = 0.1`, and the
  removal rate of notified individuals, `δ2 = 0.5`. The sampler is started in the true infection times.
* **Hard spheres** (Section 3.2). `N = 6`, `Ψ₀(x) = ‖x‖²/4`, refreshment rate 0.01, final clock 2000.
  The radii and the initial configuration were measured on the published Figure 5. At a
  teleportation the velocities of the two colliding spheres are updated with `R_n(κ(x), −v)` and the
  other spheres keep their velocity (`velocity = :pair`); this was identified from the published
  animations. `bps_hard_spheres` also implements the two teleportation rules of Appendix C and two
  other velocity rules.
* **Hard spheres: speed-up function and comparison of the samplers** (Section 3.2, Table 1 and
  Figure 7). The teleportation of Section 3.2 is the reflection of the two colliding spheres through
  the point `(r_i x_i + r_j x_j)/(r_i + r_j)`, which leaves `Σ r_l ‖x_l‖²` unchanged. With the speed-up
  function `s(x) = exp(Ψ(x) − Ψ_ω(x))`, `Ψ_ω(x) = Σ ω_l Ψ₀(x_l)`, `ω_l = r_l / max r` (keyword
  `speedup = speedup_weights(hs)` of `bps_hard_spheres`), every teleportation which proposes a valid
  configuration is accepted. The process is simulated as a change of time of the sampler without
  speed-up function for the potential `Ψ_ω` (Proposition 1), with refreshment rate `0.01 s(x)`; the time
  spent on each segment, an integral of the exponential of a quadratic polynomial, is computed with
  Gauss–Legendre quadrature (relative error below 10⁻¹²). In Figure 6 the trajectory of this sampler
  has as many events as the trajectory of the BPS with teleportation. The standard BPS, the BPS with
  teleportation (T-BPS) and the T-BPS with speed-up function (T-BPS-SU) are compared for `Ψ₀(x) = ‖x‖²/(2σ²)`,
  `σ² ∈ {2, 1, 1/2}`, through the effective sample size of `⟨x_i, x_j⟩` per event (batch means, 8 runs
  of 10⁷ to 3·10⁸ events observed on 2·10⁶ times) and its autocorrelation function. The clock of the
  process with speed-up function is not comparable with the other two, so the lags are measured in
  events. For `σ² = 1/2` the standard BPS almost never changes the arrangement of the spheres and its
  effective sample size is not estimated.

* **Piecewise-constant speed-up function** (Appendix D). Zig-Zag sampler in dimension 2 for the density
  proportional to `exp(−‖x‖²/2 − c·1(‖x‖ > r))`, with speed-up function `s = 1` in the disc of radius `r`
  and `s = s₂` outside, for `s₂ ∈ {1, e^{c/2}, e^c}`; with `s₂ = e^c` the process is never reflected at
  the circle. For `r ∈ {1, 2}` and `e^{−c} ∈ {0.5, 0.1, 0.01}` the samplers are compared through the
  variance of the estimators of `μ(‖x‖ > r)` and `E‖x‖²` over 2000 runs of 50 000 events started from
  the target (Table 2); Figure 9 shows two trajectories and the running estimates for `r = 1`, `e^{−c} = 0.1`.

The figures of the first submission use different realisations of the first three experiments:
the original scripts and seeds are lost. The reconstructed settings are documented above,
including `Γ = SS'`, `c = log 2`, `γ = 0.1`, `δ2 = 0.5` and the velocity rule at a teleportation.

## Tests

```
julia --project=. test/runtests.jl      # about one minute
```

Each sampler is compared with expectations under its target measure computed independently:
numerical integration and a Gibbs sampler for the illustrative example, numerical integration and an
independence Metropolis sampler for the SIR model, rejection sampling for the hard spheres (standard
BPS, every teleportation rule, and several speed-up functions), exact values for the Zig-Zag sampler
with speed-up function.

## Origin of the code

The original scripts of the paper are lost. The code was recovered from the `epidemiology` branch of
[ZigZagBoomerang.jl](https://github.com/mschauer/ZigZagBoomerang.jl) (S. Grazzi and M. Schauer, MIT
licence), commit `514a8d7` of April 2022, which predates the paper:

* `src/engine.jl`, `src/zigzag_rules.jl`, `src/priority_queue.jl`, `src/poisson_time.jl` and
  `src/showcase.jl`: ported from `src/engine.jl`, `src/zigzag.jl`, … and
  `research/discontinuities/teaser/zigzagex.jl`;
* `src/sinr.jl`, `src/zigzag_sinr.jl`: based on `research/discontinuities/epidemiology/`
  (`virus_forward.jl`, `opt_zz_epi3.jl`, `plotting.jl`). The sampler was brought in line with the
  paper: stuck particles are released at rate `β_i(x)/2`, a released particle is moved below the other
  stuck particles in the ordering, and a stuck particle with zero infectious pressure is never released;
* `src/hard_spheres.jl`: written from the description in the paper (the branch only contains an early
  Zig-Zag prototype, `research/discontinuities/balls/`), and checked against the published animations
  in [SebaGraz/hard-sphere-model](https://github.com/SebaGraz/hard-sphere-model); the speed-up function
  was added for the revision of November 2026;
* `src/speedup.jl`: written for the revision of November 2026 (new example of Appendix D).
