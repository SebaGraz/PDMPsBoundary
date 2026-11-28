# Figure 1 (`output1.png`): the illustrative example of Section 1.2.
#
# A d = 80 dimensional Zig-Zag sampler with boundaries targeting the measure on [0,1]^d with
# density proportional to exp(-Ψ(x)),
#
#     Ψ(x) = x'Γx/2 - Σ_{j even} log(x_j) + c Σ_j 1(x_j > 1/2),      c = log 2,
#
# with respect to ∏_j (1(0 ≤ x_j ≤ 1) dx_j + δ_{1/4}(dx_j)), where Γ = SS' and
# S = 1.3 I + 0.5 C, with the entries of C equal to 0 with probability 0.9 and N(0, 1) otherwise.
#
#   * random reflections and repelling walls: the density vanishes at x_j = 0 for even j;
#   * sticky floors: every coordinate hitting 1/4 stays there for an Exp(1) time;
#   * soft walls: a coordinate hitting 1/2 from below is reflected with probability 1/2;
#   * hard walls at 0 and 1.
#
# Usage:   julia scripts/fig1_showcase.jl
# Output:  output/output1.png
#
# Recreated from `research/discontinuities/teaser/zigzagex.jl` (epidemiology branch of
# ZigZagBoomerang.jl). The random numbers differ from those of the published figure.

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using PDMPBoundaries
using CairoMakie
using StableRNGs
using SparseArrays

const OUTDIR = joinpath(@__DIR__, "..", "output")
mkpath(OUTDIR)

# --- parameters of the experiment -------------------------------------------------------
seed = 1
d = 80          # dimension
T = 150.0       # final clock

# --- target and initial state -----------------------------------------------------------
rng = StableRNG(seed)
Γ = showcase_precision(rng, d; diagonal = 1.3, scale = 0.5, p = 0.1)
x0 = [rand(rng) for _ in 1:d]
θ0 = [randsign(rng) for _ in 1:d]

# --- Zig-Zag sampler with boundaries ----------------------------------------------------
trace, events, nactions = showcase(rng, Γ, x0, θ0, T;
    haslog = iseven,            # coordinates with density vanishing at 0 (repelling walls)
    sticky = 0.25, κ = 1.0,     # sticky floor at 1/4, sticking time Exp(κ)
    jump = 0.5, a = 0.5)        # soft wall at 1/2: reflected with probability a from below

println("Zig-Zag sampler with boundaries: d = $d, T = $T")
println("  events (changes of velocity): ", length(events), ", proposed actions: ", nactions)
for (k, name) in enumerate(SHOWCASE_ACTIONS)
    k == 1 && continue
    println("  ", rpad(name, 18), count(ev -> ev[5] == k, events))
end

# --- figure -----------------------------------------------------------------------------
ts, X = joint_path(trace, [1, 2])   # break points of the first two coordinates

fig = Figure(size = (1200, 600))
ax1 = Axis(fig[1:2, 1], xlabel = "x1", ylabel = "x2", xticks = 0:0.5:1, yticks = 0:0.5:1)
ax2 = Axis(fig[1, 2], xlabel = "t", ylabel = "x1", yticks = 0:0.5:1)
ax3 = Axis(fig[2, 2], xlabel = "t", ylabel = "x2", yticks = 0:0.5:1)

lines!(ax1, X[:, 1], X[:, 2], color = (:black, 0.5), linewidth = 1.5)
limits!(ax1, 0, 1, 0, 1)
lines!(ax2, ts, X[:, 1], color = (:black, 0.5), linewidth = 1.5)
lines!(ax3, ts, X[:, 2], color = (:black, 0.5), linewidth = 1.5)
hlines!(ax2, [0.5], color = :blue, linewidth = 1)
hlines!(ax3, [0.5], color = :blue, linewidth = 1)
Label(fig[0, 1:2], "Zig-Zag sampler on a constrained space and discontinuous target", fontsize = 20)

file = joinpath(OUTDIR, "output1.png")
save(file, fig; px_per_unit = 1)
println("saved ", file)
