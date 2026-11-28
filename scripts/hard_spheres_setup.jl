# Common setup of the hard-sphere experiment of Section 3.2: parameters, initial
# configuration and the two runs (BPS without and with teleportation). Included by
# `fig5_fig6_hard_spheres.jl`, `fig7_hard_spheres_benchmark.jl` and `hard_spheres_animation.jl`.
#
# N = 6 hard spheres in the plane with radii r_i ∈ [2, 3.5], target N(0, 2 I) for each centre
# (Ψ₀(x) = ‖x‖²/4) conditioned on the spheres not overlapping.
#
# The original script is lost. The radii and the initial configuration below were measured
# on the published Figure 5 (precision about 0.02), and the velocity rule at a teleportation
# and the time grid were identified from the published animations
# (https://github.com/SebaGraz/hard-sphere-model).

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using PDMPBoundaries
using CairoMakie
using Colors
using LinearAlgebra
using StableRNGs

const OUTDIR = joinpath(@__DIR__, "..", "output")
mkpath(OUTDIR)

# --- parameters of the experiment -------------------------------------------------------
seed = 1
T = 2000.0                 # final clock
λref = 0.01                # refreshment rate
teleportation = :weighted  # rule of Section 3.2 (:swap and :small are the alternatives of Appendix C)
velocity = :pair           # velocity after a teleportation: R_n(κ(x), -v) for the two colliding spheres
                           # (:all applies it to all the spheres, :keep leaves the velocity unchanged)
dt = 0.5                   # mesh of the time grid of the traces and of the animations

# Radii (in the paper r_i ∼ 2.0 + 1.5 Unif(0,1)) and centres of the initial configuration,
# sorted by decreasing radius.
radii = [3.274, 2.972, 2.596, 2.143, 2.100, 2.085]
centres = [(0.0, 0.0), (3.423, 5.555), (-6.382, -4.302), (5.504, -0.234), (-5.343, 1.229), (-0.582, -5.508)]
# To draw new radii instead:
#   rng0 = StableRNG(seed); radii = sort([2.0 + 1.5*rand(rng0) for _ in 1:6], rev = true)
# and choose centres such that the spheres do not overlap.

N = length(radii)
hs = HardSpheres(radii, 2; σ2 = 2.0)              # Ψ₀(x) = ‖x‖²/(2σ2) = ‖x‖²/4
x0 = collect(Iterators.flatten(centres))
@assert isadmissible(hs, x0)

# the two spheres with the largest radii, and the functional ⟨x_i, x_j⟩ shown in Figure 6
i, j = sortperm(radii, rev = true)[1:2]
inner(x) = dot(x[2i-1:2i], x[2j-1:2j])

# colours: from red (largest sphere) to green (smallest)
colors = range(colorant"red", stop = colorant"green", length = N)[invperm(sortperm(radii, rev = true))]

"Figure with the spheres in the configuration `x`; returns the figure and the observable of the circles."
function configuration_figure(x)
    fig = Figure(size = (700, 700), backgroundcolor = RGBf(0.98, 0.98, 0.98))
    ax = Axis(fig[1, 1], title = "Configuration hard balls", titlefont = :regular, aspect = DataAspect())
    limits!(ax, -10, 10, -10, 10)
    circles = Observable([Circle(Point2f(x[2k-1], x[2k]), Float32(radii[k])) for k in 1:N])
    poly!(ax, circles, color = colors)
    fig, circles
end

# --- the two samplers ---------------------------------------------------------------------
rng = StableRNG(seed)
v0 = [randnormal(rng) for _ in x0]                # initial velocity, the same for both samplers

trace_bps, stats_bps = bps_hard_spheres(StableRNG(seed), hs, x0, v0, T; λref, teleportation = :none)
trace_tbps, stats_tbps = bps_hard_spheres(StableRNG(seed), hs, x0, v0, T; λref, teleportation, velocity)

println("Hard-sphere model: N = $N spheres, final clock $T, refreshment rate $λref")
println("BPS without teleportation: ", stats_bps)
println("BPS with teleportation:    ", stats_tbps)
println("  proposals κ(x) ∈ A: ", round(100*stats_tbps.valid/stats_tbps.hits, digits = 1), "% of the collisions; ",
    "accepted: ", round(100*stats_tbps.teleportations/max(1, stats_tbps.valid), digits = 1), "% of them")
