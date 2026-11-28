# Figure 4 (`succ_teleport.png`, `unsucc_teleport2.png`) and Figure 8 (`teleport_v1.png`,
# `teleport_v2.png`, `teleport_v3.png`): illustration of the teleportation portals for
# hard-sphere models (Section 3.2 and Appendix C).
#
# Left panels: a configuration x on the boundary (the red and the blue sphere touch).
# Right panels: the proposed configuration κ(x).
#
#   teleport_v1.png  rule of Section 3.2 / Appendix C.3: the smaller sphere moves more than the larger one
#   teleport_v2.png  Appendix C.1: swap the centres
#   teleport_v3.png  Appendix C.2: move only the smaller sphere
#   succ_teleport.png      valid proposal, κ(x) ∈ A (same picture as teleport_v1.png)
#   unsucc_teleport2.png   invalid proposal, κ(x) ∉ A: after teleportation two spheres overlap
#
# Usage:   julia scripts/fig4_fig8_teleportation_rules.jl
# Output:  output/succ_teleport.png, output/unsucc_teleport2.png, output/teleport_v{1,2,3}.png

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using PDMPBoundaries
using CairoMakie

const OUTDIR = joinpath(@__DIR__, "..", "output")
mkpath(OUTDIR)

# The two touching spheres: red (small) and blue (large); their radii add up to the
# distance between the centres.
const RED, BLUE = 1, 2
centres = [(3.0, 3.3), (4.0, 2.3), (2.0, 2.0), (5.0, 4.2)]
radii = [0.4, sqrt(2) - 0.4, 0.5, 0.8]
extra_centre, extra_radius = (2.7, 2.6), 0.15   # small sphere which makes the proposal invalid

configuration(centres) = collect(Iterators.flatten(centres))

function draw!(ax, hs, x; cross = Int[])
    for i in nspheres_(hs):-1:1
        c = Point2f(x[2i-1], x[2i])
        color = i == RED ? (:red, 0.5) : i == BLUE ? (:blue, 0.5) : :white
        poly!(ax, Circle(c, Float32(hs.r[i])); color, strokecolor = :black, strokewidth = 1.5)
    end
    # spheres to be drawn on top, marked with a cross (overlapping after teleportation)
    for i in cross
        c = Point2f(x[2i-1], x[2i])
        poly!(ax, Circle(c, Float32(hs.r[i])); color = :white, strokecolor = :black, strokewidth = 1.5)
        text!(ax, c; text = "x", color = :red, align = (:center, :center), fontsize = 18)
    end
    scatter!(ax, [Point2f(x[2i-1], x[2i]) for i in (RED, BLUE)]; color = :black, markersize = 12)
    ax
end
nspheres_(hs) = length(hs.r)

function teleportation_figure(file, rule; extra = false)
    cs = extra ? [centres; extra_centre] : centres
    rs = extra ? [radii; extra_radius] : radii
    hs = HardSpheres(rs, 2)
    x = configuration(cs)
    y = teleport(hs, x, RED, BLUE, rule)
    valid = isadmissible(hs, y)

    fig = Figure(size = (900, 450))
    ax1 = Axis(fig[1, 1], title = "before teleportation", titlefont = :regular, aspect = DataAspect(), xticks = 0:6, yticks = 0:6)
    ax2 = Axis(fig[1, 2], title = "after teleportation", titlefont = :regular, aspect = DataAspect(), xticks = 0:6, yticks = 0:6)
    limits!(ax1, 0, 6, 0, 6)
    limits!(ax2, 0, 6, 0, 6)
    draw!(ax1, hs, x)
    # spheres overlapping with the red or the blue one after teleportation
    overlapping = [i for i in 3:length(rs) if any(hypot(y[2i-1] - y[2j-1], y[2i] - y[2j]) < rs[i] + rs[j] for j in (RED, BLUE))]
    draw!(ax2, hs, y; cross = overlapping)
    save(file, fig; px_per_unit = 1)
    println("saved ", file, "   (rule = :", rule, ", κ(x) ∈ A: ", valid, ")")
end

teleportation_figure(joinpath(OUTDIR, "teleport_v1.png"), :weighted)
teleportation_figure(joinpath(OUTDIR, "teleport_v2.png"), :swap)
teleportation_figure(joinpath(OUTDIR, "teleport_v3.png"), :small)
teleportation_figure(joinpath(OUTDIR, "succ_teleport.png"), :weighted)
teleportation_figure(joinpath(OUTDIR, "unsucc_teleport2.png"), :weighted; extra = true)
