# Figure 5 (`initial_configuration`) and Figure 6 (`bps_traces.png`): hard-sphere model of
# Section 3.2.
#
# Three samplers are compared: the standard Bouncy Particle Sampler on the constrained space (BPS),
# the Bouncy Particle Sampler with teleportation, which tries to swap two spheres when they collide
# (T-BPS), and the T-BPS with the speed-up function s(x) = exp(Ψ(x) - Ψ_ω(x)) of Section 3.2, for
# which every valid teleportation is accepted (T-BPS-SU). The BPS and the T-BPS have refreshment
# rate 0.01 and final clock 2000, the T-BPS-SU has refreshment rate 0.01 s(x). The clock of a
# process with speed-up function is not comparable with the clock of the other two (multiplying s
# by a constant changes the unit of time): the T-BPS-SU is run for as many events as the T-BPS.
# The figures show the trace of ⟨x_i, x_j⟩ for the two spheres i, j with the largest radii.
#
# Usage:   julia scripts/fig5_fig6_hard_spheres.jl
# Output:  output/initial_configuration.png   (Figure 5)
#          output/bps_traces.png              (Figure 6: BPS, T-BPS and T-BPS-SU; the lines are
#                                              interrupted at the teleportations, where the
#                                              trajectory jumps)
#          output/bps_1.png                   (single panel: BPS)
#          output/bps_2.png                   (single panel: T-BPS)
#          output/bps_2_jumps.png             (as bps_2.png, with the line interrupted at the
#                                              teleportations)
#          The single panels are the two-panel version of Figure 6 (first submission, and the
#          revision until 28 November 2026).
#
# The parameters of the experiment are in `hard_spheres_setup.jl`. The random numbers differ
# from those of the published Figure 6.

include(joinpath(@__DIR__, "hard_spheres_setup.jl"))

# --- Figure 5: initial configuration ----------------------------------------------------
fig, _ = configuration_figure(x0)
file = joinpath(OUTDIR, "initial_configuration.png")
save(file, fig; px_per_unit = 1)
println("saved ", file)

# --- single panels: trace of ⟨x_i, x_j⟩ for the BPS and the T-BPS -------------------------
function trace_figure(file, ts, fs, title)
    fig = Figure(size = (800, 600))
    ax = Axis(fig[1, 1]; title, titlefont = :regular, xlabel = "BPS clock", ylabel = "<x_i,x_j>",
        xlabelsize = 18, ylabelsize = 18, yticks = -50:50:50)
    lines!(ax, ts, fs, linewidth = 1.5)
    ylims!(ax, -50, 50)
    save(file, fig; px_per_unit = 1)
    println("saved ", file)
end

ts, X = discretize(trace_bps, dt)
trace_figure(joinpath(OUTDIR, "bps_1.png"), ts, [inner(view(X, k, :)) for k in axes(X, 1)], "BPS")

ts, X = discretize(trace_tbps, dt)
trace_figure(joinpath(OUTDIR, "bps_2.png"), ts, [inner(view(X, k, :)) for k in axes(X, 1)], "T-BPS")

# the same trajectory, with the line interrupted at the teleportation times
ts, fs = functional_path(inner, trace_tbps, dt)
trace_figure(joinpath(OUTDIR, "bps_2_jumps.png"), ts, fs, "T-BPS")

# --- Figure 6: traces of the BPS, the T-BPS and the T-BPS-SU ------------------------------
nevents(stats) = stats.reflections + stats.refreshments + stats.hits

"Trajectory of the sampler up to its `n`-th event (the final clock is the time of that event)."
function trace_with_events(n; kwargs...)
    T = 1.0
    while true
        tr, stats = bps_hard_spheres(StableRNG(seed), hs, x0, v0, T; kwargs...)
        nevents(stats) >= n && return PDMPTrace(tr.events[1:n+1], tr.logs)
        T *= 2
    end
end

# T-BPS-SU, with as many events as the T-BPS
trace_su = trace_with_events(nevents(stats_tbps); λref, teleportation, velocity, speedup = speedup_weights(hs))
T_su = trace_su.events[end][1]
kinds = last.(trace_su.events)
println("BPS with teleportation and speed-up function: ", nevents(stats_tbps), " events (as the BPS with teleportation), ",
    "final clock ", round(T_su, digits = 3), ", ", count(==(:teleport), kinds), " teleportations")

# colours of the samplers as in Figure 7
panels = [("BPS", trace_bps, T, colorant"#257de0"), ("T-BPS", trace_tbps, T, colorant"#f47230"),
    ("T-BPS-SU", trace_su, T_su, colorant"#00b894")]
fig = Figure(size = (1200, 400), fontsize = 22)
for (col, (title, trace, Tend, color)) in enumerate(panels)
    ax = Axis(fig[1, col]; title, titlefont = :regular, xlabel = "clock", ylabel = col == 1 ? L"\langle x_i, x_j \rangle" : "",
        xticks = col == 3 ? (0:0.5:1) : (0:1000:2000), yticks = -50:25:25, yticklabelsvisible = col == 1,
        xgridcolor = colorant"#e7e7e7", ygridcolor = colorant"#e7e7e7")
    tgrid, values = functional_path(inner, trace, Tend*dt/T)    # the same number of points for every sampler
    lines!(ax, tgrid, values; color, linewidth = 1)
    limits!(ax, -0.02*Tend, 1.02*Tend, -60, 40)
end
colgap!(fig.layout, 40)
file = joinpath(OUTDIR, "bps_traces.png")
save(file, fig; px_per_unit = 2)
println("saved ", file)
