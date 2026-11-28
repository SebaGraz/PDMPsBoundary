# Figure 2 (`epidemic_simulation.png`) and Figure 3 (`some_traces.png`, `histograms.png`):
# SIR model with notifications, Section 3.1.
#
# A population of d = 50 individuals. The infectivity of i towards j is C_ij = d(i,j) ϑ_i ξ_j with
# d(i,j) = 0.4 1(|i - j| ≤ 5) and baselines ξ_i, ϑ_i i.i.d. 0.9 Unif(0,1) + 0.7. The delay between
# infection and notification is Exp(0.3). The epidemic is simulated forward up to time T = 5,
# starting with individual 25 infected at time 0 (Figure 2). Given the notification and removal
# times, the latent infection times x_i = τ_i ∧ T are sampled with the sticky Zig-Zag sampler
# with final clock 500 (Figure 3).
#
# Usage:   julia scripts/fig2_fig3_sinr.jl
# Output:  output/epidemic_simulation.png   (Figure 2)
#          output/some_traces.png           (Figure 3, top)
#          output/histograms.png            (Figure 3, bottom)
#
# Recreated from `research/discontinuities/epidemiology/` (epidemiology branch of
# ZigZagBoomerang.jl). Two parameters are not reported in the paper and are set as in that
# code: the reduction γ = 0.1 of the infectivity after notification and the removal rate
# δ2 = 0.5 of notified individuals. The simulated data differ from those of the published figures.

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using PDMPBoundaries
using CairoMakie
using Colors
using StableRNGs
using Statistics

const OUTDIR = joinpath(@__DIR__, "..", "output")
mkpath(OUTDIR)

# --- parameters of the experiment -------------------------------------------------------
seed = 32            # all four statuses S, I, N, R are present at time T for this seed
N = 50               # population size (d in the paper)
T = 5.0              # observation time
index_case = 25      # infected at time 0
δ = 0.3              # rate of the delay between infection and notification
γ = 0.1              # reduction of the infectivity after notification (not reported in the paper)
δ2 = 0.5             # removal rate of notified individuals (not reported in the paper)
dist(i, j) = abs(i - j) <= 5 ? 0.4 : 0.0   # inverse distance d(i, j)
clock = 500.0        # final clock of the Zig-Zag sampler

# --- synthetic data ---------------------------------------------------------------------
rng = StableRNG(seed)
ξ = [0.9*rand(rng) + 0.7 for _ in 1:N]     # susceptibility baselines
ϑ = [0.9*rand(rng) + 0.7 for _ in 1:N]     # infectivity baselines
model = SINR(infectivity(dist, ϑ, ξ), γ, δ, T)
sim = forward_simulation(rng, model, δ2, index_case)
status = status_at_T(sim, T)

println("SIR model with notifications: N = $N, T = $T")
println("  infected before T: ", count(<(T), sim.τI), ", notified: ", count(<(T), sim.τN), ", removed: ", count(<(T), sim.τR))
println("  status at time T:  ", join(["$s: $(count(==(s), status))" for s in (:S, :I, :N, :R)], ", "))

# --- Figure 2: the simulated epidemic -----------------------------------------------------
colors = distinguishable_colors(N, [RGB(1, 1, 1), RGB(0, 0, 0)], dropseed = true)

fig = Figure(size = (1800, 1200))
ax = Axis(fig[1, 1], xlabel = "Time", ylabel = "Individual i", xticks = 0:2:4, yticks = 0:20:40)
vlines!(ax, [T], color = (:red, 0.5), linestyle = :dot)
for i in 1:N
    τi, τn, τr = sim.τI[i], sim.τN[i], sim.τR[i]
    τi < T || continue                              # susceptible at time T
    lines!(ax, [τi, min(τn, T)], [i, i], color = colors[i], linestyle = :dashdot, linewidth = 2)
    scatter!(ax, [τi], [i], color = colors[i], marker = :xcross, markersize = 20)
    if τn < T
        lines!(ax, [τn, min(τr, T)], [i, i], color = colors[i], linewidth = 2)
        scatter!(ax, [τn], [i], color = colors[i], marker = :star8, markersize = 20)
    end
    if τr < T
        scatter!(ax, [τr], [i], color = colors[i], marker = :circle, markersize = 20)
    end
end
limits!(ax, -0.1, T + 0.1, -1, N + 1)
file = joinpath(OUTDIR, "epidemic_simulation.png")
save(file, fig; px_per_unit = 1)
println("saved ", file)

# --- sticky Zig-Zag sampler for the latent infection times --------------------------------
data = SINRData(sim.τN, sim.τR, index_case)
x0, v0 = sinr_initial_state(rng, model, sim.τI)     # started in the true infection times
trace, u, counts = zigzag_sinr(rng, model, data, x0, v0, clock)
println("sticky Zig-Zag sampler with final clock $clock: ", sum(values(counts)), " events")
for (k, v) in sort(collect(counts), by = first)
    println("  ", rpad(k, 18), v)
end

# One individual for each status at time T: those closest to the individuals 11 (R), 13 (N),
# 38 (I) and 49 (S) shown in the paper.
function closest(s, target)
    candidates = [i for i in 1:N if status[i] == s && i != index_case]
    isempty(candidates) && error("no individual with status $s at time T: choose another seed")
    candidates[argmin(abs.(candidates .- target))]
end
shown = [closest(:R, 11), closest(:N, 13), closest(:I, 38), closest(:S, 49)]
labels = ["A$i: Y(T) = $(status[i])" for i in shown]
palette = [RGBf(0.78, 0.19, 0.86), RGBf(0.85, 0.44, 0.20), RGBf(0.13, 0.60, 0.13), RGBf(0.09, 0.53, 0.71)]
println("individuals shown in Figure 3: ", join(labels, ", "))

# --- Figure 3 (top): final part of the trajectories ---------------------------------------
window = 15.0
fig = Figure(size = (1800, 900))
ax = Axis(fig[1, 1], xlabel = "ZZ clock", ylabel = "Infection time x_i", xlabelsize = 18, ylabelsize = 18,
    xticks = 0:3:clock, yticks = 0:T)
for (i, color, label) in zip(shown, palette, labels)
    ts, xs = coordinate_path(trace, i)
    keep = findall(>=(clock - window), ts)
    first(keep) > 1 && pushfirst!(keep, first(keep) - 1)
    lines!(ax, ts[keep], xs[keep]; color, label, linewidth = 1.5)
    sim.τN[i] < T && hlines!(ax, [sim.τN[i]]; color, linestyle = :dash)      # notification time
    sim.τR[i] < T && hlines!(ax, [sim.τR[i]]; color, linestyle = :dot)       # removal time
end
xlims!(ax, clock - window - 0.75, clock + 0.75)
Legend(fig[1, 2], ax, labelsize = 18)
file = joinpath(OUTDIR, "some_traces.png")
save(file, fig; px_per_unit = 1)
println("saved ", file)

# --- Figure 3 (bottom): marginal distributions of the infection times ---------------------
# Solid red line: true infection time (T if the individual is susceptible at time T).
# Dashed red line: notification time.
ts, X = discretize(trace, 0.1)
fig = Figure(size = (1800, 900))
for (k, (i, color, label)) in enumerate(zip(shown, palette, labels))
    axk = Axis(fig[1, k], title = label, titlefont = :regular, titlesize = 18, xlabel = "t", xlabelsize = 18)
    hist!(axk, X[:, i], bins = 15, color = (color, 0.4))
    vlines!(axk, [min(sim.τI[i], T)], color = :red)
    sim.τN[i] < T && vlines!(axk, [sim.τN[i]], color = :red, linestyle = :dash)
    xlims!(axk, -0.5, T + 0.5)
end
file = joinpath(OUTDIR, "histograms.png")
save(file, fig; px_per_unit = 1)
println("saved ", file)

# posterior probability of not being infected before T
for i in 1:N
    data.τN[i] < T && continue
    i == index_case && continue
    p = time_at(trace, i, T)
    p > 0.005 && println("  individual $i (status $(status[i])): estimated probability of not being infected before T = ", round(p, digits = 3))
end
