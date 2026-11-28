# Figure 9 (`speedup.png`) and Table 2 (`speedup_table.tex`): a piecewise-constant speed-up
# function for a density with a discontinuity (Appendix D).
#
# Target on ℝ²: μ(dx) ∝ exp(-‖x‖²/2 - c 1(‖x‖ > r)) dx, a standard Gaussian density multiplied by
# ρ = exp(-c) outside the disc of radius r. The Zig-Zag sampler with speed-up function s = 1 in
# the disc and s = s_out outside is run with
#
#   s_out = 1         no speed-up: arriving at the circle from the inside, the process crosses it
#                     with probability ρ and reverses its velocity otherwise;
#   s_out = ρ^(-1/2)  the process crosses with probability ρ^(1/2);
#   s_out = ρ^(-1)    exp(-Ψ) s is continuous: the process always crosses.
#
# The samplers are compared at equal computational cost (number of events) through the variance
# of the estimators of μ(‖x‖ > r) and of E‖x‖², over independent runs started from the target.
#
# Usage:   julia scripts/fig9_speedup.jl
# Output:  output/speedup.png          (Figure 9)
#          output/speedup_table.tex    (rows of Table 2)

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using PDMPBoundaries
using CairoMakie
using StableRNGs
using Statistics
using Printf

const OUTDIR = joinpath(@__DIR__, "..", "output")
mkpath(OUTDIR)

# --- parameters of the experiment -------------------------------------------------------
d = 2
radii = (1.0, 2.0)            # radius r of the disc
ratios = (0.5, 0.1, 0.01)     # ρ = exp(-c): ratio of the density across the circle
nevents = 50_000              # events per run (computational budget)
nruns = 2000                  # independent runs
nblocks = 20                  # blocks of runs, for the standard errors of the variance ratios

# colours of the two samplers in the figure
const C_PLAIN = colorant"#2a78d6"     # no speed-up
const C_SPEED = colorant"#eb6834"     # speed-up

"Estimates of μ(‖x‖ > r) and E‖x‖² in `nruns` independent runs; fraction of reflections at the circle."
function estimates(target, sout; seed0)
    est = zeros(nruns, 2)
    reflections = 0
    for m in 1:nruns
        rng = StableRNG(seed0 + m)
        x0 = softball_sample(rng, target)
        v0 = [randsign(rng) for _ in 1:d]
        res = zigzag_softball(rng, target, x0, v0, nevents; sout)
        est[m, 1] = res.outside/res.time
        est[m, 2] = res.sqnorm/res.time
        reflections += res.counts.reflections
    end
    est, reflections/(nruns*nevents)
end

"Ratio of the variances of two sets of estimates, with a standard error from blocks of runs."
function variance_ratio(a, b)
    ratio = var(a)/var(b)
    len = length(a) ÷ nblocks
    rs = [var(a[(k-1)*len+1:k*len])/var(b[(k-1)*len+1:k*len]) for k in 1:nblocks]
    ratio, std(rs)/sqrt(nblocks)
end

# two significant digits (the standard errors of the ratios are about 5% of their values)
fmt(x) = x >= 9.95 ? @sprintf("%.0f", x) : @sprintf("%.1f", x)

# --- Table 2 ----------------------------------------------------------------------------
println("Zig-Zag sampler with a piecewise-constant speed-up function: d = $d, $nruns runs of $nevents events")
println("relative efficiency = variance without speed-up / variance with speed-up, at equal number of events")
rows = String[]
for r in radii, ρ in ratios
    target = SoftBall(d, r, -log(ρ))
    truth = softball_expectations(target)
    seed0 = round(Int, 1_000_000*r + 100_000*ρ)
    plain, refl = estimates(target, 1.0; seed0)
    # the estimators are unbiased: z-scores against the exact values
    z = [(mean(plain[:, k]) - t)/(std(plain[:, k])/sqrt(nruns)) for (k, t) in enumerate((truth.outside, truth.sqnorm))]
    @printf("r = %.0f, ρ = %-5g  μ(‖x‖>r) = %.4f  E‖x‖² = %.4f  reflections without speed-up: %4.1f%% of the events  (z = %+.1f, %+.1f)\n",
        r, ρ, truth.outside, truth.sqnorm, 100*refl, z...)
    cells = String[]
    for sout in (ρ^(-1/2), ρ^(-1))
        fast, refl_fast = estimates(target, sout; seed0 = seed0 + 10_000_000)
        zf = [(mean(fast[:, k]) - t)/(std(fast[:, k])/sqrt(nruns)) for (k, t) in enumerate((truth.outside, truth.sqnorm))]
        e1, se1 = variance_ratio(plain[:, 1], fast[:, 1])
        e2, se2 = variance_ratio(plain[:, 2], fast[:, 2])
        @printf("    s_out = %-7.4g relative efficiency: μ(‖x‖>r) %6.2f ± %.2f,  E‖x‖² %5.2f ± %.2f   reflections %4.1f%%  (z = %+.1f, %+.1f)\n",
            sout, e1, se1, e2, se2, 100*refl_fast, zf...)
        push!(cells, fmt(e1), fmt(e2))
    end
    push!(rows, @sprintf("%.0f & %g & %.4f & %.0f\\%% & %s \\\\", r, ρ, truth.outside, 100*refl, join(cells, " & ")))
end
file = joinpath(OUTDIR, "speedup_table.tex")
write(file, join(rows, "\n")*"\n")
println("saved ", file)

# --- Figure 9 ---------------------------------------------------------------------------
r, ρ = 1.0, 0.1
target = SoftBall(d, r, -log(ρ))
truth = softball_expectations(target)
npath = 150                   # events shown in the paths
ncurves = 15                  # runs shown in the right panel
nshown = 20_000               # events shown in the right panel

function run_recorded(seed, sout, n)
    rng = StableRNG(seed)
    x0 = softball_sample(rng, target)
    v0 = [randsign(rng) for _ in 1:d]
    zigzag_softball(rng, target, x0, v0, n; sout, record = true).path
end

fig = Figure(size = (1500, 520), figure_padding = (10, 40, 10, 10))   # room for the last tick label on the right
circle = [Point2f(r*cos(φ), r*sin(φ)) for φ in range(0, 2π, length = 361)]
for (k, (sout, color, title)) in enumerate(((1.0, C_PLAIN, "no speed-up: s = 1"), (1/ρ, C_SPEED, "speed-up: s = 10 outside the disc")))
    ax = Axis(fig[1, k]; title, titlefont = :regular, xlabel = "x1", ylabel = "x2", aspect = DataAspect(),
        xticks = -3:1:3, yticks = -3:1:3)
    path = run_recorded(7, sout, npath)
    lines!(ax, [Point2f(p[2][1], p[2][2]) for p in path]; color = (color, 0.8), linewidth = 1.5)
    lines!(ax, circle; color = :black, linewidth = 1.5)
    bounces = [Point2f(p[2][1], p[2][2]) for p in path if p[4] == :reflection]
    isempty(bounces) || scatter!(ax, bounces; color = :black, markersize = 8)
    limits!(ax, -3.2, 3.2, -3.2, 3.2)
    println(title, ": ", count(p -> p[4] == :reflection, path), " reflections and ", count(p -> p[4] == :crossing, path),
        " crossings of the circle in the first $npath events")
end

ax = Axis(fig[1, 3]; title = "estimate of the probability of the region outside the disc", titlefont = :regular,
    xlabel = "number of events", ylabel = "running estimate", xticks = 0:5000:nshown,
    xtickformat = xs -> [string(round(Int, x)) for x in xs])
for (sout, color, label) in ((1.0, C_PLAIN, "no speed-up"), (1/ρ, C_SPEED, "speed-up"))
    for m in 1:ncurves
        path = run_recorded(100 + m, sout, nshown)
        ks = 20:20:nshown
        lines!(ax, collect(ks), [path[k+1][5]/path[k+1][1] for k in ks]; color = (color, 0.7), linewidth = 1.2,
            label = m == 1 ? label : nothing)
    end
end
hlines!(ax, [truth.outside]; color = :black, linestyle = :dash, linewidth = 1.5, label = "exact value")
limits!(ax, 0, nshown, truth.outside - 0.08, truth.outside + 0.08)
axislegend(ax; position = :rt, merge = true, unique = true)
colsize!(fig.layout, 3, Relative(0.4))
colgap!(fig.layout, 30)

file = joinpath(OUTDIR, "speedup.png")
save(file, fig; px_per_unit = 1)
println("saved ", file)
