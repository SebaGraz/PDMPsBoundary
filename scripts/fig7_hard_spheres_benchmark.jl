# Table 1 (`hard_spheres_ess.tex`) and Figure 7 (`hard_spheres_acf.png`): quantitative comparison
# of three samplers for the hard-sphere model of Section 3.2:
#
#   BPS        standard Bouncy Particle Sampler on the constrained space;
#   T-BPS      Bouncy Particle Sampler with teleportation;
#   T-BPS-SU   the same, with the speed-up function s(x) = exp(Ψ(x) - Ψ_ω(x)),
#              Ψ_ω(x) = Σ_i (r_i/max_j r_j) Ψ₀(x^(i)), for which every teleportation
#              proposing a valid configuration is accepted.
#
# The samplers are compared, at equal number of events, through the effective sample size and
# the autocorrelation function of the functional ⟨x_i, x_j⟩ of Figure 6 (i, j: the two spheres
# with the largest radii), for the potentials Ψ₀(x) = ‖x‖²/(2σ²), σ² ∈ {2, 1, 1/2}; σ² = 2 is the
# setting of Figures 5 and 6.
#
# Usage:   julia --threads=auto scripts/fig7_hard_spheres_benchmark.jl [scale]
#          About 7 minutes on 8 cores (45 minutes on one). `scale` (default 1) multiplies the length
#          of all the runs: with `scale = 0.02` the script takes less than a minute and gives rough
#          estimates, which are written to files with the suffix `_quick`.
# Output:  output/hard_spheres_acf.png      autocorrelation functions (Figure 7)
#          output/hard_spheres_ess.tex      rows of the table of the effective sample sizes (Table 1)
#
# Method. Every sampler is run `nruns` times from the configuration of Figure 5 and observed on a
# grid of `ngrid` equally spaced times of its own clock. Each run is divided into `nbatches + 1`
# pieces and the first one is discarded. For a run of n points of the grid,
#
#     ESS = n Var_μ(f) / σ²_f,
#
# where the asymptotic variance σ²_f of the averages of f is estimated with the batch means of the
# remaining pieces, and the ESS is divided by the number of events of the run. Var_μ(f) is estimated
# from the runs of the sampler with speed-up function. The clock of a process with speed-up function
# is not comparable with the clock of the other two samplers: the autocorrelations are therefore
# shown as functions of the lag measured in number of events (the lag in time multiplied by the
# average number of events per unit of time).

include(joinpath(@__DIR__, "hard_spheres_setup.jl"))    # radii, x0, i, j, λref, teleportation, velocity

using Statistics
using Printf

# --- parameters of the experiment -------------------------------------------------------
scale = isempty(ARGS) ? 1.0 : parse(Float64, ARGS[1])
σ2s = [2.0, 1.0, 0.5]
potential_label = Dict(2.0 => "‖x‖²/4", 1.0 => "‖x‖²/2", 0.5 => "‖x‖²")
potential_tex = Dict(2.0 => raw"\|x\|^2/4", 1.0 => raw"\|x\|^2/2", 0.5 => raw"\|x\|^2")
samplers = [:bps, :tbps, :stbps]
sampler_label = Dict(:bps => "BPS", :tbps => "T-BPS", :stbps => "T-BPS-SU")
nruns = 8                                   # independent runs of each sampler
ngrid = round(Int, 2_000_000*scale)         # points of the time grid of each run
# Number of events (approximately) and number of batches of each run. A batch is at least 20 times
# longer than the integrated autocorrelation time of the sampler, measured in events.
design = Dict(
    (2.0, :bps) => (events = 4.0e7, nbatches = 100), (2.0, :tbps) => (events = 1.0e7, nbatches = 100), (2.0, :stbps) => (events = 1.0e7, nbatches = 100),
    (1.0, :bps) => (events = 2.0e8, nbatches = 25),  (1.0, :tbps) => (events = 4.0e7, nbatches = 100), (1.0, :stbps) => (events = 1.0e7, nbatches = 100),
    (0.5, :bps) => (events = 2.0e8, nbatches = 25),  (0.5, :tbps) => (events = 3.2e8, nbatches = 25),  (0.5, :stbps) => (events = 1.0e8, nbatches = 100))
# For σ² = 1/2 the standard BPS changes the arrangement of the spheres only a few times in a run:
# its effective sample size cannot be estimated with the batch means, and only the averages of f
# over the runs are reported.
not_estimated = [(0.5, :bps)]
maxlag = ngrid ÷ 40                         # largest lag of the autocorrelation function, in points of the grid
suffix = scale == 1 ? "" : "_quick"

# colours and line styles of the three samplers
sampler_color = Dict(:bps => colorant"#257de0", :tbps => colorant"#f47230", :stbps => colorant"#00b894")
sampler_style = Dict(:bps => :solid, :tbps => :dash, :stbps => :dashdot)

# --- the samplers -----------------------------------------------------------------------
const I1, I2 = i, j
f(x) = x[2I1-1]*x[2I2-1] + x[2I1]*x[2I2]                # ⟨x_i, x_j⟩
nevents(stats) = stats.reflections + stats.refreshments + stats.hits

settings(hs, sampler) = sampler == :bps ? (; λref, teleportation = :none) :
    sampler == :tbps ? (; λref, teleportation, velocity) :
    (; λref, teleportation, velocity, speedup = speedup_weights(hs))

"Final time for which a run has about `target` events (the rate of the events is estimated on pilot runs)."
function final_time(hs, target; kwargs...)
    T = 1.0e-12             # the unit of time of a process with speed-up function can be very small
    while true
        rng = StableRNG(0)
        n = nevents(bps_hard_spheres((k, x) -> nothing, rng, hs, x0, [randnormal(rng) for _ in x0], T, 1; kwargs...))
        n >= 5.0e5 && return T*target/n
        T *= n < 50 ? 30.0 : 1.0e6/n
    end
end

"""
`nruns` runs with about `target` events each: values of f on the time grid (one column for each run),
numbers of events, events at the boundary counted by pair of spheres.
"""
function runs(hs, sampler, target; seed)
    kwargs = settings(hs, sampler)
    T = final_time(hs, target; kwargs...)
    F = Matrix{Float64}(undef, ngrid + 1, nruns)
    events = zeros(Int, nruns)
    counts = zeros(Int, N, N, 3, nruns)
    Threads.@threads for r in 1:nruns
        rng = StableRNG(seed + r)
        v0 = [randnormal(rng) for _ in x0]
        col = view(F, :, r)
        stats = bps_hard_spheres(rng, hs, x0, v0, T/ngrid, ngrid; counts = view(counts, :, :, :, r), kwargs...) do k, x
            col[k+1] = f(x)
        end
        events[r] = nevents(stats)
    end
    F, events, dropdims(sum(counts, dims = 4), dims = 4)
end

# --- estimators -------------------------------------------------------------------------
batchsize(nbatches) = ngrid ÷ (nbatches + 1)
"The runs without their first piece."
kept(F, nbatches) = view(F, batchsize(nbatches)+1:(nbatches+1)*batchsize(nbatches), :)

"Asymptotic variance (for one point of the grid) of the averages of f, for each run: batch means."
function asymptotic_variances(F, nbatches)
    m = batchsize(nbatches)
    [m*var(mean(view(F, (b-1)*m+1:b*m, r)) for b in 2:nbatches+1) for r in 1:nruns]
end

"Effective sample size per event, with its standard error (jackknife over the runs)."
function ess_per_event(F, events, nbatches, variance)
    σ2f = asymptotic_variances(F, nbatches)
    rate = events./ngrid                                # events for one point of the grid
    ess(keep) = variance/(mean(σ2f[keep])*mean(rate[keep]))
    leave_one_out = [ess(setdiff(1:nruns, r)) for r in 1:nruns]
    ess(1:nruns), sqrt((nruns - 1)/nruns*sum(abs2, leave_one_out .- mean(leave_one_out)))
end

"Autocorrelation of f at the given lags (in points of the grid), averaged over the runs."
function autocorrelation(G, lags)
    μ = mean(G)
    n = size(G, 1)
    c = zeros(length(lags), nruns)
    c0 = zeros(nruns)
    Threads.@threads for r in 1:nruns
        g = view(G, :, r)
        c0[r] = sum(x -> abs2(x - μ), g)/n
        for (l, lag) in enumerate(lags)
            acc = 0.0
            @inbounds @simd for k in 1:n-lag
                acc += (g[k] - μ)*(g[k+lag] - μ)
            end
            c[l, r] = acc/(n - lag)
        end
    end
    vec(mean(c, dims = 2))./mean(c0)
end

# two significant digits
fmt(x) = x >= 99.5 ? string(round(Int, round(x, sigdigits = 2))) : x >= 9.95 ? @sprintf("%.0f", x) : x >= 0.995 ? @sprintf("%.1f", x) : @sprintf("%.2f", x)

# --- Table 1 ------------------------------------------------------------------------------
println("\nHard spheres: effective sample size (ESS) of ⟨x_i, x_j⟩ per million events")
println("$nruns runs for each sampler, observed on $ngrid times; $(Threads.nthreads()) thread(s)")
lags = unique(round.(Int, exp.(range(0, log(maxlag), length = 90))))
results = Dict{Any,Any}()
rows = String[]
for σ2 in σ2s
    hs_σ = HardSpheres(radii, 2; σ2)
    println("\nΨ₀(x) = ", potential_label[σ2], "   (σ² = $σ2)")
    cell = Dict{Symbol,Any}()
    for sampler in reverse(samplers)                    # the sampler with speed-up first: it gives the reference values
        (; events, nbatches) = design[(σ2, sampler)]
        F, nev, counts = runs(hs_σ, sampler, scale*events; seed = round(Int, 1000*σ2) + 100*findfirst(==(sampler), samplers))
        G = kept(F, nbatches)
        # standard error of the average of f over all the runs, from the batch means
        se = sqrt(mean(asymptotic_variances(F, nbatches))/length(G))
        cell[sampler] = (; mean = mean(G), se, runmeans = vec(mean(G, dims = 1)), variance = var(G), F, nev, counts, nbatches)
    end
    reference = cell[:stbps]                            # E_μ(f) and Var_μ(f)
    for (k, sampler) in enumerate(samplers)
        c = cell[sampler]
        label = sampler_label[sampler]
        row = [k == 1 ? raw"$" * potential_tex[σ2] * raw"$" : "", label]
        hits = sum(c.counts[:, :, 1]); valid = sum(c.counts[:, :, 2]); tele = sum(c.counts[:, :, 3])
        # collisions (% of the events), valid proposals (% of the collisions), accepted proposals (% of the valid ones)
        push!(row, @sprintf("%.0f", 100*hits/sum(c.nev)), sampler == :bps ? "--" : @sprintf("%.0f", 100*valid/hits),
            sampler == :bps ? "--" : @sprintf("%.0f", 100*tele/valid))
        @printf("  %-20s collisions: %d in %d events (%.1f%% of the events), all the runs together\n", label, hits, sum(c.nev), 100*hits/sum(c.nev))
        if (σ2, sampler) in not_estimated
            crude = reference.variance/var(c.runmeans)/(sum(c.nev)/nruns)
            @printf("  %-20s ESS not estimated. Averages of f over the %d runs of %.1e events: %s\n", label, nruns, sum(c.nev)/nruns, join([@sprintf("%.1f", m) for m in c.runmeans], ", "))
            @printf("  %-20s   (E f = %.2f; a crude estimate from the variance of these averages: %.3f effective samples per 1e6 events)\n", "", reference.mean, 1e6*crude)
            push!(row, "--")
        else
            ess, se = ess_per_event(c.F, c.nev, c.nbatches, reference.variance)
            z = (c.mean - reference.mean)/hypot(c.se, reference.se)
            @printf("  %-20s ESS per 1e6 events %8.1f ± %-6.1f  E f = %7.3f ± %.3f (z = %+.1f)  events/run %.1e\n",
                label, 1e6*ess, 1e6*se, c.mean, c.se, z, sum(c.nev)/nruns)
            sampler == :bps || @printf("  %-20s   valid proposals %4.1f%% of the collisions, accepted %5.1f%% of them\n",
                "", 100*valid/hits, 100*tele/valid)
            results[(σ2, sampler)] = (; ess, se, rate = sum(c.nev)/(nruns*ngrid), acf = autocorrelation(kept(c.F, c.nbatches), lags))
            push!(row, fmt(1e6*ess))
        end
        push!(rows, join(row, " & ") * " \\\\")
    end
    a, b = results[(σ2, :stbps)], results[(σ2, :tbps)]
    @printf("  speed-up function: ESS multiplied by %.2f ± %.2f;  Var f = %.1f\n", a.ess/b.ess, a.ess/b.ess*hypot(a.se/a.ess, b.se/b.ess), reference.variance)
    if haskey(results, (σ2, :bps))
        c = results[(σ2, :bps)]
        @printf("  teleportation:     ESS multiplied by %.1f ± %.1f\n", b.ess/c.ess, b.ess/c.ess*hypot(b.se/b.ess, c.se/c.ess))
    end
    σ2 == last(σ2s) || push!(rows, raw"\addlinespace")
end
ses = [100*r.se/r.ess for r in values(results)]
@printf("\nstandard errors of the ESS: between %.0f%% and %.0f%% of the estimates\n", minimum(ses), maximum(ses))
file = joinpath(OUTDIR, "hard_spheres_ess$suffix.tex")
write(file, join(rows, "\n") * "\n")
println("saved ", file)

# --- time for an event --------------------------------------------------------------------
# One thread, trajectory not observed: the sampler with speed-up function has to compute, in addition,
# the time spent on each segment.
println("\ntime for an event (µs; one thread, without observing the trajectory)")
for σ2 in σ2s
    hs_σ = HardSpheres(radii, 2; σ2)
    µs = map(samplers) do sampler
        kwargs = settings(hs_σ, sampler)
        T = final_time(hs_σ, 2.0e6*max(scale, 0.1); kwargs...)
        median(map(1:5) do rep
            rng = StableRNG(rep)
            v0 = [randnormal(rng) for _ in x0]
            seconds = @elapsed stats = bps_hard_spheres((k, x) -> nothing, rng, hs_σ, x0, v0, T, 1; kwargs...)
            1e6*seconds/nevents(stats)
        end)
    end
    @printf("  Ψ₀(x) = %-7s %s;  T-BPS-SU / T-BPS: %.2f\n", potential_label[σ2], join(["$(sampler_label[s]) $(@sprintf("%.2f", t))" for (s, t) in zip(samplers, µs)], ", "), µs[3]/µs[2])
end

# --- Figure 7: autocorrelation functions --------------------------------------------------
fig = Figure(size = (1200, 430), fontsize = 22)
axes = Axis[]
for (col, σ2) in enumerate(σ2s)
    ax = Axis(fig[1, col]; title = L"\Psi_0(x) = %$(potential_tex[σ2])", xscale = log10,
        xlabel = "lag (number of events)", ylabel = col == 1 ? "autocorrelation" : "",
        xticks = LogTicks(1:2:7), xminorticks = 10.0 .^ (2:2:6), xminorticksvisible = true,
        yticks = 0:0.25:1, xgridcolor = colorant"#e7e7e7", ygridcolor = colorant"#e7e7e7", yticklabelsvisible = col == 1)
    hlines!(ax, [0.0]; color = colorant"#c2c2c2", linewidth = 1)
    for sampler in samplers
        haskey(results, (σ2, sampler)) || continue
        res = results[(σ2, sampler)]
        lines!(ax, lags.*res.rate, res.acf; color = sampler_color[sampler], linestyle = sampler_style[sampler], linewidth = 3,
            label = sampler_label[sampler])
    end
    limits!(ax, 10.0^0.5, 10.0^7.5, -0.08, 1.02)
    push!(axes, ax)
end
Legend(fig[2, 1:3], axes[1]; orientation = :horizontal, framevisible = false, patchsize = (60, 20), colgap = 40, padding = (0, 0, 0, 0))
rowgap!(fig.layout, 8)
file = joinpath(OUTDIR, "hard_spheres_acf$suffix.png")
save(file, fig; px_per_unit = 1)
println("saved ", file)
