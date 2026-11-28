# Tests of the samplers: each sampler is compared with an independent computation of
# expectations under its target measure (numerical integration, a Gibbs sampler, an
# independence Metropolis sampler or rejection sampling).
#
# Usage:   julia --project=. test/runtests.jl      (about one minute)
#
# The comparisons are z-tests on fixed seeds; the threshold |z| < 4 leaves a wide margin
# for Monte Carlo fluctuations while detecting biases of a fraction of a percent.

using PDMPBoundaries
using Test
using StableRNGs
using Statistics
using LinearAlgebra
using SparseArrays

se(v) = std(v)/sqrt(length(v))
"z-score of the estimates `est` (independent replications) against the exact value `ref`"
zscore(est::AbstractVector, ref::Real) = (mean(est) - ref)/se(est)
"z-score of the difference between two sets of independent replications"
zscore(est::AbstractVector, ref::AbstractVector) = (mean(est) - mean(ref))/sqrt(se(est)^2 + se(ref)^2)
const ZMAX = 4.0

@testset "PDMPBoundaries" begin

@testset "poisson_time" begin
    # the integrated rate up to the event time must be equal to -log(u)
    Λ(a, b, t) = b == 0 ? max(a, 0.0)*t : (t0 = clamp(-a/b, 0.0, t); b > 0 ? (a*(t - t0) + b*(t^2 - t0^2)/2) : (a*t0 + b*t0^2/2))
    for a in (-2.0, -0.3, 0.0, 0.4, 3.0), b in (-1.5, -0.2, 0.0, 0.3, 2.0), u in (0.01, 0.2, 0.5, 0.9, 0.999)
        t = poisson_time(a, b, u)
        total = b < 0 && a > 0 ? -a^2/(2b) : (b > 0 || a > 0 ? Inf : 0.0)   # total mass of the rate
        if -log(u) > total
            @test t == Inf
        else
            @test isfinite(t) && t >= 0
            @test Λ(a, b, t) ≈ -log(u) rtol = 1e-10
        end
    end
    @test poisson_time(2.0, 0.5) ≈ -log(0.5)/2
end

@testset "priority queue" begin
    rng = StableRNG(1)
    τ = [rand(rng) for _ in 1:50]
    Q = PDMPBoundaries.SPriorityQueue(copy(τ))
    for _ in 1:2000
        k = 1 + floor(Int, 50*rand(rng))
        τ[k] = rand(rng) < 0.05 ? Inf : 10*rand(rng)
        Q[k] = τ[k]
        i, t = peek(Q)
        @test t == minimum(τ) && τ[i] == t
    end
end

@testset "trace" begin
    tr = FactTrace(0.0, [0.0, 1.0], [1.0, 0.0], 4.0, [(1.0, 1, 1.0, -1.0), (2.0, 2, 1.0, 0.5), (3.0, 1, -1.0, 0.0)])
    @test coordinate_path(tr, 1) == ([0.0, 1.0, 3.0, 4.0], [0.0, 1.0, -1.0, -1.0])
    ts, X = joint_path(tr, [1, 2])
    @test ts == [0.0, 1.0, 2.0, 3.0, 4.0] && X[:, 2] == [1.0, 1.0, 1.0, 1.5, 2.0]
    ts, X = discretize(tr, 0.5)
    @test X[:, 1] ≈ [0.0, 0.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.0, -1.0]
    @test time_average(identity, tr, 1) ≈ (0.5 + 0.0 - 1.0)/4
    @test time_average(abs2, tr, 1) ≈ (1/3 + 2/3 + 1.0)/4
    @test time_at(tr, 1, -1.0) ≈ 0.25 && time_at(tr, 2, 1.0) ≈ 0.5
    @test time_above(tr, 1, 0.5) ≈ 1.0/4 && time_above(tr, 2, 1.5) ≈ 1.0/4
end

@testset "illustrative example: Zig-Zag with sticky floors, soft, hard and repelling walls" begin
    κ, a, sticky, jump = 1.0, 0.5, 0.25, 0.5

    @testset "d = 2 against numerical integration" begin
        G = [2.0 0.7; 0.7 1.5]
        # density with respect to (Lebesgue + δ_sticky/κ)², the second coordinate has the log term
        g(x1, x2) = exp(-0.5*(G[1,1]*x1^2 + 2*G[1,2]*x1*x2 + G[2,2]*x2^2))*x2*(1 - a)^((x1 > jump) + (x2 > jump))
        n = 2000; h = 1/n
        xs = [(k - 0.5)*h for k in 1:n]
        cc = sum(g(x1, x2) for x1 in xs, x2 in xs)*h^2
        cc1 = sum(g(x1, x2)*x1 for x1 in xs, x2 in xs)*h^2
        ccu2 = sum(g(x1, x2)*(x2 > jump) for x1 in xs, x2 in xs)*h^2
        ac = sum(g(sticky, x2) for x2 in xs)*h/κ
        acu2 = sum(g(sticky, x2)*(x2 > jump) for x2 in xs)*h/κ
        ca = sum(g(x1, sticky) for x1 in xs)*h/κ
        ca1 = sum(g(x1, sticky)*x1 for x1 in xs)*h/κ
        aa = g(sticky, sticky)/κ^2
        Z = cc + ac + ca + aa
        ref = (p1 = (ac + aa)/Z, p2 = (ca + aa)/Z, Ex1 = (cc1 + sticky*ac + ca1 + sticky*aa)/Z, up2 = (ccu2 + acu2)/Z)
        ests = map(1:16) do seed
            rng = StableRNG(seed)
            trace, _ = showcase(rng, sparse(G), [rand(rng), rand(rng)], [randsign(rng), randsign(rng)], 5.0e4; κ, a, sticky, jump)
            (p1 = time_at(trace, 1, sticky), p2 = time_at(trace, 2, sticky), Ex1 = time_average(identity, trace, 1), up2 = time_above(trace, 2, jump))
        end
        for k in keys(ref)
            @test abs(zscore([e[k] for e in ests], ref[k])) < ZMAX
            @test mean(e[k] for e in ests) ≈ ref[k] rtol = 0.01
        end
    end

    @testset "d = 5, sparse Γ, against a Gibbs sampler" begin
        d = 5
        Γ = spdiagm(-1 => fill(0.8, d - 1), 0 => fill(2.0, d), 1 => fill(0.8, d - 1))
        G = Matrix(Γ)
        # Gibbs sampler: the full conditionals are evaluated on a grid
        function gibbs(seed, nsweeps; n = 200)
            rng = StableRNG(seed)
            h = 1/n
            grid = [(k - 0.5)*h for k in 1:n]
            x = fill(0.3, d); w = zeros(n)
            Ex = zeros(d); pat = zeros(d)
            dens(j, z, m) = exp(-0.5*G[j, j]*z^2 - z*m)*(iseven(j) ? z : 1.0)*(z > jump ? 1 - a : 1.0)
            for _ in 1:nsweeps, j in 1:d
                m = sum(G[j, k]*x[k] for k in 1:d if k != j)
                for k in 1:n
                    w[k] = dens(j, grid[k], m)*h
                end
                atom = dens(j, sticky, m)/κ
                u = rand(rng)*(sum(w) + atom)
                if u < atom
                    x[j] = sticky
                else
                    u -= atom
                    k = 1
                    while k < n && u > w[k]
                        u -= w[k]; k += 1
                    end
                    x[j] = grid[k] + (rand(rng) - 0.5)*h
                end
                if j == d
                    Ex .+= x; pat .+= (x .== sticky)
                end
            end
            (Ex = Ex./nsweeps, pat = pat./nsweeps)
        end
        refs = [gibbs(seed, 50_000) for seed in 1:8]
        ests = map(1:8) do seed
            rng = StableRNG(100 + seed)
            trace, _ = showcase(rng, Γ, [rand(rng) for _ in 1:d], [randsign(rng) for _ in 1:d], 5.0e4; κ, a, sticky, jump)
            (Ex = [time_average(identity, trace, i) for i in 1:d], pat = [time_at(trace, i, sticky) for i in 1:d])
        end
        for i in 1:d, k in (:Ex, :pat)
            @test abs(zscore([e[k][i] for e in ests], [r[k][i] for r in refs])) < ZMAX
        end
    end
end

@testset "SIR model with notifications: sticky Zig-Zag" begin
    @testset "forward simulation" begin
        N = 20
        C = infectivity((i, j) -> abs(i - j) <= 3 ? 0.5 : 0.0, fill(1.0, N), fill(1.0, N))
        model = SINR(C, 0.2, 0.4, 4.0)
        sim = forward_simulation(StableRNG(3), model, 0.6, 10)
        @test sim.τI[10] == 0
        @test all(sim.τI .<= sim.τN) && all(sim.τN .<= sim.τR)
        @test all(t -> t == Inf || 0 <= t <= 4.0, [sim.τI; sim.τN; sim.τR])
        st = status_at_T(sim, 4.0)
        @test count(==(:S), st) == count(==(Inf), sim.τI)
        # the true infection times have positive density
        @test isfinite(logdensity(model, SINRData(sim.τN, sim.τR, 10), min.(sim.τI, 4.0)))
    end

    @testset "2 free coordinates against numerical integration" begin
        T = 3.0
        model = SINR([0.0 0.8 0.5; 0.3 0.0 0.9; 0.6 0.4 0.0], 0.4, 0.7, T)
        # individual 1: index case, notified; 2: notified and removed; 3: not notified
        data = SINRData([0.6, 1.0, Inf], [Inf, 1.8, Inf], 1)
        h2, h3 = 0.0005, 0.001      # the grid is aligned with the notification and removal times
        x = [0.0, 0.0, 0.0]
        Z = m2 = m3 = p23 = 0.0
        for k in 1:round(Int, 1.0/h2), l in 1:round(Int, T/h3)
            x[2] = (k - 0.5)*h2; x[3] = (l - 0.5)*h3
            w = exp(logdensity(model, data, x))*h2*h3
            Z += w; m2 += w*x[2]; m3 += w*x[3]; p23 += w*(x[2] < x[3])
        end
        A = m2a = 0.0               # atom x3 = T
        x[3] = T
        for k in 1:round(Int, 1.0/h2)
            x[2] = (k - 0.5)*h2
            w = exp(logdensity(model, data, x))*h2
            A += w; m2a += w*x[2]
        end
        ref = (pT = A/(Z + A), Ex2 = (m2 + m2a)/(Z + A), Ex3 = (m3 + T*A)/(Z + A), p23 = (p23 + A)/(Z + A))
        ests = map(1:12) do seed
            trace, _ = zigzag_sinr(StableRNG(seed), model, data, [0.0, 0.5, 1.5], [0.0, 1.0, -1.0], 1.0e5)
            _, X = discretize(trace, 0.05)
            (pT = time_at(trace, 3, T), Ex2 = time_average(identity, trace, 2), Ex3 = time_average(identity, trace, 3), p23 = mean(X[:, 2] .< X[:, 3]))
        end
        for k in keys(ref)
            @test abs(zscore([e[k] for e in ests], ref[k])) < ZMAX
            @test mean(e[k] for e in ests) ≈ ref[k] rtol = 0.01
        end
    end

    @testset "6 individuals against an independence Metropolis sampler" begin
        T = 2.5; N = 6
        rngC = StableRNG(11)
        model = SINR([i == j ? 0.0 : 0.25 + 0.5*rand(rngC) for i in 1:N, j in 1:N], 0.35, 0.6, T)
        data = SINRData([0.9, 1.1, 1.7, Inf, Inf, Inf], [2.0, 1.6, Inf, Inf, Inf, Inf], 1)
        start = [0.0, 0.5, 0.8, 1.0, 1.2, T]
        # Metropolis within Gibbs with proposals Unif(0, τN) (notified) or ½δ_T + ½Unif(0, T) (not notified)
        function metropolis(seed, nsweeps)
            rng = StableRNG(seed)
            x = copy(start); lp = logdensity(model, data, x)
            Ex = zeros(N); pT = zeros(N); both = 0.0
            for _ in 1:nsweeps
                for i in 2:N
                    xi = x[i]
                    if data.τN[i] < T
                        x[i] = data.τN[i]*rand(rng); lq = 0.0
                    else
                        newatom = rand(rng) < 0.5
                        x[i] = newatom ? T : T*rand(rng)
                        lq = (xi == T ? log(0.5) : log(0.5/T)) - (newatom ? log(0.5) : log(0.5/T))
                    end
                    lpnew = logdensity(model, data, x)
                    if log(rand(rng)) < lpnew - lp + lq
                        lp = lpnew
                    else
                        x[i] = xi
                    end
                end
                Ex .+= x; pT .+= (x .== T); both += (x[4] == T) && (x[5] == T)
            end
            (Ex = Ex./nsweeps, pT = pT./nsweeps, both = both/nsweeps)
        end
        refs = [metropolis(seed, 250_000) for seed in 1:8]
        ests = map(1:8) do seed
            trace, _ = zigzag_sinr(StableRNG(seed), model, data, start, [0.0, 1.0, -1.0, 1.0, -1.0, 0.0], 1.0e5)
            _, X = discretize(trace, 0.05)
            (Ex = [time_average(identity, trace, i) for i in 1:N], pT = [time_at(trace, i, T) for i in 1:N],
             both = mean((X[:, 4] .== T) .& (X[:, 5] .== T)))
        end
        for i in 2:N
            @test abs(zscore([e.Ex[i] for e in ests], [r.Ex[i] for r in refs])) < ZMAX
        end
        for i in 4:N    # the individuals which are not notified can be susceptible at time T
            @test abs(zscore([e.pT[i] for e in ests], [r.pT[i] for r in refs])) < ZMAX
        end
        @test abs(zscore([e.both for e in ests], [r.both for r in refs])) < ZMAX
        # the state stays consistent (ordering, bookkeeping of the rates) after every event
        _, _, counts = zigzag_sinr(StableRNG(1), model, data, start, [0.0, 1.0, -1.0, 1.0, -1.0, 0.0], 500.0; check = true)
        @test counts[:stick] > 0 && counts[:unstick] > 0 && counts[:particle_cross] > 0 && counts[:obstacle_reflect] > 0
    end

    @testset "50 individuals: consistency of the state after every event" begin
        # setting of the paper; with this seed some susceptible individuals have at times zero
        # infectious pressure (all their contacts are removed or susceptible)
        N, T = 50, 5.0
        rng = StableRNG(19)
        ξ = [0.9*rand(rng) + 0.7 for _ in 1:N]
        ϑ = [0.9*rand(rng) + 0.7 for _ in 1:N]
        model = SINR(infectivity((i, j) -> abs(i - j) <= 5 ? 0.4 : 0.0, ϑ, ξ), 0.1, 0.3, T)
        sim = forward_simulation(rng, model, 0.5, 25)
        data = SINRData(sim.τN, sim.τR, 25)
        x0, v0 = sinr_initial_state(rng, model, sim.τI)
        trace, u, _ = zigzag_sinr(rng, model, data, x0, v0, 100.0; check = true)
        @test check_state(u, model)
        @test isfinite(logdensity(model, data, u.x))
        _, X = discretize(trace, 0.1)
        @test all(0 .<= X .<= T)
        @test all(all(X[:, i] .<= sim.τN[i]) for i in 1:N)  # infection before notification
    end
end

@testset "hard spheres: Bouncy Particle Sampler with teleportation" begin
    @testset "teleportation maps" begin
        hs = HardSpheres([0.7, 1.2, 0.5], 2)
        x = [0.0, 0.0, 1.9*cos(0.3), 1.9*sin(0.3), 5.0, 5.0]   # the spheres 1 and 2 touch
        for rule in (:weighted, :swap, :small)
            y = teleport(hs, x, 1, 2, rule)
            @test norm(y[1:2] - y[3:4]) ≈ 1.9                   # y is on the boundary
            @test y[1:2] - y[3:4] ≈ -(x[1:2] - x[3:4])          # n(κ(x)) = -n(x)
            @test teleport(hs, y, 1, 2, rule) ≈ x               # involution
            @test y[5:6] == x[5:6]
        end
        @test teleport(hs, x, 1, 2, :small)[3:4] == x[3:4]      # only the smaller sphere moves
        y = teleport(hs, x, 1, 2, :weighted)                    # the extremities of the pair stay in place
        u = (x[1:2] - x[3:4])/1.9
        @test y[1:2] - 0.7u ≈ x[3:4] - 1.2u && y[3:4] + 1.2u ≈ x[1:2] + 0.7u
    end

    @testset "against rejection sampling" begin
        hs = HardSpheres([0.9, 0.6, 0.4], 2)
        feats(x) = [dot(x[1:2], x[3:4]), dot(x[1:2], x[5:6]), dot(x[3:4], x[5:6]), dot(x[1:2], x[1:2]), dot(x[5:6], x[5:6]), norm(x[1:2] - x[3:4]), norm(x[3:4] - x[5:6])]
        function rejection(seed, n)
            rng = StableRNG(seed); s = zeros(7); k = 0; x = zeros(6)
            while k < n
                for i in 1:6
                    x[i] = sqrt(hs.σ2)*randnormal(rng)
                end
                isadmissible(hs, x) || continue
                s .+= feats(x); k += 1
            end
            s./n
        end
        refs = [rejection(seed, 400_000) for seed in 1:8]
        for (teleportation, velocity) in ((:none, :pair), (:weighted, :pair), (:swap, :all), (:small, :keep))
            ests = map(1:16) do seed
                rng = StableRNG(1000 + seed)
                v0 = [randnormal(rng) for _ in 1:6]
                tr, stats = bps_hard_spheres(rng, hs, [-2.0, 0.0, 0.0, 0.0, 2.0, 0.0], v0, 1.0e5; λref = 0.5, teleportation, velocity)
                @test all(isadmissible(hs, ev[2]; tol = 1e-9) for ev in tr.events)
                @test (stats.teleportations > 0) == (teleportation != :none)
                _, X = discretize(tr, 0.25)
                mean(feats(X[k, :]) for k in axes(X, 1))
            end
            for f in 1:7
                @test abs(zscore([e[f] for e in ests], [r[f] for r in refs])) < ZMAX
            end
        end
    end

    @testset "path of a functional with jumps" begin
        hs = HardSpheres([0.9, 0.6, 0.4], 2)
        rng = StableRNG(5)
        tr, stats = bps_hard_spheres(rng, hs, [-2.0, 0.0, 0.0, 0.0, 2.0, 0.0], [randnormal(rng) for _ in 1:6], 200.0; λref = 0.5, teleportation = :weighted)
        ts, fs = functional_path(x -> x[1], tr, 0.1)
        @test count(isnan, fs) == stats.teleportations == length(event_times(tr, :teleport))
        @test issorted(ts) && ts[end] == 200.0
    end

    @testset "speed-up function: time needed to travel a given length" begin
        # reference: power series of ∫_0^u exp(-(α r² + β r + γ)) dr, in extended precision
        function series(α, β, γ, u)
            setprecision(BigFloat, 400) do
                α, β, γ, u = big(α), big(β), big(γ), big(u)
                cprev, c, total, upow, small = big(0.0), big(1.0), big(0.0), u, 0
                for n in 0:5000
                    term = c*upow/(n + 1)
                    total += term
                    cprev, c = c, (-β*c - 2α*cprev)/(n + 1)
                    upow *= u
                    small = n > 30 && abs(term) <= big(10.0)^(-60)*abs(total) ? small + 1 : 0
                    small >= 4 && break
                end
                Float64(total*exp(-γ))
            end
        end
        rng = StableRNG(21)
        for _ in 1:300
            α = rand(rng) < 0.15 ? 0.0 : 6*(rand(rng) - 0.5)
            β = rand(rng) < 0.15 ? 0.0 : 12*(rand(rng) - 0.5)
            γ = 20*(rand(rng) - 0.5)
            u = 3*rand(rng)^2
            abs(α)*u^2 + abs(β)*u > 30 && continue
            τ = clock_time(α, β, γ, u)
            @test τ ≈ series(α, β, γ, u) rtol = 1e-12
            # the inverse: from u0, the time τ - τ0 brings to u
            u0 = u*rand(rng)
            τ0 = clock_time(α, β, γ, u0)
            unew = clock_advance(α, β, γ, u0, τ - τ0)
            @test clock_time(α, β, γ, unew) - τ0 ≈ τ - τ0 rtol = 1e-9 atol = 1e-13*τ
            @test clock_advance(α, β, γ, u0, 2*(τ - τ0) + 1.0, u) == u       # the length is capped
        end
        @test clock_time(0.0, 0.0, 0.0, 1.7) == 1.7                           # no speed-up
        @test clock_time(0.0, 0.5, 0.2, 2.0) ≈ exp(-0.2)*(1 - exp(-1.0))/0.5 rtol = 1e-13
        @test clock_advance(0.0, 0.0, 2.0, 0.25, 1.5) ≈ 0.25 + 1.5*exp(2.0)
        @test clock_advance(0.3, -0.2, 0.1, 0.5, 0.0, 2.0) == 0.5
        @test clock_time(2.0, 0.0, 0.0, Inf) ≈ sqrt(pi/2)/2 rtol = 1e-13      # the process explodes in finite time
        @test clock_time(-1.0, 0.0, 0.0, Inf) == Inf
    end

    @testset "speed-up function: potential which is invariant under teleportation" begin
        hs = HardSpheres([0.7, 1.2, 0.5], 2; σ2 = 0.8)
        ω = speedup_weights(hs)
        @test ω ≈ [0.7, 1.2, 0.5]./1.2 && maximum(ω) == 1
        rng = StableRNG(8)
        for _ in 1:20
            φ = 2π*rand(rng)
            c = [3*randnormal(rng), 3*randnormal(rng)]
            x = [c[1], c[2], c[1] + 1.9*cos(φ), c[2] + 1.9*sin(φ), 5.0, 5.0]     # the spheres 1 and 2 touch
            y = teleport(hs, x, 1, 2, :weighted)
            # point reflection through the weighted mean of the two centres
            m = (0.7*x[1:2] + 1.2*x[3:4])/1.9
            @test y[1:2] ≈ 2m - x[1:2] && y[3:4] ≈ 2m - x[3:4]
            @test potential(hs, y, ω) ≈ potential(hs, x, ω)
            @test logspeedup(hs, ω, x) ≈ potential(hs, x) - potential(hs, x, ω)
            @test !(potential(hs, y) ≈ potential(hs, x))
            @test logspeedup(hs, ω, x) >= 0                                     # s ≥ 1
        end
        @test potential(hs, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [1.0, 1.0, 1.0]) ≈ potential(hs, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    end

    @testset "speed-up function: against rejection sampling" begin
        hs = HardSpheres([0.9, 0.6, 0.4], 2)
        x0 = [-2.0, 0.0, 0.0, 0.0, 2.0, 0.0]
        feats(x) = [dot(x[1:2], x[3:4]), dot(x[1:2], x[5:6]), dot(x[3:4], x[5:6]), dot(x[1:2], x[1:2]), dot(x[5:6], x[5:6]), norm(x[1:2] - x[3:4]), norm(x[3:4] - x[5:6])]
        function rejection(seed, n)
            rng = StableRNG(seed); s = zeros(7); k = 0; x = zeros(6)
            while k < n
                for i in 1:6
                    x[i] = sqrt(hs.σ2)*randnormal(rng)
                end
                isadmissible(hs, x) || continue
                s .+= feats(x); k += 1
            end
            s./n
        end
        refs = [rejection(seed, 400_000) for seed in 1:8]
        ω = speedup_weights(hs)
        # (teleportation, velocity, weights of the speed-up function, final time: about 4e5 events)
        for (teleportation, velocity, speedup, T) in ((:weighted, :pair, ω, 7.0e4), (:none, :pair, ω, 7.0e4), (:small, :keep, ω, 7.0e4),
                (:weighted, :pair, [1.3, 0.8, 0.5], 1.2e5), (:swap, :all, [0.7, 1.0, 1.4], 2.2e5))
            n = 200_000
            ests = map(1:16) do seed
                rng = StableRNG(3000 + seed)
                v0 = [randnormal(rng) for _ in 1:6]
                s = zeros(7)
                valid = Ref(true)
                stats = bps_hard_spheres(rng, hs, x0, v0, T/n, n; λref = 0.5, teleportation, velocity, speedup) do k, x
                    s .+= feats(x)
                    valid[] &= isadmissible(hs, x; tol = 1e-9)
                end
                @test valid[]
                @test stats.reflections + stats.refreshments + stats.hits > 200_000
                @test (stats.teleportations > 0) == (teleportation != :none)
                # with the weights ω every valid proposal of the rule of Section 3.2 is accepted
                teleportation == :weighted && speedup === ω && @test stats.teleportations == stats.valid
                teleportation == :weighted && speedup !== ω && @test stats.teleportations < stats.valid
                s./(n + 1)
            end
            for f in 1:7
                @test abs(zscore([e[f] for e in ests], [r[f] for r in refs])) < ZMAX
            end
        end
    end

    @testset "speed-up function: trajectories" begin
        hs = HardSpheres([0.9, 0.6, 0.4], 2)
        x0 = [-2.0, 0.0, 0.0, 0.0, 2.0, 0.0]
        ω = speedup_weights(hs)
        for speedup in (nothing, ω)
            v0 = [randnormal(StableRNG(k)) for k in 1:6]
            tr, stats = bps_hard_spheres(StableRNG(5), hs, x0, v0, 100.0; λref = 0.5, teleportation = :weighted, speedup)
            @test tr.events[1][1] == 0.0 && tr.events[end][1] == 100.0 && issorted(ev[1] for ev in tr.events)
            @test all(isadmissible(hs, ev[2]; tol = 1e-9) for ev in tr.events)
            # the positions on a grid are the same when the trajectory is not stored
            ts, X = discretize(tr, 0.25)
            Y = similar(X)
            stats2 = bps_hard_spheres(StableRNG(5), hs, x0, v0, 0.25, 400; λref = 0.5, teleportation = :weighted, speedup) do k, x
                Y[k+1, :] .= x
            end
            @test stats2 == stats
            speedup === nothing ? (@test X == Y) : (@test X ≈ Y rtol = 1e-9)
            @test all(isadmissible(hs, X[k, :]; tol = 1e-9) for k in axes(X, 1))
            # consecutive events: the time between them is the time needed to travel between their positions
            a = speedup === nothing ? zeros(6) : repeat((1 .- ω)./hs.σ2, inner = 2)
            for k in 1:length(tr.events)-1
                t, x, v, _ = tr.events[k]
                t1, x1, _, kind = tr.events[k+1]
                kind == :teleport && continue                  # the position jumps at the end of the piece
                u = dot(x1 - x, v)/dot(v, v)
                @test x1 ≈ x + u*v atol = 1e-9
                α, β, γ = sum(a.*v.^2)/2, sum(a.*x.*v), sum(a.*x.^2)/2
                @test clock_time(α, β, γ, u) ≈ t1 - t rtol = 1e-8 atol = 1e-10
            end
            ts, fs = functional_path(x -> x[1], tr, 0.1)
            @test count(isnan, fs) == stats.teleportations == length(event_times(tr, :teleport))
            @test issorted(ts) && ts[end] == 100.0
        end
        # the weights must be positive, one for each sphere
        @test_throws ArgumentError bps_hard_spheres(StableRNG(1), hs, x0, ones(6), 1.0; speedup = [1.0, 0.5])
        @test_throws ArgumentError bps_hard_spheres(StableRNG(1), hs, x0, ones(6), 1.0; speedup = [1.0, 0.5, 0.0])
        # events at the boundary counted by pair of spheres: the trajectory does not change
        counts = zeros(Int, 3, 3, 3)
        tr, stats = bps_hard_spheres(StableRNG(5), hs, x0, ones(6), 300.0; λref = 0.5, teleportation = :weighted)
        tr2, stats2 = bps_hard_spheres(StableRNG(5), hs, x0, ones(6), 300.0; λref = 0.5, teleportation = :weighted, counts)
        @test tr2.events == tr.events && stats2 == stats
        @test (sum(counts[:, :, 1]), sum(counts[:, :, 2]), sum(counts[:, :, 3])) == (stats.hits, stats.valid, stats.teleportations)
        @test all(counts[i, j, k] == 0 for i in 1:3, j in 1:3, k in 1:3 if i >= j) && all(counts[:, :, 1] .>= counts[:, :, 2] .>= counts[:, :, 3])
        @test all(counts[i, j, 1] > 0 for i in 1:3 for j in i+1:3)
        @test_throws ArgumentError bps_hard_spheres(StableRNG(1), hs, x0, ones(6), 1.0; counts = zeros(Int, 3, 3))
    end
end

@testset "piecewise-constant speed-up function: Zig-Zag with a soft wall on a sphere" begin
    @testset "exact expectations" begin
        # d = 2: closed form, with q = P(‖Z‖ > r) = exp(-r²/2) for Z standard Gaussian
        r, c = 1.3, log(4.0)
        q = exp(-r^2/2)
        Z = (1 - q) + exp(-c)*q
        truth = softball_expectations(SoftBall(2, r, c))
        @test truth.outside ≈ exp(-c)*q/Z rtol = 1e-8
        @test truth.sqnorm ≈ (2 - (r^2 + 2)*q + exp(-c)*(r^2 + 2)*q)/Z rtol = 1e-8
        @test truth.x1sq ≈ truth.sqnorm/2
        # c = 0: standard Gaussian in dimension 5
        truth = softball_expectations(SoftBall(5, 2.0, 0.0))
        @test truth.sqnorm ≈ 5 rtol = 1e-8
    end

    @testset "against the exact expectations" begin
        for (d, r, c) in ((2, 1.0, log(10.0)), (3, 2.0, log(5.0)))
            target = SoftBall(d, r, c)
            truth = softball_expectations(target)
            for sout in (1.0, exp(c/2), exp(c))
                ests = map(1:200) do seed
                    rng = StableRNG(2000 + seed)
                    x0 = softball_sample(rng, target)
                    v0 = [randsign(rng) for _ in 1:d]
                    res = zigzag_softball(rng, target, x0, v0, 20_000; sout)
                    # no reflection at the sphere if and only if exp(-Ψ) s is continuous
                    @test (res.counts.reflections == 0) == (sout == exp(c))
                    @test sum(res.counts) == 20_000
                    (res.outside/res.time, res.sqnorm/res.time, res.x1sq/res.time)
                end
                for (k, ref) in enumerate((truth.outside, truth.sqnorm, truth.x1sq))
                    @test abs(zscore([e[k] for e in ests], ref)) < ZMAX
                end
            end
        end
    end

    @testset "recorded path" begin
        target = SoftBall(2, 1.0, log(10.0))
        rng = StableRNG(3)
        res = zigzag_softball(rng, target, [0.2, -0.1], [1.0, -1.0], 500; sout = 3.0, record = true)
        @test length(res.path) == 501 && res.path[1][4] == :start
        @test issorted(p[1] for p in res.path) && res.path[end][1] == res.time
        # the arrivals at the sphere are on the sphere; the flag `inside` agrees with the position elsewhere
        for p in res.path[2:end]
            ρ = hypot(p[2]...)
            p[4] == :switch ? (@test (ρ < 1) == p[3]) : (@test ρ ≈ 1 atol = 1e-9)
        end
    end
end

end
