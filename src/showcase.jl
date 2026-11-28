# The illustrative example of Section 1.2 ("teaser"): a local Zig-Zag sampler with
# random reflections, repelling walls, sticky floors, soft walls and hard walls.
#
# Ported from `research/discontinuities/teaser/zigzagex.jl` (S. Grazzi, with M. Schauer),
# `epidemiology` branch of ZigZagBoomerang.jl.
#
# Target: the measure on [0,1]^d with density proportional to exp(-Ψ(x)),
#
#     Ψ(x) = x'Γx/2 - Σ_{j : haslog(j)} log(x_j) + c Σ_j 1(x_j > jump),     c = -log(1 - a),
#
# with respect to the reference measure ∏_j ( 1(0 ≤ x_j ≤ 1) dx_j + κ⁻¹ δ_sticky(dx_j) ).

"""
    showcase_precision(rng, d; diagonal = 1.3, scale = 0.5, p = 0.1) -> Γ

Sparse matrix `Γ = S*S'` with `S = diagonal*I + scale*C`, where the entries of `C` are
independent, equal to 0 with probability `1 - p` and standard normal otherwise.
"""
function showcase_precision(rng, d; diagonal = 1.3, scale = 0.5, p = 0.1)
    I_, J_, V_ = Int[], Int[], Float64[]
    for j in 1:d, i in 1:d
        if rand(rng) < p
            push!(I_, i); push!(J_, j); push!(V_, scale*randnormal(rng))
        end
    end
    S = diagonal*sparse(I, d, d) + sparse(I_, J_, V_, d, d)
    S*S'
end

"""
    showcase_schedule(rng, Γ, x0, θ0, T; kwargs...) -> Schedule

Zig-Zag sampler with boundaries for the illustrative example, to be run with [`simulate`](@ref).

Keyword arguments (defaults as in the paper's figure):
* `haslog = iseven`: coordinates `j` with the term `-log(x_j)` in `Ψ` (density vanishing at 0:
  repelling wall),
* `sticky = 0.25`, `κ = 1.0`: sticky floor; a coordinate hitting `sticky` stays there for an
  exponential time with rate `κ`,
* `jump = 0.5`, `a = 0.5`: soft wall; a coordinate hitting `jump` from below is reflected with
  probability `a` (the density above `jump` is `1 - a` times the density below),
* hard walls at 0 and 1,
* `cfactor = 0.6`, `adapt = false`, `factor = 1.7`: tuning of the bounds used for thinning.
"""
function showcase_schedule(rng, Γ::SparseMatrixCSC, x0, θ0, T;
        haslog = iseven, sticky = 0.25, κ = 1.0, jump = 0.5, a = 0.5,
        cfactor = 0.6, adapt = false, factor = 1.7)
    d = length(x0)

    # partial derivatives of the smooth part of Ψ (sparse computation)
    ∇ϕ(x, i, Γ) = -haslog(i)/x[i] + idot(Γ, i, x)

    # G, G1: neighbours of each coordinate. G2: neighbours of neighbours
    G = G1 = [[i] => rowvals(Γ)[nzrange(Γ, i)] for i in 1:d]
    G2 = [i => setdiff(union((G1[j].second for j in G1[i].second)...), G[i].second) for i in 1:d]

    c = cfactor*[norm(Γ[:, i], 2) for i in 1:d]
    u0 = ZigZagState(x0, θ0, c)
    P = SPDMP(G, G1, G2, ∇ϕ, Γ, rng, adapt, factor)

    # The bound of the reflection rate of the coordinates with the log term is only valid
    # until the coordinate has travelled half of its distance from 0: reset the clock then.
    next_reset(j, i, t′, u, P, args...) = 0, haslog(j) ? t′ + 0.5*u.x[j] : Inf

    function next_rand_reflect_log(j, i, t′, u, P, args...)
        t, x, θ, m, c, t_old, b = u.t, u.x, u.θ, u.m, u.c, u.t_old, u.b
        if m[j] == 1
            return 0, Inf
        end
        if !haslog(j)
            b[j] = ab(j, x, θ, c, P.Γ)
        else
            # 1/(x - s) ≤ 1/x + 2s/x² for 0 ≤ s ≤ x/2
            b[j] = ab(j, x, θ, c, P.Γ) .+ (1/x[j], 2/x[j]^2)
        end
        t_old[j] = t′
        0, t[j] + poisson_time(b[j], rand(P.rng))
    end

    reflect0!(args...) = reflect!(0.0, 1, args...)
    reflect1!(args...) = reflect!(1.0, -1, args...)
    next_reflect0(args...) = next_reflect(0.0, 1, args...)
    next_reflect1(args...) = next_reflect(1.0, -1, args...)

    freeze_sticky!(args...) = freeze!(sticky, args...)
    next_freezeunfreeze_sticky(args...) = next_freezeunfreeze(sticky, κ, args...)

    discontinuity!(args...) = discontinuity_at!(jump, a, 1, args...)
    next_discontinuity(args...) = next_hit(jump, args...)

    action! = (reset!, rand_reflect!, discontinuity!, freeze_sticky!, reflect0!, reflect1!)
    next_action = (next_reset, next_rand_reflect_log, next_discontinuity, next_freezeunfreeze_sticky, next_reflect0, next_reflect1)

    Schedule(action!, next_action, u0, T, (P, Γ))
end

"""
    SHOWCASE_ACTIONS

Names of the actions of [`showcase_schedule`](@ref), in the order of their indices.
"""
const SHOWCASE_ACTIONS = (:reset, :random_reflection, :soft_wall, :sticky_floor, :hard_wall_0, :hard_wall_1)

"""
    showcase(rng, Γ, x0, θ0, T; kwargs...) -> FactTrace, events

Simulate the Zig-Zag sampler of the illustrative example up to time `T`.
"""
function showcase(rng, Γ, x0, θ0, T; kwargs...)
    h = showcase_schedule(rng, Γ, x0, θ0, T; kwargs...)
    events, _, total = simulate(h)
    trace = FactTrace(0.0, copy(x0), copy(θ0), T, [(ev[1], ev[2], ev[3], ev[4]) for ev in events])
    trace, events, total
end
