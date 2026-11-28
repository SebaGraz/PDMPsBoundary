# Bouncy Particle Sampler for hard-sphere models, with and without teleportation and with a
# speed-up function (Sections 2.7 and 3.2, Appendix C of the paper).
#
# N hard spheres in ℝ^d with radii r_1, …, r_N. The configuration is the vector
# x ∈ ℝ^{Nd} of the centres, x^(i) = x[(i-1)d+1 : id]. Target measure
#
#     μ(dx) ∝ exp(-Σ_i Ψ₀(x^(i))) 1(x ∈ A) dx,   Ψ₀(x) = ‖x‖²/(2σ²),
#     A = {x : ‖x^(i) - x^(j)‖ ≥ r_i + r_j for all i ≠ j}.
#
# The first experiment of the paper uses Ψ₀(x) = ‖x‖²/4, that is σ² = 2.
#
# Speed-up function. For weights ω_1, …, ω_N > 0 let
#
#     Ψ_ω(x) = Σ_i ω_i Ψ₀(x^(i)),      s(x) = exp(Ψ(x) - Ψ_ω(x)) = exp(Σ_i (1 - ω_i) Ψ₀(x^(i))).
#
# Then exp(-Ψ) s = exp(-Ψ_ω), so that the probability of accepting a teleportation x → κ(x) is
# min(1, exp(Ψ_ω(x) - Ψ_ω(κ(x)))) and the random reflections have rate ⟨v, s∇Ψ - ∇s⟩⁺ = s ⟨v, ∇Ψ_ω⟩⁺.
# The teleportation of Section 3.2 is the point reflection of the two colliding spheres through
# the point (r_i x^(i) + r_j x^(j))/(r_i + r_j): it leaves Σ_i r_i ‖x^(i)‖² unchanged, hence with
# ω_i ∝ r_i every proposal κ(x) ∈ A is accepted, see `speedup_weights`.
#
# The original script of this experiment is lost; this implementation follows the
# description in the paper. Some building blocks (hitting times of spheres as roots of
# a quadratic equation) are taken from `research/discontinuities/balls/zigzag_balls.jl`
# (S. Grazzi), `epidemiology` branch of ZigZagBoomerang.jl.

"""
    HardSpheres(r, d; σ2 = 2.0)

`length(r)` hard spheres with radii `r` in `ℝ^d`, with Gaussian potential
`Ψ₀(x) = ‖x‖²/(2σ2)` for the centre of each sphere.
"""
struct HardSpheres
    r::Vector{Float64}
    d::Int
    σ2::Float64
end
HardSpheres(r, d; σ2 = 2.0) = HardSpheres(collect(float.(r)), d, σ2)

nspheres(hs::HardSpheres) = length(hs.r)
block(hs::HardSpheres, i) = (i - 1)*hs.d + 1 : i*hs.d

"""
    potential(hs, x) = Σ_i Ψ₀(x^(i))
    potential(hs, x, ω) = Σ_i ω_i Ψ₀(x^(i))
"""
potential(hs::HardSpheres, x) = sum(abs2, x)/(2*hs.σ2)
function potential(hs::HardSpheres, x, ω)
    Ψ = 0.0
    for i in 1:nspheres(hs)
        Ψ += ω[i]*sum(abs2, view(x, block(hs, i)))
    end
    Ψ/(2*hs.σ2)
end

"""
    speedup_weights(hs) = hs.r ./ maximum(hs.r)

Weights `ω` of the speed-up function `s(x) = exp(Ψ(x) - Ψ_ω(x))`, `Ψ_ω(x) = Σ_i ω_i Ψ₀(x^(i))`, for
which the teleportation rule `:weighted` is accepted with probability one whenever it proposes a
valid configuration: that rule is the reflection of the two colliding spheres through the point
`(r_i x^(i) + r_j x^(j))/(r_i + r_j)`, which leaves `Σ_i r_i ‖x^(i)‖²` unchanged, so that
`Ψ_ω(κ(x)) = Ψ_ω(x)` when `ω_i ∝ r_i`. The constant is the largest one for which `ω_i ≤ 1` for all
`i`, that is `s ≥ 1`: the importance weights `1/s` of Proposition 1 of the paper are bounded.
"""
speedup_weights(hs::HardSpheres) = hs.r ./ maximum(hs.r)

"""
    logspeedup(hs, ω, x) = Ψ(x) - Ψ_ω(x)

Logarithm of the speed-up function with weights `ω`.
"""
logspeedup(hs::HardSpheres, ω, x) = potential(hs, x) - potential(hs, x, ω)

# --- clock of a process with speed-up function ------------------------------------------------
#
# Between two events the position is x + u v, where the travelled length u solves du/dt = s(x + u v).
# For the speed-up functions above log s(x + u v) = α u² + β u + γ, and the time needed to travel
# the length u is
#
#     ∫_0^u exp(-(α r² + β r + γ)) dr,
#
# a difference of error functions (of imaginary argument if α < 0). It is evaluated here with a
# composite 12-point Gauss-Legendre rule on panels on which the exponent varies by at most 2,
# for which the relative error is below 1e-13 (see the tests), and inverted by Newton's method.

# Gauss-Legendre rule on [0, 1] (Golub-Welsch)
function gauss_legendre(n)
    E = eigen(SymTridiagonal(zeros(n), [k/sqrt(4k^2 - 1) for k in 1:n-1]))
    (E.values .+ 1)./2, abs2.(E.vectors[1, :])
end
const GL_NODES, GL_WEIGHTS = gauss_legendre(12)

# coefficients (α, β, γ) of log s(x + u v), for log s(x) = Σ_c a[c] x[c]²/2
function logspeedup_coefficients(a, x, v)
    α = 0.0; β = 0.0; γ = 0.0
    @inbounds for c in eachindex(x)
        α += a[c]*v[c]^2
        β += a[c]*x[c]*v[c]
        γ += a[c]*x[c]^2
    end
    α/2, β, γ/2
end

# width of a panel starting in r on which α r² + β r varies by at most 2
panel_width(α, β, r) = 1/(abs(2α*r + β) + sqrt(abs(α)) + floatmin())

# ∫_r^{r+h} exp(-(α ρ² + β ρ + γ)) dρ
function panel_integral(α, β, γ, r, h)
    I = 0.0
    @inbounds for g in eachindex(GL_NODES)
        ρ = r + h*GL_NODES[g]
        I += GL_WEIGHTS[g]*exp(-((α*ρ + β)*ρ + γ))
    end
    I*h
end

"""
    clock_time(α, β, γ, u) = ∫_0^u exp(-(α r² + β r + γ)) dr

Time needed to travel the length `u` along a straight line on which the logarithm of the speed-up
function is `α r² + β r + γ`.
"""
function clock_time(α, β, γ, u)
    isnan(u) && return NaN
    α == 0 && β == 0 && return exp(-γ)*u                       # constant speed
    u == Inf && (α < 0 || (α == 0 && β < 0)) && return Inf
    τ = 0.0; r = 0.0
    while true
        h = panel_width(α, β, r)
        r + h >= u && return τ + panel_integral(α, β, γ, r, u - r)
        I = panel_integral(α, β, γ, r, h)
        τ += I
        # (only for u = Inf) the integrand decreases from here on and the rest is negligible
        α >= 0 && 2α*r + β > 0 && I <= 1e-18*τ && return τ
        r += h
    end
end

"""
    clock_advance(α, β, γ, u0, τ, umax = Inf) -> u

Inverse of [`clock_time`](@ref): the length `u ∈ [u0, umax]` such that
`∫_{u0}^u exp(-(α r² + β r + γ)) dr = τ` (`umax` if the integral up to `umax` is smaller than `τ`).
"""
function clock_advance(α, β, γ, u0, τ, umax = Inf)
    τ > 0 || return float(u0)
    α == 0 && β == 0 && return min(u0 + τ*exp(γ), umax)        # constant speed
    r = float(u0); left = float(τ)
    while true
        h = panel_width(α, β, r)
        last = r + h >= umax
        last && (h = umax - r)
        I = panel_integral(α, β, γ, r, h)
        if I >= left                      # the solution is in this panel: safeguarded Newton iterations
            lo, hi = 0.0, h
            z = h*(left/I)
            for _ in 1:60
                G = panel_integral(α, β, γ, r, z) - left
                abs(G) <= 1e-15*τ && break
                G > 0 ? (hi = z) : (lo = z)
                ρ = r + z
                znew = z - G*exp((α*ρ + β)*ρ + γ)
                (lo < znew < hi) || (znew = (lo + hi)/2)
                abs(znew - z) <= 4*eps(h) && (z = znew; break)
                z = znew
            end
            return r + z
        end
        last && return float(umax)
        # the integrand decreases from here on and the rest is negligible: the time τ is never reached
        α >= 0 && 2α*r + β > 0 && I <= 1e-18*τ && return r + h
        left -= I
        r += h
    end
end

# squared distance between the centres of the spheres i and j
function dist2(hs::HardSpheres, x, i, j)
    s = 0.0
    @inbounds for (ki, kj) in zip(block(hs, i), block(hs, j))
        s += (x[ki] - x[kj])^2
    end
    s
end

"""
    isadmissible(hs, x; tol = 0.0)

`true` if `x ∈ A`, that is if no two spheres overlap (by more than `tol`).
"""
function isadmissible(hs::HardSpheres, x; tol = 0.0)
    N = nspheres(hs)
    for i in 1:N, j in i+1:N
        sqrt(dist2(hs, x, i, j)) < hs.r[i] + hs.r[j] - tol && return false
    end
    true
end

# as `isadmissible`, but only for the pairs involving sphere i or sphere j (and not the pair (i, j))
function isadmissible_pair(hs::HardSpheres, x, i, j)
    for k in (i, j), l in 1:nspheres(hs)
        (l == i || l == j) && continue
        sqrt(dist2(hs, x, k, l)) < hs.r[k] + hs.r[l] && return false
    end
    true
end

"""
    collision_time(hs, x, v, i, j)

Time at which the spheres `i` and `j`, moving on straight lines, touch (`Inf` if never):
smallest root of `‖x^(i) - x^(j) + t (v^(i) - v^(j))‖² = (r_i + r_j)²` for approaching spheres.
"""
function collision_time(hs::HardSpheres, x, v, i, j)
    a = 0.0; b = 0.0; c = -(hs.r[i] + hs.r[j])^2
    @inbounds for (ki, kj) in zip(block(hs, i), block(hs, j))
        Δx = x[ki] - x[kj]
        Δv = v[ki] - v[kj]
        a += Δv^2
        b += 2*Δx*Δv
        c += Δx^2
    end
    b < 0 || return Inf            # the spheres are not approaching each other
    dis = b^2 - 4*a*c              # discriminant
    dis > 0 || return Inf          # they miss each other
    return max(0.0, (-b - sqrt(dis))/(2*a))
end

"""
    next_collision(hs, x, v) -> τ, i, j

First time `τ` at which two spheres (`i < j`) touch.
"""
function next_collision(hs::HardSpheres, x, v)
    τ, i0, j0 = Inf, 0, 0
    N = nspheres(hs)
    for i in 1:N, j in i+1:N
        τij = collision_time(hs, x, v, i, j)
        if τij < τ
            τ, i0, j0 = τij, i, j
        end
    end
    τ, i0, j0
end

"""
    reflect_boundary!(v, hs, x, i, j)

Reflection `v ↦ R_n(x, v) = v - 2⟨v, n(x)⟩/‖n(x)‖² n(x)` of the velocity at a point `x` of the
boundary where the spheres `i` and `j` touch (equation (2.19) of the paper). The normal
vector `n(x)` is `-(x^(i) - x^(j))` in block `i`, `x^(i) - x^(j)` in block `j` and zero elsewhere, so
the spheres exchange the components of their velocities along the line through their centres.
"""
function reflect_boundary!(v, hs::HardSpheres, x, i, j)
    num = 0.0; den = 0.0
    @inbounds for (ki, kj) in zip(block(hs, i), block(hs, j))
        Δx = x[ki] - x[kj]
        num += Δx*(v[ki] - v[kj])
        den += Δx^2
    end
    α = num/den
    @inbounds for (ki, kj) in zip(block(hs, i), block(hs, j))
        Δx = x[ki] - x[kj]
        v[ki] -= α*Δx
        v[kj] += α*Δx
    end
    v
end

"""
    teleport(hs, x, i, j, rule) -> y

Proposed configuration `y = κ(x)` when the spheres `i` and `j` touch. All rules map the
boundary `‖x^(i) - x^(j)‖ = r_i + r_j` onto itself, are involutions, preserve the surface
measure, and satisfy `y^(i) - y^(j) = -(x^(i) - x^(j))`, hence `n(κ(x)) = -n(x)`.

* `:weighted` (Section 3.2, Appendix C.3): the two spheres swap their sides and the smaller one
  moves more than the larger one, so that the extremities of the pair stay in place,
  `y^(i) = x^(j) + u (r_i - r_j)`, `y^(j) = x^(i) + u (r_i - r_j)`, `u = (x^(i) - x^(j))/(r_i + r_j)`;
* `:swap` (Appendix C.1): the centres are swapped;
* `:small` (Appendix C.2): only the smaller sphere moves, to the opposite side of the larger one.
"""
teleport(hs::HardSpheres, x, i, j, rule::Symbol) = teleport!(similar(x, Float64), hs, x, i, j, rule)

# the same, writing the proposed configuration into y
function teleport!(y, hs::HardSpheres, x, i, j, rule::Symbol)
    copyto!(y, x)
    bi, bj = block(hs, i), block(hs, j)
    ri, rj = hs.r[i], hs.r[j]
    if rule == :weighted
        @inbounds for (ki, kj) in zip(bi, bj)
            u = (x[ki] - x[kj])/(ri + rj)
            y[ki] = x[kj] + u*(ri - rj)
            y[kj] = x[ki] + u*(ri - rj)
        end
    elseif rule == :swap
        @inbounds for (ki, kj) in zip(bi, bj)
            y[ki] = x[kj]
            y[kj] = x[ki]
        end
    elseif rule == :small
        @inbounds for (ki, kj) in zip(bi, bj)
            if ri <= rj
                y[ki] = 2*x[kj] - x[ki]
            else
                y[kj] = 2*x[ki] - x[kj]
            end
        end
    else
        throw(ArgumentError("unknown teleportation rule $rule"))
    end
    y
end

"""
    PDMPTrace

Skeleton of a PDMP which moves on straight lines between events, possibly with jumps of the
position: `events[k] = (t, x, v, kind)` is the state right after the event at time `t`, where `kind`
is one of `:start, :reflection, :refreshment, :bounce, :teleport, :end`.

Without speed-up function the position at time `t + τ` (before the next event) is `x + τ v`. With
the speed-up function `s(x) = exp(Σ_c a[c] x[c]²/2)` it is `x + u v`, where `u` is the length
travelled in the time `τ`, see [`clock_advance`](@ref); `logs` is the vector `a` (empty if `s = 1`).
"""
struct PDMPTrace
    events::Vector{Tuple{Float64,Vector{Float64},Vector{Float64},Symbol}}
    logs::Vector{Float64}
end
PDMPTrace(events) = PDMPTrace(events, Float64[])

# length travelled in the time τ after the event k
function travelled(tr::PDMPTrace, k, τ)
    isempty(tr.logs) && return τ
    _, x, v, _ = tr.events[k]
    clock_advance(logspeedup_coefficients(tr.logs, x, v)..., 0.0, τ)
end

"""
    discretize(tr::PDMPTrace, dt) -> ts, X

Positions on the time grid `ts = t0:dt:T`: `X[k, :]` is the position at time `ts[k]`.
"""
function discretize(tr::PDMPTrace, dt)
    t0, T = tr.events[1][1], tr.events[end][1]
    ts = collect(t0:dt:T)
    X = Matrix{Float64}(undef, length(ts), length(tr.events[1][2]))
    k = 1
    n = length(tr.events)
    for (l, s) in enumerate(ts)
        while k < n && tr.events[k+1][1] <= s
            k += 1
        end
        t, x, v, _ = tr.events[k]
        @views X[l, :] .= x .+ v.*travelled(tr, k, s - t)
    end
    ts, X
end

"""
    event_times(tr::PDMPTrace, kind)

Times of the events of the given `kind`.
"""
event_times(tr::PDMPTrace, kind::Symbol) = [ev[1] for ev in tr.events if ev[4] == kind]

"""
    functional_path(f, tr::PDMPTrace, dt; jumps = (:teleport,)) -> ts, fs

Values `fs` of `f(x(t))` along the trajectory, for plotting: every piece between two events
is evaluated at its end points and on a grid with mesh at most `dt`. At the events whose kind
is in `jumps` the position is discontinuous: a `NaN` is inserted there, so that a line plot
shows the jump instead of joining its two sides.
"""
function functional_path(f, tr::PDMPTrace, dt; jumps = (:teleport,))
    ts, fs = Float64[], Float64[]
    n = length(tr.events)
    for k in 1:n-1
        t, x, v, kind = tr.events[k]
        tnext = tr.events[k+1][1]
        if kind in jumps
            push!(ts, t); push!(fs, NaN)
        end
        m = max(1, ceil(Int, (tnext - t)/dt))   # number of sub-intervals of the piece
        for l in 0:m
            s = l == m ? tnext : t + l*(tnext - t)/m
            push!(ts, s); push!(fs, f(x .+ v.*travelled(tr, k, s - t)))
        end
    end
    ts, fs
end

# --- what is kept of a trajectory -------------------------------------------------------------
# `segment!` is called for every piece between two events (from the state (x, v) at time t the
# process travels the length u and arrives at time t1; (α, β, γ) are the coefficients of the
# logarithm of the speed-up function along the piece, used only if `sped`), `event!` with the state
# right after every event.

struct TraceSink                      # keeps the skeleton
    events::Vector{Tuple{Float64,Vector{Float64},Vector{Float64},Symbol}}
end
segment!(::TraceSink, t, x, v, sped, α, β, γ, u, t1) = nothing
event!(sink::TraceSink, t, x, v, kind) = (push!(sink.events, (t, copy(x), copy(v), kind)); nothing)

mutable struct GridSink{F}            # evaluates f(k, x(k dt)) for k = 0, 1, …, without keeping anything
    const f::F
    const dt::Float64
    const buffer::Vector{Float64}
    k::Int                            # the next time of the grid is k*dt
end
function segment!(sink::GridSink, t, x, v, sped, α, β, γ, u, t1)
    ucur, tcur = 0.0, t               # length travelled at the time tcur
    while true
        s = sink.k*sink.dt
        s < t1 || return nothing
        if s > tcur
            ucur = sped ? clock_advance(α, β, γ, ucur, s - tcur, u) : s - t
            tcur = s
        end
        sink.buffer .= x .+ v.*ucur
        sink.f(sink.k, sink.buffer)
        sink.k += 1
    end
end
function event!(sink::GridSink, t, x, v, kind)
    if kind == :end                   # the final time belongs to no piece
        while sink.k*sink.dt <= t
            sink.f(sink.k, x)
            sink.k += 1
        end
    end
    nothing
end

"""
    bps_hard_spheres(rng, hs, x0, v0, T; λref = 0.01, teleportation = :none, velocity = :pair, speedup = nothing, counts = nothing)
        -> trace::PDMPTrace, stats

Bouncy Particle Sampler for the hard-sphere model `hs`, started in the valid configuration `x0`
with velocity `v0` and run up to time `T`.

* Random reflections with rate `⟨v, ∇Ψ(x)⟩⁺` (simulated exactly: the rate is piecewise
  linear along the trajectories) and kernel `v ↦ v - 2⟨v, ∇Ψ⟩/‖∇Ψ‖² ∇Ψ`.
* Refreshments `v ∼ N(0, I)` with rate `λref`.
* When two spheres `i` and `j` touch (boundary):
  - `teleportation = :none` (standard BPS on a constrained space): `v ↦ R_n(x, v)`;
  - `teleportation ∈ (:weighted, :swap, :small)`: propose `y = κ(x)`, see [`teleport`](@ref). If no
    spheres overlap in `y`, then with probability `min(1, exp(Ψ(x) - Ψ(y)))` jump to `(y, w)`;
    otherwise stay in `x` and reflect, `v ↦ R_n(x, v)`.

The velocity `w` after a teleportation is chosen with the keyword `velocity`. All three rules are
orthogonal maps of the velocity satisfying `⟨v, n(x)⟩ = -⟨w, n(y)⟩` (Section 2.7; here `n(y) = -n(x)`):
* `:pair` (default): `w = R_n(y, -v)` of Section 3.2, applied to the velocities of the two
  colliding spheres; the other spheres keep their velocity. The centre of mass of the pair
  reverses its motion and the relative normal velocity is preserved. This is the rule which
  reproduces the published animations of the experiment;
* `:all`: `w = R_n(y, -v)` with `v` the velocity of all the spheres, so that the spheres not
  involved in the collision reverse their motion as well;
* `:keep`: `w = v`, the two spheres pass through each other.

Speed-up function. With `speedup = ω`, a vector of positive weights, the process has the speed-up
function `s(x) = exp(Ψ(x) - Ψ_ω(x))`, `Ψ_ω(x) = Σ_i ω_i Ψ₀(x^(i))`: the position moves with velocity
`s(x) v` and, since `s ∇Ψ - ∇s = s ∇Ψ_ω` and `exp(-Ψ) s = exp(-Ψ_ω)`,
* the random reflections have rate `s(x) ⟨v, ∇Ψ_ω(x)⟩⁺` and kernel `v ↦ v - 2⟨v, ∇Ψ_ω⟩/‖∇Ψ_ω‖² ∇Ψ_ω`;
* a proposal `y = κ(x)` without overlaps is accepted with probability `min(1, exp(Ψ_ω(x) - Ψ_ω(y)))`,
  which is equal to one for the rule `:weighted` and `ω = speedup_weights(hs)`;
* the refreshments have rate `λref s(x)`.
In the parametrisation by the travelled length the process is the sampler without speed-up function
for the potential `Ψ_ω`, with refreshment rate `λref` (Proposition 1 of the paper), and it is simulated
exactly in this parametrisation; the time is then obtained with [`clock_time`](@ref). The target
measure is the same for every `ω`. `speedup = nothing` (default) is `s = 1`.

`stats` counts the events: `reflections, refreshments, hits` (boundary), `valid` (proposals `κ(x) ∈ A`)
and `teleportations` (accepted proposals). The events at the boundary are also counted by pair of
spheres if an array of integers `counts` of size `(N, N, 3)` is given: for `i < j`, the numbers of
collisions between the spheres `i` and `j`, of valid proposals and of teleportations are added to
`counts[i, j, 1]`, `counts[i, j, 2]` and `counts[i, j, 3]`.
"""
function bps_hard_spheres(rng, hs::HardSpheres, x0, v0, T; kwargs...)
    sink = TraceSink(Tuple{Float64,Vector{Float64},Vector{Float64},Symbol}[])
    stats, logs = bps_hard_spheres!(sink, rng, hs, x0, v0, T; kwargs...)
    PDMPTrace(sink.events, logs), stats
end

"""
    bps_hard_spheres(f, rng, hs, x0, v0, dt, n; kwargs...) -> stats

The same sampler, run up to time `n*dt` without storing the trajectory: `f(k, x)` is called with
the position `x` at the time `k*dt`, for `k = 0, 1, …, n` (the vector `x` is reused by the sampler).
"""
function bps_hard_spheres(f, rng, hs::HardSpheres, x0, v0, dt::Real, n::Integer; kwargs...)
    sink = GridSink(f, float(dt), zeros(length(x0)), 0)
    stats, _ = bps_hard_spheres!(sink, rng, hs, x0, v0, n*float(dt); kwargs...)
    stats
end

function bps_hard_spheres!(sink, rng, hs::HardSpheres, x0, v0, T; λref = 0.01, teleportation::Symbol = :none,
        velocity::Symbol = :pair, speedup = nothing, counts = nothing)
    velocity in (:pair, :all, :keep) || throw(ArgumentError("unknown velocity rule $velocity"))
    isadmissible(hs, x0) || throw(ArgumentError("the initial configuration is not valid: some spheres overlap"))
    σ2 = hs.σ2
    sped = speedup !== nothing
    if sped
        length(speedup) == nspheres(hs) && all(>(0), speedup) ||
            throw(ArgumentError("the speed-up function needs one positive weight for each sphere"))
    end
    counts === nothing || size(counts) == (nspheres(hs), nspheres(hs), 3) ||
        throw(ArgumentError("`counts` must be an array of size (N, N, 3), where N is the number of spheres"))
    # Ψ_ω(x) = Σ_c w[c] x[c]²/2 and log s(x) = Σ_c a[c] x[c]²/2
    w = sped ? repeat(float.(speedup)./σ2, inner = hs.d) : Float64[]
    a = sped ? repeat((1 .- float.(speedup))./σ2, inner = hs.d) : Float64[]
    t = 0.0
    x, v = collect(float.(x0)), collect(float.(v0))
    y = similar(x)                              # proposed configuration κ(x)
    event!(sink, t, x, v, :start)
    reflections = refreshments = hits = valid = teleportations = 0
    while true
        # Travelled lengths u up to the next events (times, if there is no speed-up function).
        # Reflection: ⟨v, ∇Ψ_ω(x + u v)⟩ is linear in u; without speed-up it is (⟨v, x⟩ + u‖v‖²)/σ².
        if sped
            aw = 0.0; bw = 0.0
            @inbounds for c in eachindex(x)
                aw += w[c]*v[c]*x[c]
                bw += w[c]*v[c]^2
            end
            u_reflection = poisson_time(aw, bw, rand(rng))
        else
            u_reflection = poisson_time(dot(v, x)/σ2, dot(v, v)/σ2, rand(rng))
        end
        u_refresh = λref > 0 ? randexp_inv(rng)/λref : Inf
        u_hit, i, j = next_collision(hs, x, v)
        u = min(u_reflection, u_refresh, u_hit)
        α, β, γ = sped ? logspeedup_coefficients(a, x, v) : (0.0, 0.0, 0.0)
        τ = sped ? clock_time(α, β, γ, u) : u       # time needed to travel the length u
        if t + τ >= T
            u = sped ? clock_advance(α, β, γ, 0.0, T - t, u) : T - t
            segment!(sink, t, x, v, sped, α, β, γ, u, T)
            x .+= v.*u
            t = T
            event!(sink, t, x, v, :end)
            break
        end
        segment!(sink, t, x, v, sped, α, β, γ, u, t + τ)
        x .+= v.*u
        t += τ
        if u == u_hit                       # two spheres touch
            hits += 1
            counts === nothing || (counts[i, j, 1] += 1)
            kind = :bounce
            if teleportation != :none
                teleport!(y, hs, x, i, j, teleportation)
                if isadmissible_pair(hs, y, i, j)
                    valid += 1
                    counts === nothing || (counts[i, j, 2] += 1)
                    # exp(-Ψ(y)) s(y) / (exp(-Ψ(x)) s(x))
                    R = sped ? exp((weighted_sqnorm(w, x) - weighted_sqnorm(w, y))/2) : exp(potential(hs, x) - potential(hs, y))
                    if rand(rng) < R
                        teleportations += 1
                        counts === nothing || (counts[i, j, 3] += 1)
                        kind = :teleport
                        x .= y
                    end
                end
            end
            if kind == :bounce                  # v ↦ R_n(x, v)
                reflect_boundary!(v, hs, x, i, j)
            elseif velocity == :pair            # v ↦ R_n(y, -v) for the two colliding spheres
                @inbounds for (ki, kj) in zip(block(hs, i), block(hs, j))
                    v[ki] = -v[ki]
                    v[kj] = -v[kj]
                end
                reflect_boundary!(v, hs, x, i, j)
            elseif velocity == :all             # v ↦ R_n(y, -v) for all the spheres
                v .*= -1
                reflect_boundary!(v, hs, x, i, j)
            end                                 # velocity == :keep: v unchanged
        elseif u == u_reflection            # random reflection with respect to ∇Ψ_ω(x) (∇Ψ(x) = x/σ² without speed-up)
            reflections += 1
            kind = :reflection
            if sped
                num = 0.0; den = 0.0
                @inbounds for c in eachindex(x)
                    num += w[c]*v[c]*x[c]
                    den += (w[c]*x[c])^2
                end
                v .-= (2*num/den).*w.*x
            else
                v .-= (2*dot(v, x)/dot(x, x)).*x
            end
        else                                # refreshment
            refreshments += 1
            kind = :refreshment
            for k in eachindex(v)
                v[k] = randnormal(rng)
            end
        end
        event!(sink, t, x, v, kind)
    end
    (; reflections, refreshments, hits, valid, teleportations), a
end

weighted_sqnorm(w, x) = sum(w[c]*x[c]^2 for c in eachindex(x))
