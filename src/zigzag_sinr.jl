# Sticky Zig-Zag sampler for the latent infection times of the SIR model with
# notifications (Section 3.1 and Appendix B of the paper).
#
# Based on `research/discontinuities/epidemiology/opt_zz_epi3.jl` (S. Grazzi), `epidemiology`
# branch of ZigZagBoomerang.jl (April 2022), which predates the paper. With respect to that
# version:
#   * stuck particles are released at rate βᵢ(x)/2 instead of βᵢ(x) (Remark 2.5 and Section 3.1:
#     the atom sits at the boundary T of the interval),
#   * a released particle is moved below the other stuck particles in the ordering
#     (they all sit at T); otherwise it would immediately stick again,
#   * `C[i, j] = d(i, j) ϑᵢ ξⱼ` is used consistently as the infectivity of `i` towards `j`.
#
# The infection times `x[1:N]` ("particles") move with velocities ±1. They are kept sorted
# together with the "obstacles": the observed notification and removal times and the
# boundaries 0 and T. A particle interacts only with its neighbours in this ordering:
#   * another particle: the two particles swap their order with probability min(1, ratio of the
#     densities) and are both reflected otherwise,
#   * a notification/removal time of another individual: crossed with probability
#     min(1, ratio of the densities), reflection otherwise,
#   * its own notification time or 0: reflection,
#   * T: the particle sticks (the individual is susceptible at time T).

"""
    SINRState

State of the Zig-Zag sampler for the [`SINR`](@ref) model.

* `x, v, s`: positions, velocities of the `N` particles and whether they are stuck at `T`,
* `λ1[i]`: infectious pressure `βᵢ(x)` on `i` at time `x[i]`,
* `λ2[i]`: slope `∂/∂xᵢ Σⱼ Bⱼ(x)`,
* `y, tag, id`: positions of the obstacles, their type (0: boundary, 2: notification time,
  3: removal time) and the individual they belong to,
* `f, b`: `f[k]` is the index of the `k`th smallest element of `[x; y]` and `b` is the inverse permutation,
* `M[i]`: indices in `[x; y]` of the obstacles of individual `i` (notification, removal).
"""
struct SINRState
    N::Int
    x::Vector{Float64}
    v::Vector{Float64}
    s::Vector{Bool}
    λ1::Vector{Float64}
    λ2::Vector{Float64}
    y::Vector{Float64}
    tag::Vector{Int}
    id::Vector{Int}
    f::Vector{Int}
    b::Vector{Int}
    M::Vector{Vector{Int}}
end

"""
    SINRState(model, data, x0, v0)

Initial state: `x0[i]` is the infection time of `i` (`≥ T` if `i` is not infected before `T`,
which is only possible if `i` has not been notified) and `v0[i] = ±1` the velocity of the
moving particles. The index case is fixed in 0.
"""
function SINRState(model::SINR, data::SINRData, x0, v0)
    N, T = nindividuals(model), model.T
    x, v, s = zeros(N), zeros(N), fill(false, N)
    for i in 1:N
        if i == data.index_case
            x[i], v[i] = 0.0, 0.0
        elseif x0[i] >= T
            data.τN[i] < T && throw(ArgumentError("individual $i has been notified: its infection time must be smaller than T"))
            x[i], v[i], s[i] = T, 0.0, true
        else
            abs(v0[i]) == 1 || throw(ArgumentError("the velocity of particle $i must be ±1"))
            0 < x0[i] < min(data.τN[i], T) || throw(ArgumentError("the infection time of $i must be in (0, min(τN[$i], T))"))
            x[i], v[i] = x0[i], v0[i]
        end
    end
    # obstacles: notification times, removal times, 0 and T
    y, tag, id = Float64[], Int[], Int[]
    for i in 1:N
        data.τN[i] < T && (push!(y, data.τN[i]); push!(tag, 2); push!(id, i))
    end
    for i in 1:N
        data.τR[i] < T && (push!(y, data.τR[i]); push!(tag, 3); push!(id, i))
    end
    push!(y, 0.0); push!(tag, 0); push!(id, 0)
    push!(y, T); push!(tag, 0); push!(id, 0)
    M = [findall(==(i), id) .+ N for i in 1:N]
    f = sortperm([x; y])  # stable: among equal times the particles come first
    b = invperm(f)
    u = SINRState(N, x, v, s, zeros(N), zeros(N), y, tag, id, f, b, M)
    recompute_lambdas!(u, model)
    for i in 1:N
        (i == data.index_case || s[i]) && continue
        u.λ1[i] > 0 || throw(ArgumentError("invalid initial configuration: nobody can have infected individual $i at time $(x[i])"))
    end
    u
end

"""
    pressure(u, model, i, j)

Rate `β_{i,j}(x)` at which `i` infects `j` at time `x[j]`, computed from the ordering.
"""
function pressure(u::SINRState, model::SINR, i, j)
    i == j && return 0.0
    b = u.b
    (u.s[i] || b[j] < b[i]) && return 0.0           # i is not infected yet at time x[j]
    ii = u.M[i]
    if length(ii) == 0                              # i is not notified before T
        return model.C[i, j]
    elseif length(ii) == 1                          # i is notified, but not removed before T
        return b[j] < b[ii[1]] ? model.C[i, j] : model.γ*model.C[i, j]
    else                                            # i is notified and removed before T
        return b[j] < b[ii[1]] ? model.C[i, j] : (b[j] < b[ii[2]] ? model.γ*model.C[i, j] : 0.0)
    end
end

"""
    slope(u, model, i, j)

Contribution `∂/∂xⱼ (B_{i,j}(x) + B_{j,i}(x))` of the pair `(i, j)` to `∂/∂xⱼ Σ_k B_k(x)`
(the term `𝒢_{i,j}(x)` of Appendix B.2).
"""
function slope(u::SINRState, model::SINR, i, j)
    i == j && return 0.0
    if u.s[i] || u.b[j] < u.b[i]                    # j is infected before i: j infects i
        return -model.C[j, i]
    else
        return pressure(u, model, i, j)
    end
end

function recompute_lambdas!(u::SINRState, model::SINR)
    for j in 1:u.N
        λ1 = 0.0
        λ2 = 0.0
        for i in 1:u.N
            λ1 += pressure(u, model, i, j)
            λ2 += slope(u, model, i, j)
        end
        u.λ1[j], u.λ2[j] = λ1, λ2
    end
    u
end

"""
    check_state(u, model; tol = 1e-8)

Consistency checks of the state (ordering, bookkeeping of the rates); throws an error if one fails.
"""
function check_state(u::SINRState, model::SINR; tol = 1e-8)
    N = u.N
    z = [u.x; u.y]
    u.b == invperm(u.f) || error("`b` is not the inverse permutation of `f`")
    for k in 2:length(z)
        z[u.f[k]] >= z[u.f[k-1]] - tol || error("ordering violated at rank $k: $(z[u.f[k-1]]) > $(z[u.f[k]])")
    end
    for j in 1:N
        λ1 = sum(pressure(u, model, i, j) for i in 1:N)
        λ2 = sum(slope(u, model, i, j) for i in 1:N)
        abs(u.λ1[j] - λ1) <= tol || error("λ1[$j] = $(u.λ1[j]), but the pressure is $λ1")
        abs(u.λ2[j] - λ2) <= tol || error("λ2[$j] = $(u.λ2[j]), but the slope is $λ2")
        if u.s[j]
            (u.x[j] == model.T && u.v[j] == 0) || error("the stuck particle $j is not at rest in T")
        elseif u.v[j] != 0
            λ1 > tol || error("the infectious pressure on the infected individual $j is zero")
        end
    end
    # the stuck particles are the last ones before the boundary T
    L = length(z)
    u.f[L] == L || error("the boundary T is not the last element")
    nstuck = count(u.s)
    for k in L-nstuck:L-1
        (u.f[k] <= N && u.s[u.f[k]]) || error("the stuck particles are not at the top of the ordering")
    end
    true
end

const ZERO_PRESSURE = 1e-9 # infectious pressures below this value are rounding errors

# Time until particle i hits its neighbour in the direction of its motion.
function hit_time(i, u::SINRState)
    x, v, s, f, b, N = u.x, u.v, u.s, u.f, u.b, u.N
    (s[i] || v[i] == 0) && return Inf
    j = v[i] > 0 ? f[b[i] + 1] : f[b[i] - 1]
    if j > N                                        # obstacles do not move
        return max(0.0, (u.y[j - N] - x[i])/v[i])
    elseif v[i] > 0 && v[j] <= 0                    # particle above, moving down or stuck at T
        return max(0.0, (x[j] - x[i])/(v[i] - v[j]))
    else                                            # same direction, or j (below, moving up) takes care of it
        return Inf
    end
end

# Time until the velocity of particle i is flipped (moving particle) or until it is released (stuck particle).
function reflection_time(rng, i, u::SINRState, model::SINR)
    if u.v[i] == 0
        u.s[i] || return Inf                        # the index case does not move
        # If nobody is infectious for i at time T the pressure is zero (up to the rounding
        # errors of the bookkeeping, which can have either sign): i cannot be released.
        u.λ1[i] > ZERO_PRESSURE || return Inf
        return -log(rand(rng))/(u.λ1[i]/2)          # release with rate βᵢ(x)/2
    else
        c = max(0.0, u.v[i]*(u.λ2[i] - model.δ))    # Zig-Zag rate (vᵢ ∂ᵢ(-log density))⁺
        return -log(rand(rng))/c
    end
end

function next_event(rng, i, t, u::SINRState, model::SINR)
    τ1 = reflection_time(rng, i, u, model)
    τ2 = hit_time(i, u)
    τ1 < τ2 ? (t + τ1, false) : (t + τ2, true)
end

# swap the particle/obstacle indices i and j in the ordering
function swap!(u::SINRState, i, j)
    f, b = u.f, u.b
    f[b[i]], f[b[j]] = j, i
    b[i], b[j] = b[j], b[i]
    u
end

# stuck particles j ≠ i in contact with i (the rates of j depend on whether i is infected)
stuck_contacts(i, u::SINRState, model::SINR) = [j for j in 1:u.N if j != i && u.s[j] && (model.C[i, j] != 0 || model.C[j, i] != 0)]

# particle i arrives in T: it sticks (the individual is not infected before T)
function stick!(affected, i, u::SINRState, model::SINR)
    u.x[i] = model.T
    u.v[i] = 0.0
    u.s[i] = true
    push!(affected, i, u.f[u.b[i] - 1])
    for j in stuck_contacts(i, u, model)            # i does not infect j any more
        u.λ1[j] -= model.C[i, j]
        u.λ2[j] -= model.C[i, j] + model.C[j, i]
        push!(affected, j)
    end
    affected
end

# the stuck particle i is released: the individual becomes infected just before T
function unstick!(affected, i, u::SINRState, model::SINR)
    N, f, b = u.N, u.f, u.b
    # all stuck particles sit at T: make i the first of them in the ordering
    while (j = f[b[i] - 1]; j <= N && u.s[j])
        swap!(u, i, j)
    end
    u.v[i] = -1.0
    u.s[i] = false
    push!(affected, i, f[b[i] - 1])
    for j in stuck_contacts(i, u, model)            # i now infects j
        u.λ1[j] += model.C[i, j]
        u.λ2[j] += model.C[i, j] + model.C[j, i]
        push!(affected, j)
    end
    affected
end

# Particle i hits its neighbour in the ordering. Returns the particles whose clocks are to be renewed.
function hit!(rng, affected, events, counts, t, i, u::SINRState, model::SINR)
    x, v, s, f, b, λ1, λ2, N = u.x, u.v, u.s, u.f, u.b, u.λ1, u.λ2, u.N
    C, γ = model.C, model.γ
    j = v[i] > 0 ? f[b[i] + 1] : f[b[i] - 1]
    if j > N                                        # obstacle
        k = j - N
        abs(x[i] - u.y[k]) < 1e-8 || error("particle $i is not at the obstacle it is supposed to hit")
        x[i] = u.y[k]
        if u.id[k] == i                             # own notification time: reflect
            v[i] = -1.0
            push!(affected, i, f[b[i] - 1])
            push!(events, (t, i, x[i], v[i]))
            counts[:own_notification] += 1
        elseif u.tag[k] == 0
            if u.y[k] == 0                          # boundary 0: reflect
                v[i] = 1.0
                push!(affected, i, f[b[i] + 1])
                counts[:boundary_0] += 1
            else                                    # boundary T: stick
                stick!(affected, i, u, model)
                counts[:stick] += 1
            end
            push!(events, (t, i, x[i], v[i]))
        else                                        # notification or removal time of individual id[k]
            c = u.tag[k] == 2 ? (1 - γ)*C[u.id[k], i] : γ*C[u.id[k], i]
            δ = v[i] > 0 ? -c : c                   # change of the pressure on i (and of the slope)
            λnew = λ1[i] + δ
            λnew < ZERO_PRESSURE && (λnew = 0.0)
            if rand(rng) < λnew/λ1[i]               # cross: ratio of the densities
                λ1[i] = λnew
                λ2[i] += δ
                swap!(u, i, j)
                lo, hi = b[i] < b[j] ? (i, j) : (j, i)
                push!(affected, f[b[lo] - 1], i, f[b[hi] + 1])
                counts[:obstacle_cross] += 1
            else                                    # reflect
                v[i] = -v[i]
                push!(affected, i, v[i] > 0 ? f[b[i] + 1] : f[b[i] - 1])
                push!(events, (t, i, x[i], v[i]))
                counts[:obstacle_reflect] += 1
            end
        end
    elseif s[j]                                     # a particle stuck at T: i sticks as well
        abs(x[i] - x[j]) < 1e-8 || error("particle $i is not at T")
        stick!(affected, i, u, model)
        push!(events, (t, i, x[i], v[i]))
        counts[:stick] += 1
    else                                            # i (below, moving up) meets j (above, moving down)
        (v[i] > 0 && v[j] < 0 && abs(x[i] - x[j]) < 1e-8) || error("particles $i and $j do not collide")
        x[i] = x[j]
        λi = λ1[i] + C[j, i]                        # after the swap j infects i ...
        λj = λ1[j] - C[i, j]                        # ... and i does not infect j any more
        λj < ZERO_PRESSURE && (λj = 0.0)
        if rand(rng) < (λi*λj)/(λ1[i]*λ1[j])        # cross: ratio of the densities
            λ1[i], λ1[j] = λi, λj
            λ2[i] += C[i, j] + C[j, i]
            λ2[j] -= C[i, j] + C[j, i]
            swap!(u, i, j)
            push!(affected, f[b[j] - 1], j, i, f[b[i] + 1])
            counts[:particle_cross] += 1
        else                                        # both particles are reflected
            v[i] = -1.0
            v[j] = 1.0
            push!(affected, f[b[i] - 1], i, j, f[b[j] + 1])
            push!(events, (t, i, x[i], v[i]), (t, j, x[j], v[j]))
            counts[:particle_reflect] += 1
        end
    end
    affected
end

# Random event of particle i: reflection of a moving particle or release of a stuck particle.
function random_event!(affected, events, counts, t, i, u::SINRState, model::SINR)
    if u.s[i]
        unstick!(affected, i, u, model)
        counts[:unstick] += 1
    else
        u.v[i] = -u.v[i]
        push!(affected, u.f[u.b[i] - 1], i, u.f[u.b[i] + 1])
        counts[:reflection] += 1
    end
    push!(events, (t, i, u.x[i], u.v[i]))
    affected
end

"""
    zigzag_sinr(rng, model, data, x0, v0, clock; check = false) -> trace::FactTrace, u, counts

Sticky Zig-Zag sampler with boundaries targeting the distribution of the latent infection
times `x`, `x[i] = τᵢ ∧ T`, of the [`SINR`](@ref) model given the observations `data`
(see [`logdensity`](@ref)), run up to time `clock`.

`x0`, `v0`: initial state, see [`SINRState`](@ref). With `check = true` the state is verified
after every event (slow, for testing). Returns the trajectory, the final state and the
number of events of each type.
"""
function zigzag_sinr(rng, model::SINR, data::SINRData, x0, v0, clock; check = false)
    u = SINRState(model, data, x0, v0)
    N = u.N
    t = 0.0
    events = Tuple{Float64,Int,Float64,Float64}[]
    trace_x0, trace_v0 = copy(u.x), copy(u.v)
    counts = Dict(k => 0 for k in (:reflection, :unstick, :stick, :own_notification, :boundary_0,
        :obstacle_cross, :obstacle_reflect, :particle_cross, :particle_reflect))
    Q = SPriorityQueue(fill(Inf, N))
    ishit = fill(false, N)
    for i in 1:N
        i == data.index_case && continue
        Q[i], ishit[i] = next_event(rng, i, t, u, model)
    end
    affected = Int[]
    nevents = 0
    while true
        i, τ = peek(Q)
        if τ >= clock
            u.x .+= u.v.*(clock - t)
            break
        end
        u.x .+= u.v.*(τ - t)
        t = τ
        empty!(affected)
        if ishit[i]
            hit!(rng, affected, events, counts, t, i, u, model)
        else
            random_event!(affected, events, counts, t, i, u, model)
        end
        for k in affected
            (k > N || k == data.index_case) && continue
            Q[k], ishit[k] = next_event(rng, k, t, u, model)
        end
        nevents += 1
        nevents % 10_000 == 0 && recompute_lambdas!(u, model) # remove accumulated rounding errors
        check && check_state(u, model)
    end
    FactTrace(0.0, trace_x0, trace_v0, clock, events), u, counts
end

"""
    sinr_initial_state(rng, model, τI) -> x0, v0

Initial state of [`zigzag_sinr`](@ref) from a vector of infection times (for instance the true
ones, when the data are simulated): `x0 = τI ∧ T` and independent uniform velocities `±1`.
"""
function sinr_initial_state(rng, model::SINR, τI)
    x0 = min.(τI, model.T)
    v0 = [randsign(rng) for _ in τI]
    x0, v0
end
