# Rules of the local (factorised) Zig-Zag sampler with boundaries:
# random reflections, hard walls, soft walls (discontinuities) and sticky points.
#
# Ported from the `epidemiology` branch of ZigZagBoomerang.jl (`src/zigzag.jl`,
# `src/fact_samplers.jl`, `src/common.jl`; S. Grazzi and M. Schauer). `StructArrays`,
# `ConcreteStructs` and `RandomNumbers` are no longer needed; the logic is unchanged.

"""
    idot(A, j, x) = dot(A[:, j], x)

Column-vector dot product exploiting the sparsity of `A`.
"""
idot(A, j, x) = dot((@view A[:, j]), x)
function idot(A::SparseMatrixCSC, j, x)
    rows = rowvals(A)
    vals = nonzeros(A)
    s = zero(eltype(x))
    @inbounds for i in nzrange(A, j)
        s += vals[i]'*x[rows[i]]
    end
    s
end

"""
    neighbours(G::Vector{<:Pair}, i) = G[i].second

Neighbourhood of `i` (including `i`) in the graph `G`.
"""
neighbours(G::Vector{<:Pair}, i) = G[i].second

"""
    ZigZagState(x, θ, c)

State of the local Zig-Zag sampler. Every coordinate `i` has its own time:
`x[i]` is the position at time `t[i]`, `θ[i]` the velocity (0 if frozen),
`θ_old[i]` the velocity before freezing, `m[i] == 1` if the coordinate is frozen,
and `b[i] = (a, b)` defines the bound `λ̄ᵢ(s) = (a + b*(s - t_old[i]))⁺` of the
reflection rate, with tuning constant `c[i]`.
"""
struct ZigZagState
    t::Vector{Float64}
    x::Vector{Float64}
    θ::Vector{Float64}
    θ_old::Vector{Float64}
    m::Vector{Int}
    c::Vector{Float64}
    t_old::Vector{Float64}
    b::Vector{Tuple{Float64,Float64}}
end
function ZigZagState(x, θ, c; t0 = 0.0)
    d = length(x)
    ZigZagState(fill(t0, d), copy(x), copy(θ), zeros(d), zeros(Int, d), copy(c), fill(t0, d), fill((0.0, 0.0), d))
end
Base.length(u::ZigZagState) = length(u.x)

"""
    SPDMP(G, G1, G2, ∇ϕ, Γ, rng, adapt, factor)

Local Zig-Zag sampler.

* `∇ϕ(x, i, args...)`: `i`th partial derivative of the potential, depending only on the
  coordinates `neighbours(G, i)`.
* `G1`: graph of the clocks to be recomputed after a velocity change of `i`,
  `G2`: further coordinates which have to be moved before doing so.
* `Γ`: sparse matrix defining the bounds of the reflection rates, see [`ab`](@ref).
* `adapt`, `factor`: if a bound turns out to be too small, multiply the tuning
  constant by `factor` (`adapt == true`) or throw an error.
"""
struct SPDMP{TG,TG1,TG2,T∇ϕ,TΓ,TR}
    G::TG
    G1::TG1
    G2::TG2
    ∇ϕ::T∇ϕ
    Γ::TΓ
    rng::TR
    adapt::Bool
    factor::Float64
end

"""
    ab(i, x, θ, c, Γ) -> (a, b)

Constant and linear term of the bound `(a + b*t)⁺` for the rate `(θᵢ (Γx(t))ᵢ)⁺` of
the `i`th coordinate, valid as long as the velocities of its neighbours do not change.
"""
function ab(i, x, θ, c, Γ)
    a = c[i] + idot(Γ, i, x)'*θ[i]
    b = c[i]/100 + θ[i]'*idot(Γ, i, θ)
    a, b
end

# Move the neighbours of `i` in `G` to time `t′` (frozen coordinates do not move).
function smove_forward!(G, i, t, x, θ, m, t′)
    for j in neighbours(G, i)
        if m[j] != 1 # not frozen
            t[j], x[j] = t′, x[j] + θ[j]*(t′ - t[j])
        else         # frozen
            t[j] = t′
        end
    end
    t, x, θ
end

### actions

"""
    reset!(i, t′, u, P, args...)

Recompute the clocks of coordinate `i` without changing the state.
"""
function reset!(i, t′, u, P::SPDMP, args...)
    smove_forward!(P.G, i, u.t, u.x, u.θ, u.m, t′)
    smove_forward!(P.G2, i, u.t, u.x, u.θ, u.m, t′)
    false, P.G1[i].first
end

"""
    rand_reflect!(i, t′, u, P, args...)

Proposed reflection of coordinate `i` at time `t′` (thinning): the velocity is
flipped with probability `λᵢ/λ̄ᵢ`.
"""
function rand_reflect!(i, t′, u, P::SPDMP, args...)
    G, G1, G2 = P.G, P.G1, P.G2
    t, x, θ, m, c, t_old, b = u.t, u.x, u.θ, u.m, u.c, u.t_old, u.b
    smove_forward!(G, i, t, x, θ, m, t′)
    ∇ϕi = P.∇ϕ(x, i, args...)
    l, lb = pos(∇ϕi'*θ[i]), pos(b[i][1] + b[i][2]*(t[i] - t_old[i]))
    if rand(P.rng)*lb < l
        if l >= lb
            !P.adapt && error("Tuning parameter `c` too small.")
            c[i] *= P.factor
        end
        smove_forward!(G2, i, t, x, θ, m, t′)
        θ[i] = -θ[i]
        return true, neighbours(G1, i)
    else
        return false, G1[i].first
    end
end

"""
    freeze!(ξ, i, t′, u, P, args...)

Sticky point at `ξ`: a moving coordinate arriving at `ξ` is frozen (velocity 0), a
frozen coordinate is released with its previous velocity.
"""
function freeze!(ξ, i, t′, u, P::SPDMP, args...)
    G, G1, G2 = P.G, P.G1, P.G2
    t, x, θ, θ_old, m = u.t, u.x, u.θ, u.θ_old, u.m

    @assert abs(x[i] + θ[i]*(t′ - t[i]) - ξ) < 1e-7
    smove_forward!(G, i, t, x, θ, m, t′)
    smove_forward!(G2, i, t, x, θ, m, t′)

    if m[i] == 0 # to freeze
        x[i] = ξ
        t[i] = t′
        m[i] = 1
        θ_old[i], θ[i] = θ[i], 0.0
    else # to unfreeze
        m[i] = 0
        t[i] = t′
        θ[i] = θ_old[i]
    end
    return true, neighbours(G1, i)
end

"""
    discontinuity_at!(ξ, a, dir, i, t′, u, P, args...)

Soft wall at `ξ`: a coordinate hitting `ξ` while moving in direction `dir`
is reflected with probability `a` and crosses otherwise. Coordinates moving
in direction `-dir` always cross.
"""
function discontinuity_at!(ξ, a, dir, i, t′, u, P::SPDMP, args...)
    G, G1, G2 = P.G, P.G1, P.G2
    t, x, θ, m = u.t, u.x, u.θ, u.m

    @assert abs(x[i] + θ[i]*(t′ - t[i]) - ξ) < 1e-7
    smove_forward!(G, i, t, x, θ, m, t′)

    x[i] = ξ
    t[i] = t′
    if dir*θ[i] > 0 && rand(P.rng) < a
        θ[i] *= -1
        smove_forward!(G2, i, t, x, θ, m, t′)
        return true, neighbours(G1, i)
    else
        return false, G1[i].first
    end
end

"""
    reflect!(ξ, dir, i, t′, u, P, args...)

Hard wall at `ξ`: the velocity of coordinate `i` is set to `dir*|θᵢ|`.
"""
function reflect!(ξ, dir, i, t′, u, P::SPDMP, args...)
    G, G1, G2 = P.G, P.G1, P.G2
    t, x, θ, m = u.t, u.x, u.θ, u.m

    @assert dir*(x[i] + θ[i]*(t′ - t[i]) - ξ) < 1e-7
    smove_forward!(G, i, t, x, θ, m, t′)
    smove_forward!(G2, i, t, x, θ, m, t′)

    x[i] = ξ
    θ[i] = dir*abs(θ[i])
    t[i] = t′
    return true, neighbours(G1, i)
end

### times of the next actions

never_reset(j, _, t′, u, P, args...) = 0, Inf

"""
    next_rand_reflect(j, i, t′, u, P, args...)

Proposed reflection time of coordinate `j` from the bound [`ab`](@ref).
"""
function next_rand_reflect(j, i, t′, u, P::SPDMP, args...)
    t, x, θ, m, c, t_old, b = u.t, u.x, u.θ, u.m, u.c, u.t_old, u.b
    if m[j] == 1
        return 0, Inf
    end
    b[j] = ab(j, x, θ, c, P.Γ)
    t_old[j] = t′
    0, t[j] + poisson_time(b[j], rand(P.rng))
end

"""
    next_reflect(ξ, dir, j, i, t′, u, P, args...)

Time at which coordinate `j` hits the hard wall at `ξ` (immediately if it is on the wrong side).
"""
function next_reflect(ξ, dir, j, i, t′, u, P::SPDMP, args...)
    t, x, θ = u.t, u.x, u.θ
    if dir*(x[j] - ξ) < 0
        return 0, t[j]
    end
    0, θ[j]*(x[j] - ξ) >= 0 ? Inf : t[j] - (x[j] - ξ)/θ[j]
end

"""
    next_hit(ξ, j, i, t′, u, P, args...)

Time at which coordinate `j` hits the level `ξ`.
"""
function next_hit(ξ, j, i, t′, u, P::SPDMP, args...)
    t, x, θ = u.t, u.x, u.θ
    0, θ[j]*(x[j] - ξ) >= 0 ? Inf : t[j] - (x[j] - ξ)/θ[j]
end

"""
    next_freezeunfreeze(ξ, κ, j, i, t′, u, P, args...)

Time at which coordinate `j` hits the sticky point `ξ` or, if it is frozen,
the time at which it is released (exponential with rate `κ`).
"""
function next_freezeunfreeze(ξ, κ, j, i, t′, u, P::SPDMP, args...)
    t, x, θ, m = u.t, u.x, u.θ, u.m
    if m[j] == 0
        0, θ[j]*(x[j] - ξ) >= 0 ? Inf : t[j] - (x[j] - ξ)/θ[j]
    else
        0, t[j] + poisson_time(κ, rand(P.rng))
    end
end
