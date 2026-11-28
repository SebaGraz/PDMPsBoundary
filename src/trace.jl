# Piecewise-linear sample paths of factorised samplers (Zig-Zag).

"""
    FactTrace(t0, x0, θ0, T, events)

Sample path of a PDMP whose coordinates move on straight lines. Coordinate `i`
starts in `x0[i]` at time `t0` with velocity `θ0[i]`; an event `(t, i, x, θ)`
means that at time `t` coordinate `i` is in `x` and continues with velocity `θ`.
The path is defined on `[t0, T]`. Events are sorted by time.
"""
struct FactTrace
    t0::Float64
    x0::Vector{Float64}
    θ0::Vector{Float64}
    T::Float64
    events::Vector{Tuple{Float64,Int,Float64,Float64}}
end

Base.length(tr::FactTrace) = length(tr.events)
dimension(tr::FactTrace) = length(tr.x0)

"""
    segments(tr::FactTrace, i) -> Vector of (t_start, t_end, x_start, θ)

Linear pieces of the path of coordinate `i`: on `[t_start, t_end]` the
coordinate is in `x_start + θ*(t - t_start)`.
"""
function segments(tr::FactTrace, i)
    segs = Tuple{Float64,Float64,Float64,Float64}[]
    t, x, θ = tr.t0, tr.x0[i], tr.θ0[i]
    for (s, j, y, η) in tr.events
        j == i || continue
        s > tr.T && break
        push!(segs, (t, s, x, θ))
        t, x, θ = s, y, η
    end
    push!(segs, (t, tr.T, x, θ))
    segs
end

"""
    coordinate_path(tr::FactTrace, i) -> ts, xs

Break points of the piecewise-linear path of coordinate `i` (for plotting).
"""
function coordinate_path(tr::FactTrace, i)
    segs = segments(tr, i)
    ts = [first(segs)[1]]
    xs = [first(segs)[3]]
    for (t1, t2, x, θ) in segs
        push!(ts, t2)
        push!(xs, x + θ*(t2 - t1))
    end
    ts, xs
end

"""
    joint_path(tr::FactTrace, I) -> ts, X

Break points of the path of the coordinates `I`: `X[k, l]` is the position of
coordinate `I[l]` at time `ts[k]`, where `ts` contains the initial time, the times
of all events of the coordinates in `I` and the final time.
"""
function joint_path(tr::FactTrace, I)
    pos = Dict(i => l for (l, i) in enumerate(I))
    t = fill(tr.t0, length(I))
    x = tr.x0[I]
    θ = tr.θ0[I]
    ts = [tr.t0]
    X = [copy(x)]
    function push_state!(s)
        for l in eachindex(I)
            x[l] += θ[l]*(s - t[l])
            t[l] = s
        end
        push!(ts, s)
        push!(X, copy(x))
    end
    for (s, j, y, η) in tr.events
        haskey(pos, j) || continue
        s > tr.T && break
        push_state!(s)
        x[pos[j]], θ[pos[j]] = y, η
        X[end][pos[j]] = y
    end
    push_state!(tr.T)
    ts, permutedims(reduce(hcat, X))
end

"""
    discretize(tr::FactTrace, dt) -> ts, X

Positions on the time grid `ts = t0:dt:T`: `X[k, i]` is the position of
coordinate `i` at time `ts[k]`.
"""
function discretize(tr::FactTrace, dt)
    ts = collect(tr.t0:dt:tr.T)
    d = dimension(tr)
    X = Matrix{Float64}(undef, length(ts), d)
    t = fill(tr.t0, d)
    x = copy(tr.x0)
    θ = copy(tr.θ0)
    k = 1 # next event
    n = length(tr.events)
    for (l, s) in enumerate(ts)
        while k <= n && tr.events[k][1] <= s
            (r, j, y, η) = tr.events[k]
            t[j], x[j], θ[j] = r, y, η
            k += 1
        end
        for i in 1:d
            X[l, i] = x[i] + θ[i]*(s - t[i])
        end
    end
    ts, X
end

"""
    time_average(f, tr::FactTrace, i; n = 4)

Time average `(T - t0)⁻¹ ∫ f(xᵢ(t)) dt` along the path of coordinate `i`. Each linear
piece of the path is split in `n` parts, each integrated with the two-point
Gauss-Legendre rule (exact if `f` is a polynomial of degree at most 3 on the piece;
constant pieces are always exact).
"""
function time_average(f, tr::FactTrace, i; n = 4)
    total = 0.0
    g = 1/(2*sqrt(3)) # Gauss-Legendre nodes: centre ± g*h
    for (t1, t2, x, θ) in segments(tr, i)
        Δ = t2 - t1
        Δ > 0 || continue
        if θ == 0
            total += Δ*f(x)
        else
            h = Δ/n
            acc = 0.0
            for k in 1:n
                c = (k - 0.5)*h
                acc += f(x + θ*(c - g*h)) + f(x + θ*(c + g*h))
            end
            total += h*acc/2
        end
    end
    total/(tr.T - tr.t0)
end

"""
    time_above(tr::FactTrace, i, c)

Fraction of time during which coordinate `i` is strictly above the level `c` (exact).
"""
function time_above(tr::FactTrace, i, c)
    total = 0.0
    for (t1, t2, x, θ) in segments(tr, i)
        Δ = t2 - t1
        Δ > 0 || continue
        if θ == 0
            total += x > c ? Δ : 0.0
        else
            y = x + θ*Δ                       # end point of the piece
            lo, hi = min(x, y), max(x, y)
            total += max(0.0, hi - max(lo, c))/abs(θ)
        end
    end
    total/(tr.T - tr.t0)
end

"""
    time_at(tr::FactTrace, i, c)

Fraction of time during which coordinate `i` rests in `c` (velocity zero).
"""
function time_at(tr::FactTrace, i, c)
    total = 0.0
    for (t1, t2, x, θ) in segments(tr, i)
        if θ == 0 && x == c
            total += t2 - t1
        end
    end
    total/(tr.T - tr.t0)
end
