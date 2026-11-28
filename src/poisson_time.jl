# Event times of (in)homogeneous Poisson processes by inversion.
#
# Ported from ZigZagBoomerang.jl (`src/poissontime.jl`), S. Grazzi and M. Schauer.

"""
    pos(x)

Positive part of `x`.
"""
pos(x) = max(zero(x), x)

"""
    poisson_time(a, b, u)

First event time of an inhomogeneous Poisson process with rate
`λ(t) = (a + b*t)⁺`, obtained by inversion from `u ~ Unif(0, 1)`.
Returns `Inf` if no event occurs.
"""
function poisson_time(a, b, u)
    if b > 0
        if a < 0
            return sqrt(-log(u)*2.0/b) - a/b
        else # a >= 0
            return sqrt((a/b)^2 - log(u)*2.0/b) - a/b
        end
    elseif b == 0
        if a > 0
            return -log(u)/a
        else # a <= 0
            return Inf
        end
    else # b < 0
        if a <= 0
            return Inf
        elseif -log(u) <= -a^2/b + a^2/(2*b)
            return -sqrt((a/b)^2 - log(u)*2.0/b) - a/b
        else
            return Inf
        end
    end
end

"""
    poisson_time(a, u)

First event time of a homogeneous Poisson process with rate `a ≥ 0`
(`Inf` if `a == 0`), obtained by inversion from `u ~ Unif(0, 1)`.
"""
poisson_time(a, u) = -log(u)/a

poisson_time((a, b)::Tuple, u) = poisson_time(a, b, u)
