# Zig-Zag sampler with a piecewise-constant speed-up function for a density with a
# discontinuity along a sphere (Remark 2.2 and Appendix D of the paper).
#
# Target on ℝ^d:
#
#     μ(dx) ∝ exp(-Ψ(x)) dx,     Ψ(x) = ‖x‖²/2 + c 1(‖x‖ > r),
#
# a standard Gaussian density which is multiplied by exp(-c) outside the ball of radius r.
# The two regions are Ω₁ = {‖x‖ < r} and Ω₂ = {‖x‖ > r}; the speed-up function is constant
# on each of them,
#
#     s(x) = 1 on Ω₁,     s(x) = s_out on Ω₂.
#
# In the interior of the regions ∇s = 0, so the i-th velocity is switched at rate
# s(x) (vᵢ xᵢ)⁺ and the position moves with velocity s(x) v. When the process hits the sphere
# it crosses it without changing its velocity with probability
#
#     min(1, exp(-c) s_out)     from Ω₁ to Ω₂,
#     min(1, exp(c)/s_out)      from Ω₂ to Ω₁,
#
# (the ratio of exp(-Ψ) s on the two sides, equation (2.15) of the paper) and is reflected
# otherwise. The normal vector x/r has no zero component (almost surely), so the reflection of
# Section 2.6 switches all the components of the velocity: v ↦ -v.
#
#   * s_out = 1:       no speed-up; the process is reflected with probability 1 - exp(-c) when it
#                      reaches the sphere from the inside;
#   * s_out = exp(c):  x ↦ exp(-Ψ(x)) s(x) is continuous and the process always crosses.

"""
    SoftBall(d, r, c)

Target `μ(dx) ∝ exp(-‖x‖²/2 - c 1(‖x‖ > r)) dx` on `ℝ^d`.
"""
struct SoftBall
    d::Int
    r::Float64
    c::Float64
end

"""
    softball_sample(rng, target) -> x

Exact draw from the target, by rejection from the standard Gaussian distribution.
"""
function softball_sample(rng, target::SoftBall)
    x = zeros(target.d)
    while true
        for i in eachindex(x)
            x[i] = randnormal(rng)
        end
        (sum(abs2, x) < target.r^2 || rand(rng) < exp(-target.c)) && return x
    end
end

"""
    softball_expectations(target) -> (; outside, sqnorm, x1sq)

Probability of `{‖x‖ > r}`, `E‖x‖²` and `E x₁²` under the target, by numerical integration of
the radial density.
"""
function softball_expectations(target::SoftBall)
    d, r, c = target.d, target.r, target.c
    # ∫ ρ^(d-1+p) exp(-ρ²/2) dρ on [a, b] with the composite Simpson rule
    function radial(p, a, b; n = 20_000)
        h = (b - a)/n
        f(ρ) = ρ^(d - 1 + p)*exp(-ρ^2/2)
        s = f(a) + f(b)
        for k in 1:n-1
            s += (iseven(k) ? 2 : 4)*f(a + k*h)
        end
        s*h/3
    end
    R = max(r, sqrt(d)) + 14.0                 # the integrand is negligible beyond R
    m_in, m_out = radial(0, 0.0, r), exp(-c)*radial(0, r, R)
    s_in, s_out = radial(2, 0.0, r), exp(-c)*radial(2, r, R)
    Z = m_in + m_out
    (; outside = m_out/Z, sqnorm = (s_in + s_out)/Z, x1sq = (s_in + s_out)/(Z*d))
end

# distance travelled (in the parametrisation x + u v) before hitting the sphere of radius r
function sphere_distance(x, v, r, inside::Bool)
    a = 0.0; b = 0.0; c0 = -r^2
    @inbounds for i in eachindex(x)
        a += v[i]^2
        b += 2*x[i]*v[i]
        c0 += x[i]^2
    end
    if inside                                  # c0 ≤ 0 (up to rounding): one positive root
        return (-b + sqrt(max(b^2 - 4*a*c0, 0.0)))/(2*a)
    else
        b < 0 || return Inf                    # moving away from the ball
        dis = b^2 - 4*a*c0
        dis > 0 || return Inf                  # the line misses the ball
        return max((-b - sqrt(dis))/(2*a), 0.0)
    end
end

"""
    zigzag_softball(rng, target, x0, v0, nevents; sout = 1.0, record = false)
        -> (; time, outside, sqnorm, x1sq, counts, path)

Zig-Zag sampler with speed-up function `s = 1` inside the ball and `s = sout` outside, started in
`(x0, v0)` and run for `nevents` events (random switches of a velocity component and arrivals at
the sphere). Returns the final clock `time` and the integrals over `[0, time]` of
`1(‖X_t‖ > r)`, `‖X_t‖²` and `X_{t,1}²` (computed exactly: the path is piecewise linear), so that
for instance `outside/time` estimates `μ(‖x‖ > r)`.

`counts = (; switches, crossings, reflections)` counts the events. With `record = true`, `path` is
the vector of the tuples `(t, x, inside, kind, outside)` after each event (`kind` is one of
`:start, :switch, :crossing, :reflection`, `outside` the time spent outside the ball so far);
otherwise it is empty.
"""
function zigzag_softball(rng, target::SoftBall, x0, v0, nevents::Integer; sout::Real = 1.0, record::Bool = false)
    d, r, c = target.d, target.r, target.c
    length(x0) == d == length(v0) || throw(DimensionMismatch("x0 and v0 must have length $d"))
    sout > 0 || throw(ArgumentError("the speed-up function must be positive"))
    x, v = collect(float.(x0)), collect(float.(v0))
    inside = sum(abs2, x) < r^2
    p_out = min(1.0, exp(-c)*sout)             # probability of crossing from the inside
    p_in = min(1.0, exp(c)/sout)               # probability of crossing from the outside
    t = 0.0
    I_out = I_sq = I_x1 = 0.0
    switches = crossings = reflections = 0
    path = Tuple{Float64,Vector{Float64},Bool,Symbol,Float64}[]
    record && push!(path, (t, copy(x), inside, :start, I_out))
    for _ in 1:nevents
        # first random switch: in the parametrisation x + u v the i-th rate is (vᵢxᵢ + u)⁺,
        # whatever the value of the speed-up function
        u_switch, k = Inf, 0
        for i in 1:d
            ui = poisson_time(v[i]*x[i], 1.0, rand(rng))
            if ui < u_switch
                u_switch, k = ui, i
            end
        end
        u_hit = sphere_distance(x, v, r, inside)
        u = min(u_switch, u_hit)
        # integrals along the segment; the clock advances by u/s
        s = inside ? 1.0 : float(sout)
        xx = 0.0; xv = 0.0
        @inbounds for i in 1:d
            xx += x[i]^2
            xv += x[i]*v[i]
        end
        t += u/s
        inside || (I_out += u/s)
        I_sq += (xx*u + xv*u^2 + d*u^3/3)/s
        I_x1 += (x[1]^2*u + x[1]*v[1]*u^2 + u^3/3)/s
        @inbounds for i in 1:d
            x[i] += v[i]*u
        end
        if u_hit <= u_switch                   # the process is on the sphere
            if rand(rng) < (inside ? p_out : p_in)
                inside = !inside
                crossings += 1
                kind = :crossing
            else
                v .*= -1
                reflections += 1
                kind = :reflection
            end
        else
            v[k] = -v[k]
            switches += 1
            kind = :switch
        end
        record && push!(path, (t, copy(x), inside, kind, I_out))
    end
    (; time = t, outside = I_out, sqnorm = I_sq, x1sq = I_x1, counts = (; switches, crossings, reflections), path)
end
