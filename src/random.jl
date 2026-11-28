# Random variates obtained from uniform random numbers only.
#
# All the randomness of the samplers goes through `rand(rng)`, so that with a
# generator whose uniform stream is stable (e.g. `StableRNGs.StableRNG`) the
# simulations are reproducible across Julia versions.

"""
    randexp_inv(rng)

Standard exponential random variable by inversion.
"""
randexp_inv(rng) = -log(rand(rng))

"""
    randnormal(rng)

Standard normal random variable (Box-Muller, uses two uniforms).
"""
function randnormal(rng)
    u1 = rand(rng)
    u2 = rand(rng)
    sqrt(-2*log(u1))*cos(2π*u2)
end

"""
    randsign(rng)

`-1.0` or `+1.0` with probability 1/2.
"""
randsign(rng) = rand(rng) < 0.5 ? -1.0 : 1.0
