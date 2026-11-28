"""
    PDMPBoundaries

Code for the numerical experiments of the paper

    J. Bierkens, S. Grazzi, G. Roberts, M. Schauer,
    "Piecewise deterministic Monte Carlo with boundary conditions".

* Illustrative example (Section 1.2): local Zig-Zag sampler with repelling walls, sticky
  floors, soft walls and hard walls, see [`showcase`](@ref).
* SIR model with notifications (Section 3.1): sticky Zig-Zag sampler for the latent
  infection times, see [`SINR`](@ref), [`forward_simulation`](@ref), [`zigzag_sinr`](@ref).
* Hard-sphere models (Section 3.2): Bouncy Particle Sampler with and without teleportation,
  and with a speed-up function for which every valid teleportation is accepted,
  see [`HardSpheres`](@ref), [`bps_hard_spheres`](@ref), [`speedup_weights`](@ref).
* Piecewise-constant speed-up function (Appendix D): Zig-Zag sampler for a density with a
  discontinuity along a sphere, see [`SoftBall`](@ref), [`zigzag_softball`](@ref).
"""
module PDMPBoundaries

using LinearAlgebra
using SparseArrays
using Random

include("random.jl")
include("poisson_time.jl")
include("priority_queue.jl")
include("trace.jl")

# local Zig-Zag sampler with boundaries (illustrative example)
include("engine.jl")
include("zigzag_rules.jl")
include("showcase.jl")

# SIR model with notifications
include("sinr.jl")
include("zigzag_sinr.jl")

# hard-sphere models
include("hard_spheres.jl")

# piecewise-constant speed-up function (Appendix D)
include("speedup.jl")

export poisson_time, randnormal, randsign, randexp_inv
export FactTrace, segments, coordinate_path, joint_path, discretize, time_average, time_above, time_at
export Schedule, simulate, ZigZagState, SPDMP
export showcase_precision, showcase_schedule, showcase, SHOWCASE_ACTIONS
export SINR, SINRData, infectivity, forward_simulation, status_at_T, logdensity
export SINRState, zigzag_sinr, sinr_initial_state, check_state
export HardSpheres, PDMPTrace, bps_hard_spheres, teleport, potential, isadmissible, event_times, next_collision, functional_path
export speedup_weights, logspeedup, clock_time, clock_advance
export SoftBall, softball_sample, softball_expectations, zigzag_softball

end
