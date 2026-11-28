# Animations of the hard-sphere experiment of Section 3.2: evolution of the spheres under the
# standard Bouncy Particle Sampler and under the Bouncy Particle Sampler with teleportation
# (the animations referred to in the paper, https://github.com/SebaGraz/hard-sphere-model).
#
# Usage:   julia scripts/hard_spheres_animation.jl [tmax]
#          `tmax`: length of the animated part of the trajectories (default: the whole run,
#          2000 time units, i.e. 4001 frames per animation).
# Output:  output/hard-sphere-standard-bps.mp4
#          output/hard-sphere-bps-teleport.mp4
#
# The parameters of the experiment are in `hard_spheres_setup.jl`.

include(joinpath(@__DIR__, "hard_spheres_setup.jl"))

tmax = isempty(ARGS) ? T : min(T, parse(Float64, ARGS[1]))
framerate = 10

function animation(file, trace)
    ts, X = discretize(trace, dt)
    frames = findall(<=(tmax), ts)
    fig, circles = configuration_figure(view(X, 1, :))
    record(fig, file, frames; framerate, px_per_unit = 1) do k
        circles[] = [Circle(Point2f(X[k, 2l-1], X[k, 2l]), Float32(radii[l])) for l in 1:N]
    end
    println("saved ", file, " (", length(frames), " frames)")
end

animation(joinpath(OUTDIR, "hard-sphere-standard-bps.mp4"), trace_bps)
animation(joinpath(OUTDIR, "hard-sphere-bps-teleport.mp4"), trace_tbps)
