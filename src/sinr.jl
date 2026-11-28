# SIR model with notifications (Section 3.1 of the paper): forward simulation and
# the target measure of the latent infection times.
#
# The forward simulation is ported from `research/discontinuities/epidemiology/virus_forward.jl`
# (S. Grazzi), `epidemiology` branch of ZigZagBoomerang.jl.

"""
    SINR(C, γ, δ, T)

SIR model with notifications for a population of `size(C, 1)` individuals, each
going through the states S(usceptible) → I(nfected) → N(otified) → R(emoved).

* `C[i, j] = d(i, j) ϑᵢ ξⱼ`: rate at which an infected and not yet notified individual `i`
  infects a susceptible individual `j`,
* `γ`: after its notification, `i` infects `j` at the reduced rate `γ C[i, j]` (until its removal),
* `δ`: the delay between infection and notification is exponential with rate `δ`,
* `T`: observation time.
"""
struct SINR
    C::Matrix{Float64}
    γ::Float64
    δ::Float64
    T::Float64
end

nindividuals(model::SINR) = size(model.C, 1)

"""
    infectivity(d, ϑ, ξ) -> C

Matrix `C[i, j] = d(i, j) ϑ[i] ξ[j]` for `i ≠ j` (zero diagonal), where `ϑ` are the
infectivity baselines, `ξ` the susceptibility baselines and `d(i, j)` is an inverse distance.
"""
function infectivity(d, ϑ, ξ)
    N = length(ϑ)
    C = zeros(N, N)
    for i in 1:N, j in 1:N
        i == j && continue
        C[i, j] = d(i, j)*ϑ[i]*ξ[j]
    end
    C
end

"""
    forward_simulation(rng, model, δ2, index_case) -> (; τI, τN, τR)

Simulate the epidemic on `[0, T]`, starting with all individuals susceptible except
`index_case`, which is infected at time 0. Notified individuals are removed at rate `δ2`.
Returns the infection times `τI`, the notification times `τN` and the removal times `τR`
(`Inf` if the event did not occur before time `T`).
"""
function forward_simulation(rng, model::SINR, δ2, index_case::Integer)
    C, γ, δ, T = model.C, model.γ, model.δ, model.T
    N = nindividuals(model)
    status = zeros(Int, N)             # 0: susceptible, 1: infected, 2: notified, 3: removed
    status[index_case] = 1
    τI, τN, τR = fill(Inf, N), fill(Inf, N), fill(Inf, N)
    τI[index_case] = 0.0
    t = 0.0
    while true
        # first of the competing exponential clocks
        τ, ii = Inf, 0
        for j in 1:N
            if status[j] == 0          # from susceptible to infected: infectious pressure on j
                β = 0.0
                for i in 1:N
                    if status[i] == 1
                        β += C[i, j]
                    elseif status[i] == 2
                        β += γ*C[i, j]
                    end
                end
                τ_new = -log(rand(rng))/β
            elseif status[j] == 1      # from infected to notified
                τ_new = -log(rand(rng))/δ
            elseif status[j] == 2      # from notified to removed
                τ_new = -log(rand(rng))/δ2
            else
                continue
            end
            if τ_new < τ
                τ, ii = τ_new, j
            end
        end
        t += τ
        t > T && break
        status[ii] += 1
        if status[ii] == 1
            τI[ii] = t
        elseif status[ii] == 2
            τN[ii] = t
        else
            τR[ii] = t
        end
    end
    (; τI, τN, τR)
end

"""
    SINRData(τN, τR, index_case)

Observations at time `T`: notification times `τN` and removal times `τR` (`Inf` for the events
which did not occur before `T`) and the index case, whose infection time 0 is known.
"""
struct SINRData
    τN::Vector{Float64}
    τR::Vector{Float64}
    index_case::Int
end

"""
    status_at_T(sim, T)

Status `:S`, `:I`, `:N` or `:R` of each individual at the observation time, from the output
of [`forward_simulation`](@ref).
"""
function status_at_T(sim, T)
    map(sim.τI, sim.τN, sim.τR) do τi, τn, τr
        τr < T ? :R : τn < T ? :N : τi < T ? :I : :S
    end
end

"""
    infection_rate(model, data, x, i, j)

Rate `β_{i,j}(x)` at which `i` infects `j` at the infection time `x[j]` of `j`.
"""
function infection_rate(model::SINR, data::SINRData, x, i, j)
    i == j && return 0.0
    if x[i] < x[j] <= data.τN[i]
        return model.C[i, j]
    elseif data.τN[i] < x[j] <= data.τR[i]
        return model.γ*model.C[i, j]
    else
        return 0.0
    end
end

"""
    logdensity(model, data, x)

Logarithm of the unnormalised density of the latent vector `x`, `x[i] = τᵢ ∧ T` (infection
time of `i`, or `T` if `i` is not infected before `T`), given the observations, with
respect to the reference measure `∏_{i notified} dxᵢ ∏_{i not notified} (dxᵢ + δ_T(dxᵢ))`.
This is equation (3.1) of the paper with the factors (3.2)-(3.3):

* `i` notified: `βᵢ(x) exp(-Bᵢ(x)) f(τᵢ* - xᵢ)` for `0 ≤ xᵢ ≤ τᵢ*`,
* `i` not notified: `βᵢ(x) exp(-Bᵢ(x)) (1 - F(T - xᵢ))` for `0 ≤ xᵢ < T` and `exp(-Bᵢ(x))` for `xᵢ = T`,

where `βᵢ(x) = Σ_k β_{k,i}(x)` is the infectious pressure on `i` at time `xᵢ`, `Bᵢ(x)` its
integral over `[0, xᵢ]`, and `f`, `F` are the density and the distribution function of the
exponential distribution with rate `δ`. The index case is fixed, `x[index_case] == 0`.
"""
function logdensity(model::SINR, data::SINRData, x)
    C, γ, δ, T = model.C, model.γ, model.δ, model.T
    N = nindividuals(model)
    x[data.index_case] == 0 || return -Inf
    lp = 0.0
    for i in 1:N
        i == data.index_case && continue
        notified = data.τN[i] < T
        upper = notified ? data.τN[i] : T
        0 <= x[i] <= upper || return -Inf
        # integrated infectious pressure on i up to time x[i]
        B = 0.0
        for k in 1:N
            k == i && continue
            B += C[k, i]*((min(data.τN[k], x[i]) - min(x[k], x[i])) + γ*(min(data.τR[k], x[i]) - min(data.τN[k], x[i])))
        end
        if !notified && x[i] == T      # not infected before T
            lp -= B
        else
            β = 0.0
            for k in 1:N
                β += infection_rate(model, data, x, k, i)
            end
            β > 0 || return -Inf
            lp += log(β) - B - δ*((notified ? data.τN[i] : T) - x[i])
        end
    end
    lp
end
