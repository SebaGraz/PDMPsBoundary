# Event-driven engine for PDMPs made of many local "clocks".
#
# Ported from the `epidemiology` branch of ZigZagBoomerang.jl
# (`src/engine.jl`, `src/switch.jl`, `src/wranglers.jl`; M. Schauer and S. Grazzi).
# The generated functions and the `FunctionWrangler` of the original are replaced
# by plain recursion over tuples of functions; the logic is unchanged.

"""
    Schedule(action!, next_action, state, T, args)

Description of a PDMP as a collection of *rules*. Rule number `k` consists of

* `next_action[k](j, i, t′, u, args...) -> (e, τ)`: the time `τ` at which the
  rule would next fire for clock `j` (`Inf` if never). It is called at time `t′`
  after an event of clock `i` which might have invalidated the previously computed
  time. If `e > 0`, action number `e` is triggered instead of number `k`.
* `action![k](i, t′, u, args...) -> (done, affected)`: what happens when the rule
  fires for clock `i` at time `t′`. `done` tells whether the state changed
  (`false` for instance for a rejected proposal in a thinning scheme) and `affected` is
  the collection of clocks whose next event time has to be recomputed.

`state` is the initial state, `T` the time horizon, and `args` are passed on to
all rules. By convention the first rule is a `reset!`: all clocks start with a
reset at time 0, which computes their first event times.
"""
struct Schedule{T1,T2,T3,T4,T5}
    action!::T1
    next_action::T2
    state::T3
    T::T4
    args::T5
end

# call the `e`th function of the tuple `actions`
@inline apply_action(::Tuple{}, e, n, args::Vararg{Any,N}) where {N} = throw(BoundsError())
@inline function apply_action(actions::Tuple, e, n, args::Vararg{Any,N}) where {N}
    if e == n
        return first(actions)(args...)
    else
        return apply_action(Base.tail(actions), e, n + 1, args...)
    end
end

# find the rule which fires first: returns its time and the action to trigger
@inline first_action(::Tuple{}, tmin, e, n, args::Vararg{Any,N}) where {N} = tmin, e
@inline function first_action(rules::Tuple, tmin, e, n, args::Vararg{Any,N}) where {N}
    k, t = first(rules)(args...)
    if t <= tmin
        tmin, e = t, (k > 0 ? k : n)
    end
    return first_action(Base.tail(rules), tmin, e, n + 1, args...)
end

"""
    handle!(u, action!, next_action, action, Q, args...) -> (t′, i, e, num)

Advance the process to its next event: repeatedly take the clock `i` which
fires first (at time `t′`), perform its action `e` and reschedule the affected clocks,
until an action reports that the state changed. `num` counts the actions
performed (`num - 1` of them left the state unchanged).
"""
function handle!(u, action!, next_action, action, Q, args::Vararg{Any,N}) where {N}
    done = false
    num = 0
    i, t′ = peek(Q)
    e = action[i]
    while !done
        num += 1
        i, t′ = peek(Q)
        e = action[i]
        done, affected = apply_action(action!, e, 1, i, t′, u, args...)
        for j in affected
            τ, ej = first_action(next_action, Inf, 0, 1, j, i, t′, u, args...)
            Q[j] = τ
            action[j] = ej
        end
    end
    return t′, i, e, num
end

"""
    simulate(h::Schedule; nclocks = length(h.state)) -> events, u

Simulate the PDMP described by `h` up to time `h.T`. Returns the vector of
events `(t, i, x_i, θ_i, e)` (at time `t` coordinate `i` has position `x_i` and
its velocity changed to `θ_i` because of action `e`) and the final internal state `u`
(coordinates are not synchronised: `u.x[i]` is the position at time `u.t[i]`).
"""
function simulate(h::Schedule; nclocks = length(h.state))
    u = deepcopy(h.state)
    action = ones(Int, nclocks)       # first a `reset!` for every clock ...
    Q = SPriorityQueue(zeros(nclocks)) # ... at time 0
    events = Tuple{Float64,Int,Float64,Float64,Int}[]
    total = 0
    while true
        t′, i, e, num = handle!(u, h.action!, h.next_action, action, Q, h.args...)
        t′ > h.T && break
        total += num
        push!(events, (t′, i, u.x[i], u.θ[i], e))
    end
    return events, u, total
end
