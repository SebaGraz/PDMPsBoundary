# Priority queue with integer keys `1:n` and fast updates of the priorities.
#
# Ported from ZigZagBoomerang.jl (`src/priorityqueue.jl`), which adapted it from
# the MIT licensed JuliaCollections/DataStructures.jl (`index` is a `Vector{Int}`).
# The binary-heap index helpers are inlined so that the queue has no dependencies.

heapleft(i::Integer) = 2i
heapright(i::Integer) = 2i + 1
heapparent(i::Integer) = div(i, 2)

"""
    SPriorityQueue(τ)

Binary heap with keys `1:length(τ)` and priorities `τ` (smallest first).
`peek(Q)` returns the pair `key => priority` with the smallest priority and
`Q[key] = priority` changes the priority of `key`.
"""
struct SPriorityQueue{V}
    xs::Vector{Pair{Int,V}}   # binary heap of (key => priority) pairs
    index::Vector{Int}        # index[key]: position of `key` in `xs`
end

function SPriorityQueue(τ::AbstractVector{V}) where {V}
    Q = SPriorityQueue{V}(Pair{Int,V}[], Int[])
    for i in eachindex(τ)
        enqueue!(Q, i => τ[i])
    end
    Q
end

Base.length(pq::SPriorityQueue) = length(pq.xs)
Base.isempty(pq::SPriorityQueue) = isempty(pq.xs)
Base.peek(pq::SPriorityQueue) = pq.xs[1]
Base.getindex(pq::SPriorityQueue, key) = pq.xs[pq.index[key]].second

function percolate_down!(pq::SPriorityQueue, i::Integer)
    x = pq.xs[i]
    L = length(pq)
    @inbounds while (l = heapleft(i)) <= L
        r = heapright(i)
        j = r > L || isless(pq.xs[l].second, pq.xs[r].second) ? l : r
        if isless(pq.xs[j].second, x.second)
            pq.index[pq.xs[j].first] = i
            pq.xs[i] = pq.xs[j]
            i = j
        else
            break
        end
    end
    pq.index[x.first] = i
    pq.xs[i] = x
end

function percolate_up!(pq::SPriorityQueue, i::Integer)
    x = pq.xs[i]
    @inbounds while i > 1
        j = heapparent(i)
        if isless(x.second, pq.xs[j].second)
            pq.index[pq.xs[j].first] = i
            pq.xs[i] = pq.xs[j]
            i = j
        else
            break
        end
    end
    pq.index[x.first] = i
    pq.xs[i] = x
end

# Change the priority of an existing key.
function Base.setindex!(pq::SPriorityQueue{V}, value, key) where {V}
    i = pq.index[key]
    oldvalue = pq.xs[i].second
    pq.xs[i] = Pair{Int,V}(key, value)
    if isless(oldvalue, value)
        percolate_down!(pq, i)
    else
        percolate_up!(pq, i)
    end
    return value
end

function enqueue!(pq::SPriorityQueue{V}, pair::Pair{Int,V}) where {V}
    key = pair.first
    if length(pq) + 1 != key
        throw(ArgumentError("Elements must be enqueued in order"))
    end
    push!(pq.xs, pair)
    push!(pq.index, length(pq))
    percolate_up!(pq, length(pq))
    return pq
end
