"""
    GraphNormalization(edges; kappa = 1.0)

Normalize a cut `a_x' * x + a_t' * t <= b` using a connected undirected graph on the
master's linking variables. Each edge is an `(i, j, length)` tuple with a positive
finite length. Indices follow [`linking_variables`](@ref). Edge orientation is arbitrary.

The geometric separation LP charges `length` per unit of mass sent along an
edge in either direction and `1 / kappa` per unit of upward displacement in
each auxiliary coordinate. The contact point has the same total linking mass
as the query. The corresponding cut satisfies
`abs(a_x[i] - a_x[j]) <= length` and `-1 / kappa <= a_t[j] <= 0` for an epigraph.

Use with a master that fixes the sum of its linking variables and a target
that is an epigraph in its auxiliary variables. For convex epigraph separation,
use [`TrivialSplit`](@ref) with [`SplitOracle`](@ref).
"""
struct GraphNormalization <: AbstractNormalization
    edges::Vector{Tuple{Int,Int,Float64}}
    kappa::Float64

    function GraphNormalization(edges; kappa::Real = 1.0)
        weight = Float64(kappa)
        isfinite(weight) && weight > 0 && isfinite(inv(weight)) ||
            throw(ArgumentError("kappa must be finite and positive with a finite reciprocal"))
        graph = Tuple{Int,Int,Float64}[edge for edge in edges]
        isempty(graph) && throw(ArgumentError("the graph must contain at least one edge"))
        for (i, j, distance) in graph
            i > 0 && j > 0 && i != j ||
                throw(ArgumentError("edge endpoints must be distinct positive indices"))
            isfinite(distance) && distance > 0 ||
                throw(ArgumentError("edge lengths must be finite and positive"))
        end
        return new(graph, weight)
    end
end

function build_dcglp(
    master::AbstractMaster, normalization::GraphNormalization, param::SplitOracleParam;
    dim_t::Int,
)
    # Geographic assignment costs are nonnegative in every branch.
    dcglp, tau, sx, st = build_dcglp_base(master, param; dim_t, auxiliary_lower_bounds = zeros(dim_t))
    if param.split_index_selection_rule isa TrivialSplit && !param.add_linking_lower_bounds
        # The active G-Oracle contact must have nonnegative facility mass.
        @constraint(dcglp, condelta, dcglp[:omega_x][2, :] .>= 0)
    end
    add_normalization_constraint!(normalization, master, dcglp, tau, sx, st)
    return dcglp
end

continue_zero_depth_refinement(::GraphNormalization, ::SplitIndexSelectionRule) = true
continue_zero_depth_refinement(::GraphNormalization, ::TrivialSplit) = false

function check_graph_connectivity(edges, n)
    neighbors = [Int[] for _ in 1:n]
    for (i, j, _) in edges
        max(i, j) <= n || throw(ArgumentError("graph endpoint exceeds the linking dimension"))
        push!(neighbors[i], j)
        push!(neighbors[j], i)
    end
    visited = falses(n)
    pending = [1]
    visited[1] = true
    while !isempty(pending)
        for j in neighbors[pop!(pending)]
            visited[j] && continue
            visited[j] = true
            push!(pending, j)
        end
    end
    all(visited) || throw(ArgumentError("the graph must connect all linking variables"))
    return nothing
end

function add_normalization_constraint!(
    normalization::GraphNormalization,
    ::AbstractMaster,
    dcglp::Model,
    tau::VariableRef,
    sx::AbstractVector{VariableRef},
    st::AbstractVector{VariableRef},
)
    return add_graph_normalization_constraints!(normalization, dcglp, tau, sx, st)
end

function add_graph_normalization_constraints!(normalization, dcglp, tau, sx, st)
    edges = normalization.edges
    check_graph_connectivity(edges, length(sx))
    @variable(dcglp, forward[eachindex(edges)] >= 0)
    @variable(dcglp, backward[eachindex(edges)] >= 0)
    flow = [AffExpr(0.0) for _ in sx]
    for (e, (i, j, _)) in enumerate(edges)
        add_to_expression!(flow[i], 1.0, forward[e])
        add_to_expression!(flow[i], -1.0, backward[e])
        add_to_expression!(flow[j], -1.0, forward[e])
        add_to_expression!(flow[j], 1.0, backward[e])
    end
    # The base linking equations use contact minus displacement = query.
    @constraint(dcglp, sx .== -flow)
    @constraint(dcglp, st .>= 0)
    @constraint(dcglp, tau >=
        sum(edges[e][3] * (forward[e] + backward[e]) for e in eachindex(edges)) +
        sum(st) / normalization.kappa)
    return nothing
end

function update_dcglp_for_candidate!(
    ::GraphNormalization, dcglp::Model, x_value::Vector{Float64}, t_value::Vector{Float64},
)
    set_normalized_rhs.(dcglp[:conx], x_value)
    set_normalized_rhs.(dcglp[:cont], t_value)
    return nothing
end

function update_dcglp_upper_bound_and_gap!(
    normalization::GraphNormalization,
    state::DcglpState,
    log::DcglpLog,
    ::Vector{Float64},
)
    # Keep the transport plan and raise each branch to satisfy its recourse estimates.
    update_upper_bound_and_gap!(state, log, (t1, t2) -> begin
        current_t1, current_t2 = state.values[:ω_t]
        correction = sum(max.(t1 .- current_t1, 0.0)) + sum(max.(t2 .- current_t2, 0.0))
        return state.LB + correction / normalization.kappa
    end)
    return nothing
end

function disjunctive_cut_normalization_value(
    normalization::GraphNormalization,
    ::Model,
    gamma_x::Vector{Float64},
    gamma_t::Vector{Float64},
)
    slope = maximum(abs(gamma_x[i] - gamma_x[j]) / distance
        for (i, j, distance) in normalization.edges)
    return max(1.0, slope, normalization.kappa * maximum(abs, gamma_t))
end
