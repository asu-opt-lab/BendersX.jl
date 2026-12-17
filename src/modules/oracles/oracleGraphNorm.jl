"""
    GraphNormOracle(master, typical; normalization, param = DcglpParam(verbose = false))

Separate a convex recourse epigraph using one persistent graph-distance LP.
The master must fix total linking mass, with linking variables bounded by
`[0, 1]`. Pass a [`GraphNormalization`](@ref) and a typical oracle that
generates supporting cuts for the target epigraph. The LP retains those cuts
across calls. When it finds a normalized cut, it also returns the most
violated supporting cut from the final typical-oracle evaluation at the
query, if one exists. If the separation loop stops before finding a
normalized cut, the oracle returns the typical cuts at the query.
"""
struct GraphNormOracle{T <: AbstractOracle} <: AbstractOracle
    typical::T
    normalization::GraphNormalization
    param::DcglpParam
    dcglp::Model
    contact_x::Vector{VariableRef}
    contact_t::Vector{VariableRef}
    auxiliary_indices::Vector{Int}
end

function GraphNormOracle(
    master::AbstractMaster,
    typical::AbstractOracle;
    normalization::GraphNormalization,
    param::DcglpParam = DcglpParam(verbose = false),
)
    is_typical_oracle(typical) || throw(ArgumentError("GraphNormOracle requires a typical oracle"))
    linking = linking_variables(master)
    n_t = length(auxiliary_variables(master))
    n_t > 0 || throw(ArgumentError("GraphNormOracle requires auxiliary variables"))
    global_dimension = typical isa SeparableOracle ?
        typical.dim_global_auxiliary : auxiliary_dimension(typical)
    global_dimension == n_t || throw(DimensionMismatch(
        "GraphNormOracle: typical oracle expects $global_dimension auxiliary coordinates, master has $n_t",
    ))
    indices = typical isa SeparableOracle ? vcat(typical.auxiliary_indices...) : collect(1:n_t)

    dcglp = Model(param.optimizer)
    @variable(dcglp, 0 <= contact_x[eachindex(linking)] <= 1)
    @variable(dcglp, contact_t[1:n_t])
    @variable(dcglp, sx[eachindex(linking)])
    @variable(dcglp, st[1:n_t])
    @variable(dcglp, tau)
    @objective(dcglp, Min, tau)
    @constraint(dcglp, conx, contact_x .- sx .== 0)
    @constraint(dcglp, cont, contact_t .- st .== 0)
    transfer_scaled_linear_rows_and_bounds_with_types!(master_model(master), linking, dcglp, contact_x, 1.0)
    add_graph_normalization_constraints!(normalization, dcglp, tau, sx, st)
    return GraphNormOracle(typical, normalization, param, dcglp, contact_x, contact_t, indices)
end

auxiliary_dimension(oracle::GraphNormOracle) = length(oracle.auxiliary_indices)

function generate_cuts(
    oracle::GraphNormOracle,
    x_value::Vector{Float64},
    t_value::Vector{Float64};
    tol_normalize = 1.0,
    time_limit = 3600.0,
)
    length(x_value) == length(oracle.contact_x) || throw(DimensionMismatch("GraphNormOracle linking dimension mismatch"))
    length(t_value) == length(oracle.contact_t) || throw(DimensionMismatch("GraphNormOracle auxiliary dimension mismatch"))

    start = time()
    param = oracle.param
    time_limit = min(Float64(time_limit), param.time_limit)
    dcglp = oracle.dcglp
    update_dcglp_for_candidate!(oracle.normalization, dcglp, x_value, t_value)
    best_cut = nothing
    upper_bound = Inf
    previous_depth = 0.0
    stalled = 0
    zero_tol = 1.0e-9
    for iteration in 1:param.iter_limit
        remaining = get_sec_remaining(start, time_limit)
        remaining > 0 || break
        set_time_limit_sec(dcglp, remaining)
        optimize!(dcglp)
        is_solved_and_feasible(dcglp; allow_local = false, dual = true) || break

        depth = objective_value(dcglp)
        if depth > zero_tol
            gamma_x = dual.(dcglp[:conx])
            gamma_t = dual.(dcglp[:cont])
            intercept = depth - dot(gamma_x, x_value) - dot(gamma_t, t_value)
            scale = disjunctive_cut_normalization_value(oracle.normalization, dcglp, gamma_x, gamma_t)
            best_cut = Hyperplane(gamma_x ./ scale, gamma_t ./ scale, intercept / scale)
        end
        contact_t = value.(oracle.contact_t)
        remaining = get_sec_remaining(start, time_limit)
        remaining > 0 || break
        contact_x = clamp.(value.(oracle.contact_x), 0.0, 1.0)
        feasible, cuts, contact_recourse = try
            generate_cuts(oracle.typical, contact_x, contact_t; tol_normalize, time_limit = remaining)
        catch err
            err isa TimeLimitException || rethrow()
            break
        end
        if feasible && depth < zero_tol
            return true, [Hyperplane(length(x_value), length(t_value))], t_value[oracle.auxiliary_indices]
        end
        feasible && break

        repaired = copy(contact_t)
        indices = oracle.auxiliary_indices
        repaired[indices] = max.(repaired[indices], contact_recourse)
        correction = sum(abs, repaired .- t_value) - sum(abs, contact_t .- t_value)
        upper_bound = min(upper_bound, depth + correction / oracle.normalization.kappa)
        gap = if isapprox(upper_bound, depth; atol = zero_tol)
            0.0
        elseif isfinite(upper_bound) && abs(upper_bound) > zero_tol
            max(0.0, (upper_bound - depth) / abs(upper_bound))
        else
            Inf
        end
        iteration == 1 && (previous_depth = depth)
        improvement = abs(depth - previous_depth)
        abs(previous_depth) >= zero_tol && (improvement /= abs(previous_depth))
        stalled = improvement < 1.0e-4 ? stalled + 1 : 0
        previous_depth = depth
        if param.verbose
            @printf("   Iter: %4d | LB: %8.4f | UB: %8.4f | Gap: %6.2f%%\n",
                iteration, depth, upper_bound, 100 * gap)
        end
        if isempty(cuts) || gap <= param.gap_tolerance || stalled >= param.halt_limit || iteration == param.iter_limit
            break
        end
        add_constraints(dcglp, :con_benders,
            hyperplanes_to_expression(dcglp, cuts, oracle.contact_x, oracle.contact_t))
    end
    query = generate_cuts(oracle.typical, x_value, t_value;
        tol_normalize, time_limit = get_sec_remaining(start, time_limit))
    isnothing(best_cut) && return query
    _, query_cuts, recourse = query
    cuts = [best_cut]
    append_most_violated_cut!(cuts, query_cuts, x_value, t_value, zero_tol)
    return false, cuts, recourse
end
