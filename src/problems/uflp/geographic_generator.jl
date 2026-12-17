"""
    generate_geographic_uflp(n_facilities, n_customers, cardinality; kwargs...)

Generate a reproducible cardinality-constrained UFLP instance with facility
and customer locations sampled uniformly from the unit square. Assignment
costs are Euclidean distances, and the returned facility graph is complete
with Euclidean edge lengths, ready for [`GraphNormalization`](@ref).

Returns a named tuple with `data::UFLPData`, `facility_locations`,
`customer_locations`, `cardinality`, and `graph` fields. Use
`update_geographic_uflp_master_model!` as the customerwise master builder.

```julia
instance = generate_geographic_uflp(20, 40, 5; seed=7)
master = Master(instance; model=update_geographic_uflp_master_model!)
normalization = GraphNormalization(instance.graph)
oracle = UFLKnapsackOracle(instance.data)
```

Keyword arguments: `seed=1`, `demand_range=(1.0, 10.0)`, and
`fixed_cost_range=(0.1, 1.0)`.
"""
function generate_geographic_uflp(
    n_facilities::Integer,
    n_customers::Integer,
    cardinality::Integer;
    seed::Integer = 1,
    demand_range::Tuple{<:Real,<:Real} = (1.0, 10.0),
    fixed_cost_range::Tuple{<:Real,<:Real} = (0.1, 1.0),
)
    n_facilities > 1 || throw(ArgumentError("n_facilities must be at least 2"))
    n_customers > 0 || throw(ArgumentError("n_customers must be positive"))
    1 <= cardinality <= n_facilities ||
        throw(ArgumentError("cardinality must be between 1 and n_facilities"))
    _check_generator_range("demand_range", demand_range; positive = true)
    _check_generator_range("fixed_cost_range", fixed_cost_range; positive = false)

    rng = Random.MersenneTwister(seed)
    facilities = rand(rng, 2, n_facilities)
    customers = rand(rng, 2, n_customers)
    demands = Float64(demand_range[1]) .+
              rand(rng, n_customers) .* (demand_range[2] - demand_range[1])
    fixed_costs = Float64(fixed_cost_range[1]) .+
                  rand(rng, n_facilities) .* (fixed_cost_range[2] - fixed_cost_range[1])

    costs = Matrix{Float64}(undef, n_facilities, n_customers)
    for i in 1:n_facilities, j in 1:n_customers
        costs[i, j] = hypot(
            facilities[1, i] - customers[1, j],
            facilities[2, i] - customers[2, j],
        )
    end
    graph = Tuple{Int,Int,Float64}[]
    for i in 1:n_facilities-1, j in i+1:n_facilities
        distance = hypot(
            facilities[1, i] - facilities[1, j],
            facilities[2, i] - facilities[2, j],
        )
        # Continuous random coordinates make coincidence essentially impossible;
        # retain a strictly positive edge length even in that limiting case.
        push!(graph, (i, j, max(distance, eps(Float64))))
    end

    return (
        data = UFLPData(n_facilities, n_customers, demands, fixed_costs, costs),
        facility_locations = facilities,
        customer_locations = customers,
        cardinality = Int(cardinality),
        graph = graph,
    )
end

function _check_generator_range(name, range; positive)
    lower, upper = Float64.(range)
    isfinite(lower) && isfinite(upper) && lower <= upper ||
        throw(ArgumentError("$name must have finite ordered endpoints"))
    (!positive || lower > 0) || throw(ArgumentError("$name must be strictly positive"))
    return nothing
end

"""
    update_geographic_uflp_aggregate_master_model!(model, instance)

Build the UFLP master with exactly `instance.cardinality` facilities open.
The returned variables use one aggregate recourse approximation and work
with `update_geographic_uflp_sub_model!`.
"""
function update_geographic_uflp_aggregate_master_model!(model::Model, instance)
    data = instance.data
    @variable(model, x[1:data.n_facilities], Bin)
    @variable(model, t >= 0)
    @constraint(model, sum(x) == instance.cardinality)
    @objective(model, Min, data.fixed_costs' * x + t)
    return (x = x,), t
end

"""
    update_geographic_uflp_master_model!(model, instance)

Build a fixed-cardinality geographic UFLP master with one recourse variable
per customer, compatible with [`UFLKnapsackOracle`](@ref).
"""
function update_geographic_uflp_master_model!(model::Model, instance)
    data = instance.data
    @variable(model, x[1:data.n_facilities], Bin)
    @variable(model, t[1:data.n_customers] >= 0)
    @constraint(model, sum(x) == instance.cardinality)
    @objective(model, Min, data.fixed_costs' * x + sum(t))
    return (x = x,), t
end

"""
    update_geographic_uflp_sub_model!(model, instance, subproblem_idx; x)

Build the assignment recourse problem over all customers for a geographic
UFLP instance. `subproblem_idx` is unused. The facility cardinality equation
is included alongside the assignment and facility availability constraints.
"""
function update_geographic_uflp_sub_model!(
    model::Model,
    instance,
    ::Int;
    x,
)
    data = instance.data
    I, J = data.n_facilities, data.n_customers
    @variable(model, y[1:I, 1:J] >= 0)
    @objective(
        model,
        Min,
        sum(data.costs[i, j] * data.demands[j] * y[i, j] for i in 1:I, j in 1:J),
    )
    @constraint(model, sum(x) == instance.cardinality)
    @constraint(model, demand[j in 1:J], sum(y[:, j]) == 1)
    @constraint(model, facility_open[i in 1:I, j in 1:J], y[i, j] <= x[i])
    return nothing
end

"""
    GeographicUFLPDualOracle(instance; normalization=:fixed, aggregate_original_candidate_cut=false, param=BasicOracleParam(), optimizer=DEFAULT_OPTIMIZER)

Typical Benders oracle using the extended validity representation of the
all-customer geographic UFLP recourse epigraph. With `normalization=:fixed`,
it fixes the epigraph coefficient to `-1`, giving the usual dual-based
classical Benders cut. Passing a [`GraphNormalization`](@ref) imposes its
facility-slope and epigraph-coefficient bounds in the cut-generating LP.
The graph normalization bounds each epigraph scale symmetrically by
`[-1 / kappa, 1 / kappa]`. Epigraph validity separately requires a
nonnegative scale because the cut coefficient on recourse is its negative.
The oracle uses one auxiliary variable per customer, matching
[`UFLKnapsackOracle`](@ref).
Membership is checked customerwise, consistent with the master epigraph vector.
With graph normalization, `aggregate_original_candidate_cut=true` also
returns the average of the Benders cuts violated at the original candidate.
The additional cut uses the dual solution of the existing recourse LP.

At a common candidate, the fixed-normalization oracle's recourse objective
matches both the all-customer [`ClassicalOracle`](@ref) and the sum of the
customer values returned by [`UFLKnapsackOracle`](@ref). With graph
normalization, its optimal cut violation is the normalized separation depth;
for a cardinality-feasible query it matches the depth from a `SplitOracle`
using `GraphNormalization`, `TrivialSplit`, and
`UFLKnapsackOracle(slim=false)`. The SplitOracle's copied cardinality row is
redundant when the query has the required cardinality, since graph flows
preserve total facility mass. Copied facility bounds are redundant with the
DCGLP's built-in scaled bounds.
"""
mutable struct GeographicUFLPDualOracle <: AbstractTypicalOracle
    model::Model
    demand_dual::Vector{VariableRef}
    facility_dual::Matrix{VariableRef}
    epigraph_scale::Vector{VariableRef}
    normalization::Union{Symbol,GraphNormalization}
    aggregate_original_candidate_cut::Bool
    recourse_model::Model
    recourse_demand_dual::Vector{VariableRef}
    recourse_facility_dual::Matrix{VariableRef}
    param::BasicOracleParam

    function GeographicUFLPDualOracle(
        instance;
        normalization = :fixed,
        aggregate_original_candidate_cut::Bool = false,
        param::BasicOracleParam = BasicOracleParam(),
        optimizer = DEFAULT_OPTIMIZER,
    )
        data = instance.data
        I, J = data.n_facilities, data.n_customers
        if aggregate_original_candidate_cut && !(normalization isa GraphNormalization)
            throw(ArgumentError("aggregate_original_candidate_cut requires GraphNormalization"))
        end
        model = Model()
        set_optimizer_checked!(model, optimizer, "GeographicUFLPDualOracle")
        @variable(model, demand_dual[1:J])
        @variable(model, facility_dual[1:I, 1:J] <= 0)
        @variable(model, epigraph_scale[1:J])
        @objective(model, Max, sum(demand_dual))
        @constraint(
            model,
            dual_feasibility[i in 1:I, j in 1:J],
            demand_dual[j] + facility_dual[i, j] <=
                epigraph_scale[j] * data.costs[i, j] * data.demands[j],
        )
        if normalization === :fixed
            @constraint(model, epigraph_scale .== 1.0)
        elseif normalization isa GraphNormalization
            check_graph_connectivity(normalization.edges, I)
            for (i, j, distance) in normalization.edges
                @constraint(
                    model,
                    sum(facility_dual[i, k] for k in 1:J) -
                    sum(facility_dual[j, k] for k in 1:J) <= distance,
                )
                @constraint(
                    model,
                    sum(facility_dual[j, k] for k in 1:J) -
                    sum(facility_dual[i, k] for k in 1:J) <= distance,
                )
            end
            scale_limit = inv(normalization.kappa)
            set_lower_bound.(epigraph_scale, -scale_limit)
            set_upper_bound.(epigraph_scale, scale_limit)
            @constraint(model, epigraph_validity, epigraph_scale .>= 0)
        else
            throw(ArgumentError("normalization must be :fixed or a GraphNormalization"))
        end

        recourse_model = Model()
    set_optimizer_checked!(
        recourse_model,
        optimizer,
        "GeographicUFLPDualOracle recourse model",
    )
        @variable(recourse_model, recourse_demand_dual[1:J])
        @variable(recourse_model, recourse_facility_dual[1:I, 1:J] <= 0)
        @objective(recourse_model, Max, sum(recourse_demand_dual))
        @constraint(
            recourse_model,
            recourse_dual_feasibility[i in 1:I, j in 1:J],
            recourse_demand_dual[j] + recourse_facility_dual[i, j] <=
                data.costs[i, j] * data.demands[j],
        )
        return new(
            model,
            collect(demand_dual),
            Matrix(facility_dual),
            collect(epigraph_scale),
            normalization,
            aggregate_original_candidate_cut,
            recourse_model,
            collect(recourse_demand_dual),
            Matrix(recourse_facility_dual),
            param,
        )
    end
end

auxiliary_dimension(oracle::GeographicUFLPDualOracle) = length(oracle.epigraph_scale)

function generate_cuts(
    oracle::GeographicUFLPDualOracle,
    x_value::Vector{Float64},
    t_value::Vector{Float64};
    tol_normalize = 1.0,
    time_limit = 3600.0,
)
    length(x_value) == size(oracle.facility_dual, 1) ||
        throw(DimensionMismatch("GeographicUFLPDualOracle: linking dimension mismatch"))
    length(t_value) == auxiliary_dimension(oracle) ||
        throw(DimensionMismatch("GeographicUFLPDualOracle auxiliary dimension mismatch"))

    set_time_limit_sec(oracle.model, time_limit)
    set_time_limit_sec(oracle.recourse_model, time_limit)
    for i in eachindex(x_value), j in eachindex(oracle.demand_dual)
        set_objective_coefficient(oracle.model, oracle.facility_dual[i, j], x_value[i])
        set_objective_coefficient(
            oracle.recourse_model,
            oracle.recourse_facility_dual[i, j],
            x_value[i],
        )
    end
    for k in eachindex(t_value)
        set_objective_coefficient(oracle.model, oracle.epigraph_scale[k], -t_value[k])
    end
    optimize!(oracle.model)
    optimize!(oracle.recourse_model)

    status = termination_status(oracle.model)
    status == MOI.TIME_LIMIT &&
        throw(TimeLimitException("GeographicUFLPDualOracle: time limit reached"))
    status == MOI.OPTIMAL || throw(UnexpectedModelStatusException(
        "GeographicUFLPDualOracle: unexpected termination status $status",
    ))
    recourse_status = termination_status(oracle.recourse_model)
    recourse_status == MOI.TIME_LIMIT &&
        throw(TimeLimitException("GeographicUFLPDualOracle: recourse time limit reached"))
    recourse_status == MOI.OPTIMAL || throw(UnexpectedModelStatusException(
        "GeographicUFLPDualOracle: unexpected recourse status $recourse_status",
    ))

    slope = vec(sum(value.(oracle.facility_dual); dims = 2))
    intercept = sum(value.(oracle.demand_dual))
    eta = value.(oracle.epigraph_scale)
    cut = Hyperplane(slope, .-eta, Float64(intercept))
    recourse_demand = value.(oracle.recourse_demand_dual)
    recourse_facility = value.(oracle.recourse_facility_dual)
    recourse_values = [
        recourse_demand[j] + sum(recourse_facility[i, j] * x_value[i] for i in eachindex(x_value))
        for j in eachindex(recourse_demand)
    ]
    is_in_L = all(
        recourse_values[j] <= t_value[j] * (1 + oracle.param.rtol) +
        oracle.param.atol / tol_normalize
        for j in eachindex(recourse_values)
    )
    cuts = [cut]
    if oracle.aggregate_original_candidate_cut && !is_in_L
        violated = findall(j -> recourse_values[j] - t_value[j] > oracle.param.zero_tol, eachindex(t_value))
        if !isempty(violated)
            count = length(violated)
            weights = zeros(length(t_value))
            weights[violated] .= -1 / count
            aggregate_slope = vec(sum(recourse_facility[:, violated]; dims = 2)) ./ count
            aggregate_intercept = sum(recourse_demand[violated]) / count
            push!(cuts, Hyperplane(aggregate_slope, weights, aggregate_intercept))
        end
    end
    return is_in_L, cuts, recourse_values
end
