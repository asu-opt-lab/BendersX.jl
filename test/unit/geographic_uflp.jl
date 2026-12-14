using Test
using BendersX
using HiGHS
using JuMP
import MathOptInterface as MOI

function geographic_uflp_test_optimizer()
    return optimizer_with_attributes(HiGHS.Optimizer, MOI.Silent() => true)
end

function solve_geographic_uflp_extensive(instance)
    data = instance.data
    model = Model(geographic_uflp_test_optimizer())
    I, J = data.n_facilities, data.n_customers
    @variable(model, x[1:I], Bin)
    @variable(model, y[1:I, 1:J] >= 0)
    @constraint(model, sum(x) == instance.cardinality)
    @constraint(model, [j in 1:J], sum(y[:, j]) == 1)
    @constraint(model, [i in 1:I, j in 1:J], y[i, j] <= x[i])
    @objective(
        model,
        Min,
        data.fixed_costs' * x +
        sum(data.costs[i, j] * data.demands[j] * y[i, j] for i in 1:I, j in 1:J),
    )
    optimize!(model)
    @test termination_status(model) == MOI.OPTIMAL
    return objective_value(model)
end

function geographic_uflp_split_master_without_copied_rows!(model, instance)
    data = instance.data
    @variable(model, x[1:data.n_facilities], Bin)
    @variable(model, t[1:data.n_customers] >= 0)
    @objective(model, Min, data.fixed_costs' * x + sum(t))
    return (x = x,), t
end

@testset "Geographic cardinality-constrained UFLP" begin
    instance = generate_geographic_uflp(6, 12, 2; seed = 17)
    mip_objective = solve_geographic_uflp_extensive(instance)

    # Aggregate slack must not hide an individual customer violation, even
    # when the returned customer cuts are aggregated in slim mode.
    membership_data = UFLPData(2, 2, ones(2), zeros(2), [1.0 10.0; 2.0 20.0])
    for slim in (false, true)
        membership_oracle = UFLKnapsackOracle(
            membership_data;
            param = UFLKnapsackOracleParam(slim = slim),
        )
        is_in_L, _, _ = BendersX.generate_cuts(membership_oracle, [1.0, 0.0], [2.0, 9.5])
        @test !is_in_L # sum(t) exceeds total recourse, but customer 2 violates its epigraph.
    end

    master = Master(
        instance;
        model = update_geographic_uflp_aggregate_master_model!,
        optimizer = geographic_uflp_test_optimizer(),
    )
    oracle = ClassicalOracle(
        instance,
        master;
        model = update_geographic_uflp_sub_model!,
        optimizer = geographic_uflp_test_optimizer(),
    )
    env = BendersSeq(
        master,
        oracle;
        param = BendersSeqParam(time_limit = 60.0, gap_tolerance = 1.0e-7, verbose = false),
    )
    solve!(env)

    @test env.termination_status == Optimal()
    @test isapprox(env.obj_value, mip_objective; atol = 1.0e-5, rtol = 1.0e-7)

    n_facilities, n_customers = instance.data.n_facilities, instance.data.n_customers
    candidates = Vector{Vector{Float64}}()
    for i in 1:n_facilities-1, j in i+1:n_facilities
        x = zeros(n_facilities)
        x[[i, j]] .= 1.0
        push!(candidates, x)
    end
    append!(candidates, [
        [0.5, 0.5, 0.5, 0.5, 0.0, 0.0],
        [0.25, 0.25, 0.75, 0.75, 0.0, 0.0],
        [0.2, 0.3, 0.5, 0.5, 0.5, 0.0],
        [0.8, 0.4, 0.4, 0.4, 0.0, 0.0],
        [0.1, 0.1, 0.2, 0.3, 0.5, 0.8],
    ])

    fixed_dual_oracle = GeographicUFLPDualOracle(
        instance;
        optimizer = geographic_uflp_test_optimizer(),
    )
    knapsack_values_oracle = UFLKnapsackOracle(instance.data)
    for x_query in candidates
        @test sum(x_query) ≈ instance.cardinality
        t_query = zeros(n_customers)
        knapsack_in_epigraph, _, knapsack_values = BendersX.generate_cuts(
            knapsack_values_oracle,
            x_query,
            t_query,
        )
        dual_in_epigraph, dual_cuts, dual_values = BendersX.generate_cuts(
            fixed_dual_oracle,
            x_query,
            t_query,
        )

        @test !knapsack_in_epigraph
        @test !dual_in_epigraph
        @test dual_values ≈ knapsack_values atol = 1.0e-7

        # The dual multipliers represent π'(b - A x): demand RHSs are one,
        # and facility RHSs are x_i under this sign convention.
        dual_objective = sum(
            value(fixed_dual_oracle.recourse_demand_dual[j]) +
            sum(
                value(fixed_dual_oracle.recourse_facility_dual[i, j]) * x_query[i]
                for i in 1:n_facilities
            ) for j in 1:n_customers
        )
        @test BendersX.evaluate_violation(only(dual_cuts), x_query, t_query) ≈
              sum(knapsack_values) atol = 1.0e-7
        if all(x -> x == 0.0 || x == 1.0, x_query)
            classical_in_epigraph, _, classical_values = BendersX.generate_cuts(
                oracle,
                x_query,
                [sum(t_query)],
            )
            @test !classical_in_epigraph
            @test only(classical_values) ≈ sum(knapsack_values) atol = 1.0e-7
            @test dual_objective ≈ only(classical_values) atol = 1.0e-7
        else
            @test dual_objective ≈ sum(knapsack_values) atol = 1.0e-7
        end
    end

    # The query points below satisfy sum(x) = cardinality. The DCGLP already
    # imposes scaled 0 <= x <= 1 bounds, and graph flows preserve total mass,
    # so copied facility bounds and the cardinality row are redundant here.
    split_master = Master(
        instance;
        model = geographic_uflp_split_master_without_copied_rows!,
        optimizer = geographic_uflp_test_optimizer(),
    )
    knapsack_oracle = UFLKnapsackOracle(
        instance.data;
        param = UFLKnapsackOracleParam(slim = false),
    )
    split_oracle = SplitOracle(
        split_master,
        (knapsack_oracle, knapsack_oracle);
        normalization = GraphNormalization(instance.graph),
        param = SplitOracleParam(
            dcglp_param = DcglpParam(
                optimizer = geographic_uflp_test_optimizer(),
                verbose = false,
            ),
            split_index_selection_rule = TrivialSplit(),
            disjunctive_cut_append_rule = NoDisjunctiveCuts(),
            add_benders_cuts_to_master = 0,
            strengthened = false,
            lift = false,
            fallback_to_typical_cuts = false,
        ),
    )
    customerwise_dual_oracle = GeographicUFLPDualOracle(
        instance;
        normalization = GraphNormalization(instance.graph),
        optimizer = geographic_uflp_test_optimizer(),
    )
    for x_query in candidates
        @test sum(x_query) ≈ instance.cardinality
        _, _, q_values = BendersX.generate_cuts(
            knapsack_values_oracle,
            x_query,
            zeros(n_customers),
        )
        t_query = 0.5 .* q_values
        dual_in_epigraph, dual_cuts, _ = BendersX.generate_cuts(
            customerwise_dual_oracle,
            x_query,
            t_query,
        )
        split_in_epigraph, split_cuts, split_values = BendersX.generate_cuts(
            split_oracle,
            x_query,
            t_query,
        )
        @test !dual_in_epigraph
        @test !split_in_epigraph
        @test all(isfinite, split_values)
        @test split_values ≈ q_values atol = 1.0e-7
        dual_depth = BendersX.evaluate_violation(only(dual_cuts), x_query, t_query)
        split_depth = BendersX.evaluate_violation(only(split_cuts), x_query, t_query)
        @test isapprox(dual_depth, split_depth; atol = 1.0e-5, rtol = 1.0e-6)
        graph_cut = only(dual_cuts)
        @test all(-1.0 - 1.0e-7 .<= graph_cut.a_t .<= 1.0e-7)
        for (i, j, distance) in instance.graph
            @test abs(graph_cut.a_x[i] - graph_cut.a_x[j]) <= distance + 1.0e-7
        end
    end
end
