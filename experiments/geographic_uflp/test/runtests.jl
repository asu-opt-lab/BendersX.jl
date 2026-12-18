using Test
using BendersX
using HiGHS
using JuMP
import MathOptInterface as MOI

include(joinpath(@__DIR__, "..", "src", "GeographicUFLPExample.jl"))
using .GeographicUFLPExample

function geographic_uflp_test_optimizer()
    return optimizer_with_attributes(HiGHS.Optimizer, MOI.Silent() => true)
end

@testset "Geographic cardinality-constrained UFLP" begin
    @test_throws ArgumentError UFLKnapsackOracleParam(slim = true)
    instance = generate_geographic_uflp(6, 12, 2; seed = 17)

    # Aggregate slack must not hide an individual customer violation, even
    # when the returned customer cuts are aggregated in slim mode.
    membership_data = UFLPData(2, 2, ones(2), zeros(2), [1.0 10.0; 2.0 20.0])
    for slim in (false, true)
        membership_oracle = UFLKnapsackOracle(
            membership_data;
            param = UFLKnapsackOracleParam(slim = slim, add_only_violated_cuts = true),
        )
        is_in_L, _, _ = BendersX.generate_cuts(membership_oracle, [1.0, 0.0], [2.0, 9.5])
        @test !is_in_L # sum(t) exceeds total recourse, but customer 2 violates its epigraph.
        is_in_L, cuts, _ = BendersX.generate_cuts(membership_oracle, [1.0, 0.0], [2.0, 11.0])
        @test is_in_L
        @test cuts == BendersX.Hyperplane[]
        @test cuts isa Vector{BendersX.Hyperplane}
    end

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

    split_master = Master(instance; model = update_geographic_uflp_master_model!,
        optimizer = geographic_uflp_test_optimizer())
    knapsack_oracle = UFLKnapsackOracle(
        instance.data;
        param = UFLKnapsackOracleParam(slim = false, add_only_violated_cuts = true),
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
            transfer_master_constraints = false,
            add_linking_lower_bounds = false,
            add_linking_upper_bounds = false,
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
    scale_oracle = GeographicUFLPDualOracle(
        instance;
        normalization = GraphNormalization(instance.graph; kappa = 2.0),
        optimizer = geographic_uflp_test_optimizer(),
    )
    @test all(==(-0.5), lower_bound.(scale_oracle.epigraph_scale))
    @test all(==(0.5), upper_bound.(scale_oracle.epigraph_scale))
    @constraint(scale_oracle.model, scale_oracle.epigraph_scale[1] == -0.25)
    optimize!(scale_oracle.model)
    @test termination_status(scale_oracle.model) == MOI.INFEASIBLE
    wrapped_split = AggregateQueryCutOracle(split_oracle, knapsack_oracle)
    wrapped_direct = AggregateQueryCutOracle(customerwise_dual_oracle, knapsack_oracle)
    for x_query in candidates
        @test sum(x_query) ≈ instance.cardinality
        _, _, q_values = BendersX.generate_cuts(
            knapsack_oracle,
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
        @test all(isinf, split_values)
        @test length(dual_cuts) == 1
        dual_depth = BendersX.evaluate_violation(first(dual_cuts), x_query, t_query)
        @test length(split_cuts) == 1
        split_depth = BendersX.evaluate_violation(first(split_cuts), x_query, t_query)
        @test isapprox(dual_depth, split_depth; atol = 1.0e-5, rtol = 1.0e-6)
        _, typical_cuts, _ = BendersX.generate_cuts(knapsack_oracle, x_query, t_query)
        expected = BendersX.aggregate(typical_cuts)
        for wrapped in (wrapped_direct, wrapped_split)
            member, wrapped_cuts, wrapped_values = BendersX.generate_cuts(wrapped, x_query, t_query)
            @test !member
            @test wrapped_values ≈ q_values atol = 1.0e-7
            @test length(wrapped_cuts) == 2
            @test BendersX.evaluate_violation(first(wrapped_cuts), x_query, t_query) ≈ dual_depth atol = 1.0e-5 rtol = 1.0e-6
            @test last(wrapped_cuts).a_x == expected.a_x
            @test last(wrapped_cuts).a_t == expected.a_t
            @test last(wrapped_cuts).a_0 == expected.a_0
        end
        graph_cut = first(dual_cuts)
        @test all(-1.0 - 1.0e-7 .<= graph_cut.a_t .<= 1.0e-7)
        for (i, j, distance) in instance.graph
            @test abs(graph_cut.a_x[i] - graph_cut.a_x[j]) <= distance + 1.0e-7
        end
    end
    x_query = first(candidates)
    _, _, q_values = BendersX.generate_cuts(knapsack_oracle, x_query, zeros(n_customers))
    t_query = q_values .+ 1.0
    t_query[1] = q_values[1] / 2
    _, mixed_cuts, _ = BendersX.generate_cuts(wrapped_direct, x_query, t_query)
    @test length(mixed_cuts) == 2
    @test last(mixed_cuts).a_t == [-1.0; zeros(n_customers - 1)]
    feasible, cuts, _ = BendersX.generate_cuts(customerwise_dual_oracle, x_query, q_values .+ 1.0)
    @test feasible
    @test length(cuts) == 1
end

include("graph_normalization.jl")
