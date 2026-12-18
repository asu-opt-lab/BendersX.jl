graph_test_dcglp_param() = DcglpParam(optimizer = geographic_uflp_test_optimizer(), verbose = false)

function has_scaled_cardinality_row(dcglp, branch, cardinality)
    return any(all_constraints(dcglp, AffExpr, MOI.EqualTo{Float64})) do row
        normalized_rhs(row) == 0 &&
            normalized_coefficient(row, dcglp[:omega_0][branch]) == -cardinality &&
            all(x -> normalized_coefficient(row, x) == 1, dcglp[:omega_x][branch, :])
    end
end

@testset "Graph normalization on a cardinality-constrained vector epigraph" begin
    data = UFLPData(3, 2, ones(2), zeros(3), [1.0 2.0; 3.0 6.0; 3.0 6.0])
    master = Master(data; optimizer = geographic_uflp_test_optimizer(), model = (model, _) -> begin
        @variable(model, 0 <= y[1:3] <= 1)
        @variable(model, theta[1:2] >= 0)
        @constraint(model, sum(y) == 2)
        @objective(model, Min, sum(theta))
        return (; y), theta
    end)
    components = [
        UFLKnapsackOracle(UFLPData(3, 1, [1.0], zeros(3), data.costs[:, j:j]);
            param = UFLKnapsackOracleParam(slim = true, add_only_violated_cuts = true)) for j in 1:2
    ]
    typical = SeparableOracle(master, components)
    param = SplitOracleParam(;
        split_index_selection_rule = TrivialSplit(),
        transfer_master_constraints = false,
        add_linking_lower_bounds = false,
        add_linking_upper_bounds = false,
        disjunctive_cut_append_rule = NoDisjunctiveCuts(),
        add_benders_cuts_to_master = 0,
        strengthened = false,
        fallback_to_typical_cuts = false,
        dcglp_param = graph_test_dcglp_param(),
    )

    @test_throws ArgumentError GraphNormalization([(1, 2, 0.0)])
    @test_throws ArgumentError GraphNormalization([(1, 2, 1.0)]; kappa = Inf)
    @test_throws ArgumentError SplitOracle(master, (typical, typical);
        normalization = GraphNormalization([(1, 2, 1.0)]), param)

    edges = [(1, 2, 0.5), (2, 3, 0.5)]
    reversed = [(j, i, distance) for (i, j, distance) in edges]
    yhat = [0.0, 1.0, 1.0]
    # A full unit of exchange costs 0.5 and removes six units of recourse
    # deficit. With kappa = 20, the vertical-only correction costs 6 / 20.
    for (graph, kappa, expected) in ((edges, 1.0, 0.5), (reversed, 1.0, 0.5), (edges, 20.0, 0.3))
        oracle = SplitOracle(master, (typical, typical);
            normalization = GraphNormalization(graph; kappa), param)
        dcglp = oracle.dcglp
        @test !haskey(dcglp, :coneta)
        @test haskey(dcglp, :condelta)
        @test !any(branch -> has_scaled_cardinality_row(dcglp, branch, 2), 1:2)
        # The master's zero lower bound applies even before recourse cuts.
        BendersX.update_dcglp_for_candidate!(oracle.normalization, dcglp, yhat, [-1.0, 0.0])
        fix(dcglp[:st][1], 0.0)
        optimize!(dcglp)
        @test termination_status(dcglp) == MOI.INFEASIBLE
        unfix(dcglp[:st][1])

        feasible, cuts, _ = BendersX.generate_cuts(oracle, yhat, [1.0, 2.0])
        @test !feasible
        cut = only(cuts)
        @test BendersX.evaluate_violation(cut, yhat, [1.0, 2.0]) ≈ expected atol = 1.0e-7
        @test sum(value.(oracle.dcglp[:omega_x][2, :])) ≈ 2.0
        @test all(iszero, value.(dcglp[:omega_t][1, :]))
        @test all(iszero, value.(dcglp[:omega_x][1, :]))
        split_constraint = dcglp[:con_split_kappa]
        @test all(abs(cut.a_x[i] - cut.a_x[j]) <= distance + 1.0e-8 for (i, j, distance) in graph)
        @test all(-1 / kappa - 1.0e-8 <= c <= 1.0e-8 for c in cut.a_t)
        # The recourse vector is affine on this slice, so its values at the
        # three vertices and the nonpositive auxiliary slopes certify validity.
        for y in (yhat, [1.0, 0.0, 1.0], [1.0, 1.0, 0.0])
            theta = [3.0 - 2.0 * y[1], 6.0 - 4.0 * y[1]]
            @test BendersX.evaluate_violation(cut, y, theta) <= 1.0e-8
        end
        # One customer is overestimated. The remaining deficit still separates.
        feasible, cuts, _ = BendersX.generate_cuts(oracle, yhat, [1.0, 7.0])
        @test !feasible
        @test dcglp[:con_split_kappa] == split_constraint
        @test BendersX.evaluate_violation(only(cuts), yhat, [1.0, 7.0]) ≈
              min(0.5, 2.0 / kappa) atol = 1.0e-7
        feasible, _, _ = BendersX.generate_cuts(oracle, yhat, [3.0, 6.0])
        @test feasible

        # A contact at [3, 6] from [3, 7] requires forbidden downward displacement.
        BendersX.update_dcglp_for_candidate!(oracle.normalization, dcglp, yhat, [3.0, 7.0])
        fix.(dcglp[:sx], 0.0)
        fix.(dcglp[:st], [0.0, -1.0])
        optimize!(dcglp)
        @test termination_status(dcglp) == MOI.INFEASIBLE
        fix.(dcglp[:st], [0.0, 1.0])
        optimize!(dcglp)
        @test termination_status(dcglp) == OPTIMAL
        @test objective_value(dcglp) ≈ 1 / kappa atol = 1.0e-7
    end
end

@testset "Graph normalization with two active disjuncts" begin
    pairs = [(i, j) for i in 1:4 for j in (i + 1):4]
    costs = fill(2.0, 4, length(pairs))
    for (k, (i, j)) in enumerate(pairs)
        costs[[i, j], k] .= 1.0
    end
    data = UFLPData(4, length(pairs), ones(length(pairs)), zeros(4), costs)
    master = Master(data; optimizer = geographic_uflp_test_optimizer(), model = (model, _) -> begin
        @variable(model, 0 <= x[1:4] <= 1)
        @variable(model, t[1:length(pairs)] >= 0)
        @constraint(model, sum(x) == 2)
        @objective(model, Min, sum(t))
        return (; x), t
    end)
    typical = UFLKnapsackOracle(data;
        param = UFLKnapsackOracleParam(slim = false, add_only_violated_cuts = true))
    oracle = SplitOracle(
        master, (typical, typical);
        normalization = GraphNormalization([(i, j, 1.0) for (i, j) in pairs]),
        param = SplitOracleParam(;
            split_index_selection_rule = MostFractional(),
            disjunctive_cut_append_rule = NoDisjunctiveCuts(),
            add_benders_cuts_to_master = 0,
            strengthened = false,
            fallback_to_typical_cuts = false,
            dcglp_param = graph_test_dcglp_param(),
        ),
    )

    x_query = fill(0.5, 4)
    @test all(branch -> has_scaled_cardinality_row(oracle.dcglp, branch, 2), 1:2)
    t_query = ones(length(pairs))
    dcglp = oracle.dcglp
    BendersX.update_dcglp_for_candidate!(oracle.normalization, dcglp, x_query, t_query)
    for branch in 1:2
        fix(dcglp[:omega_t][branch, 1], -1.0)
        optimize!(dcglp)
        @test termination_status(dcglp) == MOI.INFEASIBLE
        unfix(dcglp[:omega_t][branch, 1])
    end
    @test first(BendersX.generate_cuts(typical, x_query, t_query))
    wrapped = AggregateQueryCutOracle(oracle, typical)
    feasible, cuts, recourse = BendersX.generate_cuts(wrapped, x_query, t_query)
    @test !feasible
    @test recourse ≈ t_query
    @test all(value.(oracle.dcglp[:omega_0]) .> 1.0e-7)
    cut = only(cuts)
    # Either branch forces a total recourse excess of at least one above t_query.
    # Averaging the symmetric points on the two branches attains it at x_query.
    @test BendersX.evaluate_violation(cut, x_query, t_query) ≈ 1.0 atol = 1.0e-7
    @test first(BendersX.generate_cuts(oracle, x_query, fill(7 / 6, length(pairs))))
    for (i, j) in pairs
        x = zeros(4)
        x[[i, j]] .= 1.0
        t = [1 + max(0, 1 - x[k] - x[l]) for (k, l) in pairs]
        @test BendersX.evaluate_violation(cut, x, t) <= 1.0e-7
    end
end
