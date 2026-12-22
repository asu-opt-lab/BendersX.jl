using Test
using JuMP
using GLPK
using BendersX

# Regression tests for the cut-violation test of the oracles. With the default atol = 0, a candidate
# with f(x) = t = 0 used to be reported as violated, so the same non-violated cut was returned again and
# again (a GLPK master in BendersBnB kept proposing the same candidate until the time limit).

struct OracleToleranceTestData end

function build_oracle_tolerance_test_master!(model::Model, ::OracleToleranceTestData)
    @variable(model, 0 <= open[1:1] <= 2, Int)
    @variable(model, theta >= 0)
    @objective(model, Min, open[1] + theta)
    return (open = open,), theta
end

function build_oracle_tolerance_test_subproblem!(model::Model, ::OracleToleranceTestData, ::Int; open)
    @variable(model, y >= 0)
    @constraint(model, y >= 2 - open[1])
    @objective(model, Min, y)
    return nothing
end

# Same problem with a negative recourse: f(open) = -(2 - open) = open - 2.
function build_oracle_tolerance_negative_master!(model::Model, ::OracleToleranceTestData)
    @variable(model, 0 <= open[1:1] <= 2, Int)
    @variable(model, theta >= -10)
    @objective(model, Min, open[1] + theta)
    return (open = open,), theta
end

function build_oracle_tolerance_negative_subproblem!(model::Model, ::OracleToleranceTestData, ::Int; open)
    @variable(model, y >= 0)
    @constraint(model, y <= 2 - open[1])
    @objective(model, Min, -y)
    return nothing
end

@testset "Oracle violation tolerance" begin
    @testset "_violates" begin
        # equal values are never a violation, also with zero tolerances
        @test !BendersX._violates(0.0, 0.0, 0.0, 0.0)
        @test !BendersX._violates(5.0, 5.0, 1.0e-9, 0.0)
        @test BendersX._violates(1.0, 0.0, 1.0e-9, 0.0)
        @test !BendersX._violates(1.0e-7, 0.0, 1.0e-9, 1.0e-6)
        # the relative tolerance stays nonnegative for negative t
        @test !BendersX._violates(-10.0 + 1.0e-9, -10.0, 1.0e-9, 0.0)
        @test BendersX._violates(-9.0, -10.0, 1.0e-9, 0.0)
        @test !BendersX._violates(-11.0, -10.0, 1.0e-9, 0.0)
    end

    @testset "ClassicalOracle accepts f(x) = t = 0 with the default tolerances" begin
        master = Master(OracleToleranceTestData(); model = build_oracle_tolerance_test_master!)
        oracle = ClassicalOracle(OracleToleranceTestData(), master;
            model = build_oracle_tolerance_test_subproblem!,
            optimizer = GLPK.Optimizer)
        @test oracle.param.atol == 0.0

        # x = 2 gives f(x) = 0, so t = 0 satisfies t >= f(x)
        is_in_L, _, f_x = BendersX.generate_cuts(oracle, [2.0], [0.0])
        @test only(f_x) == 0.0
        @test is_in_L

        # x = 1 gives f(x) = 1 > t = 0: still a violation
        is_in_L, hyperplanes, f_x = BendersX.generate_cuts(oracle, [1.0], [0.0])
        @test only(f_x) == 1.0
        @test !is_in_L
        @test length(hyperplanes) == 1
    end

    @testset "ClassicalOracle with a negative recourse value" begin
        master = Master(OracleToleranceTestData(); model = build_oracle_tolerance_negative_master!)
        oracle = ClassicalOracle(OracleToleranceTestData(), master;
            model = build_oracle_tolerance_negative_subproblem!,
            optimizer = GLPK.Optimizer)
        # x = 0 gives f(x) = -2: t = -2 is exact (it used to count as violated, as -2 >= -2 * (1 + rtol))
        is_in_L, _, f_x = BendersX.generate_cuts(oracle, [0.0], [-2.0])
        @test only(f_x) == -2.0
        @test is_in_L
        # t = -2.5 < f(x) is a violation
        is_in_L, hyperplanes, _ = BendersX.generate_cuts(oracle, [0.0], [-2.5])
        @test !is_in_L
        @test length(hyperplanes) == 1
    end

    @testset "ParetoOracle accepts f(x) = t = 0 with the default tolerances" begin
        master = Master(OracleToleranceTestData(); model = build_oracle_tolerance_test_master!)
        oracle = ParetoOracle(OracleToleranceTestData(), master, ParetoOracleParam([1.0]);
            model = build_oracle_tolerance_test_subproblem!,
            optimizer = GLPK.Optimizer)
        is_in_L, _, f_x = BendersX.generate_cuts(oracle, [2.0], [0.0])
        @test only(f_x) == 0.0
        @test is_in_L
        is_in_L, hyperplanes, _ = BendersX.generate_cuts(oracle, [1.0], [0.0])
        @test !is_in_L
        @test length(hyperplanes) == 1
    end

    @testset "CFLKnapsackOracle accepts f(x) = t = 0 and uses atol" begin
        data = CFLPData(2, 1, [2.0, 2.0], [1.0], [3.0, 4.0], [0.0; 5.0;;])
        master = Master(data)
        oracle = CFLKnapsackOracle(data, master; optimizer = GLPK.Optimizer)
        is_in_L, _, _ = BendersX.generate_cuts(oracle, [1.0, 0.0], [0.0])
        @test is_in_L

        data_eps = CFLPData(2, 1, [2.0, 2.0], [1.0], [3.0, 4.0], [1.0e-7; 5.0;;])
        master_eps = Master(data_eps)
        oracle_zero_atol = CFLKnapsackOracle(data_eps, master_eps; optimizer = GLPK.Optimizer)
        @test !BendersX.generate_cuts(oracle_zero_atol, [1.0, 0.0], [0.0])[1]

        oracle_pos_atol = CFLKnapsackOracle(data_eps, master_eps;
            param = CFLKnapsackOracleParam(atol = 1.0e-6),
            optimizer = GLPK.Optimizer)
        @test BendersX.generate_cuts(oracle_pos_atol, [1.0, 0.0], [0.0])[1]
    end

    @testset "UFLKnapsackOracle with slim cuts and no violated customer" begin
        # one customer served at cost 0 by the open facility 1: f(x) = t = 0
        data = BendersX.UFLPData(2, 1, [1.0], [1.0, 1.0], [0.0; 5.0;;])
        oracle = UFLKnapsackOracle(data;
            param = UFLKnapsackOracleParam(slim = true, add_only_violated_cuts = true))
        is_in_L, hyperplanes, _ = BendersX.generate_cuts(oracle, [1.0, 0.0], [0.0])
        @test is_in_L
        @test only(hyperplanes) isa BendersX.Hyperplane   # not an empty vector
        @test iszero(only(hyperplanes).a_x) && iszero(only(hyperplanes).a_t) && iszero(only(hyperplanes).a_0)
    end

    @testset "UFLKnapsackOracle returns a separating cut whenever sum(f(x)) violates sum(t)" begin
        # two customers with costs 100 and -100: for t = [100 - 0.8e-7, -100 - 0.8e-7], neither customer
        # exceeds rtol * |t_j| = 1e-7 individually, while sum(f) - sum(t) = 1.6e-7 > rtol * |sum(t)|
        data = BendersX.UFLPData(2, 2, [1.0, 1.0], [1.0, 1.0], [100.0 -100.0; 200.0 200.0])
        t_val = [100.0 - 0.8e-7, -100.0 - 0.8e-7]
        for slim in (false, true)
            oracle = UFLKnapsackOracle(data;
                param = UFLKnapsackOracleParam(slim = slim, add_only_violated_cuts = true, rtol = 1.0e-9))
            is_in_L, hyperplanes, _ = BendersX.generate_cuts(oracle, [1.0, 0.0], t_val)
            @test !is_in_L
            @test length(hyperplanes) == 1
            @test BendersX.evaluate_violation(only(hyperplanes), [1.0, 0.0], t_val) > 0.0
        end
    end
end
