using Test
using BendersX
using JuMP
using HiGHS
import MathOptInterface as MOI
using LinearAlgebra

struct DisjunctiveNormTestData
    costs::Matrix{Float64}
end

struct DirectionalVectorTTestData end

struct DirectionalVectorTTestOracle <: BendersX.AbstractTypicalOracle end

struct DcglpInterruptionTestOracle <: BendersX.AbstractTypicalOracle end

BendersX.auxiliary_dimension(::DirectionalVectorTTestOracle) = 2

struct ExtensionContractNormalization <: BendersX.AbstractNormalization end
struct MissingContractNormalization <: BendersX.AbstractNormalization end

function disjunctive_norm_optimizer()
    return optimizer_with_attributes(HiGHS.Optimizer, MOI.Silent() => true)
end

function disjunctive_norm_data()
    return DisjunctiveNormTestData([
        1.0 3.0
        3.0 1.0
    ])
end

function update_disjunctive_norm_master!(model::Model, data::DisjunctiveNormTestData)
    set_optimizer(model, disjunctive_norm_optimizer())
    n_facilities = size(data.costs, 1)

    @variable(model, x[1:n_facilities], Bin)
    @variable(model, t[1:1] >= -1.0e6)
    @objective(model, Min, 0.1 * sum(x) + t[1])
    @constraint(model, sum(x) >= 1.0)

    return (x = x,), t
end

function update_continuous_disjunctive_norm_master!(model::Model, data::DisjunctiveNormTestData)
    set_optimizer(model, disjunctive_norm_optimizer())
    n_facilities = size(data.costs, 1)

    @variable(model, 0 <= x[1:n_facilities] <= 1)
    @variable(model, t[1:1] >= -1.0e6)
    @objective(model, Min, 0.1 * sum(x) + t[1])
    @constraint(model, sum(x) >= 1.0)

    return (x = x,), t
end

function update_disjunctive_norm_sub!(model::Model, data::DisjunctiveNormTestData, subproblem_idx::Int; x)
    set_optimizer(model, disjunctive_norm_optimizer())
    n_facilities, n_customers = size(data.costs)

    @variable(model, y[1:n_facilities, 1:n_customers] >= 0)
    @objective(model, Min, sum(data.costs .* y))
    @constraint(model, demand[j in 1:n_customers], sum(y[:, j]) == 1.0)
    @constraint(model, facility_open[i in 1:n_facilities, j in 1:n_customers], y[i, j] <= x[i])

    return nothing
end

function build_disjunctive_norm_master(; continuous::Bool = false)
    data = disjunctive_norm_data()
    model_hook = continuous ? update_continuous_disjunctive_norm_master! : update_disjunctive_norm_master!
    return data, Master(data; model = model_hook, optimizer = disjunctive_norm_optimizer())
end

function build_typical_pair(data, master)
    return (
        ClassicalOracle(data, master; model = update_disjunctive_norm_sub!, optimizer = disjunctive_norm_optimizer()),
        ClassicalOracle(data, master; model = update_disjunctive_norm_sub!, optimizer = disjunctive_norm_optimizer()),
    )
end

function disjunctive_norm_dcglp_param(; verbose::Bool = false)
    return DcglpParam(;
        optimizer = disjunctive_norm_optimizer(),
        time_limit = 20.0,
        gap_tolerance = 1.0e-5,
        halt_limit = 3,
        iter_limit = 20,
        verbose = verbose,
    )
end

function update_directional_vector_t_master!(model::Model, ::DirectionalVectorTTestData)
    set_optimizer(model, disjunctive_norm_optimizer())

    @variable(model, x[1:2], Bin)
    @variable(model, t[1:2] >= -1.0e6)
    @objective(model, Min, sum(t))

    return (x = x,), t
end

function BendersX.generate_cuts(
    ::DirectionalVectorTTestOracle,
    x_value::Vector{Float64},
    t_value::Vector{Float64};
    tol_normalize::Float64 = 1.0,
    time_limit::Float64 = 3600.0,
)
    hyperplanes = BendersX.Hyperplane[]
    for j in eachindex(t_value)
        h = BendersX.Hyperplane(length(x_value), length(t_value))
        h.a_x[j] = -1.0
        h.a_t[j] = -1.0
        h.a_0 = 1.0
        push!(hyperplanes, h)
    end

    f_x = 1.0 .- x_value[1:length(t_value)]
    is_in_L = all(f_x .<= t_value .+ 1.0e-9)
    return is_in_L, hyperplanes, f_x
end

function BendersX.generate_cuts(
    ::DcglpInterruptionTestOracle,
    ::Vector{Float64},
    ::Vector{Float64};
    tol_normalize = 1.0,
    time_limit = 3600.0,
)
    throw(BendersX.TimeLimitException("test DCGLP interruption"))
end

function BendersX.add_normalization_constraint!(
    normalization::ExtensionContractNormalization,
    master::BendersX.AbstractMaster,
    dcglp::Model,
    tau::VariableRef,
    sx::AbstractVector{VariableRef},
    st::AbstractVector{VariableRef},
)
    var_vec = [tau; sx; st]
    @constraint(dcglp, con_extension_norm, var_vec in MOI.NormInfinityCone(length(var_vec)))
end

function BendersX.update_dcglp_upper_bound_and_gap!(
    ::ExtensionContractNormalization,
    state::BendersX.DcglpState,
    log::BendersX.DcglpLog,
    t_value::Vector{Float64},
)
    BendersX.update_upper_bound_and_gap!(
        state,
        log,
        (t1, t2) -> LinearAlgebra.norm([state.values[:sx]; t1 .+ t2 .- t_value], Inf),
    )
end

function BendersX.update_dcglp_for_candidate!(
    ::ExtensionContractNormalization,
    dcglp::Model,
    x_value::Vector{Float64},
    t_value::Vector{Float64},
)
    BendersX.set_normalized_rhs.(dcglp[:conx], x_value)
    BendersX.set_normalized_rhs.(dcglp[:cont], t_value)
    return nothing
end

function BendersX.disjunctive_cut_normalization_value(
    normalization::ExtensionContractNormalization,
    dcglp::Model,
    gamma_x::Vector{Float64},
    gamma_t::Vector{Float64},
)
    return max(1.0, LinearAlgebra.norm(vcat(gamma_x, gamma_t), 1.0))
end

function run_direct_cut_smoke(oracle)
    is_in_L, hyperplanes, f_x = BendersX.generate_cuts(
        oracle,
        [0.5, 0.5],
        [0.0];
        time_limit = 20.0
    )

    @test is_in_L isa Bool
    @test hyperplanes isa Vector{BendersX.Hyperplane}
    @test f_x isa Vector{Float64}
    @test !isempty(hyperplanes)
    @test all(h -> BendersX.evaluate_violation(h, [0.5, 0.5], [0.0]) isa Number, hyperplanes)
end

@testset "Disjunctive norm oracles" begin
    @testset "evaluate_violation returns numeric value" begin
        h = BendersX.Hyperplane([1.0, -2.0], [-1.0], 0.5)
        @test BendersX.evaluate_violation(h, [2.0, 1.0], [0.25]) == 0.25
    end

    @testset "parameter validation" begin
        dcglp_param = disjunctive_norm_dcglp_param()
        @test_throws ArgumentError SplitOracleParam(; dcglp_param = dcglp_param, add_benders_cuts_to_master = 3)
        @test_throws ArgumentError SplitOracleParam(; dcglp_param = dcglp_param, fraction_of_benders_cuts_to_master = 1.1)
        @test_throws MethodError SplitOracleParam(; normalization = LpDistanceNormalization())
        @test_throws ArgumentError ReversePolarNormalization(; core_point_x = Float64[], core_point_t = [0.0])
        @test_throws ArgumentError ReversePolarNormalization(; core_point_x = [0.0])
        @test_throws ArgumentError ReversePolarNormalization(; core_direction_x = [0.0])
        @test_throws ArgumentError ReversePolarNormalization(; core_direction_x = [0.0], core_direction_t = [0.0])
        @test_throws ArgumentError ReversePolarNormalization(;
            core_point_x = [0.0],
            core_point_t = [0.0],
            core_direction_x = [0.0],
            core_direction_t = [1.0],
        )
    end

    @testset "normalization object constructor" begin
        default_dcglp_param = DcglpParam()
        @test default_dcglp_param isa DcglpParam

        default_reverse_polar = ReversePolarNormalization()
        @test default_reverse_polar.core_point_x === nothing
        @test default_reverse_polar.core_point_t === nothing
        @test default_reverse_polar.core_direction_x === nothing
        @test default_reverse_polar.core_direction_t === nothing
        @test !default_reverse_polar.use_core_point

        normalization = LpDistanceNormalization(1.0)
        param = SplitOracleParam(;
            dcglp_param = disjunctive_norm_dcglp_param(),
            reuse_dcglp = false,
        )
        @test param isa SplitOracleParam
        @test :normalization ∉ fieldnames(SplitOracleParam)
        @test normalization.norm_p == 1.0
        @test !param.reuse_dcglp
        @test LpDistanceNormalization(1).norm_p == 1.0
        @test LpDistanceNormalization(Inf).norm_p == Inf
        @test_throws ArgumentError LpDistanceNormalization(3.0)

        directional_normalization = ReversePolarNormalization(;
            core_point_x = [0.25, 0.25],
            core_point_t = [0.0],
        )
        @test directional_normalization isa ReversePolarNormalization
        @test directional_normalization.core_point_x == [0.25, 0.25]
        @test directional_normalization.use_core_point

        fixed_direction_normalization = ReversePolarNormalization(;
            core_direction_x = [0.0, 0.0],
            core_direction_t = [1.0],
        )
        @test fixed_direction_normalization isa ReversePolarNormalization
        @test fixed_direction_normalization.core_point_x === nothing
        @test fixed_direction_normalization.core_direction_x == [0.0, 0.0]
        @test fixed_direction_normalization.core_direction_t == [1.0]
        @test !fixed_direction_normalization.use_core_point
    end

    @testset "constructor validation" begin
        data, master = build_disjunctive_norm_master()
        typical_oracles = build_typical_pair(data, master)
        dcglp_param = disjunctive_norm_dcglp_param()

        @test_throws MethodError SplitOracle(
            master,
            collect(typical_oracles);
            normalization = LpDistanceNormalization(),
            param = SplitOracleParam(; dcglp_param = dcglp_param),
        )
    end

    @testset "reverse polar initialization validates dimensions" begin
        data, master = build_disjunctive_norm_master()
        typical_oracles = build_typical_pair(data, master)
        dcglp_param = disjunctive_norm_dcglp_param()

        default_normalization = ReversePolarNormalization()
        default_oracle = SplitOracle(
            master,
            typical_oracles;
            normalization = default_normalization,
            param = SplitOracleParam(; dcglp_param = dcglp_param),
        )
        @test default_oracle.normalization === default_normalization
        @test default_oracle.normalization.core_direction_x == zeros(master.dim_x)
        @test default_oracle.normalization.core_direction_t == ones(master.dim_t)

        @test_throws DimensionMismatch SplitOracle(
            master,
            typical_oracles;
            normalization = ReversePolarNormalization(; core_point_x = [0.25], core_point_t = [0.0]),
            param = SplitOracleParam(; dcglp_param = dcglp_param),
        )
        @test_throws DimensionMismatch SplitOracle(
            master,
            typical_oracles;
            normalization = ReversePolarNormalization(; core_point_x = [0.25, 0.25], core_point_t = [0.0, 0.0]),
            param = SplitOracleParam(; dcglp_param = dcglp_param),
        )
        @test_throws DimensionMismatch SplitOracle(
            master,
            typical_oracles;
            normalization = ReversePolarNormalization(; core_direction_x = [0.0], core_direction_t = [1.0]),
            param = SplitOracleParam(; dcglp_param = dcglp_param),
        )
        @test_throws DimensionMismatch SplitOracle(
            master,
            typical_oracles;
            normalization = ReversePolarNormalization(; core_direction_x = [0.0, 0.0], core_direction_t = [1.0, 1.0]),
            param = SplitOracleParam(; dcglp_param = dcglp_param),
        )
    end

    @testset "generic split oracle constructor" begin
        data, master = build_disjunctive_norm_master()
        default_oracle = SplitOracle(master, build_typical_pair(data, master))
        @test default_oracle isa SplitOracle
        @test default_oracle.normalization isa LpDistanceNormalization
        @test default_oracle.normalization.norm_p == Inf

        oracle = SplitOracle(
            master,
            build_typical_pair(data, master);
            normalization = LpDistanceNormalization(),
            param = SplitOracleParam(;
                dcglp_param = disjunctive_norm_dcglp_param(),
                reuse_dcglp = false,
            ),
        )

        @test oracle isa SplitOracle
        @test oracle.normalization isa LpDistanceNormalization
        @test oracle isa BendersX.AbstractDisjunctiveOracle
        @test !oracle.param.reuse_dcglp

        reverse_polar_oracle = SplitOracle(
            master,
            build_typical_pair(data, master);
            normalization = ReversePolarNormalization(;
                core_direction_x = zeros(master.dim_x),
                core_direction_t = ones(master.dim_t),
            ),
            param = oracle.param,
        )
        @test reverse_polar_oracle.param === oracle.param
        @test reverse_polar_oracle.normalization isa ReversePolarNormalization
    end

    @testset "direct generate_cuts smoke" begin
        for normalization in [
            LpDistanceNormalization(Inf),
            ReversePolarNormalization(),
            ReversePolarNormalization(; core_point_x = [0.25, 0.25], core_point_t = [0.0]),
            ReversePolarNormalization(; core_direction_x = [0.0, 0.0], core_direction_t = [1.0]),
        ]
            data, master = build_disjunctive_norm_master()
            oracle = SplitOracle(
                master,
                build_typical_pair(data, master);
                normalization = normalization,
                param = SplitOracleParam(;
                    dcglp_param = disjunctive_norm_dcglp_param(),
                    reuse_dcglp = false,
                ),
            )
            run_direct_cut_smoke(oracle)
        end
    end

    @testset "DCGLP interruption preserves the original exception" begin
        _, master = build_disjunctive_norm_master()
        oracle = SplitOracle(
            master,
            (DcglpInterruptionTestOracle(), DcglpInterruptionTestOracle());
            normalization = LpDistanceNormalization(),
            param = SplitOracleParam(;
                dcglp_param = disjunctive_norm_dcglp_param(),
                reuse_dcglp = false,
            ),
        )

        err = try
            BendersX.generate_cuts(oracle, [0.5, 0.5], [0.0]; time_limit = 20.0)
            nothing
        catch caught
            caught
        end

        @test err isa BendersX.TimeLimitException
        @test err.msg == "test DCGLP interruption"
    end

    @testset "normalization extension defaults" begin
        
        data, master = build_disjunctive_norm_master()

        model = Model()
        @variable(model, tau)
        @variable(model, sx[1:1])
        @variable(model, st[1:1])
        @test_throws BendersX.UnimplementedInterfaceException BendersX.add_normalization_constraint!(
            MissingContractNormalization(),
            master,
            model,
            tau,
            sx,
            st,
        )
        @test_throws BendersX.UnimplementedInterfaceException BendersX.update_dcglp_upper_bound_and_gap!(
            MissingContractNormalization(),
            BendersX.DcglpState(),
            BendersX.DcglpLog(),
            [0.0],
        )
        @test_throws BendersX.UnimplementedInterfaceException BendersX.disjunctive_cut_normalization_value(
            MissingContractNormalization(),
            model,
            [0.0],
            [0.0],
        )

        oracle = SplitOracle(
            master,
            build_typical_pair(data, master);
            normalization = ExtensionContractNormalization(),
            param = SplitOracleParam(;
                dcglp_param = disjunctive_norm_dcglp_param(),
                reuse_dcglp = false,
            ),
        )

        run_direct_cut_smoke(oracle)
    end

    @testset "cut history" begin
        data, master = build_disjunctive_norm_master()
        oracle = SplitOracle(
            master,
            build_typical_pair(data, master);
            normalization = ReversePolarNormalization(),
            param = SplitOracleParam(;
                dcglp_param = disjunctive_norm_dcglp_param(),
                split_index_selection_rule = LargestFractional(),
                disjunctive_cut_append_rule = DisjunctiveCutsSmallerIndices(),
                reuse_dcglp = false,
            ),
        )

        _, hyperplanes, _ = BendersX.generate_cuts(
            oracle,
            [0.5, 0.5],
            [0.0];
            time_limit = 20.0,
        )

        @test length(oracle.splits) == 1
        @test !isempty(oracle.disjunctive_cuts)
        @test all(cut -> cut in hyperplanes, oracle.disjunctive_cuts)
    end

    @testset "directional lift cut normalization" begin
        data = DirectionalVectorTTestData()
        master = Master(data; model = update_directional_vector_t_master!, optimizer = disjunctive_norm_optimizer())
        oracle = SplitOracle(
            master,
            (DirectionalVectorTTestOracle(), DirectionalVectorTTestOracle());
            normalization = ReversePolarNormalization(; core_point_x = [0.5, 0.5], core_point_t = [0.75, 0.75]),
            param = SplitOracleParam(;
                dcglp_param = disjunctive_norm_dcglp_param(),
                split_index_selection_rule = MostFractional(),
                disjunctive_cut_append_rule = AllDisjunctiveCuts(),
                add_benders_cuts_to_master = 2,
                reuse_dcglp = true,
                strengthened = false,
                lift = true,
            ),
        )

        x_value = [0.5, 0.5]
        t_value = [0.0, 0.0]
        is_in_L, _, _ = BendersX.generate_cuts(oracle, x_value, t_value; time_limit = 20.0)

        @test !is_in_L
        @test !isempty(oracle.disjunctive_cuts)
        cut = last(oracle.disjunctive_cuts)
        direction_x = x_value .- oracle.normalization.core_point_x
        direction_t = t_value .- oracle.normalization.core_point_t
        @test isapprox(dot(cut.a_x, direction_x) + dot(cut.a_t, direction_t), 1.0; atol = 1.0e-6)
        @test BendersX.evaluate_violation(cut, x_value, t_value) > 0.0
    end

    @testset "fixed direction lift cut normalization" begin
        data = DirectionalVectorTTestData()
        master = Master(data; model = update_directional_vector_t_master!, optimizer = disjunctive_norm_optimizer())
        direction_x = [0.0, 0.0]
        direction_t = [0.75, 0.75]
        oracle = SplitOracle(
            master,
            (DirectionalVectorTTestOracle(), DirectionalVectorTTestOracle());
            normalization = ReversePolarNormalization(; core_direction_x = direction_x, core_direction_t = direction_t),
            param = SplitOracleParam(;
                dcglp_param = disjunctive_norm_dcglp_param(),
                split_index_selection_rule = MostFractional(),
                disjunctive_cut_append_rule = AllDisjunctiveCuts(),
                add_benders_cuts_to_master = 2,
                reuse_dcglp = true,
                strengthened = false,
                lift = true,
            ),
        )

        x_value = [0.5, 0.5]
        t_value = [0.0, 0.0]
        is_in_L, _, _ = BendersX.generate_cuts(oracle, x_value, t_value; time_limit = 20.0)

        @test !is_in_L
        @test !isempty(oracle.disjunctive_cuts)
        cut = last(oracle.disjunctive_cuts)
        cut_direction_x = .-oracle.normalization.core_direction_x
        cut_direction_t = .-oracle.normalization.core_direction_t
        @test isapprox(dot(cut.a_x, cut_direction_x) + dot(cut.a_t, cut_direction_t), 1.0; atol = 1.0e-6)
        @test BendersX.evaluate_violation(cut, x_value, t_value) > 0.0
    end

    @testset "BendersSeq solve smoke" begin
        data, master = build_disjunctive_norm_master()
        oracle = SplitOracle(
            master,
            build_typical_pair(data, master);
            normalization = ReversePolarNormalization(),
            param = SplitOracleParam(;
                dcglp_param = disjunctive_norm_dcglp_param(),
                split_index_selection_rule = LargestFractional(),
                reuse_dcglp = false,
                add_benders_cuts_to_master = 2,
            ),
        )
        env = BendersSeq(master, oracle; param = BendersSeqParam(time_limit = 30.0, gap_tolerance = 1.0e-5, verbose = false))
        solve!(env)
        @test env.termination_status == Optimal()
        @test isfinite(env.obj_value)
    end
end

@testset "transfer_scaled_linear_rows_and_bounds_with_types!" begin
    function transferred_status(point::Vector{Float64}; omega0_value::Float64 = 1.0)
        master = Model()
        @variable(master, x[1:2] >= 0)
        @constraint(master, x[1] + x[2] >= 1.0)
        @constraint(master, x[1] + x[2] <= 1.5)
        @constraint(master, x[1] - x[2] == 0.0)

        dcglp = Model(optimizer_with_attributes(HiGHS.Optimizer, MOI.Silent() => true))
        @variable(dcglp, omega0)
        @variable(dcglp, omega[1:2])
        @objective(dcglp, Min, 0.0)

        fix(omega0, omega0_value; force = true)
        fix.(omega, point; force = true)

        BendersX.transfer_scaled_linear_rows_and_bounds_with_types!(master, x, dcglp, omega, omega0)
        optimize!(dcglp)

        return termination_status(dcglp)
    end

    @test transferred_status([0.75, 0.75]) == OPTIMAL
    @test transferred_status([0.2, 0.2]) == INFEASIBLE
    @test transferred_status([0.2, 0.2]; omega0_value = 0.4) == OPTIMAL
    @test transferred_status([1.0, 1.0]) == INFEASIBLE
end

@testset "SplitOracle with one active disjunct" begin
    data, master = build_disjunctive_norm_master(; continuous = true)
    active = ClassicalOracle(
        data, master; model = update_disjunctive_norm_sub!, optimizer = disjunctive_norm_optimizer(),
    )
    # This fixture throws if the inactive branch calls its oracle.
    oracle = SplitOracle(
        master, (DcglpInterruptionTestOracle(), active);
        normalization = LpDistanceNormalization(Inf),
        param = SplitOracleParam(;
            split_index_selection_rule = TrivialSplit(),
            disjunctive_cut_append_rule = NoDisjunctiveCuts(),
            add_benders_cuts_to_master = 0,
            strengthened = false,
            fallback_to_typical_cuts = false,
            dcglp_param = disjunctive_norm_dcglp_param(),
        ),
    )

    x, t = [0.5, 0.5], [1.75]
    is_in_L, cuts, _ = BendersX.generate_cuts(oracle, x, t)
    @test !is_in_L
    @test value.(oracle.dcglp[:omega_0]) ≈ [0.0, 1.0]
    @test length(cuts) == 1
    cut = only(cuts)
    # Recourse is 6 - 2sum(x). Moving both x coordinates and t by δ
    # closes the query's recourse deficit of 2.25 at δ = 2.25 / 5.
    @test BendersX.evaluate_violation(cut, x, t) ≈ 0.45 atol = 1.0e-7
    for vertex in ([1.0, 0.0], [0.0, 1.0], [1.0, 1.0])
        @test BendersX.evaluate_violation(cut, vertex, [6.0 - 2.0 * sum(vertex)]) <= 1.0e-7
    end
    feasible, _, _ = BendersX.generate_cuts(oracle, x, [4.0])
    @test feasible
end

function has_scaled_cardinality_row(dcglp, branch, cardinality)
    return any(all_constraints(dcglp, AffExpr, MOI.EqualTo{Float64})) do row
        normalized_rhs(row) == 0 &&
            normalized_coefficient(row, dcglp[:omega_0][branch]) == -cardinality &&
            all(x -> normalized_coefficient(row, x) == 1, dcglp[:omega_x][branch, :])
    end
end

@testset "Graph normalization on a cardinality-constrained vector epigraph" begin
    data = UFLPData(3, 2, ones(2), zeros(3), [1.0 2.0; 3.0 6.0; 3.0 6.0])
    master = Master(data; optimizer = disjunctive_norm_optimizer(), model = (model, _) -> begin
        @variable(model, 0 <= y[1:3] <= 1)
        @variable(model, theta[1:2] >= 0)
        @constraint(model, sum(y) == 2)
        @objective(model, Min, sum(theta))
        return (; y), theta
    end)
    components = [
        UFLKnapsackOracle(UFLPData(3, 1, [1.0], zeros(3), data.costs[:, j:j]);
            param = UFLKnapsackOracleParam(slim = true)) for j in 1:2
    ]
    typical = SeparableOracle(master, components)
    param = SplitOracleParam(;
        split_index_selection_rule = TrivialSplit(),
        disjunctive_cut_append_rule = NoDisjunctiveCuts(),
        add_benders_cuts_to_master = 0,
        strengthened = false,
        fallback_to_typical_cuts = false,
        dcglp_param = disjunctive_norm_dcglp_param(),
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
    master = Master(data; optimizer = disjunctive_norm_optimizer(), model = (model, _) -> begin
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
            dcglp_param = disjunctive_norm_dcglp_param(),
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
    feasible, cuts, recourse = BendersX.generate_cuts(oracle, x_query, t_query)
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
