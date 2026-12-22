using Test
using JuMP
using GLPK
using HiGHS
using BendersX

# Regression tests for a time limit reached by an oracle inside a BendersBnB callback.
# The run must end with TimeLimit (not an error), and the solver's bound, incumbent and
# node count must be reported whenever the solver keeps them valid.
# With CPLEX, `callback_terminate` stops the solver from inside the callback.

# CPLEX tests need the package and a working installation.
const CALLBACK_TIME_LIMIT_CPLEX_AVAILABLE = !isnothing(Base.find_package("CPLEX")) && try
    @eval using CPLEX
    true
catch
    false
end

struct CallbackTimeLimitTestData end

function build_callback_time_limit_test_master!(model::Model, ::CallbackTimeLimitTestData)
    @variable(model, 0 <= open[1:1] <= 2, Int)
    @variable(model, theta >= 0)
    @objective(model, Min, open[1] + theta)
    return (open = open,), theta
end

function build_callback_time_limit_test_subproblem!(model::Model, ::CallbackTimeLimitTestData, ::Int; open)
    @variable(model, y >= 0)
    @constraint(model, y >= 2 - open[1])
    @objective(model, Min, y)
    return nothing
end

const CALLBACK_TIME_LIMIT_TEST_OPTIMUM = 2.0

# A 0-1 knapsack master (optimum -309) on which the solver finds incumbents before the time limit.
struct CallbackTimeLimitKnapsackData end

function build_callback_time_limit_knapsack_master!(model::Model, ::CallbackTimeLimitKnapsackData)
    w = [23, 31, 29, 44, 53, 38, 63, 85, 89, 82, 17, 41]
    v = [92, 57, 49, 68, 60, 43, 67, 84, 87, 72, 33, 50]
    @variable(model, x[1:12], Bin)
    @variable(model, theta >= 0)
    @constraint(model, w' * x <= 165)
    @objective(model, Min, -v' * x + theta)
    return (x = x,), theta
end

const CALLBACK_TIME_LIMIT_KNAPSACK_OPTIMUM = -309.0

# Oracle that reaches its time limit on the first call, as a slow oracle would.
mutable struct TimeLimitOnCallOracle <: BendersX.AbstractOracle
    n_calls::Int
end

function BendersX.generate_cuts(oracle::TimeLimitOnCallOracle, x_value::Vector{Float64},
        t_value::Vector{Float64}; tol_normalize = 1.0, time_limit = 3600.0)
    oracle.n_calls += 1
    throw(BendersX.TimeLimitException("TimeLimitOnCallOracle: time limit reached during cut generation"))
end

# Oracle that answers like `inner` but reaches its time limit on call `k`.
mutable struct TimeLimitOnKthCallOracle <: BendersX.AbstractOracle
    inner::BendersX.AbstractOracle
    k::Int
    n_calls::Int
end

function BendersX.generate_cuts(oracle::TimeLimitOnKthCallOracle, x_value::Vector{Float64},
        t_value::Vector{Float64}; kwargs...)
    oracle.n_calls += 1
    oracle.n_calls >= oracle.k &&
        throw(BendersX.TimeLimitException("TimeLimitOnKthCallOracle: time limit reached during cut generation"))
    return BendersX.generate_cuts(oracle.inner, x_value, t_value; kwargs...)
end

# Oracle that accepts every candidate (theta = 0 is exact for the knapsack master) and reaches its
# time limit on call `k`.
mutable struct AcceptThenTimeLimitOracle <: BendersX.AbstractOracle
    k::Int
    n_calls::Int
end

function BendersX.generate_cuts(oracle::AcceptThenTimeLimitOracle, x_value::Vector{Float64},
        t_value::Vector{Float64}; kwargs...)
    oracle.n_calls += 1
    oracle.n_calls >= oracle.k &&
        throw(BendersX.TimeLimitException("AcceptThenTimeLimitOracle: time limit reached during cut generation"))
    return true, BendersX.Hyperplane[], copy(t_value)
end

# Oracle that fails with `err`, which must never be reported as a time limit.
struct ErrorOnCallOracle <: BendersX.AbstractOracle
    err::Exception
end

function BendersX.generate_cuts(oracle::ErrorOnCallOracle, x_value::Vector{Float64},
        t_value::Vector{Float64}; tol_normalize = 1.0, time_limit = 3600.0)
    throw(oracle.err)
end

# atol > 0: with atol = 0, f(x) = t = 0 must not count as a violation, which needs a fix of the
# oracles' violation test that is not part of these tests
classical_test_oracle(master) = ClassicalOracle(CallbackTimeLimitTestData(), master;
    model = build_callback_time_limit_test_subproblem!,
    param = ClassicalOracleParam(atol = 1.0e-6),
    optimizer = GLPK.Optimizer)

function callback_time_limit_env(optimizer, oracle_builder;
        data = CallbackTimeLimitTestData(), master_model = build_callback_time_limit_test_master!,
        user_oracle = nothing)
    master = Master(data; model = master_model, optimizer = optimizer)
    oracle = oracle_builder(master)
    env = BendersBnB(master;
        lazy_callback = LazyCallback(oracle),
        user_callback = isnothing(user_oracle) ? NoUserCallback() :
            UserCallback(user_oracle; param = UserCallbackParam(frequency = 1)),
        preprocessing = NoPreprocessing(),
        param = BendersBnBParam(time_limit = 30.0, gap_tolerance = 1.0e-8, verbose = false))
    return env, oracle
end

@testset "Time limit inside B&B callbacks" begin
    @testset "log flag defaults to false" begin
        @test BendersX.BendersBnBLog().time_limit_reached == false
    end

    @testset "solvers without callback_terminate keep the old behavior" begin
        for optimizer in (GLPK.Optimizer, HiGHS.Optimizer)
            model = Model(optimizer)
            @test BendersX.callback_terminate(nothing, model, true) == false
            @test BendersX.callback_terminate(nothing, model, false) == false

            log = BendersX.BendersBnBLog()
            # false: the callback then rethrows the TimeLimitException
            @test !BendersX._terminate_on_time_limit(BendersX.TimeLimitException("time limit"), nothing, model, log, true)
            @test log.time_limit_reached == false
        end
    end

    @testset "other exceptions are always rethrown" begin
        log = BendersX.BendersBnBLog()
        @test !BendersX._terminate_on_time_limit(ErrorException("not a time limit"), nothing, Model(GLPK.Optimizer), log, true)
        @test log.time_limit_reached == false
    end

    @testset "trailing callbacks after time_limit_reached do not call the oracle" begin
        moiu = JuMP.MOI.Utilities
        master = Master(CallbackTimeLimitTestData();
            model = build_callback_time_limit_test_master!,
            optimizer = () -> moiu.MockOptimizer(moiu.Model{Float64}()))
        model = BendersX.master_model(master)
        moiu.attach_optimizer(model)
        mock = JuMP.unsafe_backend(model)

        oracle = TimeLimitOnCallOracle(0)
        param = BendersBnBParam(time_limit = 30.0, verbose = false)
        log = BendersX.BendersBnBLog()
        log.time_limit_reached = true

        JuMP.MOI.set(mock, JuMP.MOI.CallbackNodeStatus(:cb), JuMP.MOI.CALLBACK_NODE_STATUS_INTEGER)
        BendersX.lazy_callback(:cb, master, log, param, LazyCallback(oracle))
        @test oracle.n_calls == 0

        JuMP.MOI.set(mock, JuMP.MOI.CallbackNodeStatus(:cb), JuMP.MOI.CALLBACK_NODE_STATUS_FRACTIONAL)
        BendersX.user_callback(:cb, master, log, param, UserCallback(oracle; param = UserCallbackParam(frequency = 1)))
        @test oracle.n_calls == 0
        @test log.fractional_nodes_since_cut == 0

        # huge uninitialized solver bounds (e.g. CPLEX -1e75, Gurobi -1e100) are reported as -Inf
        log.solver_returned = true
        JuMP.MOI.set(mock, JuMP.MOI.NodeCount(), 0)
        JuMP.MOI.set(mock, JuMP.MOI.ObjectiveBound(), -1.0e75)
        env = BendersBnB(master, oracle; param = param)
        df = BendersX.to_dataframe(env, log)
        @test only(df.obj_bound) == -Inf
    end

    @testset "GLPK: time limit inside the lazy callback ends as TimeLimit" begin
        env, oracle = callback_time_limit_env(GLPK.Optimizer, _ -> TimeLimitOnCallOracle(0))
        solve!(env)   # must not throw (GLPK.jl wraps the exception in a CapturedException)
        @test oracle.n_calls >= 1
        @test env.termination_status isa TimeLimit
    end

    @testset "GLPK: incumbent found before a callback time limit" begin
        let k = 2   # GLPK finds the optimum at the 2nd integer candidate
            env, _ = callback_time_limit_env(GLPK.Optimizer, _ -> AcceptThenTimeLimitOracle(k, 0);
                data = CallbackTimeLimitKnapsackData(), master_model = build_callback_time_limit_knapsack_master!)
            df = solve!(env)
            @test env.termination_status isa TimeLimit
            @test isfinite(env.obj_value)
            @test only(df.obj_bound) <= CALLBACK_TIME_LIMIT_KNAPSACK_OPTIMUM + 1.0e-8 <= env.obj_value + 2.0e-8
            @test only(df.rel_gap) ≈ abs(env.obj_value - only(df.obj_bound)) / abs(env.obj_value)
        end
    end

    @testset "GLPK: time limit inside the user-cut callback" begin
        env, _ = callback_time_limit_env(GLPK.Optimizer, _ -> AcceptThenTimeLimitOracle(typemax(Int), 0);
            data = CallbackTimeLimitKnapsackData(), master_model = build_callback_time_limit_knapsack_master!,
            user_oracle = AcceptThenTimeLimitOracle(1, 0))
        df = solve!(env)
        @test env.termination_status isa TimeLimit
        @test only(df.obj_bound) <= CALLBACK_TIME_LIMIT_KNAPSACK_OPTIMUM + 1.0e-8
    end

    @testset "results of an earlier solve are not reported again" begin
        env, _ = callback_time_limit_env(GLPK.Optimizer, _ -> TimeLimitOnCallOracle(0))
        solve!(env)
        env.param.time_limit = 0.0   # the second solve stops before branch-and-bound
        df = solve!(env)
        @test env.termination_status isa TimeLimit
        @test only(df.obj_bound) == -Inf
        @test only(df.node_count) == -1
    end

    @testset "GLPK: valid bound and incumbent after a callback time limit" begin
        @test BendersX.keeps_results_after_callback_exception(Model(GLPK.Optimizer))
        @test !BendersX.keeps_results_after_callback_exception(Model(HiGHS.Optimizer))
        for k in 1:2   # the test problem is solved after two oracle calls
            env, _ = callback_time_limit_env(GLPK.Optimizer,
                master -> TimeLimitOnKthCallOracle(classical_test_oracle(master), k, 0))
            df = solve!(env)
            @test env.termination_status isa TimeLimit
            # GLPK stops normally; without reading its results the bound was reported as -Inf
            @test isfinite(only(df.obj_bound))
            @test only(df.obj_bound) <= CALLBACK_TIME_LIMIT_TEST_OPTIMUM + 1.0e-8
            # an incumbent, if any, was checked by the oracle and is therefore not below the optimum
            @test env.obj_value >= CALLBACK_TIME_LIMIT_TEST_OPTIMUM - 1.0e-8
            @test only(df.obj_val) == env.obj_value
        end
    end

    @testset "GLPK: other errors inside the lazy callback still propagate" begin
        env, _ = callback_time_limit_env(GLPK.Optimizer, _ -> ErrorOnCallOracle(ErrorException("cut generation failed")))
        err = try
            solve!(env)
            nothing
        catch e
            e
        end
        @test err isa CapturedException && err.ex isa ErrorException
        @test env.termination_status isa BendersX.NotSolved

        env, _ = callback_time_limit_env(GLPK.Optimizer,
            _ -> ErrorOnCallOracle(BendersX.UnexpectedModelStatusException("subproblem failed")))
        solve!(env)
        @test env.termination_status isa BendersX.InfeasibleOrNumericalIssue
    end

    @testset "GLPK: normal solve, unsupported gap tolerance and node count" begin
        env, _ = callback_time_limit_env(GLPK.Optimizer, classical_test_oracle)
        local df
        @test_logs (:warn, r"does not support MOI.RelativeGapTolerance") match_mode = :any begin
            df = solve!(env)
        end
        @test env.termination_status isa Optimal
        @test isapprox(env.obj_value, CALLBACK_TIME_LIMIT_TEST_OPTIMUM; atol = 1.0e-8)
        @test only(df.node_count) == -1   # GLPK does not report MOI.NodeCount
    end

    if CALLBACK_TIME_LIMIT_CPLEX_AVAILABLE
        cplex = optimizer_with_attributes(CPLEX.Optimizer, "CPX_PARAM_THREADS" => 1)

        @testset "CPLEX: lazy callback stops the solver instead of aborting it" begin
            env, oracle = callback_time_limit_env(cplex, _ -> TimeLimitOnCallOracle(0))
            df = solve!(env)   # must not throw
            model = BendersX.master_model(env.master)

            @test oracle.n_calls >= 1
            @test env.termination_status isa TimeLimit
            # the solver returned normally (CPXcallbackabort -> MOI.INTERRUPTED), so its
            # statistics are available; without callback_terminate the status was OPTIMIZE_NOT_CALLED
            @test termination_status(model) == JuMP.MOI.INTERRUPTED
            @test isfinite(only(df.obj_bound))
            @test abs(only(df.obj_bound)) < 1e70
            @test only(df.node_count) >= 0
            # the candidate the oracle could not check was rejected, not accepted as incumbent
            @test env.obj_value == Inf
        end

        @testset "CPLEX: valid bound and incumbent after a callback time limit" begin
            for k in (2, 3)
                env, _ = callback_time_limit_env(cplex, _ -> AcceptThenTimeLimitOracle(k, 0);
                    data = CallbackTimeLimitKnapsackData(), master_model = build_callback_time_limit_knapsack_master!)
                df = solve!(env)
                @test env.termination_status isa TimeLimit
                @test only(df.obj_bound) <= CALLBACK_TIME_LIMIT_KNAPSACK_OPTIMUM + 1.0e-8
                @test env.obj_value >= CALLBACK_TIME_LIMIT_KNAPSACK_OPTIMUM - 1.0e-8
            end
            env, _ = callback_time_limit_env(cplex, _ -> AcceptThenTimeLimitOracle(typemax(Int), 0);
                data = CallbackTimeLimitKnapsackData(), master_model = build_callback_time_limit_knapsack_master!,
                user_oracle = AcceptThenTimeLimitOracle(1, 0))
            df = solve!(env)
            @test env.termination_status isa TimeLimit   # user-cut callback stopped the solver
            @test only(df.obj_bound) <= CALLBACK_TIME_LIMIT_KNAPSACK_OPTIMUM + 1.0e-8
        end

        @testset "CPLEX: normal solve is unchanged" begin
            env, _ = callback_time_limit_env(cplex, classical_test_oracle)
            solve!(env)
            @test env.termination_status isa Optimal
            @test isapprox(env.obj_value, CALLBACK_TIME_LIMIT_TEST_OPTIMUM; atol = 1.0e-8)
        end
    else
        @test_skip "CPLEX is required for the callback time-limit integration tests"
    end
end
