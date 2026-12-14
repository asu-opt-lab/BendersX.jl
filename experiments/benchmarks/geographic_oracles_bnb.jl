using BendersX
using CPLEX
using JuMP
using Printf
import MathOptInterface as MOI

benchmark_optimizer() = optimizer_with_attributes(
    CPLEX.Optimizer,
    "CPXPARAM_Threads" => 1,
    "CPX_PARAM_EPRHS" => 1.0e-9,
    "CPX_PARAM_EPOPT" => 1.0e-9,
    MOI.Silent() => true,
)

mutable struct CountedBendersOracle{O <: BendersX.AbstractOracle} <: BendersX.AbstractOracle
    inner::O
    cut_counts::Vector{Int}
    query_x::Vector{Vector{Float64}}
    is_in_L::Vector{Bool}
    oracle_seconds::Vector{Float64}
    trace_dcglp::Bool
end

function BendersX.generate_cuts(
    oracle::CountedBendersOracle,
    x_value::Vector{Float64},
    t_value::Vector{Float64};
    tol_normalize = 1.0,
    time_limit = 3600.0,
)
    started = time()
    call_id = length(oracle.cut_counts) + 1
    oracle.trace_dcglp && println("ORACLE_PROFILE_START,", call_id)
    result = BendersX.generate_cuts(
        oracle.inner,
        x_value,
        t_value;
        tol_normalize,
        time_limit,
    )
    push!(oracle.cut_counts, length(result[2]))
    push!(oracle.query_x, copy(x_value))
    push!(oracle.is_in_L, result[1])
    push!(oracle.oracle_seconds, time() - started)
    oracle.trace_dcglp && println("ORACLE_PROFILE_END,", call_id, ",", time() - started)
    return result
end

function build_geographic_bnb_oracle(
    master,
    instance,
    method;
    dcglp_verbose = false,
    only_violated_dcglp = false,
)
    if method === :knapsack_slim
        return UFLKnapsackOracle(
            instance.data;
            # Lazy cuts must separate the incumbent. Restrict the averaged
            # cut to violated customer cuts so its violation remains positive.
            param = UFLKnapsackOracleParam(
                slim = true,
                add_only_violated_cuts = true,
            ),
        )
    elseif method === :dual_graph
        return GeographicUFLPDualOracle(
            instance;
            normalization = GraphNormalization(instance.graph),
            optimizer = benchmark_optimizer(),
        )
    elseif method === :split_graph
        knapsack_oracle = UFLKnapsackOracle(
            instance.data;
            param = UFLKnapsackOracleParam(
                slim = false,
                # This filters customer cuts added at each disjunctive point
                # to those violated there, keeping the DCGLP master smaller.
                add_only_violated_cuts = only_violated_dcglp,
            ),
        )
        return SplitOracle(
            master,
            (knapsack_oracle, knapsack_oracle);
            normalization = GraphNormalization(instance.graph),
            param = SplitOracleParam(
                dcglp_param = DcglpParam(
                    optimizer = benchmark_optimizer(),
                    verbose = dcglp_verbose,
                ),
                split_index_selection_rule = TrivialSplit(),
                disjunctive_cut_append_rule = NoDisjunctiveCuts(),
                add_benders_cuts_to_master = 0,
                strengthened = false,
                lift = false,
                fallback_to_typical_cuts = false,
            ),
        )
    end
    throw(ArgumentError("unknown geographic B&B method: $method"))
end

function solve_geographic_bnb_case(
    instance,
    method;
    time_limit = 600.0,
    user_cut_frequency = 0,
    dcglp_verbose = false,
    only_violated_dcglp = false,
)
    master = Master(
        instance;
        model = update_geographic_uflp_master_model!,
        optimizer = benchmark_optimizer(),
    )
    inner_oracle = build_geographic_bnb_oracle(
        master,
        instance,
        method;
        dcglp_verbose,
        only_violated_dcglp,
    )
    oracle = CountedBendersOracle(
        inner_oracle,
        Int[],
        Vector{Float64}[],
        Bool[],
        Float64[],
        dcglp_verbose,
    )
    user_callback = user_cut_frequency > 0 ? UserCallback(
        oracle;
        param = UserCallbackParam(frequency = user_cut_frequency),
    ) : NoUserCallback()
    env = BendersBnB(
        master;
        lazy_callback = LazyCallback(oracle),
        user_callback,
        param = BendersBnBParam(
            time_limit = time_limit,
            gap_tolerance = 1.0e-6,
            verbose = false,
        ),
    )
    wall_seconds = @elapsed summary = solve!(env)
    solver_seconds = max(0.0, wall_seconds - sum(oracle.oracle_seconds))
    return (
        status = env.termination_status,
        objective = env.obj_value,
        node_count = only(summary.node_count),
        objective_bound = only(summary.obj_bound),
        relative_gap = only(summary.rel_gap),
        lazy_cuts = only(summary.n_lazy_cuts),
        user_cuts = only(summary.n_user_cuts),
        callback_calls = length(oracle.cut_counts),
        generated_cuts = sum(oracle.cut_counts),
        submitted_cuts = sum(
            oracle.is_in_L[i] ? 0 : oracle.cut_counts[i]
            for i in eachindex(oracle.cut_counts)
        ),
        one_cut_each = all(==(1), oracle.cut_counts),
        converged = env.termination_status == Optimal(),
        wall_seconds,
        oracle_seconds = sum(oracle.oracle_seconds),
        solver_seconds,
        callbacks = [
            (
                callback = i,
                x = oracle.query_x[i],
                cuts = oracle.cut_counts[i],
                is_in_L = oracle.is_in_L[i],
                oracle_seconds = oracle.oracle_seconds[i],
            ) for i in eachindex(oracle.cut_counts)
        ],
    )
end

function print_bnb_result(n_facilities, n_customers, cardinality, seed, method, result)
    @printf(
        "SUMMARY,%d,%d,%d,%d,%s,%s,%d,%.10f,%.10f,%.6g,%d,%d,%d,%d,%d,%s,%.4f,%.4f,%.4f\n",
        n_facilities,
        n_customers,
        cardinality,
        seed,
        method,
        result.status,
        result.node_count,
        result.objective_bound,
        result.objective,
        result.relative_gap,
        result.lazy_cuts,
        result.user_cuts,
        result.callback_calls,
        result.generated_cuts,
        result.submitted_cuts,
        result.one_cut_each,
        result.wall_seconds,
        result.solver_seconds,
        result.oracle_seconds,
    )
    for row in result.callbacks
        @printf(
            "CALLBACK,%d,%d,%d,%d,%s,%d,%s,%d,%s,%.6f\n",
            n_facilities,
            n_customers,
            cardinality,
            seed,
            method,
            row.callback,
            join(row.x, ':'),
            row.cuts,
            row.is_in_L,
            row.oracle_seconds,
        )
    end
end

function main()
    n_facilities = isempty(ARGS) ? 20 : parse(Int, ARGS[1])
    n_seeds = length(ARGS) < 2 ? 1 : parse(Int, ARGS[2])
    time_limit = length(ARGS) < 3 ? 600.0 : parse(Float64, ARGS[3])
    user_cut_frequency = length(ARGS) < 4 ? 0 : parse(Int, ARGS[4])
    requested_method = length(ARGS) < 5 ? "all" : ARGS[5]
    dcglp_verbose = length(ARGS) < 6 ? false : parse(Bool, ARGS[6])
    only_violated_dcglp = length(ARGS) < 7 ? false : parse(Bool, ARGS[7])
    all_methods = (:knapsack_slim, :dual_graph, :split_graph)
    methods = requested_method == "all" ? all_methods :
        (Symbol(requested_method),)
    all(method -> method in all_methods, methods) ||
        throw(ArgumentError("method must be all or one of $(all_methods)"))
    results = NamedTuple[]

    println("# SUMMARY: facilities,customers,cardinality,seed,method,status,node_count,obj_bound,obj_val,rel_gap,n_lazy_cuts,n_user_cuts,callback_calls,generated_cuts,submitted_cuts,one_cut_each,wall_s,solver_s,oracle_s")
    println("# CALLBACK: facilities,customers,cardinality,seed,method,callback_id,x,cuts,is_in_L,oracle_s")
    flush(stdout)
    for seed in 1:n_seeds
        cardinality = max(2, cld(n_facilities, 4))
        n_customers = 2 * n_facilities
        instance = generate_geographic_uflp(
            n_facilities,
            n_customers,
            cardinality;
            seed,
        )
        for method in methods
            GC.gc()
            result = solve_geographic_bnb_case(
                instance,
                method;
                time_limit,
                user_cut_frequency,
                dcglp_verbose,
                only_violated_dcglp,
            )
            push!(results, (; n_facilities, n_customers, cardinality, seed, method, result...))
            print_bnb_result(n_facilities, n_customers, cardinality, seed, method, result)
            flush(stdout)
        end
    end

    println("\nMEAN,method,cases,callbacks,generated_cuts,wall_s,solver_s,oracle_s")
    for method in methods
        rows = filter(row -> row.method == method, results)
        @printf(
            "MEAN,%s,%d,%.2f,%.2f,%.4f,%.4f,%.4f\n",
            method,
            length(rows),
            sum(row.callback_calls for row in rows) / length(rows),
            sum(row.generated_cuts for row in rows) / length(rows),
            sum(row.wall_seconds for row in rows) / length(rows),
            sum(row.solver_seconds for row in rows) / length(rows),
            sum(row.oracle_seconds for row in rows) / length(rows),
        )
    end
end

main()
