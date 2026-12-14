using BendersX
using HiGHS
using JuMP
using Printf
import MathOptInterface as MOI

benchmark_optimizer() = optimizer_with_attributes(HiGHS.Optimizer, MOI.Silent() => true)

mutable struct CountedOracle{O <: BendersX.AbstractOracle} <: BendersX.AbstractOracle
    inner::O
    cut_counts::Vector{Int}
    query_x::Vector{Vector{Float64}}
end

function BendersX.generate_cuts(
    oracle::CountedOracle,
    x_value::Vector{Float64},
    t_value::Vector{Float64};
    tol_normalize = 1.0,
    time_limit = 3600.0,
)
    result = BendersX.generate_cuts(
        oracle.inner,
        x_value,
        t_value;
        tol_normalize,
        time_limit,
    )
    push!(oracle.cut_counts, length(result[2]))
    push!(oracle.query_x, copy(x_value))
    return result
end

function solve_geographic_case(instance, method)
    master = Master(
        instance;
        model = update_geographic_uflp_master_model!,
        optimizer = benchmark_optimizer(),
    )
    inner_oracle = if method === :knapsack_slim
        UFLKnapsackOracle(
            instance.data;
            param = UFLKnapsackOracleParam(slim = true),
        )
    elseif method === :dual_graph
        GeographicUFLPDualOracle(
            instance;
            normalization = GraphNormalization(instance.graph),
            optimizer = benchmark_optimizer(),
        )
    elseif method === :split_graph
        knapsack_oracle = UFLKnapsackOracle(
            instance.data;
            param = UFLKnapsackOracleParam(slim = false),
        )
        SplitOracle(
            master,
            (knapsack_oracle, knapsack_oracle);
            normalization = GraphNormalization(instance.graph),
            param = SplitOracleParam(
                dcglp_param = DcglpParam(
                    optimizer = benchmark_optimizer(),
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
    else
        throw(ArgumentError("unknown geographic benchmark method: $method"))
    end
    counted_oracle = CountedOracle(inner_oracle, Int[], Vector{Float64}[])
    env = BendersSeq(
        master,
        counted_oracle;
        param = BendersSeqParam(
            time_limit = 600.0,
            gap_tolerance = 1.0e-6,
            halt_limit = 10,
            iter_limit = typemax(Int),
            verbose = false,
        ),
    )
    wall_seconds = @elapsed log = solve!(env)

    length(log.LB) == length(counted_oracle.cut_counts) || error(
        "oracle call count does not match Benders iteration count for $method",
    )
    per_iteration = [
        (
            iteration = i,
            x = counted_oracle.query_x[i],
            cuts = counted_oracle.cut_counts[i],
            master_seconds = log.master_time[i],
            oracle_seconds = log.oracle_time[i],
            total_seconds = log.total_time[i],
            lower_bound = log.LB[i],
            upper_bound = log.UB[i],
            gap = log.gap[i],
        ) for i in eachindex(log.LB)
    ]
    gap_converged = !isempty(log.LB) && log.gap[end] <= 1.0e-6

    return (
        status = env.termination_status,
        objective = env.obj_value,
        iterations = length(log.LB),
        gap_converged,
        one_cut_each = all(==(1), counted_oracle.cut_counts),
        wall_seconds,
        master_seconds = sum(log.master_time),
        oracle_seconds = sum(log.oracle_time),
        per_iteration,
    )
end

function print_case_result(n_facilities, n_customers, cardinality, seed, method, result)
    @printf(
        "SUMMARY,%d,%d,%d,%d,%s,%s,%.10f,%d,%s,%s,%.4f,%.4f,%.4f\n",
        n_facilities,
        n_customers,
        cardinality,
        seed,
        method,
        result.status,
        result.objective,
        result.iterations,
        result.one_cut_each,
        result.gap_converged,
        result.wall_seconds,
        result.master_seconds,
        result.oracle_seconds,
    )
    for row in result.per_iteration
        @printf(
            "ITER,%d,%d,%d,%d,%s,%d,%s,%d,%.6f,%.6f,%.6f,%.10f,%.10f,%.6g\n",
            n_facilities,
            n_customers,
            cardinality,
            seed,
            method,
            row.iteration,
            join(row.x, ':'),
            row.cuts,
            row.master_seconds,
            row.oracle_seconds,
            row.total_seconds,
            row.lower_bound,
            row.upper_bound,
            row.gap,
        )
    end
end

function main()
    sizes = isempty(ARGS) ? [20] : parse.(Int, split(ARGS[1], ','))
    n_seeds = length(ARGS) < 2 ? 1 : parse(Int, ARGS[2])
    results = NamedTuple[]
    methods = (:knapsack_slim, :dual_graph, :split_graph)

    println("record,facilities,customers,cardinality,seed,method,iteration,x_or_status,cut_count,master_s,oracle_s,total_s,LB,UB,gap")
    flush(stdout)
    for n_facilities in sizes, seed in 1:n_seeds
        n_customers = 2 * n_facilities
        cardinality = max(2, cld(n_facilities, 4))
        instance = generate_geographic_uflp(
            n_facilities,
            n_customers,
            cardinality;
            seed,
        )
        case_results = Dict{Symbol,Any}()
        method_order = isodd(seed) ? methods : reverse(methods)
        for method in method_order
            GC.gc()
            result = solve_geographic_case(instance, method)
            case_results[method] = result
            push!(results, (; n_facilities, n_customers, cardinality, seed, method, result...))
            print_case_result(n_facilities, n_customers, cardinality, seed, method, result)
            flush(stdout)
        end

        for method in methods
            result = case_results[method]
            if !result.one_cut_each
                @warn "$method did not return exactly one cut at every candidate" facilities = n_facilities seed = seed cut_counts = getfield.(result.per_iteration, :cuts)
            end
        end
        reference = case_results[first(methods)]
        for method in methods[2:end]
            isapprox(reference.objective, case_results[method].objective; atol = 1.0e-5, rtol = 1.0e-7) ||
                @warn "methods have different incumbent objectives" facilities = n_facilities seed = seed reference_method = first(methods) reference_objective = reference.objective method = method candidate_objective = case_results[method].objective
        end
    end

    println("\nMEAN,method,cases,iterations,gap_converged_cases,one_cut_cases,wall_s,master_s,oracle_s")
    for method in methods
        rows = filter(row -> row.method == method, results)
        @printf(
            "MEAN,%s,%d,%.2f,%d,%d,%.4f,%.4f,%.4f\n",
            method,
            length(rows),
            sum(row.iterations for row in rows) / length(rows),
            count(row -> row.gap_converged, rows),
            count(row -> row.one_cut_each, rows),
            sum(row.wall_seconds for row in rows) / length(rows),
            sum(row.master_seconds for row in rows) / length(rows),
            sum(row.oracle_seconds for row in rows) / length(rows),
        )
    end
end

main()
