using BendersX
using Printf

function solve_geographic_case(instance, normalization)
    master = Master(instance; model = update_geographic_uflp_master_model!)
    oracle = normalization === :fixed ?
        GeographicUFLPDualOracle(instance) :
        GeographicUFLPDualOracle(instance; normalization = GraphNormalization(instance.graph))
    env = BendersSeq(
        master,
        oracle;
        param = BendersSeqParam(
            time_limit = 600.0,
            gap_tolerance = 1.0e-6,
            verbose = false,
        ),
    )
    wall_seconds = @elapsed log = solve!(env)
    return (
        status = env.termination_status,
        objective = env.obj_value,
        iterations = length(log.LB),
        wall_seconds,
        master_seconds = sum(log.master_time),
        oracle_seconds = sum(log.oracle_time),
    )
end

function main()
    sizes = isempty(ARGS) ? [12, 20] : parse.(Int, split(ARGS[1], ','))
    n_seeds = length(ARGS) < 2 ? 2 : parse(Int, ARGS[2])
    results = NamedTuple[]

    # Warm up both model constructions and the solver before recording timings.
    warmup = generate_geographic_uflp(5, 8, 2; seed = 0)
    solve_geographic_case(warmup, :fixed)
    solve_geographic_case(warmup, :graph)

    println("facilities,customers,cardinality,seed,normalization,status,objective,wall_s,iterations,master_s,oracle_s")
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
        for normalization in (isodd(seed) ? (:fixed, :graph) : (:graph, :fixed))
            GC.gc()
            result = solve_geographic_case(instance, normalization)
            result.status == Optimal() || error(
                "$normalization failed on facilities=$n_facilities seed=$seed: $(result.status)",
            )
            case_results[normalization] = result
            push!(results, (; n_facilities, n_customers, cardinality, seed, normalization, result...))
            @printf(
                "%d,%d,%d,%d,%s,%s,%.10f,%.4f,%d,%.4f,%.4f\n",
                n_facilities,
                n_customers,
                cardinality,
                seed,
                normalization,
                result.status,
                result.objective,
                result.wall_seconds,
                result.iterations,
                result.master_seconds,
                result.oracle_seconds,
            )
        end
        fixed = case_results[:fixed]
        graph = case_results[:graph]
        isapprox(fixed.objective, graph.objective; atol = 1.0e-5, rtol = 1.0e-7) ||
            error("normalizations disagree on objective for facilities=$n_facilities seed=$seed")
    end

    println("\nMean performance by normalization")
    for normalization in (:fixed, :graph)
        rows = filter(row -> row.normalization == normalization, results)
        @printf(
            "%s: cases=%d, wall_s=%.4f, iterations=%.2f, master_s=%.4f, oracle_s=%.4f\n",
            normalization,
            length(rows),
            sum(row.wall_seconds for row in rows) / length(rows),
            sum(row.iterations for row in rows) / length(rows),
            sum(row.master_seconds for row in rows) / length(rows),
            sum(row.oracle_seconds for row in rows) / length(rows),
        )
    end
end

main()
