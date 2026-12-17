include("geographic_graph_comparison.jl")

# Use nested customer sets so facility locations, demands of retained
# customers, and fixed costs match across the scaling experiment.
function customer_prefix(instance, m)
    data = instance.data
    return merge(instance, (;
        data = UFLPData(data.n_facilities, m, data.demands[1:m], data.fixed_costs, data.costs[:, 1:m]),
        customer_locations = instance.customer_locations[:, 1:m],
    ))
end

function lp_nonzeros(model::Model)
    return sum(all_constraints(model; include_variable_in_set_constraints = true); init = 0) do constraint
        func = constraint_object(constraint).func
        func isa VariableRef ? 1 : length(func.terms)
    end
end

function timed_lp_solves!(model)
    calls = Ref(0)
    seconds = Ref(0.0)
    if model !== nothing
        set_optimize_hook(model, function (lp; kwargs...)
            calls[] += 1
            seconds[] += @elapsed optimize!(lp; ignore_optimize_hook = true, kwargs...)
            return nothing
        end)
    end
    return (; calls, seconds)
end

function measure_customer_scaling(io, query_io, instance, seed, limit; record = true)
    master = make_master(instance)
    normalization = GraphNormalization(instance.graph)
    n, m = instance.data.n_facilities, instance.data.n_customers
    queries = fixed_queries(instance, seed)
    if record
        for query in queries
            println(query_io, join((n, m, seed, query.name, join(query.x, ':'), join(query.t, ':')), ','))
        end
        flush(query_io)
    end
    for method in (:direct_cgp, :trivial_refinement)
        typical = customer_oracle(instance)
        setup_seconds = @elapsed oracle = comparison_oracle(instance, master, method, normalization, typical)
        lp = separation_model(oracle)
        recourse = recourse_model(oracle)
        lp_stats = timed_lp_solves!(lp)
        recourse_stats = timed_lp_solves!(recourse)
        recourse_size = model_size(recourse)
        recourse_nnz = recourse === nothing ? 0 : lp_nonzeros(recourse)
        for query in queries
            typical.calls = 0
            for stats in (lp_stats, recourse_stats)
                stats.calls[] = 0
                stats.seconds[] = 0.0
            end
            seconds = @elapsed inside, cuts, _ = BendersX.generate_cuts(
                oracle, query.x, query.t; time_limit = limit,
            )
            depth = objective_value(lp)
            violation = maximum(c -> BendersX.evaluate_violation(c, query.x, query.t), cuts; init = 0.0)
            if record
                println(io, join((n, m, seed, query.name, method, inside, depth, violation, seconds,
                    lp_stats.seconds[], recourse_stats.seconds[], lp_stats.calls[], typical.calls,
                    model_size(lp)..., lp_nonzeros(lp), recourse_size..., recourse_nnz, setup_seconds), ','))
                flush(io)
            end
        end
    end
end

function customer_scaling_main()
    length(ARGS) == 4 || error("usage: geographic_customer_scaling.jl customers seeds seconds output_directory")
    customers = parse.(Int, split(ARGS[1], ','))
    seeds = parse.(Int, split(ARGS[2], ','))
    limit = parse(Float64, ARGS[3])
    output = mkpath(ARGS[4])
    warmup = generate_geographic_uflp(6, 12, 2; seed = 0)
    measure_customer_scaling(devnull, devnull, warmup, 0, limit; record = false)
    open(joinpath(output, "queries.csv"), "w") do queries
        open(joinpath(output, "customer_scaling.csv"), "w") do results
            println(queries, "facilities,customers,seed,query,x,t")
            println(results, "facilities,customers,seed,query,method,in_epigraph,lp_objective,cut_violation,seconds,separation_lp_seconds,recourse_lp_seconds,lp_solves,knapsack_calls,variables,rows_including_bounds,nonzeros_including_bounds,recourse_variables,recourse_rows_including_bounds,recourse_nonzeros_including_bounds,setup_seconds")
            for seed in seeds
                full = generate_geographic_uflp(30, maximum(customers), 8; seed)
                for m in customers
                    measure_customer_scaling(results, queries, customer_prefix(full, m), seed, limit)
                    println("Completed ", m, " customers for seed ", seed)
                    flush(stdout)
                end
            end
        end
    end
end

customer_scaling_main()
