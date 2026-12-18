include(joinpath(@__DIR__, "..", "geographic_graph_comparison.jl"))

output = isempty(ARGS) ?
    joinpath(@__DIR__, "..", "results", "geographic_paper_fractional_split_bnb") : only(ARGS)
mkpath(output)
limit = 120.0
warmup = generate_geographic_uflp(6, 12, 2; seed = 1)
measure_fixed(devnull, devnull, warmup, 1, limit; record = false, slim_knapsack = true)

open(joinpath(output, "queries.csv"), "w") do queries
    open(joinpath(output, "fixed_queries.csv"), "w") do fixed
        println(queries, "facilities,customers,seed,query,split_index,x,t")
        println(fixed, join((
            "facilities", "customers", "seed", "query", "split_index", "method",
            "in_target", "raw_violation", "normalized_violation", "reference_depth",
            "depth_shortfall", "seconds", "base_calls", "lp_solves", "variables",
            "rows_including_bounds", "recourse_lp_solves", "recourse_variables",
            "recourse_rows_including_bounds", "setup_seconds",
        ), ','))
        for (facilities, customers) in ((30, 60), (30, 120), (40, 80)), seed in (2, 3)
            instance = generate_geographic_uflp(facilities, customers, cld(facilities, 4); seed)
            measure_fixed(fixed, queries, instance, seed, limit; slim_knapsack = true)
            flush(fixed)
            flush(queries)
        end
    end
end
