include("geographic_oracles_bnb.jl")
using LinearAlgebra

const GRAPH_METHODS = (:knapsack, :direct_cgp, :trivial_refinement, :split_refinement)

mutable struct CountedUFLP <: BendersX.AbstractTypicalOracle
    inner::UFLKnapsackOracle
    calls::Int
end

BendersX.auxiliary_dimension(oracle::CountedUFLP) = BendersX.auxiliary_dimension(oracle.inner)

function BendersX.generate_cuts(oracle::CountedUFLP, x::Vector{Float64}, t::Vector{Float64}; kwargs...)
    oracle.calls += 1
    return BendersX.generate_cuts(oracle.inner, x, t; kwargs...)
end

customer_oracle(instance) = CountedUFLP(
    UFLKnapsackOracle(instance.data;
        param = UFLKnapsackOracleParam(slim = false, add_only_violated_cuts = true)),
    0,
)

# The extended graph-distance reference contains the assignment formulation
# of both branches of the split.
function direct_disjunctive_cgp(instance, normalization, split_index)
    data = instance.data
    n, m = data.n_facilities, data.n_customers
    branches = 1:2
    lp = Model(benchmark_optimizer())
    @variable(lp, lambda[branches] >= 0)
    @variable(lp, x[1:n, branches] >= 0)
    @variable(lp, assignment[1:n, 1:m, branches] >= 0)
    @variable(lp, t[1:m, branches])
    @variable(lp, sx[1:n])
    @variable(lp, st[1:m])
    @variable(lp, tau)
    @constraint(lp, sum(lambda) == 1)
    @constraint(lp, [b in branches], sum(x[:, b]) == instance.cardinality * lambda[b])
    @constraint(lp, [i in 1:n, b in branches], x[i, b] <= lambda[b])
    @constraint(lp, x[split_index, 1] == lambda[1])
    @constraint(lp, x[split_index, 2] == 0)
    @constraint(lp, [j in 1:m, b in branches], sum(assignment[:, j, b]) == lambda[b])
    @constraint(lp, [i in 1:n, j in 1:m, b in branches], assignment[i, j, b] <= x[i, b])
    @constraint(lp, [j in 1:m, b in branches],
        t[j, b] >= sum(data.costs[i, j] * data.demands[j] * assignment[i, j, b] for i in 1:n))
    @constraint(lp, conx[i in 1:n], sum(x[i, :]) - sx[i] == 0)
    @constraint(lp, cont[j in 1:m], sum(t[j, :]) - st[j] == 0)
    @objective(lp, Min, tau)
    BendersX.add_graph_normalization_constraints!(normalization, lp, tau, sx, st)
    return lp
end

struct DirectDisjunctiveReference <: BendersX.AbstractOracle
    model::Model
    typical::CountedUFLP
    normalization::GraphNormalization
end

# Let CPLEX stop the master normally at its deadline so it preserves its
# incumbent and bound. An in-progress callback may finish just after the cap.
struct MasterTimedOracle{T <: BendersX.AbstractOracle} <: BendersX.AbstractOracle
    inner::T
end

function BendersX.generate_cuts(
    oracle::MasterTimedOracle, x::Vector{Float64}, t::Vector{Float64};
    tol_normalize = 1.0, time_limit = 3600.0,
)
    return BendersX.generate_cuts(oracle.inner, x, t; tol_normalize, time_limit = max(1.0, time_limit))
end

function BendersX.generate_cuts(
    oracle::DirectDisjunctiveReference, x::Vector{Float64}, t::Vector{Float64};
    tol_normalize = 1.0, time_limit = 3600.0,
)
    started = time()
    model = oracle.model
    BendersX.update_dcglp_for_candidate!(oracle.normalization, model, x, t)
    set_time_limit_sec(model, time_limit)
    optimize!(model)
    status = termination_status(model)
    status == MOI.TIME_LIMIT && throw(BendersX.TimeLimitException("Direct CGP reached its time limit."))
    status == MOI.OPTIMAL || throw(BendersX.UnexpectedModelStatusException("Direct CGP returned $status."))
    depth = objective_value(model)
    a, c = dual.(model[:conx]), dual.(model[:cont])
    intercept = depth - dot(a, x) - dot(c, t)
    scale = BendersX.disjunctive_cut_normalization_value(oracle.normalization, model, a, c)
    cut = BendersX.Hyperplane(a ./ scale, c ./ scale, intercept / scale)
    _, _, values = BendersX.generate_cuts(oracle.typical, x, t;
        tol_normalize, time_limit = BendersX.get_sec_remaining(started, time_limit))
    return depth <= 1e-9, [cut], values
end

function comparison_oracle(instance, master, method, normalization, typical)
    method === :knapsack && return typical
    method === :direct_cgp && return GeographicUFLPDualOracle(instance; normalization, optimizer = benchmark_optimizer())
    return SplitOracle(master, (typical, typical); normalization,
        param = SplitOracleParam(;
            dcglp_param = DcglpParam(optimizer = benchmark_optimizer(),
                gap_tolerance = 1e-8, halt_limit = 250, iter_limit = 250, verbose = false),
            split_index_selection_rule = method === :split_refinement ? MostFractional() : TrivialSplit(),
            disjunctive_cut_append_rule = NoDisjunctiveCuts(),
            add_benders_cuts_to_master = 0,
            strengthened = false,
            fallback_to_typical_cuts = false,
        ),
    )
end

make_master(instance) = Master(instance; model = update_geographic_uflp_master_model!, optimizer = benchmark_optimizer())

function fixed_queries(instance, seed)
    n, k = instance.data.n_facilities, instance.cardinality
    rng = MersenneTwister(seed)
    integer_x = Float64.(in.(1:n, Ref(Set(randperm(rng, n)[1:k]))))
    other_x = Float64.(in.(1:n, Ref(Set(randperm(rng, n)[1:k]))))
    typical = customer_oracle(instance)
    points = [
        ("uniform_deficit", fill(k / n, n), 0.5),
        ("uniform_boundary", fill(k / n, n), 1.0),
        ("mixed_fractional", 0.4 .* integer_x .+ 0.6 .* other_x, 0.9),
        ("integer_deficit", integer_x, 0.5),
    ]
    return map(points) do (name, x, multiplier)
        _, _, q = BendersX.generate_cuts(typical, x, zeros(instance.data.n_customers))
        (; name, x, t = multiplier .* q)
    end
end

model_size(::Nothing) = (0, 0)
model_size(model::Model) = (num_variables(model), num_constraints(model; count_variable_in_set_constraints = true))
separation_model(::CountedUFLP) = nothing
separation_model(oracle::GeographicUFLPDualOracle) = oracle.model
separation_model(oracle::SplitOracle) = oracle.dcglp
recourse_model(::BendersX.AbstractOracle) = nothing
recourse_model(oracle::GeographicUFLPDualOracle) = oracle.recourse_model

function count_lp_solves!(model)
    count = Ref(0)
    if model !== nothing
        set_optimize_hook(model, function (lp; kwargs...)
            count[] += 1
            return optimize!(lp; ignore_optimize_hook = true, kwargs...)
        end)
    end
    return count
end

function measure_fixed(io, query_io, instance, seed, limit; record = true)
    master = make_master(instance)
    normalization = GraphNormalization(instance.graph)
    tracked = map(GRAPH_METHODS) do method
        typical = customer_oracle(instance)
        setup_seconds = @elapsed oracle = comparison_oracle(instance, master, method, normalization, typical)
        model = separation_model(oracle)
        recourse = recourse_model(oracle)
        (; method, typical, oracle, model, recourse, lp_solves = count_lp_solves!(model),
            recourse_solves = count_lp_solves!(recourse), setup_seconds)
    end
    n, m = instance.data.n_facilities, instance.data.n_customers
    for (index, query) in enumerate(fixed_queries(instance, seed))
        (; x, t) = query
        rng_seed = 1_000 * seed + index
        Random.seed!(rng_seed)
        phi, _ = BendersX.select_disjunctive_inequality(x, MostFractional())
        split_index = findfirst(!iszero, phi)
        setup_seconds = @elapsed reference = direct_disjunctive_cgp(instance, normalization, split_index)
        reference_typical = customer_oracle(instance)
        direct = DirectDisjunctiveReference(reference, reference_typical, normalization)
        reference_lp_solves = count_lp_solves!(reference)
        reference_seconds = @elapsed _, reference_cuts, _ = BendersX.generate_cuts(direct, x, t; time_limit = limit)
        disjunctive_depth = max(0.0, objective_value(reference))
        runs = map(tracked) do run
            Random.seed!(rng_seed)
            run.lp_solves[] = 0
            run.recourse_solves[] = 0
            run.typical.calls = 0
            seconds = @elapsed inside, cuts, _ = BendersX.generate_cuts(run.oracle, x, t; time_limit = limit)
            raw = maximum(cut -> BendersX.evaluate_violation(cut, x, t), cuts; init = 0.0)
            depth = if run.method === :knapsack
                maximum(cuts; init = 0.0) do cut
                    scale = BendersX.disjunctive_cut_normalization_value(normalization,
                        tracked[2].model, collect(cut.a_x), collect(cut.a_t))
                    BendersX.evaluate_violation(cut, x, t) / scale
                end
            else
                raw
            end
            (; run.method, inside, raw, depth, seconds, calls = run.typical.calls,
                lp_solves = run.lp_solves[], size = model_size(run.model),
                recourse_solves = run.recourse_solves[], recourse_size = model_size(run.recourse),
                run.setup_seconds)
        end
        base_depth = runs[2].depth
        if record
            println(query_io, join((n, m, seed, query.name, split_index, join(x, ':'), join(t, ':')), ','))
            for run in runs
                expected = run.method === :split_refinement ? disjunctive_depth : base_depth
                println(io, join((n, m, seed, query.name, split_index, run.method, run.inside,
                    run.raw, run.depth, expected, expected - run.depth, run.seconds,
                    run.calls, run.lp_solves, run.size..., run.recourse_solves, run.recourse_size...,
                    run.setup_seconds), ','))
            end
            println(io, join((n, m, seed, query.name, split_index, :direct_disjunctive_reference,
                disjunctive_depth <= 1e-9, BendersX.evaluate_violation(only(reference_cuts), x, t), disjunctive_depth,
                disjunctive_depth, 0.0, reference_seconds, reference_typical.calls, reference_lp_solves[],
                model_size(reference)..., 0, 0, 0, setup_seconds), ','))
        end
    end
end

function measure_bnb(io, instance, seed, method, limit, root_only; record = true)
    Random.seed!(seed)
    master = make_master(instance)
    model = BendersX.master_model(master)
    if root_only
        set_optimizer_attribute(model, "CPXPARAM_MIP_Limits_Nodes", 0)
    end
    typical = customer_oracle(instance)
    normalization = GraphNormalization(instance.graph)
    setup_seconds = @elapsed inner = comparison_oracle(instance, master, method, normalization, typical)
    counter = CountedBendersOracle(MasterTimedOracle(inner),
        Int[], Vector{Float64}[], Bool[], Float64[], false)
    env = BendersBnB(master; lazy_callback = LazyCallback(counter),
        user_callback = UserCallback(counter; param = UserCallbackParam(frequency = 10)),
        param = BendersBnBParam(time_limit = limit, gap_tolerance = 1e-6, verbose = false))
    wall_seconds = @elapsed summary = solve!(env)
    if record
        submitted = sum((counter.cut_counts[i] for i in eachindex(counter.cut_counts) if !counter.is_in_L[i]); init = 0)
        incumbent = has_values(model) ? objective_value(model) : Inf
        println(io, join((instance.data.n_facilities, instance.data.n_customers, seed, method,
            root_only ? :root : :full, termination_status(model), root_only ? :root_probe : env.termination_status,
            only(summary.obj_bound), incumbent, only(summary.rel_gap), only(summary.node_count),
            submitted, length(counter.cut_counts), typical.calls, sum(counter.oracle_seconds),
            wall_seconds, setup_seconds), ','))
        flush(io)
    end
end

function graph_comparison_main()
    length(ARGS) == 4 || error("usage: geographic_graph_comparison.jl facilities seeds seconds output_directory")
    sizes = parse.(Int, split(ARGS[1], ','))
    seeds = parse.(Int, split(ARGS[2], ','))
    limit = parse(Float64, ARGS[3])
    output = mkpath(ARGS[4])
    small = generate_geographic_uflp(6, 12, 2; seed = 0)
    measure_fixed(devnull, devnull, small, 0, limit; record = false)
    for method in GRAPH_METHODS, root_only in (true, false)
        measure_bnb(devnull, small, 0, method, limit, root_only; record = false)
    end
    open(joinpath(output, "queries.csv"), "w") do queries
        open(joinpath(output, "fixed_queries.csv"), "w") do fixed
            open(joinpath(output, "branch_and_cut.csv"), "w") do bnb
                println(queries, "facilities,customers,seed,query,split_index,x,t")
                println(fixed, "facilities,customers,seed,query,split_index,method,in_target,raw_violation,normalized_violation,reference_depth,depth_shortfall,seconds,base_calls,lp_solves,variables,rows_including_bounds,recourse_lp_solves,recourse_variables,recourse_rows_including_bounds,setup_seconds")
                println(bnb, "facilities,customers,seed,method,scope,solver_status,benders_status,bound,objective,gap,nodes,submitted_cuts,callbacks,base_calls,separation_seconds,wall_seconds,setup_seconds")
                for n in sizes, seed in seeds
                    instance = generate_geographic_uflp(n, 2 * n, max(2, cld(n, 4)); seed)
                    measure_fixed(fixed, queries, instance, seed, limit)
                    flush(fixed)
                    flush(queries)
                    println("Fixed queries completed for ", n, " facilities and seed ", seed)
                    flush(stdout)
                    for method in GRAPH_METHODS, root_only in (true, false)
                        measure_bnb(bnb, instance, seed, method, limit, root_only)
                    end
                end
            end
        end
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && graph_comparison_main()
