using BendersX, JuMP, CPLEX, Random, CSV, DataFrames, YAML
import BendersX: AbstractLazyCallback, AbstractMaster, AbstractNormalization, AbstractTypicalOracle,
    BendersBnBLog, DcglpState,
    DcglpLog, Hyperplane, add_normalization_constraint!, auxiliary_dimension, auxiliary_variables,
    disjunctive_cut_normalization_value, generate_cuts, is_applicable, lazy_callback,
    linking_variables, master_model,
    update_dcglp_for_candidate!, update_dcglp_upper_bound_and_gap!

# Per-run counters are shared by the sequential master callback and its
# independent recourse LPs. Atomic component counters also cover interrupted batches.
struct WorkCounts
    batches::Threads.Atomic{Int}
    components::Threads.Atomic{Int}
    component_ns::Threads.Atomic{Int}
end
WorkCounts() = WorkCounts(Threads.Atomic{Int}(0), Threads.Atomic{Int}(0), Threads.Atomic{Int}(0))

struct MeasuredLazy <: AbstractLazyCallback
    base::LazyCallback
    started::Float64
    history::Vector{NamedTuple}
end

function cplex_callback_metric(cb_data, key)
    value = Ref{Cdouble}()
    code = CPLEX.CPXcallbackgetinfodbl(cb_data, key, value)
    return code == 0 && isfinite(value[]) && abs(value[]) < CPLEX.CPX_INFBOUND ?
        value[] : missing
end

function lazy_callback(cb_data, master::AbstractMaster, log::BendersBnBLog,
    param::BendersBnBParam, callback::MeasuredLazy)
    incumbent = cplex_callback_metric(cb_data, CPLEX.CPXCALLBACKINFO_BEST_SOL)
    bound = cplex_callback_metric(cb_data, CPLEX.CPXCALLBACKINFO_BEST_BND)
    node = BendersX.callback_node_count(cb_data, master_model(master))
    push!(callback.history, (; elapsed=time()-callback.started, node, incumbent, bound,
        event="integer_callback"))
    return lazy_callback(cb_data, master, log, param, callback.base)
end

struct MeasuredRecourse{O} <: AbstractTypicalOracle
    base::O
    counts::WorkCounts
    batches::Int
    components::Int
end

auxiliary_dimension(oracle::MeasuredRecourse) = auxiliary_dimension(oracle.base)

function generate_cuts(oracle::MeasuredRecourse, x::Vector{Float64}, t::Vector{Float64}; kwargs...)
    start = time_ns()
    Threads.atomic_add!(oracle.counts.batches, oracle.batches)
    Threads.atomic_add!(oracle.counts.components, oracle.components)
    try
        return generate_cuts(oracle.base, x, t; kwargs...)
    finally
        if oracle.components > 0
            Threads.atomic_add!(oracle.counts.component_ns, Int(time_ns() - start))
        end
    end
end

mutable struct MeasuredNormalization{N} <: AbstractNormalization
    base::N
    rounds::Int
    lp_seconds::Float64
    last_depth::Float64
    certified::Bool
end
MeasuredNormalization(base) = MeasuredNormalization(base, 0, 0.0, NaN, false)

function add_normalization_constraint!(n::MeasuredNormalization, master::AbstractMaster,
    model::Model, tau::VariableRef, sx::AbstractVector{VariableRef}, st::AbstractVector{VariableRef})
    return add_normalization_constraint!(n.base, master, model, tau, sx, st)
end

function is_applicable(n::MeasuredNormalization, oracle::BendersX.AbstractDisjunctiveOracle,
    x::Vector{Float64}, t::Vector{Float64})
    return is_applicable(n.base, oracle, x, t)
end

function update_dcglp_for_candidate!(n::MeasuredNormalization, model::Model,
    x::Vector{Float64}, t::Vector{Float64})
    n.last_depth = NaN
    n.certified = false
    return update_dcglp_for_candidate!(n.base, model, x, t)
end

function update_dcglp_upper_bound_and_gap!(n::MeasuredNormalization, state::DcglpState,
    log::DcglpLog, t::Vector{Float64})
    n.rounds += 1
    n.lp_seconds += state.master_time
    n.last_depth = state.LB
    n.certified = all(state.is_in_L) &&
        all(weight -> weight == 0.0 || weight >= 1e-9, state.values[:ω_0])
    return update_dcglp_upper_bound_and_gap!(n.base, state, log, t)
end

function disjunctive_cut_normalization_value(n::MeasuredNormalization, model::Model,
    x::Vector{Float64}, t::Vector{Float64})
    return disjunctive_cut_normalization_value(n.base, model, x, t)
end

function cplex_optimizer(threads; display=0, seed=1)
    return optimizer_with_attributes(CPLEX.Optimizer,
        "CPXPARAM_Threads" => threads,
        "CPXPARAM_MIP_Tolerances_Integrality" => 1e-9,
        "CPXPARAM_Simplex_Tolerances_Feasibility" => 1e-9,
        "CPXPARAM_Simplex_Tolerances_Optimality" => 1e-9,
        "CPXPARAM_Emphasis_Numerical" => 1,
        "CPXPARAM_RandomSeed" => seed,
        "CPXPARAM_MIP_Display" => display,
        "CPXPARAM_MIP_Interval" => 100,
        MOI.Silent() => (display == 0),
    )
end

function build_recourse(master, data::UFLPData, counts, optimizer)
    oracle = UFLKnapsackOracle(data; param=UFLKnapsackOracleParam(add_only_violated_cuts=true))
    return MeasuredRecourse(oracle, counts, 1, data.n_customers)
end

function build_recourse(master, data::SNIPData, counts, optimizer)
    children = [
        MeasuredRecourse(ClassicalOracle(data, master; model=update_sub_model!,
            subproblem_idx=i, optimizer), counts, 0, 1)
        for i in 1:data.num_scenarios
    ]
    return MeasuredRecourse(SeparableOracle(master, children), counts, 1, 0)
end

function make_split(master, data, counts, lp, threads, limit, family, separation;
    lift, strengthen, exact=false, seed=1)
    name = family["normalization"]
    base = if name == "reverse_polar"
        ReversePolarNormalization(core_direction_x=zeros(length(linking_variables(master))),
            core_direction_t=ones(length(auxiliary_variables(master))))
    elseif name == "infinity_distance"
        LpDistanceNormalization(Inf)
    else
        error("Unknown study normalization: $name")
    end
    normalization = MeasuredNormalization(base)
    dcglp = DcglpParam(optimizer=cplex_optimizer(threads; seed),
        time_limit=exact ? limit : min(separation["time_limit"], limit),
        gap_tolerance=exact ? -1.0 : separation["gap_tolerance"],
        halt_limit=exact ? typemax(Int) : separation["halt_limit"],
        iter_limit=exact ? typemax(Int) : separation["iteration_limit"], verbose=false)
    param = SplitOracleParam(; dcglp_param=dcglp,
        split_index_selection_rule=LargestFractional(),
        disjunctive_cut_append_rule=AllDisjunctiveCuts(),
        add_benders_cuts_to_master=2, fraction_of_benders_cuts_to_master=family["byproduct_fraction"],
        reuse_dcglp=family["reuse_dcglp"], strengthened=strengthen, lift, zero_tol=1e-9)
    pair = ntuple(_ -> build_recourse(master, data, counts, lp), 2)
    return SplitOracle(master, pair; normalization, param)
end

function split_pool(oracle::SplitOracle, x, t; kwargs...)
    old_count = length(oracle.disjunctive_cuts)
    inside, cuts, values = generate_cuts(oracle, x, t; kwargs...)
    disjunctive = oracle.disjunctive_cuts[old_count+1:end]
    byproducts = inside ? Hyperplane[] :
        filter(cut -> !any(candidate -> cut === candidate, disjunctive), cuts)
    return inside, byproducts, disjunctive, values
end

function cut_event(events, x, t, method, elapsed, ordinary, split, rounds, lp_time, dimensions;
    completed=true)
    rows, columns = dimensions
    violation = isempty(split) ? missing : maximum(h -> BendersX.evaluate_violation(h, x, t), split)
    push!(events, (; method, elapsed, completed, ordinary_cuts=length(ordinary),
        split_generated=length(split), rounds, lp_time, dcglp_rows=rows, dcglp_columns=columns,
        split_violation=violation))
end

struct FractionalRecourse{O} <: AbstractTypicalOracle
    base::O
    fraction::Float64
    events::Vector{NamedTuple}
end

function generate_cuts(oracle::FractionalRecourse, x::Vector{Float64}, t::Vector{Float64}; kwargs...)
    start = time()
    inside, cuts, values = try
        generate_cuts(oracle.base, x, t; kwargs...)
    catch
        cut_event(oracle.events, x, t, "cbd-f", time()-start, Hyperplane[], Hyperplane[],
            0, 0.0, (missing, missing); completed=false)
        rethrow()
    end
    cuts = inside ? Hyperplane[] : filter(h -> BendersX.evaluate_violation(h, x, t) > 0, cuts)
    if !isempty(cuts)
        cuts = BendersX.select_top_fraction(cuts, h -> BendersX.evaluate_violation(h, x, t), oracle.fraction)
    end
    cut_event(oracle.events, x, t, "cbd-f", time()-start, cuts, Hyperplane[], 0, 0.0,
        (missing, missing))
    return inside, cuts, values
end

struct FractionalSplit{O} <: BendersX.AbstractOracle
    base::O
    byproducts_only::Bool
    events::Vector{NamedTuple}
end

function dcglp_dimensions(oracle::SplitOracle)
    model = oracle.dcglp
    constraints = sum(num_constraints(model, F, S) for (F, S) in list_of_constraint_types(model)
        if F != VariableRef)
    return constraints, num_variables(model)
end

function generate_cuts(oracle::FractionalSplit, x::Vector{Float64}, t::Vector{Float64}; kwargs...)
    start = time()
    stats = oracle.base.normalization
    rounds, lp_time = stats.rounds, stats.lp_seconds
    label = oracle.byproducts_only ? "dbd-b" : "dbd"
    inside, ordinary, split, values = try
        split_pool(oracle.base, x, t; kwargs...)
    catch
        cut_event(oracle.events, x, t, label, time()-start, Hyperplane[], Hyperplane[],
            stats.rounds-rounds, stats.lp_seconds-lp_time, dcglp_dimensions(oracle.base);
            completed=false)
        rethrow()
    end
    elapsed = time()-start
    if oracle.byproducts_only
        empty!(oracle.base.disjunctive_cuts)
        foreach(empty!, oracle.base.disjunctive_cuts_by_index)
    end
    cut_event(oracle.events, x, t, label,
        elapsed, ordinary, split, stats.rounds-rounds, stats.lp_seconds-lp_time,
        dcglp_dimensions(oracle.base))
    return inside, oracle.byproducts_only ? ordinary : [ordinary; split], values
end

include("frozen_root.jl")

function main(args; data = nothing)
    length(args) == 10 || error("Expected family, instance, network, budget, method, frequency, limit, seed, CPUs, output")
    family, instance, network, budget, method, frequency_arg, limit_arg, seed_arg, cpus, output = args
    family in ("uflp", "snip") || error("Unknown problem family: $family")
    method in ("cbd", "cbd-f", "dbd", "dbd-b", "root", "no-strengthening",
        "opposite-face", "root-depth") || error("Unknown benchmark mode: $method")
    frequency, threads = parse.(Int, (frequency_arg, cpus))
    threads == Threads.nthreads() || error("Julia thread count differs from CPU allocation")
    limit = parse(Float64, limit_arg)
    seed = parse(Int, seed_arg)
    Random.seed!(seed)
    study = YAML.load_file(joinpath(@__DIR__, "study.yaml"))
    family_settings = study["families"][family]
    separation = study["separation"]
    started = time()
    counts = WorkCounts()
    events = NamedTuple[]
    lp = cplex_optimizer(1; seed)
    mip = cplex_optimizer(1; display=4, seed)
    uflp = family == "uflp"
    data = if !isnothing(data)
        data
    elseif uflp
        read_Simple_data(instance)
    else
        read_snip_data(parse(Int, instance), parse(Int, network), parse(Float64, budget))
    end
    if !uflp && (isempty(data.D) || isempty(data.A_minus_D) || data.num_scenarios == 0)
        error("Incomplete SNIP artifact data for instance $instance")
    end
    builder = uflp ? BendersX.update_knapsack_master_model! : update_master_model!
    master = Master(data; model=builder, optimizer=mip)
    uflp && set_optimizer_attribute(master_model(master), "CPXPARAM_MIP_Strategy_Branch", 1)
    lazy_oracle = build_recourse(master, data, counts, lp)
    preprocessing = LPRelaxationPreprocessing(lazy_oracle; seq_env_type=BendersSeq,
        param=BendersSeqParam(time_limit=min(limit, family_settings["preprocessing_time_limit"]),
            gap_tolerance=1e-9, verbose=true))

    if method in ("root", "root-depth")
        root_probe!(master, data, counts, lp, threads, limit, preprocessing, method, output, seed, family_settings, separation)
        CSV.write(joinpath(output, "work.csv"), DataFrame(wall_seconds=[time()-started],
            recourse_batches=[counts.batches[]], recourse_components=[counts.components[]],
            component_seconds=[counts.component_ns[] / 1e9]))
        return
    end

    callback = if method == "cbd"
        NoUserCallback()
    elseif method == "cbd-f"
        UserCallback(FractionalRecourse(build_recourse(master, data, counts, lp),
            family_settings["byproduct_fraction"], events); param=UserCallbackParam(; frequency))
    else
        lift = method == "opposite-face" ? !family_settings["lift"] : family_settings["lift"]
        oracle = make_split(master, data, counts, lp, threads, limit, family_settings, separation;
            lift, strengthen=method != "no-strengthening", seed)
        UserCallback(FractionalSplit(oracle, method == "dbd-b", events);
            param=UserCallbackParam(; frequency))
    end

    history = NamedTuple[]
    env = BendersBnB(master; preprocessing,
        lazy_callback=MeasuredLazy(LazyCallback(lazy_oracle), started, history),
        user_callback=callback, param=BendersBnBParam(time_limit=limit, gap_tolerance=1e-6, verbose=true))
    local summary
    try
        summary = solve!(env)
    catch
        isempty(history) || CSV.write(joinpath(output, "history.csv"), DataFrame(history))
        rethrow()
    finally
        isempty(events) || CSV.write(joinpath(output, "separation.csv"), DataFrame(events))
    end
    summary.status = [string(nameof(typeof(env.termination_status)))]
    summary.wall_seconds = [time()-started]
    summary.recourse_batches = [counts.batches[]]
    summary.recourse_components = [counts.components[]]
    summary.component_seconds = [counts.component_ns[] / 1e9]
    summary.fractional_calls = [length(events)]
    summary.disjunctive_calls = [count(e -> e.method != "cbd-f", events)]
    summary.disjunctive_seconds = [sum((e.elapsed for e in events if e.method != "cbd-f"); init=0.0)]
    summary.dcglp_rounds = [sum((e.rounds for e in events); init=0)]
    summary.dcglp_lp_seconds = [sum((e.lp_time for e in events); init=0.0)]
    summary.ordinary_user_cuts = [sum((e.ordinary_cuts for e in events); init=0)]
    summary.disjunctive_user_cuts = [method == "dbd-b" ? 0 :
        sum((e.split_generated for e in events); init=0)]
    push!(history, (; elapsed=only(summary.wall_seconds), node=only(summary.node_count),
        incumbent=isfinite(only(summary.obj_val)) ? only(summary.obj_val) : missing,
        bound=isfinite(only(summary.obj_bound)) ? only(summary.obj_bound) : missing, event="final"))
    CSV.write(joinpath(output, "history.csv"), DataFrame(history))
    CSV.write(joinpath(output, "summary.csv"), summary)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
