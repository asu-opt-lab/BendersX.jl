using ArgParse
using BendersX
using CSV
using JuMP
using Random
using YAML

include("solver_defaults.jl")

const DRIVER_PARAMETERS = Dict(
    "milp" => (),
    "cflp_typical_knapsack" => ("preprocessing_time_limit" => Float64,),
    "cflp_disjunctive_knapsack" => (
        "preprocessing_time_limit" => Float64, "frequency" => Int,
        "dcglp_time_limit" => Float64, "dcglp_iter_limit" => Int, "dcglp_halt_limit" => Int,
    ),
    "uflp_bnb_knapsack" => ("preprocessing_time_limit" => Float64,),
    "uflp_bnb_disj_freq500" => (
        "preprocessing_time_limit" => Float64, "frequency" => Int,
        "dcglp_time_limit" => Float64, "dcglp_iter_limit" => Int, "dcglp_halt_limit" => Int,
        "reuse_dcglp" => Bool, "strengthened" => Bool, "lift" => Bool,
    ),
)

function create_mip_model(data::CFLPData)
    model = Model(mip_optimizer)
    I, J = data.n_facilities, data.n_customers
    @variable(model, x[1:I], Bin)
    @variable(model, y[1:I, 1:J] >= 0)
    @variable(model, t)

    cost_demands = data.costs .* data.demands'
    @objective(model, Min, data.fixed_costs' * x + t)

    @constraint(model, t >= sum(cost_demands .* y))
    @constraint(model, demand[j in 1:J], sum(y[:, j]) == 1)
    @constraint(model, facility_open, y .<= x)
    @constraint(model, capacity[i in 1:I], sum(data.demands .* y[i, :]) <= data.capacities[i] * x[i])
    @constraint(model, capacity_total, sum(data.capacities[i] * x[i] for i in 1:I) >= sum(data.demands))
    return model
end

function create_mip_model(data::UFLPData)
    model = Model(mip_optimizer)
    I, J = data.n_facilities, data.n_customers
    @variable(model, x[1:I], Bin)
    @variable(model, y[1:I, 1:J] >= 0)
    @variable(model, t[1:J] >= 0)

    cost_demands = data.costs .* data.demands'
    @objective(model, Min, data.fixed_costs' * x + sum(t))

    @constraint(model, obj[j in 1:J], t[j] >= sum(cost_demands[:, j] .* y[:, j]))
    @constraint(model, demand[j in 1:J], sum(y[:, j]) == 1)
    @constraint(model, facility_open, y .<= x)
    return model
end

function benchmark_arguments(args, default_config)
    settings = ArgParseSettings()
    @add_arg_table! settings begin
        "--config"
            help = "Path to a benchmark YAML preset"
            default = default_config
            required = isnothing(default_config)
        "--instance"
            help = "Run only this instance"
        "--output_dir"
            help = "Directory for result CSVs"
            default = "output"
        "--seed"
            arg_type = Int
        "--time_limit"
            arg_type = Float64
        "--threads"
            arg_type = Int
        "--build_only"
            help = "Build the model without solving"
            arg_type = Bool
            default = false
        "--job-plan"
            help = "Print the solver thread count followed by one instance per line"
            action = :store_true
            dest_name = "job_plan"
    end
    return parse_args(args, settings)
end

valid_name(value) = value isa AbstractString && occursin(r"\A[A-Za-z0-9][A-Za-z0-9_.-]*\z", value)

valid_parameter(value, ::Type{Bool}) = value isa Bool
valid_parameter(value, ::Type{Int}) = value isa Int && value > 0
valid_parameter(value, ::Type{Float64}) = value isa Real && !(value isa Bool) && isfinite(value) && value > 0

function load_benchmark_config(path)
    config = YAML.load_file(path)
    required = ("name", "driver", "problem", "dataset", "solver", "seed", "time_limit", "threads", "instances")
    config isa AbstractDict && all(haskey(config, key) for key in required) &&
        all(key in required || key == "parameters" for key in keys(config)) ||
        throw(ArgumentError("The preset accepts these fields: " * join((required..., "parameters"), ", ")))
    valid_name(config["name"]) || throw(ArgumentError("Invalid benchmark name."))
    config["problem"] in ("cflp", "uflp") || throw(ArgumentError("Choose cflp or uflp."))
    config["dataset"] in ("large", "locssall") || throw(ArgumentError("Choose large or locssall."))
    config["solver"] == "CPLEX" || throw(ArgumentError("The benchmark runner supports CPLEX."))
    driver = config["driver"]
    haskey(DRIVER_PARAMETERS, driver) || throw(ArgumentError("Unsupported benchmark driver: $driver."))
    driver == "milp" || startswith(driver, config["problem"] * "_") ||
        throw(ArgumentError("Driver $driver does not match the selected problem."))
    specification = DRIVER_PARAMETERS[driver]
    parameters = get(config, "parameters", Dict())
    parameters isa AbstractDict && Set(keys(parameters)) == Set(first.(specification)) ||
        throw(ArgumentError("Parameters for $driver: " * join(first.(specification), ", ")))
    for (name, type) in specification
        valid_parameter(parameters[name], type) || throw(ArgumentError("Invalid value for $name."))
    end
    instances = config["instances"]
    instances isa AbstractVector && !isempty(instances) && all(valid_name, instances) && allunique(instances) ||
        throw(ArgumentError("Provide a nonempty list of distinct instance names."))
    return config
end

function run_milp(config, instance; seed, threads, time_limit, output_dir, build_only)
    Random.seed!(seed)
    problem, dataset = config["problem"], config["dataset"]
    data = if problem == "cflp"
        dataset == "large" ? read_cfl_file(instance) : read_cflp_benchmark_data(instance)
    else
        dataset == "large" ? read_Simple_data(instance) : read_uflp_benchmark_data(instance)
    end

    model = create_mip_model(data)
    set_optimizer_attribute(model, "CPXPARAM_Threads", threads)
    set_optimizer_attribute(model, "CPXPARAM_RandomSeed", seed)
    data isa UFLPData && set_optimizer_attribute(model, "CPX_PARAM_BRDIR", 1)
    set_time_limit_sec(model, time_limit)
    set_optimizer_attribute(model, MOI.Silent(), false)

    name = config["name"]
    @info "MILP benchmark" name problem dataset instance seed threads time_limit build_only
    build_only && return
    optimize!(model)

    result = (;
        name, problem, dataset, instance, solver = config["solver"], seed, threads, time_limit,
        status = string(termination_status(model)),
        solve_time = solve_time(model),
        node_count = node_count(model),
        objective = has_values(model) ? objective_value(model) : missing,
        bound = objective_bound(model),
        gap = has_values(model) ? relative_gap(model) : missing,
    )
    @info "MILP result" result
    mkpath(output_dir)
    mktemp(output_dir) do temporary_path, io
        CSV.write(io, [result])
        close(io)
        mv(temporary_path, joinpath(output_dir, "$(name)_$(instance).csv"); force = true)
    end
    return
end

function run_benders(config, instance; seed, threads, time_limit, output_dir, build_only)
    driver = config["driver"]
    build_only && config["problem"] == "cflp" &&
        throw(ArgumentError("$driver requires a solve and does not support --build_only."))
    arguments = [
        "--instance", instance, "--dataset", config["dataset"], "--output_dir", output_dir,
        "--seed", string(seed), "--threads", string(threads), "--time_limit", string(time_limit),
    ]
    for (name, _) in DRIVER_PARAMETERS[driver]
        append!(arguments, ["--" * name, string(config["parameters"][name])])
    end
    build_only && append!(arguments, ["--build_only", "true"])

    @info "Benders benchmark" name = config["name"] driver instance arguments = join(repr.(arguments), " ")
    project = dirname(Base.active_project())
    script = joinpath(@__DIR__, driver * ".jl")
    run(`$(Base.julia_cmd()) --project=$project $script $arguments`)
    return
end

function main(args; default_config = nothing, default_instance = nothing)
    options = benchmark_arguments(args, default_config)
    config = load_benchmark_config(options["config"])
    seed = something(options["seed"], config["seed"])
    threads = something(options["threads"], config["threads"])
    time_limit = something(options["time_limit"], config["time_limit"])
    seed isa Integer && !(seed isa Bool) && seed >= 0 ||
        throw(ArgumentError("Seed must be a nonnegative integer."))
    threads isa Integer && !(threads isa Bool) && threads > 0 ||
        throw(ArgumentError("Threads must be a positive integer."))
    time_limit isa Real && !(time_limit isa Bool) && isfinite(time_limit) && time_limit > 0 ||
        throw(ArgumentError("Time limit must be positive and finite."))

    instance = options["instance"]
    if isnothing(instance) && options["config"] == default_config
        instance = default_instance
    end
    instances = isnothing(instance) ? config["instances"] : [instance]
    all(valid_name, instances) || throw(ArgumentError("Invalid instance name."))
    if options["job_plan"]
        println(threads)
        foreach(println, instances)
        return
    end

    run_instance = config["driver"] == "milp" ? run_milp : run_benders
    for name in instances
        run_instance(config, name; seed, threads, time_limit,
            output_dir = options["output_dir"], build_only = options["build_only"])
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
