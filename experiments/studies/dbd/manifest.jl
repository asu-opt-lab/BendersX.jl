using ArgParse
using CSV
using YAML

const FAMILIES = ("uflp", "snip")
const METHODS = ("cbd", "cbd-f", "dbd", "dbd-b", "root", "no-strengthening", "opposite-face", "root-depth")

function load_instances(path)
    instances = collect(CSV.File(path; types = Dict(:instance => String, :network => String, :budget => String)))
    ids = [row.instance_id for row in instances]
    allunique(ids) || error("Instance IDs must be unique.")
    for row in instances
        row.family in FAMILIES || error("Unknown family for $(row.instance_id).")
        occursin(r"\A[A-Za-z0-9][A-Za-z0-9_.-]*\z", row.instance_id) || error("Invalid instance ID: $(row.instance_id).")
        row.tuning && row.mechanism && error("Tuning and mechanism subsets overlap at $(row.instance_id).")
        row.face && !row.mechanism && error("The face subset must be contained in the mechanism subset.")
    end
    return instances
end

function difficult_instances(path, instances, per_family)
    isnothing(path) && error("The long stage requires a frozen historical CBD CSV via --history.")
    families = Dict(row.instance_id => row.family for row in instances)
    results = Dict{String,Tuple{Bool,Float64}}()
    for row in CSV.File(path; types = Dict(:solved => Bool))
        id = row.instance_id
        haskey(families, id) && !haskey(results, id) || error("Unknown or duplicate historical instance: $id.")
        isfinite(row.cbd_seconds) && row.cbd_seconds >= 0 || error("Invalid historical time for $id.")
        results[id] = (row.solved, -row.cbd_seconds)
    end

    selected = Set{String}()
    for family in FAMILIES
        eligible = filter(id -> families[id] == family, collect(keys(results)))
        length(eligible) >= per_family || error("Need $per_family historical CBD results for $family.")
        sort!(eligible; by = id -> (results[id]..., id))
        union!(selected, eligible[1:per_family])
    end
    return selected
end

function study_tasks(study_path, stage; uflp_frequency = nothing, snip_frequency = nothing, history = nothing, seed = nothing)
    study = YAML.load_file(study_path)
    protocol = study["stages"][stage]
    limit = protocol["time_limit"]
    limit isa Int && limit > 0 || error("The stage time limit must be a positive integer.")
    selected_seed = something(seed, study["seed"])
    selected_seed isa Int && selected_seed >= 0 || error("The seed must be a nonnegative integer.")
    instances = load_instances(joinpath(dirname(study_path), study["instances"]))
    tuned = Dict("uflp" => uflp_frequency, "snip" => snip_frequency)
    difficult = stage == "long" ? difficult_instances(history, instances, study["historical_per_family"]) : Set{String}()
    subsets = Dict(
        "all" => Set(row.instance_id for row in instances),
        "tuning" => Set(row.instance_id for row in instances if row.tuning),
        "mechanism" => Set(row.instance_id for row in instances if row.mechanism),
        "face" => Set(row.instance_id for row in instances if row.face),
        "difficult" => difficult,
    )

    tasks = NamedTuple[]
    for row in instances, entry in protocol["matrix"]
        row.instance_id in subsets[entry["subset"]] || continue
        row.family == get(entry, "family", row.family) || continue
        method = entry["method"]
        method in METHODS || error("Unknown study method: $method.")
        frequencies = entry["frequencies"]
        if frequencies == "pilot"
            frequencies = study["tuning_frequencies"]
        elseif frequencies == "tuned"
            selected_frequency = tuned[row.family]
            selected_frequency in study["tuning_frequencies"] ||
                error("Supply a tuned frequency for $(row.family) from $(study["tuning_frequencies"]).")
            frequencies = [selected_frequency]
        end
        for frequency in frequencies
            frequency isa Int && (method == "cbd" ? frequency == 0 : frequency > 0) ||
                error("Invalid frequency for $method.")
            push!(tasks, (;
                stage, family = row.family, instance = row.instance, network = row.network,
                budget = row.budget, method, frequency, limit, seed = selected_seed, instance_id = row.instance_id,
            ))
        end
    end
    isempty(tasks) && error("The stage selected no jobs.")
    allunique((task.instance_id, task.method, task.frequency) for task in tasks) ||
        error("The stage creates duplicate jobs.")
    return tasks
end

function main(args)
    options = ArgParseSettings()
    @add_arg_table! options begin
        "stage"
            required = true
            range_tester = value -> value in ("tune", "main", "controls", "long")
        "--uflp-frequency"
            arg_type = Int
            dest_name = "uflp_frequency"
        "--snip-frequency"
            arg_type = Int
            dest_name = "snip_frequency"
        "--history"
            help = "Frozen historical CBD CSV for the long stage"
        "--seed"
            arg_type = Int
    end
    values = parse_args(args, options)
    tasks = study_tasks(joinpath(@__DIR__, "study.yaml"), values["stage"];
        uflp_frequency = values["uflp_frequency"], snip_frequency = values["snip_frequency"],
        history = values["history"], seed = values["seed"])
    CSV.write(stdout, tasks; delim = '\t')
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
