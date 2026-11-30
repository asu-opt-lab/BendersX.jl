using JuMP, DataFrames, Logging, CSV
using BendersX
using ArgParse
using Random
using Printf
using Statistics
using CPLEX
include(joinpath(@__DIR__, "solver_defaults.jl"))

function parse_commandline()
    s = ArgParseSettings()
    @add_arg_table! s begin
        "--instance"
            help = "Instance name"
            arg_type = String
            default = "T100x100_5_1"
        "--dataset"
            help = "Dataset for the instance (large or locssall)"
            arg_type = String
            default = "large"
            range_tester = value -> value in ("large", "locssall")
        "--seed"
            help = "Random seed"
            arg_type = Int
            default = 1
        "--output_dir"
            help = "Output directory"
            arg_type = String
            default = "output"
        "--time_limit"
            help = "Benders branch-and-bound time limit in seconds"
            arg_type = Float64
            default = 200.0
        "--threads"
            help = "Number of CPLEX threads"
            arg_type = Int
            default = 7
            range_tester = value -> value > 0
        "--preprocessing_time_limit"
            help = "Preprocessing time limit in seconds"
            arg_type = Float64
            default = 100.0
        "--dcglp_time_limit"
            arg_type = Float64
            default = 1000.0
        "--dcglp_iter_limit"
            arg_type = Int
            default = 250
        "--dcglp_halt_limit"
            arg_type = Int
            default = 3
        "--frequency"
            help = "User callback frequency"
            arg_type = Int
            default = 250
    end
    return parse_args(s)
end

# load settings
args = parse_commandline()

Random.seed!(args["seed"])
instance = args["instance"]
threads = args["threads"]
output_dir = args["output_dir"]
time_limit = args["time_limit"]
preprocessing_time_limit = args["preprocessing_time_limit"]
frequency = args["frequency"]

# -----------------------------------------------------------------------------
# load problem data
# -----------------------------------------------------------------------------
data = args["dataset"] == "large" ? read_cfl_file(instance) : read_cflp_benchmark_data(instance)

# -----------------------------------------------------------------------------
# load parameters
# -----------------------------------------------------------------------------
# Algorithm parameters
benders_param = BendersBnBParam(
    time_limit = time_limit,
    gap_tolerance = 1e-6,
    verbose = true
)

dcglp_optimizer = optimizer_with_attributes(CPLEX.Optimizer,
    "CPXPARAM_Threads" => threads,
    "CPX_PARAM_EPRHS" => 1e-9, "CPX_PARAM_NUMERICALEMPHASIS" => 1,
    "CPX_PARAM_EPOPT" => 1e-9, MOI.Silent() => true)
dcglp_param = DcglpParam(; optimizer = dcglp_optimizer,
    time_limit = args["dcglp_time_limit"],
    gap_tolerance = 1e-3,
    halt_limit = args["dcglp_halt_limit"],
    iter_limit = args["dcglp_iter_limit"],
    verbose = true
)

oracle_param = SplitOracleParam(; dcglp_param = dcglp_param,
    split_index_selection_rule = RandomFractional(),
    disjunctive_cut_append_rule = AllDisjunctiveCuts(),
    strengthened = true,
    add_benders_cuts_to_master = true,
    fraction_of_benders_cuts_to_master = 0.5,
    reuse_dcglp = true
)

# -----------------------------------------------------------------------------
# master model
# -----------------------------------------------------------------------------
master = Master(data; model = update_master_model!, optimizer = mip_optimizer)
set_optimizer_attribute(master.model, "CPXPARAM_Threads", threads)

# -----------------------------------------------------------------------------
# typical oracles
# -----------------------------------------------------------------------------
# Create two oracles for kappa & nu
typical_oracles = [
    CFLKnapsackOracle(data, master; model = update_sub_model!, optimizer = optimizer),
    CFLKnapsackOracle(data, master; model = update_sub_model!, optimizer = optimizer)
]
for child in typical_oracles
    set_optimizer_attribute(child.model, "CPXPARAM_Threads", threads)
end

# -----------------------------------------------------------------------------
# disjunctive oracle
# -----------------------------------------------------------------------------
disjunctive_oracle = SplitOracle(
    master,
    Tuple(typical_oracles);
    normalization = LpDistanceNormalization(1.0),
    param = oracle_param,
)

# -----------------------------------------------------------------------------
# Benders preprocessing
# -----------------------------------------------------------------------------
lazy_oracle = CFLKnapsackOracle(data, master; model = update_sub_model!, optimizer = optimizer)
set_optimizer_attribute(lazy_oracle.model, "CPXPARAM_Threads", threads)

preprocessing_seq_type = BendersSeqInOut
preprocessing_seq_param = BendersSeqInOutParam(
    time_limit = preprocessing_time_limit,
    gap_tolerance = 1e-6,
    stabilizing_x = ones(data.n_facilities),
    α = 0.9,
    λ = 0.1,
    verbose = true
)

# Create Benders preprocessing with oracle
preprocessing = LPRelaxationPreprocessing(lazy_oracle; seq_env_type = preprocessing_seq_type, param = preprocessing_seq_param)

# -----------------------------------------------------------------------------
# lazy callback
# -----------------------------------------------------------------------------
lazy_callback = LazyCallback(lazy_oracle)

# -----------------------------------------------------------------------------
# user callback
# -----------------------------------------------------------------------------
user_callback = UserCallback(disjunctive_oracle; param=UserCallbackParam(frequency=frequency))

# -----------------------------------------------------------------------------
# BendersBnB
# -----------------------------------------------------------------------------
env = BendersBnB(
    master;
    preprocessing = preprocessing,
    lazy_callback = lazy_callback,
    user_callback = user_callback,
    param = benders_param,
)

# -----------------------------------------------------------------------------
# solve
# -----------------------------------------------------------------------------
solution_log = solve!(env)
