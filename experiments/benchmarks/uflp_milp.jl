include("run_benchmark.jl")

main(ARGS; default_config = joinpath(@__DIR__, "configs", "uflp_milp.yaml"), default_instance = "ga250a-1")
