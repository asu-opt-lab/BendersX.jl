include("run_benchmark.jl")

main(ARGS; default_config = joinpath(@__DIR__, "configs", "cflp_milp.yaml"), default_instance = "T100x100_5_1")
