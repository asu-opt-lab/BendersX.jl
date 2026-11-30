module IntegrationTests

using Test
using BendersX

const full_integration = get(ENV, "BENDERSX_FULL_INTEGRATION", "false") == "true"
const facility_instances = full_integration ? setdiff(1:71, [67]) : (1:1)
const stochastic_instances = full_integration ? ["f25-c50-s64-r10-$i" for i in 1:5] : ["f10-c10-s5-r3-1"]

const suites = (
    "sequential_typical",
    "sequential_in_out_typical",
    "sequential_disjunctive",
    "callback_typical",
    "callback_disjunctive",
)
const selected_suites = abspath(PROGRAM_FILE) == (@__FILE__) && !isempty(ARGS) ? ARGS : suites

@testset "Integration tests" begin
    all(in(suites), selected_suites) || throw(ArgumentError("Choose an integration suite from: " * join(suites, ", ")))
    if isnothing(Base.find_package("CPLEX")) || isnothing(Base.find_package("CSV"))
        @warn "CPLEX and CSV are required for the integration tests. See test/integration/README.md for setup."
        @test_skip "CPLEX or CSV is unavailable"
    else
        include("../solver_defaults.jl")
        include("../reference_objectives/snip_instance.jl")

        for suite in selected_suites
            include(joinpath(suite, "runtests.jl"))
        end
    end
end

end
