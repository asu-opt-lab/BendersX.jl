using Test
using BendersX

@testset "BendersX.jl" begin
    include("unit/public_api.jl")
    include("unit/artifacts.jl")
    include("unit/solver_extensions.jl")
    include("unit/master_interface.jl")
    include("unit/callback_metadata.jl")
    include("unit/callback_time_limit.jl")
    include("unit/preprocessing.jl")
    include("unit/disjunctive_norm_oracles.jl")
    include("unit/dcglp_time_limit.jl")
    include("unit/separable_oracle.jl")
    include("unit/suflp.jl")
    include("unit/scalarize_constraints.jl")
    include("unit/validate_LP.jl")
    include("unit/model_variables.jl")
    include("unit/interface.jl")
    include("unit/unified_oracle.jl")
    include("unit/pareto_oracle.jl")
    include("integration/runtests.jl")
end
