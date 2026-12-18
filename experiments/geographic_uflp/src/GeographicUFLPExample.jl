module GeographicUFLPExample

using BendersX
using JuMP
using Random
import MathOptInterface as MOI
import BendersX: generate_cuts, auxiliary_dimension,
    add_normalization_constraint!, update_dcglp_for_candidate!,
    update_dcglp_upper_bound_and_gap!, disjunctive_cut_normalization_value,
    build_dcglp, continue_zero_depth_refinement
using BendersX: AbstractOracle, AbstractTypicalOracle, AbstractMaster, AbstractNormalization,
    SplitIndexSelectionRule, DEFAULT_OPTIMIZER, DcglpState, DcglpLog,
    Hyperplane, TimeLimitException, UnexpectedModelStatusException, aggregate,
    evaluate_violation, get_sec_remaining, is_typical_oracle, set_optimizer_checked!,
    update_upper_bound_and_gap!, build_dcglp_base

export GraphNormalization
export generate_geographic_uflp, update_geographic_uflp_master_model!
export GeographicUFLPDualOracle, AggregateQueryCutOracle

include("modules/oracles/disjunctive/normalization/normalizationGraph.jl")
include("problems/uflp/geographic_generator.jl")
include("modules/oracles/oracleAggregateQueryCut.jl")

end
