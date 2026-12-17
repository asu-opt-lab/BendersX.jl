using Test
using JuMP
using BendersX

const MOIU = JuMP.MOI.Utilities

# A DCGLP solve that stops at the time limit can still report duals (has_duals is true), but they belong to a
# non-optimal solve and must not be used to build a disjunctive cut.
function dcglp_mock_model(status)
    mock = MOIU.MockOptimizer(MOIU.Model{Float64}())
    model = direct_model(mock)
    @variable(model, x >= 0)
    c = @constraint(model, x >= 1)
    @objective(model, Min, x)
    MOIU.set_mock_optimize!(mock, m -> begin
        MOI.set(m, MOI.TerminationStatus(), status)
        MOI.set(m, MOI.ResultCount(), 1)
        MOI.set(m, MOI.PrimalStatus(), MOI.FEASIBLE_POINT)
        MOI.set(m, MOI.DualStatus(), MOI.FEASIBLE_POINT)
        MOI.set(m, MOI.VariablePrimal(), JuMP.index(x), 1.0)
        MOI.set(m, MOI.ConstraintDual(), JuMP.index(c), 1.0)
    end)
    optimize!(model)
    return model
end

@testset "DCGLP cut only from an optimal solve with duals" begin
    timed_out = dcglp_mock_model(MOI.TIME_LIMIT)
    @test has_duals(timed_out)   # the previous check would have built a cut
    @test !BendersX._dcglp_solved_with_duals(timed_out)

    @test BendersX._dcglp_solved_with_duals(dcglp_mock_model(MOI.OPTIMAL))
end
