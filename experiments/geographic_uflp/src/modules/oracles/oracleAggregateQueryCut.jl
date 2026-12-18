"""
    AggregateQueryCutOracle(separation, typical; zero_tol = 1.0e-9)

Wrap a separation oracle and append the average of the Benders cuts violated
at the original candidate. The typical oracle must return globally valid
Benders cuts in the same linking and auxiliary coordinates. Supply a typical
oracle configured to return individual cuts, such as
`UFLKnapsackOracle` with `slim=false`.
For a graph cut plus one aggregate, configure the separation oracle to
return only its graph cut.

The separation oracle determines target membership. At a separated candidate,
one call to the typical oracle supplies the original-query recourse estimates
and the cuts to average. The wrapper returns those estimates even when no
customer cut exceeds `zero_tol`.
"""
struct AggregateQueryCutOracle{S <: AbstractOracle,T <: AbstractOracle} <: AbstractOracle
    separation::S
    typical::T
    zero_tol::Float64

    function AggregateQueryCutOracle(separation::S, typical::T; zero_tol = 1.0e-9) where {
        S <: AbstractOracle,T <: AbstractOracle,
    }
        is_typical_oracle(typical) || throw(ArgumentError("the aggregate cut requires a typical oracle"))
        tolerance = Float64(zero_tol)
        isfinite(tolerance) && tolerance >= 0 ||
            throw(ArgumentError("zero_tol must be finite and nonnegative"))
        return new{S,T}(separation, typical, tolerance)
    end
end

auxiliary_dimension(oracle::AggregateQueryCutOracle) = auxiliary_dimension(oracle.separation)

function generate_cuts(
    oracle::AggregateQueryCutOracle, x_value::Vector{Float64}, t_value::Vector{Float64};
    tol_normalize = 1.0, time_limit = 3600.0,
)
    started = time()
    result = generate_cuts(oracle.separation, x_value, t_value; tol_normalize, time_limit)
    in_target, cuts, recourse = result
    in_target && return result
    remaining = get_sec_remaining(started, Float64(time_limit))
    remaining > 0 || return result
    _, candidates, recourse = try
        generate_cuts(oracle.typical, x_value, t_value; tol_normalize, time_limit = remaining)
    catch err
        err isa TimeLimitException || rethrow()
        return result
    end
    violated = filter(cut -> evaluate_violation(cut, x_value, t_value) > oracle.zero_tol, candidates)
    isempty(violated) && return false, cuts, recourse
    return false, vcat(cuts, [aggregate(violated)]), recourse
end
