# Q. `DEFAULT_OPTIMIZER` and `default_optimizer()` are defining the same thing. why is it defined twice?
const DEFAULT_OPTIMIZER = optimizer_with_attributes(GLPK.Optimizer, MOI.Silent() => true)

default_optimizer() = optimizer_with_attributes(GLPK.Optimizer, MOI.Silent() => true)

function set_optimizer_checked!(model::Model, optimizer, context::AbstractString)
    try
        set_optimizer(model, optimizer)
    catch err
        throw(ArgumentError(
            "$(context) could not attach optimizer $(repr(optimizer)). " *
            "Omit `optimizer` to use the default GLPK optimizer, or pass a JuMP-compatible optimizer constructor. " *
            "Original error: $(sprint(showerror, err))"
        ))
    end
    return model
end

callback_solver_tag(model::Model) = Val(Symbol(solver_name(model)))

"""
    callback_node_count(cb_data, model::Model)

Return the solver-reported callback node count, or `nothing` if this metadata is not supported for the active solver.

Solver-specific support is provided by specializing `callback_node_count(cb_data, model, ::Val{:SolverName})` for the solver of interest through a package extension. For instance,CPLEX support is implemented by `BendersXCPLEXExt` when `CPLEX.jl` is loaded. If no implementation is available, this function emits a warning and returns `nothing`.

See also: [`callback_node_depth`](@ref)
"""
function callback_node_count(cb_data, model::Model)
    node_count = callback_node_count(cb_data, model, callback_solver_tag(model))
    if isnothing(node_count)
        message =
            "$(solver_name(model)) callback node count metadata is not currently supported. " *
            "If you need it, add a solver extension implementing `callback_node_count`."
        @warn message maxlog = 1 _id = :callback_missing_node_count_metadata
    end
    return node_count
end
callback_node_count(cb_data, model::Model, ::Val) = nothing

"""
    callback_node_depth(cb_data, model::Model)

Return the solver-reported node depth for the current callback, or nothing if node-depth metadata is not supported for the active solver.

Solver-specific support is provided by specializing `callback_node_depth(cb_data, model, ::Val{:SolverName})` for the solver of interest through a package extension. For instance, CPLEX support is implemented by `BendersXCPLEXExt` when `CPLEX.jl` is loaded. If no implementation is available, this function emits a warning and returns `nothing`.

# Notes
- Solver-specific support is provided through package extensions.
- CPLEX support is implemented by `BendersXCPLEXExt` when `CPLEX.jl` is loaded.
- If the active solver does not support this metadata, BendersX emits a warning
  and returns `nothing`.

See also: [`callback_node_count`](@ref)
"""
function callback_node_depth(cb_data, model::Model)
    node_depth = callback_node_depth(cb_data, model, callback_solver_tag(model))
    if isnothing(node_depth)
        message =
            "$(solver_name(model)) callback node depth metadata is not currently supported. " *
            "If you need it, add a solver extension implementing `callback_node_depth`."
        @warn message maxlog = 1 _id = :callback_missing_depth_metadata
    end
    return node_depth
end
callback_node_depth(cb_data, model::Model, ::Val) = nothing

"""
    callback_terminate(cb_data, model::Model, lazy::Bool) -> Bool

Stop the branch-and-bound search from inside a callback, so that the solver returns normally and its
bound, incumbent and node count remain available. Return `true` if the active solver supports this,
`false` otherwise (the caller then rethrows its exception, which aborts the solver through the callback).

`lazy = true` means the call is made from a lazy-constraint callback whose candidate solution has not been
checked by the oracle; implementations must then reject the candidate so that it does not become an incumbent.

Solver-specific support is provided by specializing `callback_terminate(cb_data, model, lazy, ::Val{:SolverName})`
through a package extension (CPLEX: `BendersXCPLEXExt`).

See also: [`callback_node_count`](@ref)
"""
callback_terminate(cb_data, model::Model, lazy::Bool) =
    callback_terminate(cb_data, model, lazy, callback_solver_tag(model))
callback_terminate(cb_data, model::Model, lazy::Bool, ::Val) = false

"""
    keeps_results_after_callback_exception(model::Model) -> Bool

Return `true` if the master solver, when a callback throws, stops the branch-and-bound search normally and
keeps a valid bound and incumbent (the candidate that the callback could not check is not accepted).
`BendersBnB` then reads these results from the solver after a time limit reached inside a callback, although
JuMP treats the interrupted `optimize!` call as not completed.

This holds for GLPK (`GLPK.jl` calls `glp_ios_terminate` and rethrows). Other solvers return `false` until
verified; solver-specific support is provided by specializing
`keeps_results_after_callback_exception(::Val{:SolverName})`.

See also: [`callback_terminate`](@ref)
"""
keeps_results_after_callback_exception(model::Model) =
    keeps_results_after_callback_exception(callback_solver_tag(model))
keeps_results_after_callback_exception(::Val) = false
keeps_results_after_callback_exception(::Val{:GLPK}) = true

"""
Objective value of the incumbent of `model`, or `Inf` if there is none. Reads the solver backend directly, so
it also works after an `optimize!` call that a callback exception interrupted (see
[`keeps_results_after_callback_exception`](@ref)).
"""
function _master_objective_value(model::Model)
    optimizer = JuMP.backend(model)
    return MOI.get(optimizer, MOI.ResultCount()) > 0 ? MOI.get(optimizer, MOI.ObjectiveValue()) : Inf
end

"""
Relative gap `|obj_val - obj_bound| / |obj_val|` as defined by `MOI.RelativeGap`, or `Inf` without an incumbent.
"""
_relative_gap(obj_val::Real, obj_bound::Real) =
    isfinite(obj_val) ? abs(obj_val - obj_bound) / max(abs(obj_val), eps()) : Inf

"""
Return the branch-and-bound node count reported by the solver of `model`, or `-1` if the solver does not
report it (e.g. GLPK). Reads the solver backend directly, so it also works after an interrupted `optimize!`.
"""
function _node_count(model::Model)
    try
        return Int(MOI.get(JuMP.backend(model), MOI.NodeCount()))
    catch e
        e isa Union{MOI.GetAttributeNotAllowed, MOI.UnsupportedAttribute} || rethrow()
        return -1
    end
end
