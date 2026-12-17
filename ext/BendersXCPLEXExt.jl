module BendersXCPLEXExt

using BendersX
using CPLEX
using JuMP

function BendersX.callback_node_count(cb_data, model::JuMP.Model, ::Val{:CPLEX})
    n_count = Ref{CPXINT}()
    CPXcallbackgetinfoint(cb_data, CPXCALLBACKINFO_NODECOUNT, n_count)
    return Int(n_count[])
end

function BendersX.callback_node_depth(cb_data, model::JuMP.Model, ::Val{:CPLEX})
    node_depth = Ref{CPXINT}()
    CPXcallbackgetinfoint(cb_data, CPXCALLBACKINFO_NODEDEPTH, node_depth)
    return Int(node_depth[])
end

function BendersX.callback_terminate(cb_data, model::JuMP.Model, lazy::Bool, ::Val{:CPLEX})
    if lazy
        # reject the unchecked candidate without adding a cut, so it does not become an incumbent
        CPXcallbackrejectcandidate(cb_data, 0, 0, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL) == 0 || return false
    end
    CPXcallbackabort(cb_data)   # CPLEX then stops with CPXMIP_ABORT_FEAS/INFEAS (MOI.INTERRUPTED)
    return true
end

end
