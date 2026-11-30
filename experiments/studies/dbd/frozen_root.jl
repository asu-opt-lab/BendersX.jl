function root_probe!(master, data, counts, lp, threads, limit, preprocessing, mode, output, seed, family, separation)
    start = time()
    preprocessing_time = BendersX.preprocess!(master, preprocessing; time_limit=limit)
    model = master_model(master)
    relax_integrality(model)
    set_time_limit_sec(model, max(0.0, limit-(time()-start)))
    optimize!(model)
    termination_status(model) == MOI.OPTIMAL || error("Frozen master LP did not reach optimality")
    bound = objective_value(model)
    x_variables, t_variables = linking_variables(master), auxiliary_variables(master)
    x, t = value.(x_variables), value.(t_variables)
    events = NamedTuple[]
    if !any(z -> 1e-9 < z < 1-1e-9, x)
        CSV.write(joinpath(output, "root.csv"), DataFrame(status=["no_fractional_query"],
            root_lower_bound=[bound], preprocessing_time=[preprocessing_time]))
        return
    end

    if mode == "root-depth"
        rows = NamedTuple[]
        # Both solves use the same query; lifting is compared before strengthening.
        for lift in (false, true)
            Random.seed!(seed)
            oracle = make_split(master, data, counts, lp, threads, limit, family, separation; lift, strengthen=false, exact=true, seed)
            elapsed = @elapsed _, _, cuts, _ = split_pool(oracle, x, t;
                time_limit=max(0.0, limit-(time()-start)))
            n = oracle.normalization
            violation = isempty(cuts) ? missing : maximum(h -> BendersX.evaluate_violation(h, x, t), cuts)
            unsnapped = all(z -> z == 0 || z == 1 || 1e-9 < z < 1-1e-9, x)
            # A positive depth needs a returned cut with matching violation.
            certified = n.certified && unsnapped &&
                ((isfinite(n.last_depth) && abs(n.last_depth) <= 1e-8) ||
                 (!ismissing(violation) && isapprox(violation, n.last_depth; atol=1e-7, rtol=1e-7)))
            push!(rows, (; lift, depth=n.last_depth, cut_violation=violation, certified,
                elapsed, rounds=n.rounds, lp_time=n.lp_seconds, root_lower_bound=bound))
        end
        CSV.write(joinpath(output, "root.csv"), DataFrame(rows))
        return
    end

    oracle = make_split(master, data, counts, lp, threads, limit, family, separation;
        lift=family["lift"], strengthen=true, seed)
    elapsed = @elapsed _, ordinary, split, _ = split_pool(oracle, x, t;
        time_limit=max(0.0, limit-(time()-start)))
    cut_event(events, x, t, "root", elapsed, ordinary, split, oracle.normalization.rounds,
        oracle.normalization.lp_seconds, dcglp_dimensions(oracle))
    CSV.write(joinpath(output, "separation.csv"), DataFrame(events))

    rows = NamedTuple[]
    byproduct_bound = missing
    for (label, cuts) in (("B", ordinary), ("D", split), ("B+D", [ordinary; split]))
        copied, refs = copy_model(model)
        set_optimizer(copied, lp)
        set_time_limit_sec(copied, max(0.0, limit-(time()-start)))
        expressions = BendersX.hyperplanes_to_expression(copied, cuts,
            [refs[v] for v in x_variables], [refs[v] for v in t_variables])
        for cut in expressions
            @constraint(copied, cut <= 0)
        end
        reoptimization = @elapsed optimize!(copied)
        status = termination_status(copied)
        lower = status == MOI.OPTIMAL ? objective_value(copied) : missing
        label == "B" && (byproduct_bound = lower)
        push!(rows, (; cut_set=label, status=string(status), cuts=length(cuts),
            root_lower_bound=bound, lower_bound=lower, improvement=lower-bound,
            extra_over_B=label == "B+D" ? lower-byproduct_bound : missing, reoptimization))
    end
    CSV.write(joinpath(output, "root.csv"), DataFrame(rows))
end
