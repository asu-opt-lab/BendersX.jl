function load_snip_reference_instance(instance, snipno, budget; small)
    data = read_snip_data(instance, snipno, budget)
    name = "instance=$instance;snipno=$snipno;budget=$budget"
    small || return (data, name)

    scenario_indices = 1:3
    selected_scenarios = data.scenarios[scenario_indices]
    probability = sum(last, selected_scenarios)
    scenarios = [(source, target, weight / probability) for (source, target, weight) in selected_scenarios]
    small_data = SNIPData(
        data.num_nodes,
        length(scenarios),
        scenarios,
        data.D,
        data.A_minus_D,
        data.ψ[scenario_indices],
        data.budget,
    )
    return (small_data, name * ";scenarios=3")
end
