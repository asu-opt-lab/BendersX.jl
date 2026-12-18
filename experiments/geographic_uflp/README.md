# Geographic UFLP manuscript example

This example runs the four-method comparison in the
[manuscript section](manuscript/geographic_paper_experiment.tex). It loads
BendersX as a dependency and defines the geographic model and its custom
oracles in a separate Julia module. The `src/` layout mirrors the relevant
BendersX directories.

| Where to extend the example | What lives there |
| --- | --- |
| [src/GeographicUFLPExample.jl](src/GeographicUFLPExample.jl) | The example module imports BendersX, extends its oracle interface, and includes the local components. |
| [src/modules/oracles/disjunctive/normalization/normalizationGraph.jl](src/modules/oracles/disjunctive/normalization/normalizationGraph.jl) | The graph displacement LP, its candidate updates and depth bound, and the graph-specific policies for the shared DCGLP solver. |
| [src/problems/uflp/geographic_generator.jl](src/problems/uflp/geographic_generator.jl) | Instance generation, the master builder passed to `Master`, and the explicit direct CGP oracle. |
| [src/modules/oracles/oracleAggregateQueryCut.jl](src/modules/oracles/oracleAggregateQueryCut.jl) | A wrapper that calls a primary oracle and appends a violated-customer aggregate. |
| [scripts/geographic_oracles_bnb.jl](scripts/geographic_oracles_bnb.jl) | Composition with BendersX's knapsack, split, normalization, and callback components. This is where the example assigns G-Oracle to G-Split's integer callbacks and MostFractional to its scheduled fractional callbacks. |
| [scripts/geographic_graph_comparison.jl](scripts/geographic_graph_comparison.jl) | Fixed-query construction, the explicit split LP reference, and LP solve counts. |

To add another cut generator, implement `BendersX.generate_cuts` and
`BendersX.auxiliary_dimension` for its oracle type, include the implementation
from the example module, and select it in the benchmark driver. To change
when cuts are generated, change the driver's `LazyCallback` or
`UserCallback` configuration. BendersX supplies the common DCGLP and
split refinement loop. The example supplies its graph normalization.
The example's graph DCGLP starts with nonnegative auxiliary coordinates.
G-Oracle uses BendersX's `TrivialSplit` and disables master constraint transfer
and both built-in facility bounds. The example adds nonnegativity of the
active facility coordinates locally. Graph displacement preserves cardinality at its
single active branch. G-Split uses the default transfer to enforce the master
cardinality row in each branch.

The archived manuscript runs include the earlier G-Oracle upper facility bound
and evaluate original-query recourse inside the primary separation oracles.
The current example omits that bound and obtains original-query recourse
estimates and the supplemental aggregate from the same call to the knapsack
oracle in the wrapper. Formulation sizes and search trajectories can differ.

### Dependencies on the local BendersX branch

The graph normalization is defined here and the trivial split rule is supplied by BendersX. The experiment
still uses the checkout for two behaviors that differ from upstream `main`.

- **DCGLP refinement.** Upstream already has normalization and split-selection
  interfaces, so the graph LP and trivial disjunction can be defined in an
  example. Reproducing the manuscript also requires its initialization,
  active-branch handling and zero-depth stopping policy. A future port can
  use generic DCGLP hooks upstream or an
  example-local refinement oracle that implements `BendersX.generate_cuts`.
- **Customerwise knapsack membership.** Upstream's multi-customer knapsack
  oracle checks aggregate membership. An example-local oracle can compose
  one knapsack oracle per customer, check all memberships, and aggregate
  only the returned cuts for KN. Matching the manuscript requires checking
  tolerances, recourse values, and callback counts for that replacement.

## Run the manuscript experiment

Use Julia 1.11 and a working IBM ILOG CPLEX runtime. Run from the repository
root. The example's project resolves BendersX from the checkout through
`[sources]`. Set `out` to a fresh directory to preserve the archived
manuscript timings.

```sh
example=experiments/geographic_uflp
julia --project="$example" -e 'using Pkg; Pkg.instantiate()'
out=$(mktemp -d)
for profile in 30:60 30:120 40:80; do
  facilities=${profile%:*}
  customers=${profile#*:}
  julia --project="$example" "$example/scripts/geographic_oracles_bnb.jl" \
    "$facilities" 2 120 0 shared_violated_aggregate_comparison false 2 "$customers" \
    > "$out/${facilities}_${customers}_seeds_2_to_3.csv"
done
julia --project="$example" "$example/scripts/geographic_paper_fixed_queries.jl" "$out"
julia --project="$example" "$example/test/runtests.jl"
```

For the branch-and-cut table, group `SUMMARY` records by profile and method.
Count optimal statuses, sum submitted cuts, nodes, and callbacks, and
average oracle and wall times over both seeds. Divide total refinement rounds
by total oracle callbacks for G-Oracle and G-Split. A round is one DCGLP
solve. Both totals for G-Split include integer G-Oracle calls and fractional
split calls. For the fixed-query table, average violation, time, LP solves,
and knapsack calls over the eight queries per profile and method. Report
peak LP size for the primary separation LP.

[Per-seed B&B summary](results/bnb_summary.csv) ·
[Refinement rounds by seed](results/refinement_rounds.csv) ·
[Fixed-query results](results/fixed_queries.csv) ·
[Query vectors](results/queries.csv)
