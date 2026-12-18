# Geographic UFLP manuscript experiment

The [manuscript section](geographic_paper_experiment.tex) uses the four-method
branch-and-cut preset and the fixed-query diagnostic below. Both use
profiles 30/60, 30/120, and 40/80 with seeds 2 and 3.

## Implementation checks

- Graph refinement uses upward epigraph displacement. G-Oracle and both branches
  of G-Split enforce the master's explicit zero lower bounds on customer costs.
  G-Split also copies the facility box and cardinality constraints into its
  branches. G-Oracle obtains cardinality through graph mass conservation.
  [Graph geometry](../../src/modules/oracles/disjunctive/normalization/normalizationGraph.jl) · [DCGLP](../../src/modules/oracles/disjunctive/utilsDcglp.jl)
- G-Split uses G-Oracle at integer lazy callbacks and MostFractional at every
  tenth fractional callback opportunity. The graph methods evaluate the same
  violated-customer aggregate after primary separation. KN returns its own
  violated-customer aggregate in slim mode.
  [Benchmark driver](geographic_oracles_bnb.jl) · [Aggregate wrapper](../../src/modules/oracles/oracleAggregateQueryCut.jl)
- The fixed-query diagnostic uses the primary cut generators, a tighter
  refinement gap tolerance, and a direct two-branch assignment LP as the
  split-target reference. Direct CGP time includes its separate recourse LP.
  [Fixed-query implementation](geographic_graph_comparison.jl)

## Reproduce the tables

Use Julia 1.11, CPLEX, and the [integration environment](../../test/integration/README.md).
Run from the repository root. Timings depend on the machine and run.

```sh
out=experiments/benchmarks/results/geographic_paper_fractional_split_bnb
mkdir -p "$out"
for profile in 30:60 30:120 40:80; do
  facilities=${profile%:*}
  customers=${profile#*:}
  julia --project=test/integration experiments/benchmarks/geographic_oracles_bnb.jl \
    "$facilities" 2 120 0 shared_violated_aggregate_comparison false true 2 "$customers" \
    > "$out/${facilities}_${customers}_seeds_2_to_3.csv"
done
julia --project=test/integration experiments/benchmarks/scripts/geographic_paper_fixed_queries.jl "$out"
```

For the branch-and-cut table, group `SUMMARY` records by profile and method.
Count optimal statuses, sum `submitted_cuts`, nodes, and callbacks, and
average oracle and wall times over both seeds. Report each time-limited
run's incumbent, bound, and relative gap in the timeout table. For the
fixed-query table, average violation, time, LP solves, and knapsack calls
over the eight queries per profile and method. Report peak LP variables
and rows, including variable bounds, for the primary separation LP.

[Per-seed B&B summary](results/geographic_paper_fractional_split_bnb/bnb_summary.csv) ·
[Fixed-query results](results/geographic_paper_fractional_split_bnb/fixed_queries.csv) ·
[Query vectors](results/geographic_paper_fractional_split_bnb/queries.csv)
