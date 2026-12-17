# Graph normalization and separation targets on geographic UFLP

The standalone and refinement methods use
`UFLKnapsackOracleParam(slim=false, add_only_violated_cuts=true)`.
The two refinement methods add individual customer cuts
to the separation LP and return a graph-normalized cut to the B&B master.
The standalone method submits the violated customer cuts directly.

| Method | Target | Separation |
| --- | --- | --- |
| `knapsack` | Base epigraph | Customerwise Benders cuts |
| `direct_cgp` | Base epigraph | `GeographicUFLPDualOracle` with graph normalization |
| `trivial_refinement` | Base epigraph | Graph `SplitOracle` with `TrivialSplit()` |
| `split_refinement` | Split hull | Graph `SplitOracle` with `MostFractional()` |

Both refinement methods disable strengthening, lifting, original-candidate
cuts and reuse of previously generated graph cuts. They retain the Benders
cuts in the separation LP across calls. The direct CGP also reuses its model.
All graph methods use the same graph and `kappa=1`. Separation and B&B use
single-threaded CPLEX.

The fixed-query experiment stores the same candidates for every method. The
queries are the uniform fractional point at half and at all of its base
recourse, a seeded mixture of two integer points at 90% of its base recourse,
and an integer point at half of its base recourse. For the knapsack method,
the raw and normalized violations are the maxima over its returned pool,
computed independently. Each cut is scaled to satisfy the graph coefficient
bounds before taking the normalized maximum. The direct CGP provides the
reference for the base epigraph. An expanded two-branch assignment LP with
the same split provides the reference for the split hull.

`fixed_queries.csv` records cut generation time, base-oracle calls, LP solves,
and the number of LP variables and constraints, including variable bounds.
For refinement, LP solves count the refinement iterations. For the direct CGP
the count is one. The LP sizes are formulation-size measures. The
`setup_seconds` field records model construction separately, once per
instance for each persistent method and once per query for the direct split
reference. `GeographicUFLPDualOracle` solves a separate recourse LP, whose
solve count and size have their own columns. Its cut-generation time includes
both LPs. Iterative methods and the direct split reference obtain recourse
values from the knapsack oracle, and those calls are included.

`branch_and_cut.csv` records a full solve and a separate root-only run with
CPLEX's node limit set to zero. All methods use lazy cuts and a user-cut
frequency of 10 fractional callback opportunities. The root-only best bound
is the root-bound measurement. Use the full run's proven optimum for the
instance to compute a relative root gap. The CSV includes solver and Benders
statuses, objective bound, incumbent, final gap, node count, submitted cuts,
callback counts, base-oracle calls, separation time, and wall time.
The standalone method can submit several cuts on a callback. The graph
methods route one graph cut to the master on successful separation.
CPLEX enforces the B&B cap. A callback near the deadline gets at least one
second to finish, which lets CPLEX retain the incumbent and bound and can
produce a wall time slightly over the cap.

Run from the repository root with the
[integration environment](../../test/integration/README.md) and a CPLEX
runtime.

    julia --project=test/integration experiments/benchmarks/geographic_graph_comparison.jl \
      6,12,30 1,2 30 experiments/benchmarks/results/geographic_graph_comparison

The first two arguments are comma-separated facility sizes and seeds. Customer
count is twice the facility count and cardinality is one quarter of the
facility count rounded up, with a minimum of two. The third argument is the
time cap in seconds. The fourth argument is the output directory. The script
warms up all methods on a separate instance before recording times.

## Customer scaling at fixed facility count

The customer-scaling experiment fixes 30 facilities, cardinality 8, and
`kappa=1`. For each seed it generates the largest customer set once and
uses prefixes for the smaller profiles. It measures Direct CGP and
`TrivialSplit` on the four shared queries, reusing each separation LP
across those queries. It records total oracle time, time inside the
separation and recourse LP solves, and JuMP formulation sizes including
coefficient counts and variable bounds. The measured scope is fixed-query
separation.

    julia --project=test/integration experiments/benchmarks/geographic_customer_scaling.jl \
      60,120,240,480,960 1,2 60 experiments/benchmarks/results/geographic_customer_scaling

The arguments select customer counts, seeds, query time limit in seconds,
and the output directory. The output includes the paired measurements in
`customer_scaling.csv` and the stored queries in `queries.csv`.
