# Geographic SplitOracle: violated-only DCGLP cuts

## Question

The graph-normalized `SplitOracle` was spending most of its time in its
separation oracle. The DCGLP calls the two typical oracles at each
disjunctive point. With `UFLKnapsackOracle(slim=false)`, each typical oracle
can return one supporting cut per customer, including cuts that are already
satisfied at the current disjunctive point. The DCGLP then adds those cuts to
its LP master.

This experiment checks whether restricting those additions to currently
violated customer cuts reduces DCGLP solve time. It sets
`UFLKnapsackOracleParam(add_only_violated_cuts=true)` for the two typical
oracles used by the split oracle. The SplitOracle still uses
`GraphNormalization`, `TrivialSplit`, and `slim=false`.

This setting filters cuts sent into the **DCGLP master**. The benchmark has
`add_benders_cuts_to_master=0`, so it does not add the typical customer cuts
to the original BendersBnB master. The SplitOracle's returned disjunctive cut
is still used by BendersBnB.

## Result

Both runs use the same generated instance: 30 facilities, 60 customers,
cardinality 8, seed 1. They solve to the same objective, `39.0850066495`,
with zero reported gap and one generated cut per callback.

| DCGLP cut selection | B&B nodes | Oracle calls | DCGLP iterations | Wall time | Oracle time |
| --- | ---: | ---: | ---: | ---: | ---: |
| All customer cuts | 197 | 3,877 | 3,955 | 144.36 s | 128.91 s |
| Violated customer cuts only | 56 | 2,570 | 2,685 | 27.12 s | 17.26 s |

On this instance, violated-only cuts reduced total time by 81% and oracle time
by 87%. Total DCGLP iterations fell by 32%; iterations per oracle call stayed
near one (1.02 versus 1.04). The larger gain is that each DCGLP master has
fewer accumulated rows and solves faster. The verbose iteration log prints
master timings rounded to two decimal places, so its accumulated master-time
breakdown is approximate.

These results are for this instance and solver configuration; they do not
guarantee the same speedup on other instances.

## Reproduce

From the repository root, run the baseline and violated-only versions:

```sh
julia --project=. experiments/benchmarks/geographic_oracles_bnb.jl \
  30 1 120 0 split_graph false false

julia --project=. experiments/benchmarks/geographic_oracles_bnb.jl \
  30 1 120 0 split_graph false true
```

The final argument controls `only_violated_dcglp`. Set the penultimate
argument to `true` to print per-iteration DCGLP timing diagnostics.

## Artifacts

- Baseline BendersBnB run: [`geographic_oracles_bnb_30_1.csv`](results/geographic_oracles_bnb_30_1.csv)
- Violated-only BendersBnB run: [`geographic_split_30_1_violated_only.csv`](results/geographic_split_30_1_violated_only.csv)
- Baseline DCGLP profile: [`geographic_split_profile_30_1.log`](results/geographic_split_profile_30_1.log)
- Violated-only DCGLP profile: [`geographic_split_profile_30_1_violated_only.log`](results/geographic_split_profile_30_1_violated_only.log)
- Benchmark implementation: [`geographic_oracles_bnb.jl`](geographic_oracles_bnb.jl)
