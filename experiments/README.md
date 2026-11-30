# Computational benchmarks

The scripts in `benchmarks/` run larger UFLP and CFLP instances for computational
and performance evaluation. Routine package testing runs the small reference
cases under `test/integration/`. Both use the published Julia artifacts.

Install a supported IBM ILOG CPLEX runtime, then run from the repository root.

```bash
julia --project=experiments -e 'using Pkg; Pkg.instantiate()'
julia --project=experiments experiments/benchmarks/run_benchmark.jl --help
julia --project=experiments experiments/benchmarks/run_benchmark.jl \
  --config experiments/benchmarks/configs/uflp_milp.yaml --instance ga250b-1 --output_dir output
```

The six presets in `benchmarks/configs/` specify the Julia driver, problem,
artifact dataset, instance list, solver, seed, time limit in seconds, and
solver threads.
The shared runner executes the full instance list unless you pass `--instance`.
Use `--build_only true` with a MILP or UFLP Benders preset to build without
solving. Each MILP solve writes a CSV named `<preset name>_<instance>.csv`
with the effective settings and solver results.
The existing `cflp_milp.jl` and `uflp_milp.jl` commands still default to their
original single instances.

The runner supports the `large` and `locssall` datasets for both problem families.
The knapsack and disjunctive presets also specify their preprocessing limits
and, where applicable, callback frequency and DCGLP settings. The runner
logs the effective arguments and calls the corresponding Julia driver.
The drivers retain their existing direct command-line entry points.

SLURM launchers in `benchmarks/scripts/` submit one job per instance, read
the instance list and thread count from the YAML preset, and save a copy of
the preset and Julia scripts with the job output. Adjust the partition,
account, wall-clock allocation, and module settings for your cluster.

## Matched DBD paper study

The [DBD study](studies/dbd/README.md) fixes the UFLP and SNIP instance
populations, method comparisons, and solve budgets. Its SLURM launcher
snapshots the study YAML, source, and package versions. The standalone
benchmark presets above remain available for individual runs.
