# Computational benchmarks

The scripts in `benchmarks/` run larger UFLP and CFLP instances for computational
and performance evaluation. Routine package testing runs the small reference
cases under `test/integration/`. Both use the published Julia artifacts.

Install a supported IBM ILOG CPLEX runtime, then run from the repository root.

```bash
julia --project=experiments -e 'using Pkg; Pkg.instantiate()'
julia --project=experiments experiments/benchmarks/uflp_milp.jl --help
julia --project=experiments experiments/benchmarks/uflp_milp.jl --instance ga250a-1 --output_dir output
```

The Julia entry points contain the benchmark-specific model formulations,
Benders configurations, and result handling. Their command-line options
select instances and set run parameters. SLURM launchers in
`benchmarks/scripts/` record study settings and submit jobs. Adjust their
partition, account, and module settings for your cluster before running them.

## Manuscript example

The [geographic UFLP example](geographic_uflp/README.md) has its own Julia
environment, local model and oracle extensions, benchmark drivers, and
manuscript data.
