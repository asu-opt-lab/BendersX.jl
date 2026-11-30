# Integration tests

These suites exercise sequential, in-out, disjunctive, and callback Benders
configurations against the objectives in [reference_objectives](../reference_objectives).
The routine selection uses UFLP and CFLP `p1`, the 10-facility, 10-customer,
5-scenario stochastic instance `f10-c10-s5-r3-1`, and the first three scenarios from SNIP instance 0 at budget 30, with their
probabilities rescaled to sum to one.
The problem readers obtain these datasets from the shared Julia artifacts.

Install a supported IBM ILOG CPLEX runtime and run from the repository root.

```bash
julia --project=test/integration -e 'using Pkg; Pkg.instantiate()'
julia --project=test/integration test/runtests.jl
```

The regular package environment can run the unit tests without CPLEX.
The integration runner skips its suites when CPLEX or CSV is unavailable.
To run the original instance ranges, or to regenerate the reference CSVs,
use the following commands from the repository root.

```bash
BENDERSX_FULL_INTEGRATION=true julia --project=test/integration test/runtests.jl
julia --project=test/integration test/reference_objectives/generate_reference_objectives.jl
```

To run a single suite, pass its directory name to the integration runner.

```bash
julia --project=test/integration test/integration/runtests.jl sequential_typical
```

The optional `runtests.sh` launcher submits the full instance ranges as one
SLURM job per suite. Adjust the cluster settings before submitting.
