## Small-instance integration tests

The `test/integration/` directory contains a structured collection of runnable test
suites. Each suite focuses on a specific **execution environment**, and within
each suite, the algorithms are checked on multiple problem families:

* Uncapacitated Facility Location Problem (UFLP)
* Capacitated Facility Location Problem (CFLP)
* Stochastic Capacitated Facility Location Problem (SCFLP)
* Stochastic Uncapacitated Facility Location Problem (SUFLP)
* Stochastic Network Interdiction Problem (SNIP)

| Test suite | Folder | Oracles demonstrated | Environments demonstrated |
| --- | --- | --- | --- |
| **Sequential (typical)** | `sequential_typical/` | Typical oracles, including `ClassicalOracle`, problem-specific knapsack oracles, and `SeparableOracle` (for SCFLP and SNIP) | `BendersSeq` |
| **Sequential In-Out (typical)** | `sequential_in_out_typical/` | Typical oracles (same as above) | `BendersSeqInOut` |
| **Sequential (disjunctive)** | `sequential_disjunctive/` | `SplitOracle` with `LpDistanceNormalization` combined with typical oracles | `BendersSeq` |
| **Callback (typical)** | `callback_typical/` | Typical oracles (classical, knapsack-based, and separable) | `BendersBnB` with lazy callbacks and varying root preprocessing via subtypes of `AbstractBendersSeq` |
| **Callback (disjunctive)** | `callback_disjunctive/` | `SplitOracle` with `LpDistanceNormalization` combined with typical oracles | Same as above, additionally including user callbacks |

---


## Structure of Each Test Suite

Within each test-suite directory (e.g. `sequential_typical/`), the
corresponding `runtests.jl` typically includes:

```text
ufl.jl    # Uncapacitated Facility Location
cfl.jl    # Capacitated Facility Location
scfl.jl   # Stochastic Capacitated Facility Location
snip.jl   # Stochastic Network Interdiction
```

Each of these files:

* loads problem-specific data, models, and oracles from `src/problems/...`,
* constructs appropriate masters, oracles, and environments,
* runs the algorithm and validates correctness (often against a reference MIP).

---

## Running the integration tests

Install a supported IBM ILOG CPLEX runtime and instantiate the separate test
environment. Run these commands from the repository root.

```bash
julia --project=test/integration -e 'using Pkg; Pkg.instantiate()'
julia --project=test/integration test/runtests.jl
```

The default run selects one reference instance per problem family. Set
`BENDERSX_FULL_INTEGRATION=true` to include the original instance ranges.
The expected objectives are stored in `test/reference_objectives/`.
