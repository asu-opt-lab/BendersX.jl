# Matched DBD study on ASU Phoenix

Run these commands from the repository root with Julia 1.11, a working CPLEX.jl installation, and SLURM. Dataset files are resolved
through the package artifacts. Instantiate and run one task on a compute
node before launching a full array, especially if the nodes use a separate
Julia depot or cannot fetch artifacts.

## Prepare and tune

On Phoenix, `DBD_SITE=phoenix` selects `htc/public` for tuning, main, and
controls, and `public/public` for the long array. The long array requests
4 hours and 15 minutes of wall time so the solver can have its full four
hours. Phoenix's HTC partition has a four-hour wall limit.
[Phoenix partitions and QoS](https://asurc.atlassian.net/wiki/spaces/RC/pages/2594111489/Phoenix%2BPartitions%2Band%2BQoS)

Check the available Julia and CPLEX modules on Phoenix. The repository's
existing launchers use the names `julia` and `cplex`. Use versioned module
names when available so setup and compute jobs use the same versions.
[ASU software modules](https://asurc.atlassian.net/wiki/spaces/RC/pages/1904902157/Using%2BSoftware%2BModules)

~~~bash
module avail julia
module avail cplex
export DBD_SITE=phoenix DBD_CPUS=7 DBD_SLOTS=8 DBD_MEMORY=60G
export DBD_JULIA_MODULE=julia DBD_CPLEX_MODULE=cplex
module load "$DBD_JULIA_MODULE" "$DBD_CPLEX_MODULE"
julia --version

run="${SCRATCH:-/scratch/$USER}/dbd-study"
launcher=experiments/studies/dbd/submit.sh
export JULIA_DEPOT_PATH="$run/julia-depot:"
JULIA_LOAD_PATH="@:@stdlib" julia --project=experiments -e '
    using Pkg
    Pkg.instantiate()
    using BendersX, CPLEX
    BendersX.get_artifact_path("uflp_allkoerkelghosh")
    BendersX.get_artifact_path("snip")
'
DBD_DRY_RUN=1 bash "$launcher" "$run" tune
~~~

A dry run writes the task manifest and snapshots the code, study YAML, instance
catalog, and resolved experiments environment. Run it from the revision you
want to use for all stages. Setup uses a shared scratch depot so compute jobs
can reuse the installed packages and datasets.
Keep the run directory and depot paths the same for later submissions, and
copy completed results to durable storage.
[ASU storage documentation](https://asurc.atlassian.net/wiki/spaces/RC/pages/1853292563/Storage%2BFile%2BSystems)

If CPLEX.jl cannot locate the library, check `module show "$DBD_CPLEX_MODULE"`.
Set `CPLEX_STUDIO_BINARIES` to the module's directory containing
`libcplex*.so`, then run `Pkg.build("CPLEX")` in the snapshot environment.
For a lab allocation, override `DBD_PARTITION`, `DBD_QOS`, and
`DBD_ACCOUNT` with the partition, QoS, and account assigned to you.
[CPLEX.jl installation](https://github.com/jump-dev/CPLEX.jl#installation)

Copy the historical CBD table to `$run/historical-cbd.csv` before inspecting
the new comparisons. Its header is `instance_id,cbd_seconds,solved`, where
`solved` is `true` or `false`. Use IDs such as `ga250a-1` and
`snip3-i0-b30`. Keep the frozen file with the study outputs. The long
manifest chooses six from each family, putting unsolved instances first,
then sorting by decreasing CBD time and by instance ID.

Before the full array, check the study objective against an independent
formulation on small UFLP and SNIP cases. In local validation, the existing
uninstrumented CBD solve reported an optimum of 130 for a synthetic tied-cost
UFLP instance whose optimum is 40. The four study methods reproduced the
reference objective on UFLP `p1`.

Submit one smoke task to a compute node. Once it completes successfully,
submit the tuning array:

~~~bash
DBD_SMOKE_TASK=1 bash "$launcher" "$run" tune
# After the smoke job succeeds:
bash "$launcher" "$run" tune
~~~

Each tuning frequency uses the same 12 instances, disjoint from the control
subset. The full benchmark includes those 12 instances. The manifest IDs
also allow a summary on the 148 instances outside the pilot. After comparing
the pilot results, freeze one CBD-F interval per family. Frequency is measured
in **fractional callback opportunities**, consistent with BendersX's
`UserCallbackParam`.

## Submit the study

Set `uflp_frequency` and `snip_frequency` to the selected values (1 or 250).
Before inspecting the main results, freeze the long-run selection with a dry
run of the long stage and the historical CBD CSV. Main and long use the same
tuned frequencies. The stages reuse the pilot's snapshot and Julia manifest.

~~~bash
DBD_DRY_RUN=1 bash "$launcher" "$run" long \
    --history "$run/historical-cbd.csv" \
    --uflp-frequency "$uflp_frequency" --snip-frequency "$snip_frequency"
main_job=$(bash "$launcher" "$run" main \
    --uflp-frequency "$uflp_frequency" --snip-frequency "$snip_frequency")
controls_job=$(DBD_DEPENDENCY="afterany:${main_job%%;*}" \
    bash "$launcher" "$run" controls)
DBD_DEPENDENCY="afterany:${controls_job%%;*}" \
    bash "$launcher" "$run" long \
      --history "$run/historical-cbd.csv" \
      --uflp-frequency "$uflp_frequency" --snip-frequency "$snip_frequency"
~~~

The dependency chain keeps the main, control, and long arrays from
overlapping. The throttle applies per array. Wait for tuning to finish
before submitting the chain.

| Stage | Tasks | Solve budget |
| --- | ---: | ---: |
| Tuning | 24 CBD-F runs | 1 hour |
| Main | 480 runs across 90 UFLP and 70 SNIP instances | 1 hour |
| Controls | 24 DBD-B, 24 frozen-root, 24 no-strengthening, 12 opposite-face, and 6 depth-check jobs | 1 hour |
| Long | 36 runs on 12 historical CBD selections | 4 hours |

The job wall limits include 15 minutes for Julia startup and output.
Manifests record each seed, instance, method, and budget. A stage's manifest
must match the existing file on resubmission. Each attempt has a separate
results directory. Use a new run directory for changed code or fixtures.

## Configurations and records

[`study.yaml`](study.yaml) defines the stage matrix, solve budgets, and
family-specific settings. [`instances.csv`](instances.csv) lists all 90 UFLP
and 70 SNIP IDs and freezes membership in the tuning, mechanism, and face
subsets. In SNIP IDs such as `snip3-i0-b30`, `3` is the interdiction setting
passed as `snip_no`, `0` is the network instance, and `30` is the budget.
The long subset is selected from historical results supplied by the user.

- UFLP uses `LargestFractional()` (largest fractional **index** in this
  implementation), vertical reverse-polar normalization, and the top 5%
  of violated byproducts. SNIP uses the same split rule, infinity-distance
  normalization, DCGLP reuse, lifting, and all violated byproducts. DBD
  runs every 250 fractional callback opportunities in both families.
- CBD, CBD-F, and DBD start with the same family-specific LP preprocessing.
  The preprocessing caps are 100 seconds for UFLP and 200 for SNIP.
  The matched runs supply no external incumbent or MIP start. Ordinary DBD
  calls use a 100-second separation cap and at most 250 refinement rounds.
  The CPLEX master uses one thread. Independent SNIP scenario LPs use one
  solver thread per Julia worker. The DCGLP can use all allocated CPUs
  because it is solved separately from the scenario batch. The SNIP
  threading choice differs from the historical record and applies across
  all matched configurations.
- DBD-B charges the full separation call and discards generated split cuts
  from the user-cut stream and its retained pool. Frozen-root B, D, and
  B+D copy the same LP and use the same separation call's returned cut
  pool. A root with no fractional query is recorded explicitly.
- The six UFLP depth probes use the same root candidate and split seed for
  both face settings, disable strengthening and early round/gap stops,
  and have a finite job budget. The CSV labels numerical acceptance
  `certified` only when the recorded recourse checks accept and the
  returned cut matches the positive depth within tolerance. Compare
  depths for pairs with both rows certified.
- `summary.csv` records the final Benders status, incumbent, bound, gap,
  wall time, nodes, cut counts, and work counters. `separation.csv` records
  fractional attempts, whether they completed, returned cuts, normalized split violation,
  and DCGLP dimensions. `root.csv` reports reoptimization results or
  paired depth checks. `history.csv` records time-stamped CPLEX bounds
  and incumbents at integer callbacks and at termination. The solver log supplements it,
  including incumbent updates and node log entries sampled every 100 nodes.
  `task.tsv` and `exit-code.txt` identify each attempt and its exit status.
- Recourse batches count calls to a problem-level recourse oracle.
  Components count attempted SNIP scenario LPs or the customers evaluated
  as a single solver-free UFLP batch. Component seconds sum scenario wall
  times (or the UFLP batch time once), so they may exceed elapsed wall
  time. The DCGLP round and LP counters cover rounds that reached the
  normalization update. Total disjunctive-call time also includes
  interrupted final rounds when the Oracle returns through its fallback.

## Later paper studies

Add focused matrices after their Julia workflows are available. The current
protocol covers the matched one-hour benchmark, byproduct control,
frozen-root comparison, strengthening and face probes, and four-hour
robustness runs. The extensive-form baseline, joint versus componentwise
separation, matched normalization and scheduling comparisons, and
closest-method comparison need separate study configurations. Keep the
multiterm extension optional.
