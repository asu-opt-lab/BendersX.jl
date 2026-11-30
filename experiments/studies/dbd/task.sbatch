#!/usr/bin/env bash
set -euo pipefail

run_dir=$1
manifest=$2
task=${SLURM_ARRAY_TASK_ID:?Missing Slurm array index}
row=$(sed -n "$(( task + 1 ))p" "$manifest")
IFS=$'\t' read -r stage family instance network budget method frequency limit seed instance_id <<< "$row"
: "${instance_id:?Invalid task row}"
cpus=${SLURM_CPUS_PER_TASK:?Missing Slurm CPU allocation}

if [[ -n ${DBD_MODULE_INIT:-} ]]; then
    source "$DBD_MODULE_INIT"
fi
if [[ -n ${DBD_JULIA_MODULE:-} ]]; then module load "$DBD_JULIA_MODULE"; fi
if [[ -n ${DBD_CPLEX_MODULE:-} ]]; then module load "$DBD_CPLEX_MODULE"; fi

# Recourse scenarios may run concurrently. Each scenario LP uses one CPLEX
# thread. The separate DCGLP solve can use the entire allocation.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export JULIA_LOAD_PATH="@:@stdlib"
cd "$run_dir/source"
result_dir="$run_dir/results/$stage/$instance_id/$method-f$frequency"
mkdir -p "$result_dir"
output=$(mktemp -d "$result_dir/job-${SLURM_ARRAY_JOB_ID:-local}-$task.XXXXXX")
{
    head -n 1 "$manifest"
    printf '%s\n' "$row"
} > "$output/task.tsv"

exit_code=0
"${DBD_JULIA:-julia}" --startup-file=no --threads="$cpus" --project=experiments \
    experiments/studies/dbd/run.jl "$family" "$instance" "$network" "$budget" \
    "$method" "$frequency" "$limit" "$seed" "$cpus" "$output" > "$output/solver.log" 2>&1 || exit_code=$?
printf '%s\n' "$exit_code" > "$output/exit-code.txt"
exit "$exit_code"
