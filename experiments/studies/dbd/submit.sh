#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
    echo "Usage: bash submit.sh RUN_DIRECTORY {tune|main|controls|long} [manifest flags]" >&2
    exit 2
fi

checkout=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
mkdir -p "$1"
run_dir=$(cd "$1" && pwd)
stage=$2
shift 2
threads=${DBD_CPUS:-7}
slots=${DBD_SLOTS:-8}
mode=${DBD_DRY_RUN:-0}
site=${DBD_SITE:-generic}
partition=${DBD_PARTITION:-}
qos=${DBD_QOS:-}
[[ $threads =~ ^[1-9][0-9]*$ && $slots =~ ^[1-9][0-9]*$ ]] || exit 2

case "$site" in
    generic) ;;
    phoenix)
        # Phoenix's HTC limit is four hours, including startup and output.
        if [[ $stage == long ]]; then
            partition=${partition:-public}
        else
            partition=${partition:-htc}
        fi
        qos=${qos:-public}
        export DBD_JULIA_MODULE=${DBD_JULIA_MODULE-julia}
        export DBD_CPLEX_MODULE=${DBD_CPLEX_MODULE-cplex}
        ;;
    *)
        echo "Unknown DBD_SITE: $site. Use generic or phoenix." >&2
        exit 2
        ;;
esac

snapshot="$run_dir/source"
if [[ ! -d $snapshot ]]; then
    if [[ ! -f $checkout/experiments/Manifest.toml ]]; then
        echo "Instantiate the checkout's experiments environment before creating a study snapshot." >&2
        exit 2
    fi
    prepared=$(mktemp -d "$run_dir/.source.XXXXXX")
    trap 'rm -rf "$prepared"' EXIT
    mkdir -p "$prepared/experiments/studies"
    cp -R "$checkout/src" "$checkout/ext" "$prepared/"
    cp "$checkout/Project.toml" "$checkout/Artifacts.toml" "$prepared/"
    cp "$checkout/experiments/Project.toml" "$checkout/experiments/Manifest.toml" "$prepared/experiments/"
    cp -R "$checkout/experiments/studies/dbd" "$prepared/experiments/studies/"
    git -C "$checkout" rev-parse HEAD > "$prepared/base-revision.txt"
    git -C "$checkout" status --short > "$prepared/working-tree-status.txt"
    mv "$prepared" "$snapshot"
    trap - EXIT
fi

manifest=$(mktemp "$run_dir/.tasks.XXXXXX")
trap 'rm -f "$manifest"' EXIT
export JULIA_LOAD_PATH="@:@stdlib"
"${DBD_JULIA:-julia}" --startup-file=no --project="$snapshot/experiments" \
    "$snapshot/experiments/studies/dbd/manifest.jl" "$stage" "$@" > "$manifest"
tasks=$(( $(wc -l < "$manifest") - 1 ))
(( tasks > 0 ))

mkdir -p "$run_dir/manifests" "$run_dir/slurm"
destination="$run_dir/manifests/$stage.tsv"
matched_stage=
case "$stage" in
    main) matched_stage=long ;;
    long) matched_stage=main ;;
esac
if [[ -n $matched_stage && -f $run_dir/manifests/$matched_stage.tsv ]]; then
    for family in uflp snip; do
        proposed=$(awk -F '\t' -v family="$family" '$2 == family && $6 == "cbd-f" {print $7; exit}' "$manifest")
        frozen=$(awk -F '\t' -v family="$family" '$2 == family && $6 == "cbd-f" {print $7; exit}' "$run_dir/manifests/$matched_stage.tsv")
        if [[ $proposed != "$frozen" ]]; then
            echo "Main and long CBD-F frequencies must match for $family." >&2
            exit 2
        fi
    done
fi

solve_limit=$(awk -F '\t' 'NR > 1 && $8 > limit {limit = $8} END {print limit}' "$manifest")
wall_seconds=$((solve_limit + 900))
if [[ $site == phoenix && $partition == htc ]] && (( wall_seconds > 14400 )); then
    echo "Requested wall time exceeds Phoenix's four-hour HTC limit." >&2
    exit 2
fi
printf -v wall '%02d:%02d:%02d' "$((wall_seconds / 3600))" "$((wall_seconds / 60 % 60))" "$((wall_seconds % 60))"
if ! ln "$manifest" "$destination" 2>/dev/null; then
    cmp "$manifest" "$destination"
fi
array="1-$tasks%$slots"
if [[ -n ${DBD_SMOKE_TASK:-} ]]; then
    if ! [[ $DBD_SMOKE_TASK =~ ^[1-9][0-9]*$ ]] || (( DBD_SMOKE_TASK > tasks )); then
        echo "DBD_SMOKE_TASK must select one task between 1 and $tasks." >&2
        exit 2
    fi
    array=$DBD_SMOKE_TASK
fi
options=(--parsable --job-name="dbd-$stage" --array="$array"
         --nodes=1 --ntasks=1 --cpus-per-task="$threads" --mem="${DBD_MEMORY:-60G}"
         --time="$wall" --output="$run_dir/slurm/%x-%A_%a.log")
[[ -z $partition ]] || options+=(--partition="$partition")
[[ -z $qos ]] || options+=(--qos="$qos")
[[ -z ${DBD_ACCOUNT:-} ]] || options+=(--account="$DBD_ACCOUNT")
[[ -z ${DBD_DEPENDENCY:-} ]] || options+=(--dependency="$DBD_DEPENDENCY")

if [[ $mode == 1 ]]; then
    printf '%q ' sbatch "${options[@]}" "$snapshot/experiments/studies/dbd/task.sbatch" "$run_dir" "$destination"
    printf '\n'
    exit
fi
sbatch "${options[@]}" "$snapshot/experiments/studies/dbd/task.sbatch" "$run_dir" "$destination"
