#!/bin/bash
#SBATCH -t 0-01:00:00

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"

ROUND_VERSION="vertical_reverse_polar/uflp_knapsack"
ROUND_DESCRIPTION="vertical_reverse_polar hard UFL, freq500, knapsack, 7 private cores, CPLEX"
EXPERIMENT_VERSION="750_supplemental"
HOUR="04"
EXPERIMENT_DESCRIPTION="${HOUR} hr SLURM allocation"

FILE_NAME="uflp_bnb_disj_freq500.jl"
RUNNER="experiments/benchmarks/run_benchmark.jl"
CONFIG="experiments/benchmarks/configs/uflp_bnb_disj_freq500.yaml"
SHELL_FILE_NAME="uflp_bnb_disj_freq500.sh"

OUTPUT_DIR="experiments/${ROUND_VERSION}/${EXPERIMENT_VERSION}"
ERR_OUT_DIR="${OUTPUT_DIR}/results"

if [ -d "${OUTPUT_DIR}" ]; then
    echo "Error: Experiment directory ${OUTPUT_DIR} already exists. Please use a different EXPERIMENT_VERSION or remove the existing directory."
    exit 1
fi

module load julia
module load cplex
plan="$(julia --project=experiments "${RUNNER}" --config "${CONFIG}" --job-plan)"
IFS=$'\n' read -r -d '' -a job_plan < <(printf '%s\0' "${plan}")
THREADS="${job_plan[0]}"
instances=("${job_plan[@]:1}")

mkdir -p "${OUTPUT_DIR}"
mkdir -p "${ERR_OUT_DIR}"

cp "${CONFIG}" "${OUTPUT_DIR}/benchmark.yaml"
cp "${RUNNER}" "${OUTPUT_DIR}/run_benchmark.jl"
cp "experiments/benchmarks/solver_defaults.jl" "${OUTPUT_DIR}/solver_defaults.jl"
cp "experiments/benchmarks/${FILE_NAME}" "${OUTPUT_DIR}/${FILE_NAME}"
cp "experiments/benchmarks/scripts/${SHELL_FILE_NAME}" "${OUTPUT_DIR}/${SHELL_FILE_NAME}"

cat > "${OUTPUT_DIR}/experiment_metadata.md" << EOF
# Experiment Metadata

- **Round Version**: ${ROUND_VERSION}
- **Round Description**: ${ROUND_DESCRIPTION}
- **Experiment Version**: ${EXPERIMENT_VERSION}
- **Experiment Description**: ${EXPERIMENT_DESCRIPTION}
- **Date**: $(date "+%Y-%m-%d %H:%M:%S")
EOF


for instance in "${instances[@]}"; do
    JOBSCRIPT_FILE="${OUTPUT_DIR}/${instance}.sh"

    echo "#!/bin/bash" > "${JOBSCRIPT_FILE}"

    echo "#SBATCH -p general" >> "${JOBSCRIPT_FILE}"
    echo "#SBATCH -q grp_gbyeon" >> "${JOBSCRIPT_FILE}"
    echo "#SBATCH -N 1" >> "${JOBSCRIPT_FILE}"
    echo "#SBATCH -n 1" >> "${JOBSCRIPT_FILE}"
    echo "#SBATCH -c ${THREADS}" >> "${JOBSCRIPT_FILE}"
    echo "#SBATCH --nodelist=pcc036,pcc037" >> "${JOBSCRIPT_FILE}"
    echo "#SBATCH --mem=60G" >> "${JOBSCRIPT_FILE}"

    echo "#SBATCH -t 0-${HOUR}:30:00" >> "${JOBSCRIPT_FILE}"
    echo "#SBATCH -o ${ERR_OUT_DIR}/${instance}.out%j" >> "${JOBSCRIPT_FILE}"
    echo "#SBATCH -e ${ERR_OUT_DIR}/${instance}.err%j" >> "${JOBSCRIPT_FILE}"

    echo "module purge" >> "${JOBSCRIPT_FILE}"
    echo "module load julia" >> "${JOBSCRIPT_FILE}"
    echo "module load cplex" >> "${JOBSCRIPT_FILE}"

    printf '%q ' julia --project=experiments "${OUTPUT_DIR}/run_benchmark.jl" --config "${OUTPUT_DIR}/benchmark.yaml" --instance "${instance}" --output_dir "${OUTPUT_DIR}" >> "${JOBSCRIPT_FILE}"
    printf '\n' >> "${JOBSCRIPT_FILE}"

    sbatch --partition=general "${JOBSCRIPT_FILE}"
    rm "${JOBSCRIPT_FILE}"
done
