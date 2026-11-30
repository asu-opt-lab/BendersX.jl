#!/bin/bash
#SBATCH -t 0-01:00:00

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"

# Define variables to make the script more readable and maintainable

ROUND_VERSION="cflp_disjunctive_knapsack"
ROUND_DESCRIPTION="CFLP Benders BnB, disjunctive knapsack oracle, 7 private cores"
EXPERIMENT_VERSION="1"
HOUR="04"
EXPERIMENT_DESCRIPTION="${HOUR} hr SLURM allocation"

FILE_NAME="cflp_disjunctive_knapsack.jl"
RUNNER="experiments/benchmarks/run_benchmark.jl"
CONFIG="experiments/benchmarks/configs/cflp_disjunctive_knapsack.yaml"

# Define variables to make the script more readable and maintainable
OUTPUT_DIR="experiments/${ROUND_VERSION}/${EXPERIMENT_VERSION}"
ERR_OUT_DIR="${OUTPUT_DIR}/results"

if [ -d "${OUTPUT_DIR}" ]; then
    echo "Error: Experiment directory ${OUTPUT_DIR} already exists. Please use a different EXPERIMENT_VERSION or remove the existing directory."
    exit 1
fi

# Create necessary directories
module load julia
module load cplex
plan="$(julia --project=experiments "${RUNNER}" --config "${CONFIG}" --job-plan)"
IFS=$'\n' read -r -d '' -a job_plan < <(printf '%s\0' "${plan}")
THREADS="${job_plan[0]}"
instances=("${job_plan[@]:1}")

mkdir -p "${OUTPUT_DIR}"
mkdir -p "${ERR_OUT_DIR}"

# Save the preset and Julia scripts with the job output
cp "${CONFIG}" "${OUTPUT_DIR}/benchmark.yaml"
cp "${RUNNER}" "${OUTPUT_DIR}/run_benchmark.jl"
cp "experiments/benchmarks/solver_defaults.jl" "${OUTPUT_DIR}/solver_defaults.jl"
cp "experiments/benchmarks/${FILE_NAME}" "${OUTPUT_DIR}/${FILE_NAME}"

# Create experiment metadata markdown file
cat > "${OUTPUT_DIR}/experiment_metadata.md" << EOF
# Experiment Metadata

- **Round Version**: ${ROUND_VERSION}
- **Round Description**: ${ROUND_DESCRIPTION}
- **Experiment Version**: ${EXPERIMENT_VERSION}
- **Experiment Description**: ${EXPERIMENT_DESCRIPTION}
- **Date**: $(date "+%Y-%m-%d %H:%M:%S")
EOF

# Loop through the instances and create a job script for each
for instance in "${instances[@]}"; do
    JOBSCRIPT_FILE="${OUTPUT_DIR}/${instance}.sh"

    # Create job script file
    echo "#!/bin/bash" > "${JOBSCRIPT_FILE}"

    echo "#SBATCH -p htc" >> "${JOBSCRIPT_FILE}"
    # echo "#SBATCH -q grp_gbyeon" >> "${JOBSCRIPT_FILE}"
    echo "#SBATCH -N 1" >> "${JOBSCRIPT_FILE}"
    echo "#SBATCH -n 1" >> "${JOBSCRIPT_FILE}"
    echo "#SBATCH -c ${THREADS}" >> "${JOBSCRIPT_FILE}"
    # echo "#SBATCH --nodelist=pcc036" >> "${JOBSCRIPT_FILE}"
    echo "#SBATCH --mem=60G" >> "${JOBSCRIPT_FILE}"

    echo "#SBATCH -t 0-${HOUR}:00:00" >> "${JOBSCRIPT_FILE}"
    echo "#SBATCH -o ${ERR_OUT_DIR}/${instance}.out%j" >> "${JOBSCRIPT_FILE}"
    echo "#SBATCH -e ${ERR_OUT_DIR}/${instance}.err%j" >> "${JOBSCRIPT_FILE}"

    # Load necessary modules
    echo "module purge" >> "${JOBSCRIPT_FILE}"
    echo "module load julia" >> "${JOBSCRIPT_FILE}"
    echo "module load cplex" >> "${JOBSCRIPT_FILE}"

    # Run Julia script with algorithm parameters
    printf '%q ' julia --project=experiments "${OUTPUT_DIR}/run_benchmark.jl" --config "${OUTPUT_DIR}/benchmark.yaml" --instance "${instance}" --output_dir "${OUTPUT_DIR}" >> "${JOBSCRIPT_FILE}"
    printf '\n' >> "${JOBSCRIPT_FILE}"

    # Submit job
    sbatch "${JOBSCRIPT_FILE}"
    rm "${JOBSCRIPT_FILE}"
done
