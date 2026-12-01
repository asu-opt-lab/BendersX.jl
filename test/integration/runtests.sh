#!/bin/bash
#SBATCH -t 0-01:00:00

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

OUTPUT_DIR="test/results/round3"
# Define job script directory
JOBSCRIPT_DIR="./job_scripts"

# Create necessary directories
mkdir -p "${OUTPUT_DIR}"
mkdir -p "${JOBSCRIPT_DIR}"

instances=(
    "sequential_typical"
    "sequential_in_out_typical"
    "sequential_disjunctive"
    "callback_typical"
    "callback_disjunctive"
)

# Loop through the instances and create a job script for each
for instance in "${instances[@]}"; do
    JOBSCRIPT_FILE="${JOBSCRIPT_DIR}/${instance}.sh"
    
    # Create job script file
    echo "#!/bin/bash" > "${JOBSCRIPT_FILE}"

    echo "#SBATCH -p htc" >> "${JOBSCRIPT_FILE}"
    echo "#SBATCH -q grp_gbyeon" >> "${JOBSCRIPT_FILE}"
    echo "#SBATCH -N 1" >> "${JOBSCRIPT_FILE}"
    echo "#SBATCH -n 1" >> "${JOBSCRIPT_FILE}"
    echo "#SBATCH -c 14" >> "${JOBSCRIPT_FILE}"
    echo "#SBATCH --nodelist=pcc036" >> "${JOBSCRIPT_FILE}"
    echo "#SBATCH --mem=100G" >> "${JOBSCRIPT_FILE}"

    echo "#SBATCH -t 0-04:00:00" >> "${JOBSCRIPT_FILE}"
    echo "#SBATCH -o ${OUTPUT_DIR}/${instance}.out%j" >> "${JOBSCRIPT_FILE}"
    echo "#SBATCH -e ${OUTPUT_DIR}/${instance}.err%j" >> "${JOBSCRIPT_FILE}"

    # Load necessary modules
    echo "module purge" >> "${JOBSCRIPT_FILE}"
    echo "module load julia" >> "${JOBSCRIPT_FILE}"
    echo "module load cplex" >> "${JOBSCRIPT_FILE}"

    # Run Julia script with algorithm parameters
    echo "BENDERSX_FULL_INTEGRATION=true julia --project=test/integration test/integration/runtests.jl ${instance}" >> "${JOBSCRIPT_FILE}"

    # Submit job
    sbatch "${JOBSCRIPT_FILE}"
    rm "${JOBSCRIPT_FILE}"
done
