#!/bin/bash
#SBATCH --job-name=pfbench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=shard:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --output=pfbench-%j.out

# Submit from the repository root with gpu_deps activated. The batch
# script already runs on the allocated node. One process drives all trials.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the repository root}"
exec bash scripts/run.sh "$@"
