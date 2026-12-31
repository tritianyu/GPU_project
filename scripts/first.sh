#!/usr/bin/env bash
# From the Nash login node, with gpu_deps activated. The --compute branch
# is re-entered once by srun in the same shared working directory.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} == --compute ]]; then
    : "${SLURM_JOB_ID:?Missing Slurm allocation}"
    out=${2:?Missing output directory}
    export BIN=build-nash/pfbench
    unset PLAN_ONLY METHODS BACKENDS CASES REPS WARMUP
    echo "Slurm job $SLURM_JOB_ID on $(hostname)"
    build-nash/device_query
    # Keep the optional oracle solve separate from the model checks.
    METHODS=gain bash scripts/run.sh validate "$out/check"
    bash scripts/run.sh smoke "$out/smoke"
    # Benchmark failures remain in failures.csv even when the suite completes.
    CASES="case118 case300" REPS=1 WARMUP=0 METHODS="gain ilu klu" \
        bash scripts/run.sh main "$out/pilot"
    cat "$out/pilot/failures.csv"
    exit 0
fi

[[ $# == 0 ]] || { echo "Usage: bash scripts/first.sh" >&2; exit 2; }
mkdir -p runs
out=$(mktemp -d runs/first-XXXXXXXX)
pack() {
    local status=$?
    trap - EXIT
    echo "$status" > "$out/exit.txt"
    tar -czf "$out.tar.gz" "$out"
    echo "Exit $status. Return this file: $out.tar.gz"
    exit "$status"
}
trap pack EXIT

build() {
    : "${CONDA_PREFIX:?Run micromamba activate gpu_deps first}"
    git rev-parse HEAD
    git status --short --untracked-files=no
    cmake --version
    nvcc --version
    python3 -c 'import sys; print(sys.version); assert sys.version_info >= (3, 8)'
    (cd data && sha256sum -c SHA256SUMS)
    cmake -S . -B build-nash -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_ARCHITECTURES="${PF_ARCH:-75}" -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" \
        -DPF_CUDA=ON -DPF_KLU=ON -DPF_OPENMP=ON
    cmake --build build-nash --parallel 4
}
build 2>&1 | tee "$out/build.log"
srun --ntasks=1 --gres=shard:1 --cpus-per-task=4 --mem=4G \
    bash scripts/first.sh --compute "$out" 2>&1 | tee "$out/slurm.log"
