#!/usr/bin/env bash
# Run from the Nash login node. Each grid has a separate allocation and archive.
#   bash scripts/final.sh [--plan] [all|check|main|profile|m100|m500]
#   CASES="case9241pegase case13659pegase" bash scripts/final.sh main
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C BIN=build-nash/pfbench
unset BACKENDS METHODS PLAN_ONLY
all_cases="case118 case300 case1354pegase case2869pegase case9241pegase case13659pegase"
profile_cases="case1354pegase case9241pegase"
die() { echo "$*" >&2; exit 2; }

# Called on a compute node (or locally to write plans only). Keep profiling
# separate from timing, even if they share an allocation and an executable.
run_grid() {
    local dir=$1 grid=$2 phase suite reps warm code=0
    shift 2
    for phase in "$@"; do
        reps=${REPS:-5}
        warm=${WARMUP:-3}
        case $phase in
            main) suite=final ;;
            m100) suite=final-m100 ;;
            m500)
                suite=final-m500
                reps=${LONG_REPS:-3}
                warm=${LONG_WARMUP:-1} ;;
            profile)
                suite=final-profile
                reps=${PROFILE_REPS:-1}
                warm=${PROFILE_WARMUP:-1} ;;
            *) die "Unknown phase $phase" ;;
        esac
        CASES="$grid" REPS="$reps" WARMUP="$warm" bash scripts/run.sh "$suite" "$dir/$phase" || code=$?
    done
    return "$code"
}
run_checks() {
    local dir=$1 grids=$2
    if [[ ${PLAN_ONLY:-0} != 1 ]]; then
        export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
        export OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_PLACES=cores
        export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        echo "Checking Cap64 on $(hostname) in job $SLURM_JOB_ID"
        build-nash/device_query
        python3 scripts/check_cap64.py --bin "$BIN" --out "$dir/check"
    fi
    CASES="$grids" REPS=1 WARMUP=0 bash scripts/run.sh shapes "$dir/shapes"
}
case ${1:-} in
    --compute|--check)
        : "${SLURM_JOB_ID:?Missing Slurm allocation}"
        mode=$1
        shift
        if [[ $mode == --check ]]; then run_checks "$@"; else run_grid "$@"; fi
        exit 0 ;;
    --plan) export PLAN_ONLY=1; shift ;;
esac
phase=${1:-all}
usage='Usage: bash scripts/final.sh [--plan] [all|check|main|profile|m100|m500]'
[[ $# -le 1 ]] || die "$usage"
case $phase in
    all|check|main|m100) grids=${CASES:-$all_cases} ;;
    m500) grids=${CASES:-case13659pegase} ;;
    profile) grids=${CASES:-$profile_cases} ;;
    *) die "$usage" ;;
esac
read -ra cases <<< "$grids"
(( ${#cases[@]} )) || die "No cases selected"
seen=" "
for grid in "${cases[@]}"; do
    [[ " $all_cases " == *" $grid "* && $seen != *" $grid "* ]] || die "Invalid or duplicate case $grid"
    seen+="$grid "
done
phases_for() {
    phases=("$phase")
    if [[ $phase == all ]]; then
        phases=(main)
        if [[ $1 == case13659pegase ]]; then phases+=(m500); fi
        if [[ -n ${CASES:-} || " $profile_cases " == *" $1 "* ]]; then phases+=(profile); fi
    fi
}
mkdir -p runs
if [[ ${PLAN_ONLY:-0} == 1 ]]; then
    out=$(mktemp -d runs/final-plan-XXXXXXXX)
    echo 'At execution, scripts/check_cap64.py checks CPU and GPU before timing.'
    run_checks "$out" "$grids"
    if [[ $phase != check ]]; then
        for grid in "${cases[@]}"; do
            phases_for "$grid"
            run_grid "$out/$grid" "$grid" "${phases[@]}"
        done
    fi
    echo "Plans only, no build or Slurm calls. See $out"
    exit 0
fi

: "${CONDA_PREFIX:?Run micromamba activate gpu_deps first}"
command -v srun >/dev/null || die 'Run on the Nash login node or use --plan'
out=$(mktemp -d runs/final-XXXXXXXX)
echo "Results: $out"
echo 'case,phase,failed_trials' > "$out/status.csv"
echo 'case,srun_exit,archive' > "$out/archives.csv"
pack_index() {
    local status=$?
    trap - EXIT
    echo "$status" > "$out/exit.txt"
    # Retain all per-trial timings, logs, manifests and failure explanations.
    # Keep check and shapes exports. Only the per-grid archives duplicate
    # the much larger solve states and profiled inverse coefficients.
    tar -czf "$out-index.tar.gz" --exclude='*/case*/*/*.state.csv' \
        --exclude='*/case*/*/*.inverse.csv' --exclude='*/case*/*/*.tiles.csv' "$out"
    echo "Exit $status. Return $out-index.tar.gz first."
    cat "$out/archives.csv"
    exit "$status"
}
trap pack_index EXIT
build() {
    echo "phase=$phase grids=$grids"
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
resources=(--ntasks=1 --gres="${PF_GRES:-shard:1}" --cpus-per-task=4 --mem="${PF_MEM:-4G}")
srun "${resources[@]}" bash scripts/final.sh --check "$out" "$grids" 2>&1 | tee "$out/check.log"

# A recorded solver failure is data. Missing files and incomplete Slurm
# allocations are driver errors. Retain both and continue to the next grid.
driver_status=0
record_failures() {
    local csv=$1 label=$2 count
    if [[ -s $csv ]]; then
        count=$(awk 'END {print NR-1}' "$csv")
        if (( count )); then echo "$label: $count failed trials. See $csv"; fi
    else
        count=missing
        driver_status=1
    fi
    echo "$label,$count" >> "$out/status.csv"
}
record_failures "$out/shapes/failures.csv" "all,shapes"
if [[ $phase != check ]]; then
    for grid in "${cases[@]}"; do
        phases_for "$grid"
        dir="$out/$grid"
        mkdir "$dir"
        code=0
        srun "${resources[@]}" bash scripts/final.sh --compute "$dir" "$grid" "${phases[@]}" \
            2>&1 | tee "$dir/slurm.log" || code=$?
        if (( code )); then driver_status=1; fi
        for stage in "${phases[@]}"; do
            record_failures "$dir/$stage/failures.csv" "$grid,$stage"
        done
        archive="$out-$grid.tar.gz"
        if ! tar -czf "$archive" "$dir"; then driver_status=1; archive=failed; fi
        echo "$grid,$code,$archive" >> "$out/archives.csv"
    done
fi
echo 'Solver failures are recorded separately from driver errors:'
cat "$out/status.csv"
exit "$driver_status"
