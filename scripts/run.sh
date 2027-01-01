#!/usr/bin/env bash
# On Nash launch this script once per suite with srun or scripts/run.sbatch.
set -euo pipefail
export LC_ALL=C
die() { printf '%s\n' "$*" >&2; exit 2; }

all_cases="case118 case300 case1354pegase case2869pegase case9241pegase case13659pegase"
cases=$all_cases backends="cpu gpu" reps=11 warm=3
suite=${1:-}
case "$suite" in
    smoke) cases=case118; reps=1; warm=0 ;;
    validate) cases="case118 case300"; backends=cpu; reps=1; warm=0 ;;
    shapes) backends=cpu; reps=1; warm=0 ;;
    main|ablations|sensitivity) ;;
    scaling) cases="case1354pegase case9241pegase"; backends=cpu ;;
    profile) cases="case118 case1354pegase"; reps=1; warm=1 ;;
    final|final-m100) reps=5 ;;
    final-m500) cases=case13659pegase; reps=3; warm=1 ;;
    final-profile) cases="case1354pegase case9241pegase"; backends=gpu; reps=1; warm=1 ;;
    *) die "Usage: bash scripts/run.sh {smoke|validate|shapes|main|ablations|sensitivity|scaling|profile|final|final-m100|final-m500|final-profile} [OUT]" ;;
esac
(( $# <= 2 )) || die "Expected suite and optional output directory"
out=${2:-runs/$suite-${SLURM_JOB_ID:-$(date -u +%Y%m%dT%H%M%SZ)}}
bin=${BIN:-build/pfbench}
read -ra grids <<< "${CASES:-$cases}"
read -ra devices <<< "${BACKENDS:-$backends}"
cores=(1 2 4 8)
limit=
if [[ $suite == scaling ]]; then
    if [[ -n ${THREADS:-} ]]; then read -ra cores <<< "$THREADS"; fi
    if [[ -n ${SLURM_JOB_ID:-} || -n ${SLURM_CPUS_PER_TASK:-} ]]; then
        limit=${SLURM_CPUS_PER_TASK:-1}
        [[ $limit =~ ^[1-9][0-9]*$ ]] || die "Invalid SLURM_CPUS_PER_TASK: $limit"
        if [[ -z ${THREADS:-} ]]; then
            cores=(1)
            for t in 2 4 8; do
                if (( t <= limit )); then cores+=("$t"); fi
            done
        fi
    fi
fi
reps=${REPS:-$reps}
warm=${WARMUP:-$warm}
seed=${SEED:-2026}
for x in "$reps" "$warm" "$seed" "${cores[@]}"; do
    [[ $x =~ ^(0|[1-9][0-9]{0,8})$ ]] || die "Invalid integer: $x"
done
(( reps > 0 && seed > 0 )) || die "REPS and SEED must be positive"
for x in "${cores[@]}"; do
    (( x > 0 )) || die "Invalid thread count"
    if [[ $suite == scaling && -n ${limit:-} ]] && (( x > limit )); then
        die "THREADS requests $x CPUs, Slurm allocated $limit. Increase --cpus-per-task or reduce THREADS."
    fi
done
for x in "${devices[@]}"; do [[ $x == cpu || $x == gpu ]] || die "Invalid backend: $x"; done
for x in "${grids[@]}"; do
    [[ $x =~ ^[[:alnum:]_]+$ && -f data/$x.m ]] || die "Missing case data/$x.m"
done
if [[ ${PLAN_ONLY:-0} != 1 ]]; then
    if [[ -z ${SLURM_JOB_ID:-} && ${PF_LOCAL:-0} != 1 ]] && command -v srun >/dev/null; then
        die "Outside a Slurm allocation. Use srun with bash scripts/run.sh $suite (see README). For a standalone workstation set PF_LOCAL=1."
    fi
    [[ -x "$bin" ]] || die "Cannot execute $bin"
    if [[ $suite == validate || $suite == smoke ]]; then
        command -v python3 >/dev/null || die "Python 3.8+ is required for validation"
    fi
fi

# Jobs in this array contain only case IDs, identifiers and numeric CLI settings.
# File paths are passed separately and never evaluated as shell source.
jobs=()
add_job() {
    local method=$1 mode=$2 variant=$3
    shift 3
    if [[ -n ${METHODS:-} && " ${METHODS:-} " != *" $method "* ]]; then return 0; fi
    jobs+=("$grid,$device,$method,$mode,$variant,$*")
}
controls() {
    local v=$1 method
    shift
    if [[ $device == cpu ]]; then
        add_job klu solve "$v" "$@"
    else
        for method in none jacobi block; do add_job "$method" solve "$v" "$@"; done
    fi
    add_job ilu solve "$v" "$@"
    add_job ilu solve "${v}_rcm" --rcm "$@"
    for method in one two cost loss gain mapped; do add_job "$method" solve "$v" "$@"; done
}
cap64_controls() {
    local method restart=50
    case $suite in
        final-m100) restart=100 ;;
        final-m500) restart=500 ;;
    esac
    local common=(--eta 0.01 --restart "$restart" --limit 1000)
    if [[ $suite == final-profile ]]; then common+=(--profile); fi
    add_job one solve default "${common[@]}"
    add_job ilu solve default_rcm --rcm "${common[@]}"
    add_job cap64 solve default "${common[@]}"
    add_job cap64 solve delayed --delay "${common[@]}"
    if [[ $device == cpu ]]; then
        add_job klu solve default "${common[@]}"
    else
        for method in two gain loss cost; do add_job "$method" solve default "${common[@]}"; done
        # Reproduce the third round's dynamic Cap64: positive loss, relaxed
        # budgets, same dimension caps. Keep both timings of the first fit.
        local dynamic=(--bw 1000000 --bn 1000000 --pmax 64 --qmax 32)
        add_job loss solve cap64 "${dynamic[@]}" "${common[@]}"
        add_job loss solve cap64_immediate --immediate "${dynamic[@]}" "${common[@]}"
    fi
}
for grid in "${grids[@]}"; do
    for device in "${devices[@]}"; do
        case "$suite" in
            smoke)
                add_job gain fit default --profile
                add_job gain fit mixed --profile --immediate
                add_job gain solve default ;;
            validate)
                [[ $device == cpu ]] || continue
                add_job gain validate default
                add_job gain switch default
                if [[ $grid == case118 || $grid == case300 ]]; then add_job oracle solve default; fi ;;
            shapes)
                [[ $device == cpu ]] || continue
                add_job gain shapes default ;;
            main) controls default ;;
            final|final-m100|final-m500|final-profile) cap64_controls ;;
            sensitivity)
                controls tight --eta 1e-4
                controls adaptive --adaptive
                controls supplied --case-start ;;
            ablations)
                add_job gain solve default
                add_job gain solve immediate --immediate
                add_job gain solve small --pmax 32 --qmax 16
                add_job gain solve large --pmax 128 --qmax 64
                for w in 0 0.5 2; do add_job gain solve "bw$w" --bw "$w"; done
                for n in 0 0.125 0.5; do add_job gain solve "bn$n" --bn "$n"; done
                if [[ $device == gpu ]]; then
                    add_job gain solve serial --serial
                    add_job gain solve split --split
                    add_job gain solve widths --exact-widths
                    add_job gain solve separate --separate-pq
                    add_job gain solve nu1 --nu 1
                    add_job gain solve library --library
                fi ;;
            scaling)
                [[ $device == cpu ]] || continue
                for t in "${cores[@]}"; do add_job gain fit "t$t" --threads "$t"; done ;;
            profile)
                add_job gain fit default --profile
                add_job gain fit mixed --profile --immediate
                add_job gain linear default --profile
                add_job gain linear mixed --profile --immediate
                add_job gain solve default --profile
                if [[ $device == gpu ]]; then
                    add_job gain fit widths --profile --exact-widths
                    add_job gain fit separate --profile --separate-pq
                    add_job gain fit split --profile --split
                    add_job gain linear split --profile --split
                    add_job gain linear serial --profile --serial
                    add_job gain linear nu1 --profile --nu 1
                    add_job gain linear library --profile --library
                    add_job gain linear mixed_nu1 --profile --immediate --nu 1
                    add_job gain linear mixed_library --profile --immediate --library
                    for method in none jacobi block ilu one two cost loss mapped; do
                        add_job "$method" solve default --profile
                    done
                    add_job ilu solve default_rcm --profile --rcm
                fi ;;
        esac
    done
done
count=${#jobs[@]}
(( count > 0 )) || die "No jobs selected"
uses_gpu=0
for job in "${jobs[@]}"; do
    if [[ $job == *,gpu,* ]]; then uses_gpu=1; break; fi
done
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out" || die "Choose a new directory to avoid mixing experiments"

# Generate the whole manifest before starting. A stopped job still has an
# expected count for each variant and cannot produce spurious speedups.
state=$seed
{
    echo "tag,case,backend,method,mode,variant,rep,flags"
    for ((r=1; r<=reps; ++r)); do
        order=("${jobs[@]}")
        for ((i=count-1; i>0; --i)); do
            state=$((48271*state % 2147483647))
            j=$((state % (i+1)))
            tmp=${order[i]}; order[i]=${order[j]}; order[j]=$tmp
        done
        for job in "${order[@]}"; do
            IFS=, read -r grid device method mode variant flags <<< "$job"
            tag=${grid}_${device}_${method}_${variant//./p}_${mode}_r$r
            echo "$tag,$grid,$device,$method,$mode,$variant,$r,$flags"
        done
    done
} > "$out/plan.csv"
awk -F, 'seen[$1]++ { exit 1 }' "$out/plan.csv" || die "Duplicate cases, backends or thread counts"
echo "$((count*reps)) invocations in $out/plan.csv (warm-ups per invocation: $warm)"
if [[ ${PLAN_ONLY:-0} == 1 ]]; then exit 0; fi

export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE OMP_PROC_BIND=${OMP_PROC_BIND:-close} OMP_PLACES=${OMP_PLACES:-cores}
if [[ -n ${CONDA_PREFIX:-} && -d $CONDA_PREFIX/lib ]]; then
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
echo "Output: $out"
{
    date -u
    echo "suite=$suite seed=$seed reps=$reps warmup=$warm bin=$bin"
    git rev-parse HEAD || :
    uname -smr
    hostname
    env | grep -E '^(OMP_[A-Z_]+|OPENBLAS_NUM_THREADS|MKL_NUM_THREADS|BLIS_NUM_THREADS|VECLIB_MAXIMUM_THREADS|CUDA_VISIBLE_DEVICES|CONDA_PREFIX|SLURM_(JOB_ID|STEP_ID|JOB_PARTITION|JOB_NODELIST|CPUS_PER_TASK|MEM_PER_NODE|JOB_GPUS|STEP_GPUS|TRES_PER_TASK))='
    taskset -pc $$ || :
    lscpu || :
    if (( uses_gpu )); then
        nvidia-smi --query-gpu=index,name,driver_version,clocks.sm,clocks.mem,memory.total --format=csv || :
    fi
    nvcc --version || :
    c++ --version || :
    sha256sum "$bin" data/*.m || :
    grep -E '^(CMAKE_(BUILD_TYPE|CXX_FLAGS|CUDA_FLAGS|CUDA_ARCHITECTURES|PREFIX_PATH)|KLU_LIBRARY|LAPACKE_LIBRARY)' "$(dirname -- "$bin")/CMakeCache.txt" || :
    if command -v ldd >/dev/null; then ldd "$bin" || :; fi
} > "$out/environment.txt" 2>&1
printf 'tag,exit\n' > "$out/exits.csv"
query="$(dirname -- "$bin")/device_query"
if (( uses_gpu )) && [[ -x $query ]]; then
    "$query" >> "$out/environment.txt" 2>&1 || die "CUDA device query failed. See $out/environment.txt and check the Slurm GPU allocation."
fi
index=0
driver_errors=0
while IFS=, read -r tag grid device method mode variant r flags; do
    if [[ $tag == tag ]]; then continue; fi
    read -ra args <<< "$flags"
    index=$((index+1))
    echo "[$index/$((count*reps))] $tag"
    code=0
    "$bin" --case "data/$grid.m" --backend "$device" --method "$method" \
        --mode "$mode" --warmup "$warm" --repeat 1 --out "$out" --tag "$tag" \
        ${args[@]+"${args[@]}"} </dev/null > "$out/$tag.log" 2>&1 || code=$?
    echo "$tag,$code" >> "$out/exits.csv"
    if (( code != 0 )); then echo "Exit $code, see $out/$tag.log" >&2; fi
    if (( code > 1 )) || [[ ! -s "$out/$tag.csv" ]] || ! awk 'END {exit NR!=2}' "$out/$tag.csv"; then
        driver_errors=$((driver_errors+1))
    fi
done < "$out/plan.csv"
if command -v python3 >/dev/null; then
    case "$suite" in
        smoke) python3 scripts/summarize.py "$out" --strict --compare-smoke ;;
        validate|shapes) python3 scripts/summarize.py "$out" --strict ;;
        *) python3 scripts/summarize.py "$out" ;;
    esac
else
    echo "To summarize later, run python3 scripts/summarize.py \"$out\""
fi
(( driver_errors == 0 )) || die "$driver_errors abnormal exits or missing trial records. Inspect the logs."
