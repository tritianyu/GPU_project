# Running the comparison

For the Cap64 campaign, activate `gpu_deps` on the Nash login node and run
`bash scripts/final.sh`. The driver builds, verifies CPU and CUDA support
selection and runs each grid in its own Slurm allocation. Use
`bash scripts/final.sh --plan` to print the workload without a build or GPU.
The `main` phase of this driver uses the `final` suite below. The older suite
named `main` remains available for reproducing the earlier experiment.
The default driver also runs a separate `m500` phase on the 13,659-bus grid.
Use `bash scripts/final.sh m500` to repeat just that phase after preflight.
It retains the 1,000-step limit and both tolerances. The `main` phase still
records failures at restart 50. Never pool these timing groups.

For the complete Nash workflow see [the experiment checklist](EXPERIMENTS.md).
The one-command pilot builds in `build-nash`. Set `export BIN=build-nash/pfbench`
before the commands below if you used that build.

On Nash, activate `gpu_deps` and build on the login node following the
[root README](../README.md). Submit one task per suite from the repository
root. Each suite launches its trials sequentially in the same allocation.
Only manifest generation (`PLAN_ONLY=1`) needs no compute node.

```bash
micromamba activate gpu_deps
srun --ntasks=1 --cpus-per-task=1 --mem=4G bash scripts/run.sh validate runs/check
srun --gres=shard:1 --cpus-per-task=4 --mem=4G bash scripts/run.sh smoke runs/smoke
CASES="case118 case300" REPS=1 WARMUP=0 METHODS="gain ilu klu" \
  srun --gres=shard:1 --cpus-per-task=4 --mem=4G bash scripts/run.sh main runs/pilot
```

Each suite creates a fresh directory. If no path is specified, it uses
`runs/<suite>-<job ID>` under Slurm or a UTC timestamp on a workstation.
Give distinct output paths when repeating the same suite inside a single job.
Within an interactive compute shell the command is simply `bash scripts/run.sh smoke`.
Outside an allocation, the runner exits with a reminder when it finds `srun`
on PATH. Set `PF_LOCAL=1` for a standalone workstation with Slurm tools.

Inspect `failures.csv` and the per-trial logs first. The validate and smoke
suites return a nonzero status on any trial failure. Smoke also checks matching
CPU/GPU exports with Python, writes `comparisons.txt`, and returns a nonzero
status for mismatches. To repeat the checks use
`python3 scripts/summarize.py runs/smoke --strict --compare-smoke`.
In particular, verify
that the intended KLU, CUDA and OpenMP components were built. A smoke run
can expose a convergence failure even when the numerical checks pass.
To inspect individual comparisons on the same initial Jacobian, run
the following commands.

```bash
python3 scripts/compare.py runs/smoke/case118_{cpu,gpu}_gain_default_fit_r1.inverse.csv
python3 scripts/compare.py runs/smoke/case118_{cpu,gpu}_gain_default_fit_r1.tiles.csv
python3 scripts/compare.py runs/smoke/case118_{cpu,gpu}_gain_mixed_fit_r1.tiles.csv
python3 scripts/compare.py runs/smoke/case118_{cpu,gpu}_gain_mixed_fit_r1.inverse.csv
python3 scripts/compare.py runs/smoke/case118_{cpu,gpu}_gain_default_solve_r1.state.csv
```

The brace expansions above need Bash. Only compare final states after both
solves converge. Angles are in radians and are compared modulo a full turn.
The comparator checks the structural index sets and integer decisions
exactly, then checks each floating-point difference against
`atol + rtol * max(abs(x), abs(y))`. The two tolerances default to
`1e-8` and can be set with `--atol` and `--rtol`. A changed selection
may reflect a near tie. Inspect the two score columns before drawing a
conclusion. A converged residual alone cannot distinguish multiple roots.

## Suites

| Suite | Coverage | Default cases | Timed repetitions / warm-ups |
|---|---|---|---|
| `final` | Five CPU and ten GPU configurations including four GPU Cap64 schedules | all six | 5 / 3 |
| `final-profile` | Instrumented runs of the ten GPU configurations | 1354, 9241 | 1 / 1 |
| `final-m100` | Same as final, with restart length 100 | all six | 5 / 3 |
| `final-m500` | Same 15 controls at restart 500, stored separately | 13659 | 3 / 1 |
| `validate` | CPU local consistency, PV-to-PQ map rebuild, small oracle solve | 118, 300 | 1 / 0 |
| `smoke` | CPU and GPU first fit with diagnostics, then a full solve | 118 | 1 / 0 |
| `shapes` | Sizes at both radii, one-hop fit and loss excluded by each cap | all six | 1 / 0 |
| `main` | End-to-end reference and SPAI solvers | all six | 11 / 3 |
| `ablations` | Caps, one budget at a time, delay, GPU schedule, QR, row products | all six | 11 / 3 |
| `sensitivity` | Main comparisons under tighter or adaptive forcing and supplied voltages, one change at a time | all six | 11 / 3 |
| `profile` | Instrumented fits, initial linear systems and full solves with GPU controls | 118, 1354 | 1 / 1 |
| `scaling` | CPU fit with 1, 2, 4 and 8 threads up to the CPU allocation | 1354, 9241 | 11 / 3 |

The main suite pairs sequential C++ and CUDA for `one`, `two`, `cost`,
`loss`, `gain` and the exploratory `mapped` ordering. It includes CPU KLU,
both orderings of ILU(0) on each backend, and GPU controls `none`,
`jacobi` and `block`. A full two-hop fit can be expensive at high-degree
buses. Confirm memory headroom on one case before a long batch. The main
suite defaults to 20 variants per case, or 1,320 solver invocations. Each
invocation is a separate process with its own warm-ups and one timed run.
Warm-ups are excluded from the timing distribution. Each repetition
shuffles all case and variant combinations without replacement.

```bash
PLAN_ONLY=1 bash scripts/run.sh main runs/preview
srun --ntasks=1 --cpus-per-task=1 --mem=4G bash scripts/run.sh shapes runs/shapes
srun --ntasks=1 --cpus-per-task=4 --mem=4G bash scripts/run.sh scaling runs/scaling
CASES=case118 sbatch --time=00:30:00 scripts/run.sbatch main
CASES=case1354pegase sbatch --mem=8G --time=01:00:00 scripts/run.sbatch ablations
CASES=case118 REPS=3 sbatch --time=00:30:00 scripts/run.sbatch profile
CASES=case300 sbatch --time=01:00:00 scripts/run.sbatch sensitivity
```

The example time and memory requests are adjustable. Check the partition limits
and pilot data first. The GPU batch script defaults to one shard, four CPUs and
4G of host memory. It runs on the allocated node and inherits the activated
environment under the default Slurm export policy. Submit with the repository
root as your working directory. Find the log in `pfbench-<job ID>.out` and
the host, Slurm allocation, loaded library paths and device details in
`environment.txt`. A shard may share GPU resources with other users.
For reliable comparisons preserve the scheduling details and timing spread.

The default scaling sequence stops at `SLURM_CPUS_PER_TASK` (one if omitted
under Slurm). Explicit `THREADS` values above the allocation cause an error.
To include eight threads request `--cpus-per-task=8` and omit `THREADS`.

Use `PLAN_ONLY=1` to write the randomized manifest without launching a
solver. Override `BIN`, `SEED` (default 2026), `REPS` and `WARMUP` as
needed. `CASES` takes space-separated file stems in `data/`. `BACKENDS`
and `METHODS` filter the variants available in each suite. Set
`BACKENDS=cpu` for a CPU-only pilot. Reserve enough physical CPU cores for
the largest `THREADS` value and keep 1 as a reference. The runner requests
single-threaded BLAS and records environment details on a best-effort basis.
Keep the build log, toolkit versions and job allocation with the CSVs.

## Reading the outputs

The runner records `plan.csv` before the first launch, `exits.csv` as trials
finish and a log per trial. Solver failures do not interrupt the remaining
schedule. A missing output file makes the runner exit with an error after
the schedule finishes. Python 3.8+ with the standard library regenerates
both summary files automatically when available. Substitute the actual output
directory in `python3 scripts/summarize.py runs/main-12345` to rebuild them later, including
after a scheduler interruption.

* `failures.csv` lists missing runs, unsuccessful solves, failed warm-ups,
  malformed records, abnormal exits, invalid linear residuals and solves exceeding the final mismatch tolerance of
  `1e-8`. Review failures before comparing timings.
* `summary.csv` gives the expected and successful counts per variant.
  Each metric is the median across all planned repetitions, with
  `_iqr` giving the inclusive 75th minus 25th percentile. A single
  observation has no IQR. Partial groups retain their counts only.
  `per_apply_ms` divides each trial's cumulative application time by its
  application count before aggregation. Unmeasured metrics stay empty.
* `S_alg` divides the matched sequential median by the GPU median for the
  same SPAI variant. `R_solver` uses the fastest successful reference median
  among the included CPU KLU and ILU(0) orderings with matching start and
  forcing policy. The final suite uses KLU and reordered ILU(0).
  Both ratios exclude zero-step solves.
* For Cap64 runs, `state-checks.csv` records maximum absolute differences in
  angles (modulo a full turn) and free magnitudes against one converged state,
  preferring CPU KLU. A missing state or a difference above `1e-8` flags a run
  for review and suppresses `S_alg` and `R_solver` for that group.
  `cap64-pairs.csv` compares the dynamic and static median times separately
  for each activation schedule. The ratio requires complete, unprofiled
  groups, full selection of the eligible buses after activation, equal slot
  counts, GMRES cycle lengths per step, and matching backtracks. All states
  within a pair are compared with its first static result to within `1e-8`.
  The separate `reference_review` flag preserves any warning against the
  common reference, which can stop at a slightly different voltage.
  Values above one favor static construction. Per-trial step sums include
  `layouts`, `oversize`, `fallback` and phase timings. The fields `selected`,
  `eligible`, `nnz`, `fill`, `gain`, `loss` and `ratio` refer to the final fit.
* `cycle_residuals` stores the true relative residual at each completed
  cycle, in the order of `cycle_lengths`. For successful iterative solves,
  `basis_bytes` gives the allocated FP64 basis size and `cgs2_flops` models
  four basis passes per Arnoldi step. Neither is a hardware counter.
* For scaling, `S_a`, `efficiency` and `cost_ms` use the CPU numerical
  `fit_ms` field at one and at the requested number of threads. The profiled
  `device_fit_ms` is separate. Use unprofiled `solve` rows for end-to-end
  comparisons and the `*.steps.csv` files for the step-by-step analysis.

## Reproducing the sequential restart check

The report's Table 5 is a convergence check on one CPU. To repeat it after a
Nash build, run the following from the repository root. This is optional.
The default campaign already compares restart lengths 50 and 500. Exit 1
with a solver record is expected for several short cycles. Inspect each
last step's `valid`, `linear_rel`, `cycle_lengths` and `cycle_residuals`.

```bash
mkdir -p runs
out=$(mktemp -d runs/restart-check-XXXXXXXX)
srun --ntasks=1 --cpus-per-task=1 --mem=4G bash -eu -s -- "$out" <<'BASH'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for m in 50 100 200 300 400 500; do
  for schedule in immediate delayed; do
    flags=()
    if [[ $schedule == delayed ]]; then flags=(--delay); fi
    tag="cap64_${schedule}_m$m"
    code=0
    build-nash/pfbench --case data/case13659pegase.m --backend cpu --method cap64 \
      "${flags[@]}" --restart "$m" --limit 1000 --eta 0.01 --tol 1e-8 \
      --out "$1" --tag "$tag" || code=$?
    if (( code > 1 )) || [[ ! -s "$1/$tag.csv" ]]; then exit 2; fi
  done
done
BASH
```
