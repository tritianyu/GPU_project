# Running the comparison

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

* `failures.csv` lists missing runs, unsuccessful solves, malformed records,
  abnormal exits and solves exceeding the final mismatch tolerance of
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
  forcing policy. The chosen reference is recorded. Keep all three CPU
  controls for the report. Both ratios exclude zero-step solves. Check the
  final states before reporting either ratio.
* For scaling, `S_a`, `efficiency` and `cost_ms` use the CPU numerical
  `fit_ms` field at one and at the requested number of threads. The profiled
  `device_fit_ms` is separate. Use unprofiled `solve` rows for end-to-end
  comparisons and the `*.steps.csv` files for the step-by-step analysis.
